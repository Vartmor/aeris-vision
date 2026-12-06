"""Measure blur, JPEG and post-image displacement on the frozen release model."""

import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from aeris.calibration.frozen import sha256
from aeris.data.targets import target_path
from aeris.eval.g4 import _verify_protocol
from aeris.eval.pipeline import load_evaluation
from aeris.eval.xview2 import MaskPair, score_mask_pairs
from aeris.train.common import git_commit

SEED = 2026
VALIDATION_IMAGES = 64
BORDER = 8
CONDITIONS = [
    {"kind": "clean"},
    *({"kind": "blur", "sigma": sigma} for sigma in (1, 2, 3)),
    *({"kind": "jpeg", "quality": quality} for quality in (80, 50, 25)),
    *({"kind": "shift", "dx": sign * pixels if axis == "x" else 0,
       "dy": sign * pixels if axis == "y" else 0}
      for pixels in (2, 4, 8) for axis in ("x", "y") for sign in (-1, 1)),
]


def perturb(pre: Image.Image, post: Image.Image, condition: dict) -> tuple[Image.Image, Image.Image]:
    kind = condition["kind"]
    if kind == "clean":
        return pre, post
    if kind == "blur":
        return tuple(image.filter(ImageFilter.GaussianBlur(condition["sigma"])) for image in (pre, post))
    if kind == "jpeg":
        result = []
        for image in (pre, post):
            with BytesIO() as encoded:
                image.save(encoded, "JPEG", quality=condition["quality"], subsampling=2)
                encoded.seek(0)
                with Image.open(encoded, formats=["JPEG"]) as decoded:
                    result.append(decoded.convert("RGB"))
        return tuple(result)
    if kind == "shift":
        shifted = Image.new("RGB", post.size, (124, 116, 104))
        shifted.paste(post, (condition["dx"], condition["dy"]))
        return pre, shifted
    raise ValueError(f"Unknown perturbation: {kind}")


def interior(mask: np.ndarray) -> np.ndarray:
    """Use the same evaluation area for every condition, including the baseline."""
    masked = np.zeros_like(mask)
    masked[BORDER:-BORDER, BORDER:-BORDER] = mask[BORDER:-BORDER, BORDER:-BORDER]
    return masked


def _read_image(path: Path, digest: str) -> Image.Image:
    if sha256(path) != digest:
        raise ValueError(f"{path}: source differs from the frozen manifest")
    with Image.open(path, formats=["PNG"]) as image:
        return image.copy()


def _inputs(evaluation, samples: list[str]):
    for key in samples:
        row = evaluation.records[key]
        images, masks = [], []
        for phase in ("pre", "post"):
            path = evaluation.raw / row[f"{phase}_image_path"]
            images.append(_read_image(path, row["sha256"][f"{phase}_image"]))
            target = _read_image(target_path(path), row["sha256"][f"{phase}_target"])
            masks.append(interior(np.asarray(target)))
        yield key, *images, *masks


def _shift_example(stage: Path, key: str, condition: dict, post, shifted, original, changed) -> dict | None:
    for clean, shifted_detection in zip(original, changed, strict=True):
        if clean.footprint.bbox != shifted_detection.footprint.bbox:
            raise ValueError("Post-image shift changed pre-image localization candidates")
        if clean.damage_class == shifted_detection.damage_class:
            continue
        left, top, right, bottom = clean.footprint.bbox
        if min(left, top, post.width - right, post.height - bottom) < BORDER + 12:
            continue
        crop = left - 12, top - 12, right + 12, bottom + 12
        canvas = Image.new("RGB", (608, 300), "#281a24")
        for index, source in enumerate((post, shifted)):
            panel = source.crop(crop)
            scale = min(300 / panel.width, 300 / panel.height)
            panel = panel.resize((round(scale * panel.width), round(scale * panel.height)), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(panel)
            draw.rectangle((12 * scale, 12 * scale, (right - left + 12) * scale, (bottom - top + 12) * scale),
                           outline="#65f7d0", width=2)
            canvas.paste(panel, (304 * index + (300 - panel.width) // 2, (300 - panel.height) // 2))
        canvas.save(stage / "shift-example.png")
        return {
            "sample_id": key, "shift": condition, "bbox_xyxy": clean.footprint.bbox,
            "clean_class_id": clean.damage_class, "shifted_class_id": shifted_detection.damage_class,
        }
    return None


def evaluate_robustness(config: Path, data: Path, freeze: Path, output: Path, device: str) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    evaluation = load_evaluation(config, data, device)
    frozen = _verify_protocol(evaluation, config, freeze)
    partition = evaluation.split["partitions"]["validation"]
    samples = sorted(Random(SEED).sample(partition, min(len(partition), VALIDATION_IMAGES)))
    support: Counter = Counter()
    for key in samples:
        support.update(evaluation.records[key]["damage_class_counts"])
    protocol = {
        "seed": SEED, "partition": "validation", "samples": samples, "label_counts": dict(support),
        "conditions": CONDITIONS, "common_excluded_border_px": BORDER,
        "perturbed_inputs": {"blur": ["pre", "post"], "jpeg": ["pre", "post"], "shift": ["post"]},
        "jpeg_subsampling": "4:2:0", "shift_fill_rgb": [124, 116, 104], "freeze_sha256": frozen.sha256,
        "git_commit": git_commit(), "evaluator_sha256": sha256(Path(__file__)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".robustness-") as temporary:
        stage = Path(temporary)
        (stage / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        rows, example = [], None
        pipeline = evaluation.pipeline
        clean_detections = {}

        def predictions(condition: dict):
            nonlocal example
            for key, pre, post, loc, dmg in _inputs(evaluation, samples):
                perturbed_pre, perturbed_post = perturb(pre, post, condition)
                prediction = pipeline.predict(perturbed_pre, perturbed_post)
                if condition["kind"] == "clean":
                    clean_detections[key] = prediction.detections
                elif condition["kind"] == "shift" and example is None:
                    example = _shift_example(stage, key, condition, post, perturbed_post,
                                             clean_detections[key], prediction.detections)
                yield MaskPair(interior(prediction.localization), interior(prediction.damage), loc, dmg, key)

        for condition in CONDITIONS:
            scores = score_mask_pairs(predictions(condition)).to_dict()
            baseline = rows[0]["scores"] if rows else scores
            delta = {metric: scores[metric] - baseline[metric] for metric in ("damage_f1", "localization_f1", "score")}
            rows.append({"condition": condition, "scores": scores, "delta": delta})
            print(f"{condition}: damage F1={scores['damage_f1']:.5f}, delta={delta['damage_f1']:+.5f}", flush=True)
        report = {"protocol": protocol, "model": evaluation.identity, "conditions": rows, "shift_example": example}
        (stage / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    return report
