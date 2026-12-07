"""Compare ONNX Runtime and PyTorch with the frozen CPU inference pipeline."""

import platform
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from aeris.calibration.frozen import FrozenCalibration, load_freeze, sha256
from aeris.eval.pipeline import load_evaluation
from aeris.infer.output import _building_record
from aeris.infer.pipeline import InferencePipeline, Prediction
from aeris.runtime.benchmark import benchmark_inputs, open_benchmark_pairs
from aeris.train.common import git_commit, write_run_report

OPSET = 18
LOGIT_ATOL = 1e-3
CONFIDENCE_ATOL = 1e-4


class OnnxModel(nn.Module):
    def __init__(self, path: Path, threads: int):
        super().__init__()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        scores, = self.session.run(["logits"], {"image": inputs.numpy()})
        return torch.from_numpy(scores)


def export_onnx(model: nn.Module, side: int, path: Path) -> None:
    torch.onnx.export(
        model, (torch.zeros((2, 3, side, side)),), path, dynamo=True,
        input_names=["image"], output_names=["logits"], opset_version=OPSET,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), external_data=False,
    )
    onnx.checker.check_model(str(path))


def _compare_prediction(expected: Prediction, actual: Prediction, frozen: FrozenCalibration) -> dict:
    geometry = abs(len(expected.detections) - len(actual.detections))
    classes = reviews = 0
    max_logit_delta = max_confidence_delta = 0.0
    for first, second in zip(expected.detections, actual.detections):
        if (first.footprint.building_id != second.footprint.building_id
                or first.footprint.bbox != second.footprint.bbox
                or not np.array_equal(first.footprint.pixels, second.footprint.pixels)):
            geometry += 1
            continue
        a, b = _building_record(first, frozen), _building_record(second, frozen)
        classes += a["damage_class_id"] != b["damage_class_id"]
        reviews += a["manual_review"] != b["manual_review"]
        max_logit_delta = max(max_logit_delta, float(np.abs(np.asarray(first.logits) - second.logits).max()))
        max_confidence_delta = max(max_confidence_delta, abs(a["confidence"] - b["confidence"]))
    localization = int(np.count_nonzero(expected.localization != actual.localization))
    damage = int(np.count_nonzero(expected.damage != actual.damage))
    filter_delta = actual.filtered_components - expected.filtered_components
    return {
        "pytorch_candidates": len(expected.detections), "onnx_candidates": len(actual.detections),
        "candidate_geometry_mismatches": geometry, "damage_class_mismatches": classes, "review_mismatches": reviews,
        "localization_pixel_mismatches": localization, "damage_pixel_mismatches": damage,
        "filtered_components_delta": filter_delta, "max_logit_abs_delta": max_logit_delta,
        "max_confidence_abs_delta": max_confidence_delta,
        "pass": (not any((geometry, classes, reviews, localization, damage, filter_delta))
                 and max_logit_delta <= LOGIT_ATOL and max_confidence_delta <= CONFIDENCE_ATOL),
    }


def compare_onnx(config: Path, data_config: Path, freeze_path: Path, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"ONNX output already exists: {output}")
    evaluation = load_evaluation(config, data_config, "cpu")
    pytorch = evaluation.pipeline
    frozen = load_freeze(freeze_path)
    frozen.check_model(evaluation.identity, pytorch.settings)
    if frozen.record["config_sha256"] != sha256(config) or frozen.record["manifest_sha256"] != evaluation.split["manifest_sha256"]:
        raise ValueError("ONNX comparison inputs differ from the G4 freeze")
    chosen = benchmark_inputs(evaluation)
    output.parent.mkdir(parents=True, exist_ok=True)
    warmups, repeats = 20, 200
    threads = torch.get_num_threads()
    with TemporaryDirectory(prefix=".onnx-", dir=output.parent) as work, ExitStack() as stack:
        stage = Path(work)
        loc, damage = stage / "localization.onnx", stage / "damage.onnx"
        export_onnx(pytorch.localization, pytorch.settings.localization_crop_size, loc)
        export_onnx(pytorch.damage, pytorch.settings.damage_crop_size, damage)
        runtime = InferencePipeline(OnnxModel(loc, threads), OnnxModel(damage, threads),
                                    pytorch.settings, torch.device("cpu"), amp=False)
        pairs = open_benchmark_pairs(evaluation, chosen, stack)
        parity = []
        for row, pair in zip(chosen, pairs, strict=True):
            parity.append({
                "sample_id": row["sample_id"], "image_sha256": {p: row["sha256"][f"{p}_image"] for p in ("pre", "post")},
                **_compare_prediction(pytorch.predict(*pair), runtime.predict(*pair), frozen),
            })
        print(f"ONNX parity: {sum(row['pass'] for row in parity)}/{len(parity)}; measuring CPU latency", flush=True)
        engines = [("pytorch", pytorch), ("onnxruntime", runtime)]
        timings = {name: [] for name, _ in engines}
        for index in range(warmups + repeats):
            pair = pairs[index % len(pairs)]
            order = engines if (index // len(pairs)) % 2 == 0 else reversed(engines)
            for name, engine in order:
                started = perf_counter_ns()
                prediction = engine.predict(*pair)
                [_building_record(detection, frozen) for detection in prediction.detections]
                elapsed = (perf_counter_ns() - started) / 1e6
                if index >= warmups:
                    timings[name].append(elapsed)
            if index >= warmups and (index - warmups + 1) % 50 == 0:
                print(f"ONNX latency: {index - warmups + 1}/{repeats} paired measurements", flush=True)
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(),
            "freeze_sha256": frozen.sha256, "model": evaluation.identity, "partition": "validation",
            "torch": str(torch.__version__), "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "python": platform.python_version(), "opset": OPSET, "provider": "CPUExecutionProvider",
            "threads": threads, "precision": "float32", "warmups": warmups, "measurements": repeats,
            "logit_atol": LOGIT_ATOL, "confidence_atol": CONFIDENCE_ATOL, "parity": parity,
            "all_pairs_pass": all(item["pass"] for item in parity),
            "exports": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in (loc, damage)},
            "latency": {name: {"p50_ms": float(np.percentile(values, 50)),
                               "p95_ms": float(np.percentile(values, 95)), "times_ms": values}
                        for name, values in timings.items()},
        }
        write_run_report(stage / "results.json", report)
        stage.rename(output)
    return report
