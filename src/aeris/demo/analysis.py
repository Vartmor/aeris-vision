"""Validate local uploads and present the frozen inference outputs."""

import csv
import json
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
from PIL.ImageColor import getrgb

MAX_UPLOAD_MIB = 20
MAX_PIXELS = 2048**2
CLASS_LABELS = {1: "Hasarsız", 2: "Hafif hasar", 3: "Ağır hasar", 4: "Yıkılmış"}
CLASS_COLORS = {1: "#62bcab", 2: "#f1c65e", 3: "#ed885f", 4: "#d14f76"}
MASK_LABELS = ("Hasar sınıfları", "Bina maskesi")


@dataclass(frozen=True, slots=True)
class Analysis:
    pre: Image.Image
    post: Image.Image
    localization: np.ndarray
    damage: np.ndarray
    record: dict


def decode_upload(data: bytes, label: str) -> Image.Image:
    if len(data) > MAX_UPLOAD_MIB * 2**20:
        raise ValueError(f"{label} görüntüsü {MAX_UPLOAD_MIB} MiB sınırını aşıyor.")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"{label} için tek kareli bir RGB PNG veya JPEG seç.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"{label} görüntüsü 4.194.304 piksel sınırını aşıyor.")
            return image.copy()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{label} görüntüsü açılamadı. Geçerli bir PNG veya JPEG seç.") from error


def analyze_pair(pre_data: bytes, post_data: bytes, config: Path, freeze: Path, device: str) -> Analysis:
    pre = decode_upload(pre_data, "Afet öncesi")
    post = decode_upload(post_data, "Afet sonrası")
    if pre.size != post.size:
        raise ValueError("İki görüntü aynı genişlik ve yükseklikte olmalı.")

    from aeris.infer.output import predict_pair

    prediction, record = predict_pair(pre, post, config, device=device, calibration_path=freeze, sample_id="local-pair")
    return Analysis(pre, post, prediction.localization, prediction.damage, record)


def overlay(result: Analysis, layer: str, *, review_markers: bool) -> Image.Image:
    if layer not in MASK_LABELS:
        raise ValueError(f"Unknown mask layer: {layer}")
    mask, palette = (result.damage, CLASS_COLORS) if layer == MASK_LABELS[0] else (
        result.localization, {1: CLASS_COLORS[1]},
    )
    lookup = np.zeros((len(palette) + 1, 4), dtype=np.uint8)
    for label, color in palette.items():
        lookup[label] = (*getrgb(color), 175)
    blended = Image.alpha_composite(result.post.convert("RGBA"), Image.fromarray(lookup[mask])).convert("RGB")
    if review_markers:
        draw = ImageDraw.Draw(blended)
        for building in result.record["buildings"]:
            if building["manual_review"]:
                left, top, right, bottom = building["bbox_xyxy"]
                draw.rectangle((left - 1, top - 1, right, bottom), outline="#281a24", width=1)
                draw.rectangle((left, top, right - 1, bottom - 1), outline="white", width=1)
    return blended


def export_result(result: Analysis) -> bytes:
    csv_output = StringIO(newline="")
    writer = csv.writer(csv_output)
    writer.writerow(("building_id", "x_min", "y_min", "x_max", "y_max", "area_pixels", "predicted_class",
                     "confidence", "manual_review"))
    for building in result.record["buildings"]:
        writer.writerow((building["building_id"], *building["bbox_xyxy"], building["area_pixels"],
                         building["predicted_class"], building["confidence"], building["manual_review"]))
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        output.writestr("prediction.json", json.dumps(result.record, indent=2, allow_nan=False) + "\n")
        output.writestr("buildings.csv", csv_output.getvalue())
        for name, mask in (("localization", result.localization), ("damage", result.damage)):
            encoded = BytesIO()
            Image.fromarray(mask).save(encoded, format="PNG")
            output.writestr(result.record["masks"][name], encoded.getvalue())
    return archive.getvalue()
