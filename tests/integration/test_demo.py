import csv
import json
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from aeris.demo.analysis import MASK_LABELS, Analysis, analyze_pair, decode_upload, export_result, overlay


def png(mode, size):
    data = BytesIO()
    Image.new(mode, size).save(data, format="PNG")
    return data.getvalue()


def test_demo_rejects_invalid_uploads_before_inference():
    with pytest.raises(ValueError, match="açılamadı"):
        decode_upload(b"not a PNG", "Afet öncesi")
    with pytest.raises(ValueError, match="RGB"):
        decode_upload(png("RGBA", (10, 10)), "Afet öncesi")
    with pytest.raises(ValueError, match="aynı genişlik"):
        analyze_pair(png("RGB", (10, 10)), png("RGB", (11, 10)), Path("unused"), Path("unused"), "cpu")


def test_demo_keeps_review_markers_separate_from_exported_class_masks():
    post = Image.new("RGB", (8, 8))
    damage = np.zeros((8, 8), dtype=np.uint8)
    damage[2:6, 2:6] = 3
    loc = (damage != 0).astype(np.uint8)
    building = {"building_id": "c00001", "bbox_xyxy": [2, 2, 6, 6], "area_pixels": 16,
                "predicted_class": "major_damage", "confidence": 0.36, "manual_review": True}
    record = {"buildings": [building], "masks": {"localization": "localization.png", "damage": "damage.png"}}
    analysis = Analysis(post, post, loc, damage, record)

    plain = overlay(analysis, MASK_LABELS[0], review_markers=False)
    marked = overlay(analysis, MASK_LABELS[0], review_markers=True)
    assert plain.getpixel((0, 0)) == post.getpixel((0, 0))
    assert marked.getpixel((2, 2)) == (255, 255, 255)
    assert plain.getpixel((3, 3)) == marked.getpixel((3, 3))

    with ZipFile(BytesIO(export_result(analysis))) as archive:
        assert set(archive.namelist()) == {"prediction.json", "buildings.csv", "localization.png", "damage.png"}
        assert json.loads(archive.read("prediction.json")) == record
        row, = csv.DictReader(StringIO(archive.read("buildings.csv").decode()))
        assert row["building_id"] == "c00001"
        assert row["manual_review"] == "True" and row["confidence"] == "0.36"
        for name, expected in (("localization", loc), ("damage", damage)):
            with Image.open(BytesIO(archive.read(name + ".png"))) as exported:
                np.testing.assert_array_equal(np.asarray(exported), expected)
