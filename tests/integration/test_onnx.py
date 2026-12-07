import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from aeris.runtime.onnx import OnnxModel, export_onnx


def test_onnx_export_preserves_logits_with_variable_batch(tmp_path):
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 3, padding=1), torch.nn.AvgPool2d(2)).eval()
    destination = tmp_path / "dynamic.onnx"
    export_onnx(model, 16, destination)
    runtime = OnnxModel(destination, threads=1)
    generator = torch.Generator().manual_seed(2026)
    with torch.inference_mode():
        for batch in (1, 3):
            image = torch.rand((batch, 3, 16, 16), generator=generator)
            torch.testing.assert_close(runtime(image), model(image), atol=1e-6, rtol=1e-5)
