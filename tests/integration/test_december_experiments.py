import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from aeris.data.damage import DamageCrop
from aeris.models.temporal import SiameseDamage
from aeris.robustness.experiment import BORDER, CONDITIONS, interior, perturb
from aeris.train.temporal import PairedCrops


def test_shifts_keep_pre_image_and_share_one_valid_target_region():
    shape = (32, 35, 3)
    source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape).astype(np.uint8)
    post = Image.fromarray(source)
    pre = Image.new("RGB", post.size)
    shifts = {(condition["dx"], condition["dy"]) for condition in CONDITIONS if condition["kind"] == "shift"}
    assert shifts == {(offset, 0) for offset in (-8, -4, -2, 2, 4, 8)} | {
        (0, offset) for offset in (-8, -4, -2, 2, 4, 8)
    }
    for dx, dy in shifts:
        kept, changed = perturb(pre, post, {"kind": "shift", "dx": dx, "dy": dy})
        assert kept is pre
        np.testing.assert_array_equal(
            np.asarray(changed)[BORDER:-BORDER, BORDER:-BORDER],
            source[BORDER - dy:shape[0] - BORDER - dy, BORDER - dx:shape[1] - BORDER - dx],
        )
    mask = interior(np.ones(shape[:2], dtype=np.uint8))
    assert mask.sum() == (shape[0] - 2 * BORDER) * (shape[1] - 2 * BORDER)
    assert mask[:BORDER].sum() == mask[:, -BORDER:].sum() == 0


def test_siamese_uses_same_augmentation_for_both_views(tmp_path):
    crop = DamageCrop("sample", tmp_path / "post.png", None, 0, None, (0, 0, 3, 3), 3)
    pre_file, post_file = tmp_path / "pre.npy", tmp_path / "post.npy"
    post = np.arange(27, dtype=np.uint8).reshape(1, 3, 3, 3)
    np.save(pre_file, post + 12)
    np.save(post_file, post)
    aug = PairedCrops([crop], pre_file, post_file, train=True)
    clean, _ = PairedCrops([crop], pre_file, post_file, train=False)[0]
    control = PairedCrops([crop], None, post_file, train=True)
    for seed in range(4):
        torch.manual_seed(seed)
        pair, label = aug[0]
        torch.manual_seed(seed)
        identical, _ = control[0]
        assert label == 2
        torch.testing.assert_close(pair[1], identical[0])
        torch.testing.assert_close(identical[0], identical[1])
        assert any(torch.equal(pair, augmented) for augmented in (
            clean, clean.flip((-1,)), clean.flip((-2,)), clean.flip((-1, -2)),
        ))


def test_identical_views_have_zero_feature_difference():
    torch.set_num_threads(2)
    model = SiameseDamage().eval()
    received = []
    model.head.register_forward_pre_hook(lambda _, input: received.append(input[0]))
    first = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        assert model(torch.stack((first, first), dim=1)).shape == (2, 4)
        assert model(torch.stack((first, torch.zeros_like(first)), dim=1)).shape == (2, 4)
    assert torch.count_nonzero(received[0][:, 1024:]).item() == 0
    assert torch.count_nonzero(received[1][:, 1024:]).item() > 0
