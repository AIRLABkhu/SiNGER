"""Compatibility contract for the native ADE20K color wrapper."""
import importlib
import sys
from pathlib import Path
from types import ModuleType

import albumentations as A
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def native():
    # Use the real sibling modules without importing unrelated dataset stacks.
    package = ModuleType("_singer_native_color_jitter_test")
    package.__path__ = [str(ROOT / "mdistiller" / "dataset")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, package.__name__, package)
        ade20k = importlib.import_module(f"{package.__name__}.ade20k")
        yield ade20k, ade20k.SafeColorJitter


IDENTITY = ((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0))
FLOAT_RGB = np.array([
    [[-0.25, 0.0, 0.125], [0.25, 0.5, 0.75]],
    [[0.875, 1.0, 1.5], [0.375, 0.625, 0.9375]],
], dtype=np.float32)
# Literal arithmetic oracle: floor(255 * clip(x, 0, 1)), per channel.
EXPECTED_RGB = np.array([
    [[0, 0, 31], [63, 127, 191]],
    [[223, 255, 255], [95, 159, 239]],
], dtype=np.uint8)
LABELS = np.array([[0, 2], [5, 7]], dtype=np.uint8)


@pytest.mark.parametrize("always_apply,p,effective", [
    (False, 0.0, 0.0),
    (False, 1.0, 1.0),
    (True, 0.0, 1.0),
])
def test_identity_application_and_float_conversion(native, always_apply, p, effective):
    _, wrapper = native
    # Check the original public positional calling convention as well as the result.
    jitter = wrapper(*IDENTITY, always_apply, p)
    assert jitter.p == effective
    assert jitter.jitter.p == 1.0
    result = A.Compose([jitter], seed=27)(image=FLOAT_RGB.copy(), mask=LABELS.copy())
    expected = EXPECTED_RGB if effective == 1.0 else FLOAT_RGB
    assert result["image"].dtype == expected.dtype
    np.testing.assert_array_equal(result["image"], expected)
    np.testing.assert_array_equal(result["mask"], LABELS)


def test_uint8_identity_preserves_values_and_dtype(native):
    _, wrapper = native
    result = A.Compose([wrapper(*IDENTITY)], seed=31)(
        image=EXPECTED_RGB.copy(), mask=LABELS.copy()
    )
    assert result["image"].dtype == np.uint8
    np.testing.assert_array_equal(result["image"], EXPECTED_RGB)
    np.testing.assert_array_equal(result["mask"], LABELS)


def test_defaults_and_intermediate_probability(native):
    _, wrapper = native
    assert wrapper().p == 1.0
    assert wrapper(p=0.7).p == 0.7
    assert wrapper(always_apply=True, p=0.7).p == 1.0


def test_nonidentity_matches_native_fixed_brightness(native):
    _, wrapper = native
    fixed = ((1.25, 1.25), *IDENTITY[1:])
    image = EXPECTED_RGB.copy()
    result = A.Compose([wrapper(*fixed)], seed=39)(image=image, mask=LABELS)
    reference = A.Compose([A.ColorJitter(*fixed, p=1.0)], seed=39)(
        image=image, mask=LABELS
    )
    assert not np.array_equal(reference["image"], image)
    np.testing.assert_array_equal(result["image"], reference["image"])
    np.testing.assert_array_equal(result["mask"], LABELS)


def test_default_ade20k_training_composer_uses_real_wrapper(native):
    ade20k, wrapper = native
    transform = ade20k.get_ade20k_train_transform()
    transform.set_random_seed(47)
    jitter, = (step for step in transform.transforms if isinstance(step, wrapper))
    assert jitter.p == 0.7
    image = np.tile(EXPECTED_RGB, (3, 4, 1))
    labels = np.tile(LABELS, (3, 4))
    result = transform(image=image, label=labels)
    assert result["image"].shape == (3, 224, 224)
    assert result["image"].dtype == torch.float32
    assert torch.isfinite(result["image"]).all()
    assert result["label"].shape == (224, 224)
    assert not result["label"].is_floating_point()
    assert set(result["label"].unique().tolist()) == set(LABELS.ravel().tolist())
