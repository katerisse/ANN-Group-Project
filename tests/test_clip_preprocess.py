import numpy as np
import torch
from PIL import Image

from clip_unlearning.preprocess import assert_preprocess_parity, image_to_batch


def test_openclip_transform_parity(random_bundle) -> None:
    array = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    image = Image.fromarray(array, mode="RGB")
    preprocess = random_bundle.preprocess

    actual = image_to_batch(image, preprocess)
    expected = preprocess(image.convert("RGB")).unsqueeze(0)
    assert actual.shape == (1, 3, 224, 224)
    assert torch.allclose(actual, expected)
    assert_preprocess_parity(image, preprocess, preprocess)
