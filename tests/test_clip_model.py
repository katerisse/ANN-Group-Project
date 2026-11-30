import torch

from clip_unlearning.model import load_model, text_tower_checksum


def test_only_visual_projection_is_trainable(random_bundle) -> None:
    assert random_bundle.trainable_parameter_names() == ["visual.proj"]
    assert tuple(random_bundle.projection.shape) == (768, 512)


def test_pooled_and_projected_shapes(random_bundle) -> None:
    images = torch.rand(2, 3, 224, 224)
    pooled = random_bundle.pooled_features(images)
    projected = random_bundle.projected_embeddings(images)
    assert tuple(pooled.shape) == (2, 768)
    assert tuple(projected.shape) == (2, 512)
    assert torch.allclose(projected.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_set_projection_changes_embeddings(random_bundle) -> None:
    images = torch.rand(2, 3, 224, 224)
    original_projection = random_bundle.projection_tensor()
    original = random_bundle.projected_embeddings(images)
    changed = torch.full_like(original_projection, 0.01)
    try:
        random_bundle.set_projection(changed)
        updated = random_bundle.projected_embeddings(images)
        assert not torch.allclose(original, updated, atol=1e-4)
    finally:
        random_bundle.set_projection(original_projection)


def test_text_embedding_shape(random_bundle) -> None:
    text = random_bundle.text_embeddings(["a photo of a dog", "a photo of a wolf"])
    assert tuple(text.shape) == (2, 512)
    assert torch.allclose(text.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_text_tower_checksum_is_stable(random_bundle) -> None:
    first = text_tower_checksum(random_bundle.model)
    second = text_tower_checksum(random_bundle.model)
    assert first == second
    assert len(first) == 64


def test_random_init_is_seeded() -> None:
    first = load_model(model_name="ViT-B-16", pretrained=None, device="cpu", init_seed=123)
    second = load_model(model_name="ViT-B-16", pretrained=None, device="cpu", init_seed=123)
    assert torch.equal(first.projection_tensor(), second.projection_tensor())
