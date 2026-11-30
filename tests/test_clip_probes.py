import numpy as np

from clip_unlearning.probes import (
    ProbeBundle,
    binary_scores,
    fit_binary_probe,
    fit_retain_probe,
    load_probes,
    save_probes,
)


def test_binary_and_retain_probes() -> None:
    rng = np.random.default_rng(0)
    dog = rng.normal(loc=2.0, scale=0.2, size=(40, 8))
    other = rng.normal(loc=-2.0, scale=0.2, size=(40, 8))
    embeddings = np.vstack([dog, other])
    labels = np.array([1] * 40 + [0] * 40)

    probe = fit_binary_probe(embeddings, labels, seed=0)
    scores = binary_scores(probe, embeddings)
    assert ((scores > 0).astype(int) == labels).all()

    retain_embeddings = rng.normal(size=(60, 8))
    retain_labels = np.repeat(np.arange(3), 20)
    retain_embeddings += retain_labels[:, None] * 2.0
    retain_probe = fit_retain_probe(retain_embeddings, retain_labels, seed=0)
    assert (retain_probe.predict(retain_embeddings) == retain_labels).all()


def test_probe_bundle_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 4))
    dog = fit_binary_probe(x, np.array([0, 1] * 10), seed=1)
    retain = fit_retain_probe(x, np.array([0, 1] * 10), seed=1)
    path = tmp_path / "probes.joblib"
    save_probes(ProbeBundle(dog=dog, retain=retain), path)
    loaded = load_probes(path)
    assert loaded.dog is not None and loaded.retain is not None
