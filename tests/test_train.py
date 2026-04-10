from __future__ import annotations

from anima_malinois.train import train_synthetic


def test_train_synthetic_returns_status_dict():
    out = train_synthetic(backend="cpu", epochs=1, batch_size=2)
    assert "backend" in out
    assert "trained" in out
