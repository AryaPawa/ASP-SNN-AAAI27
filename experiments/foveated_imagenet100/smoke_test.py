"""smoke_test.py - CPU sanity check that the foveated model builds and runs a
forward + backward pass on tiny synthetic images in a few seconds.

Added under implementation-plan T26 (the foveated folder previously had no
runnable smoke test). Requires no dataset.

Usage:
    python smoke_test.py
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.foveater_asp import FoveaTerASP


def _make_model(**overrides):
    kw = dict(num_classes=10, image_size=32, feature_grid=8, embed_dim=48,
              depth=2, num_heads=3, mlp_ratio=2.0, max_fixations=3,
              max_tokens=12)
    kw.update(overrides)
    return FoveaTerASP(**kw)


def test_train_forward():
    print("[1/3] train forward+backward ... ", end="", flush=True)
    model = _make_model()
    model.train()
    x = torch.randn(2, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (2, 10), logits.shape
    loss = F.cross_entropy(logits, torch.randint(0, 10, (2,)))
    loss.backward()
    print(f"OK  (logits {tuple(logits.shape)})")


def test_active_infer():
    print("[2/3] active inference (early exit) ... ", end="", flush=True)
    model = _make_model()
    model.eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 10)
    print("OK")


def test_checkpoint_roundtrip():
    print("[3/3] checkpoint save/load ... ", end="", flush=True)
    import tempfile
    model = _make_model()
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out1 = model(x)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "smoke.pt")
        torch.save({"model": model.state_dict()}, path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model2 = _make_model()
        model2.load_state_dict(ckpt["model"])
        model2.eval()
        with torch.no_grad():
            out2 = model2(x)
    assert torch.allclose(out1, out2, atol=1e-5), "round-trip changed output"
    print("OK")


def main():
    print("=" * 55)
    print("  Foveated ImageNet-100 smoke test (CPU, synthetic)")
    print("=" * 55)
    passed = failed = 0
    for fn in [test_train_forward, test_active_infer, test_checkpoint_roundtrip]:
        try:
            fn(); passed += 1
        except Exception as exc:
            failed += 1
            print(f"FAIL  ({exc})")
    print("=" * 55)
    print(f"  {passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
