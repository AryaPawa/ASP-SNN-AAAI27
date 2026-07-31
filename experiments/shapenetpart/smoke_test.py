"""smoke_test.py - CPU sanity check that the ShapeNetPart model builds and runs
a forward + backward pass on tiny synthetic data in a few seconds.

Ported/adapted from the source archive's smoke test (implementation-plan T26),
matched to this repository's ASPSegmentor interface. Requires no dataset. The
optional multiscale / boundary-aware / soft-FP components are disabled here so
the base path is exercised; enable them via the config to test those paths.

Usage:
    python smoke_test.py
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config


def make_cfg(**overrides):
    defaults = dict(
        feat_dim=64, k_edge=8, transformer_heads=4, transformer_ffn_dim=64,
        hidden_dim=64, num_lif_layers=2, lif_leak=0.9, lif_threshold=1.0,
        d_ssp=32, score_form="tanh", ssp_mode="learned", cat_emb_dim=8, T=3,
        tau_start=1.0, geo_dim=8, num_classes=50, in_channels=6,
        point_feat_dim=32, num_categories=16, use_category=True,
        encoder_type="analog", encoder_T=2, lif_learnable=True,
        lif_use_mpbn=True, use_multiscale=False, use_boundary_aware=False,
        use_soft_fp=False, seg_head_type="analog", seg_head_T=2,
    )
    defaults.update(overrides)
    return Config(defaults)


def _forward_backward(cfg):
    from models.asp_segmentor import ASPSegmentor
    model = ASPSegmentor(cfg)
    model.train()
    B, M, K = 2, 4, 16
    N = 64
    slices = torch.randn(B, M, K, cfg.in_channels)
    geo = torch.randn(B, M, 8)
    geo[:, :, 6] = torch.rand(B, M)  # max_radial channel used for the chunk sort
    sid_arr = torch.randint(0, M, (B, N))
    cat_ids = torch.randint(0, cfg.num_categories, (B,))
    pts_features = torch.randn(B, N, 3)
    logits, all_logits = model(slices, geo, sid_arr, cat_ids, pts_features,
                               training=True)
    assert logits.shape == (B, N, cfg.num_classes), logits.shape
    loss = F.cross_entropy(logits.reshape(B * N, cfg.num_classes),
                           torch.randint(0, cfg.num_classes, (B * N,)))
    loss.backward()
    return model, (slices, geo, sid_arr, cat_ids, pts_features)


def test_segmentor():
    print("[1/3] ASPSegmentor forward+backward ... ", end="", flush=True)
    _forward_backward(make_cfg())
    print("OK")


def test_score_forms():
    print("[2/3] tanh + dot score forms ... ", end="", flush=True)
    _forward_backward(make_cfg(score_form="tanh"))
    _forward_backward(make_cfg(score_form="dot"))
    print("OK")


def test_checkpoint_roundtrip():
    print("[3/3] checkpoint save/load ... ", end="", flush=True)
    import tempfile
    from models.asp_segmentor import ASPSegmentor
    cfg = make_cfg()
    model, inputs = _forward_backward(cfg)
    model.eval()
    with torch.no_grad():
        out1, _ = model(*inputs, training=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "smoke.pt")
        torch.save({"model": model.state_dict()}, path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model2 = ASPSegmentor(cfg)
        model2.load_state_dict(ckpt["model"])
        model2.eval()
        with torch.no_grad():
            out2, _ = model2(*inputs, training=False)
    assert torch.allclose(out1, out2, atol=1e-5), "round-trip changed output"
    print("OK")


def main():
    print("=" * 55)
    print("  ShapeNetPart smoke test (CPU, synthetic)")
    print("=" * 55)
    passed = failed = 0
    for fn in [test_segmentor, test_score_forms, test_checkpoint_roundtrip]:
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
