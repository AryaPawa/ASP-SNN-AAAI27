"""smoke_test.py - CPU sanity check that the S3DIS model builds, slices, and
runs a forward + backward pass on tiny synthetic data in a few seconds.

Ported and adapted from the source archive's smoke test (implementation-plan
T26); scrubbed of out-of-scope benchmarks and matched to this repository's
ASPSegmentor interface. Requires no downloaded dataset.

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
        d_ssp=32, score_form="tanh", T=3, tau_start=1.0,
        geo_dim=8, num_classes=13, in_channels=7, point_feat_dim=32,
        num_categories=0, use_category=False,
        use_rgb=True, use_height=True, use_room_prior=False,
        spike_dropout=0.0, lif_learnable=True,
    )
    defaults.update(overrides)
    return Config(defaults)


def test_slicing():
    print("[1/4] slicing pipeline ... ", end="", flush=True)
    import numpy as np
    from datasets.slicing import slice_point_cloud, assign_points_to_slices
    N, C, M, K = 256, 7, 8, 32
    pts = np.random.randn(N, C).astype("float32")
    slices, geo, anchors = slice_point_cloud(pts, M, K)
    assert slices.shape == (M, K, C), slices.shape
    assert geo.shape == (M, 8), geo.shape
    assert anchors.shape == (M, 3), anchors.shape
    sid = assign_points_to_slices(pts[:, :3], anchors)
    assert sid.shape == (N,) and sid.min() >= 0 and sid.max() < M
    print(f"OK  (slices {slices.shape}, geo {geo.shape})")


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
    cat_ids = torch.zeros(B, dtype=torch.long)
    pts_features = torch.randn(B, N, 7)  # xyz + rgb + height
    logits, all_logits = model(slices, geo, sid_arr, cat_ids, pts_features,
                               training=True)
    assert logits.shape == (B, N, cfg.num_classes), logits.shape
    assert len(all_logits) == cfg.T
    loss = F.cross_entropy(logits.reshape(B * N, cfg.num_classes),
                           torch.randint(0, cfg.num_classes, (B * N,)))
    loss.backward()
    return model, (slices, geo, sid_arr, cat_ids, pts_features)


def test_segmentor():
    print("[2/4] ASPSegmentor forward+backward ... ", end="", flush=True)
    _forward_backward(make_cfg())
    print("OK")


def test_tanh_and_dot_scorers():
    print("[3/4] tanh + dot score forms ... ", end="", flush=True)
    _forward_backward(make_cfg(score_form="tanh"))
    _forward_backward(make_cfg(score_form="dot"))
    print("OK")


def test_checkpoint_roundtrip():
    print("[4/4] checkpoint save/load ... ", end="", flush=True)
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
    assert torch.allclose(out1, out2, atol=1e-5), "checkpoint round-trip changed output"
    print("OK")


def main():
    print("=" * 55)
    print("  S3DIS smoke test (CPU, synthetic)")
    print("=" * 55)
    passed = failed = 0
    for fn in [test_slicing, test_segmentor, test_tanh_and_dot_scorers,
               test_checkpoint_roundtrip]:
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
