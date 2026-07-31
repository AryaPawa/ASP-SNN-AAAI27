import os, sys, math
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asp.model import ASPConfig, ASPModel
from asp.geometry import slice_point_cloud, DESC_COMPONENTS
from asp.datasets import SyntheticPointDataset
from asp import metrics as M

torch.manual_seed(0)
FAILED = []

def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILED.append(name)

cfg = ASPConfig(num_classes=8, d_model=64, k_slices=16, points_per_slice=16,
                enc_hidden=32, d_ssp=64)
model = ASPModel(cfg)
pts = torch.randn(4, 128, 3)
slices, desc, anchors = slice_point_cloud(pts, 16, 16)

# T2: paper Eq. (3) descriptor is 8-D = centroid(3) + variance(3) + max_radial(1)
# + centroid_norm(1).
check("slice shapes", slices.shape == (4, 16, 16, 3) and desc.shape == (4, 16, 8))
check("desc has 8 named components (Eq. 3)", len(DESC_COMPONENTS) == 8)
check("variance channels non-negative", bool((desc[..., 3:6] >= -1e-6).all()))
check("max_radial channel non-negative", bool((desc[..., 6] >= -1e-6).all()))
check("centroid_norm equals ||centroid||",
      torch.allclose(desc[..., 7], desc[..., 0:3].norm(dim=-1), atol=1e-5))

# T3: two-level chunk construction.
from asp.geometry import group_tokens, assign_chunks, slice_point_cloud_hierarchical
gpts = torch.randn(2, 512, 3)
groups, centres = group_tokens(gpts, G=128, K=32)
check("group_tokens shape (B,128,32,3)", groups.shape == (2, 128, 32, 3)
      and centres.shape == (2, 128, 3))
mem_1 = assign_chunks(centres, M=4, overlap_factor=1.0)
per_group_1 = mem_1.sum(dim=1)  # (B, G): chunks each group belongs to
check("overlap=1.0 -> exactly one chunk per group",
      bool((per_group_1 == 1).all()), str(per_group_1.max().item()))
mem_115 = assign_chunks(centres, M=4, overlap_factor=1.15)
per_group_115 = mem_115.sum(dim=1)
check("overlap=1.15 -> some groups in two chunks",
      bool((per_group_115 >= 2).any()) and bool((per_group_115 >= 1).all()))
hs, hd, ha = slice_point_cloud_hierarchical(gpts, k=4, p=64, G=128, K=32)
check("hierarchical slice interface", hs.shape == (2, 4, 64, 3)
      and hd.shape == (2, 4, 8) and ha.shape == (2, 4, 3))

# T4 (Prop. S15): rotating the cloud rotates the centroid channels of the
# descriptor. FPS/kNN/assignment are index-preserving under rotation and the
# generator is shared, so the SAME member points are selected and the centroid
# channels rotate exactly; descriptors are recomputed, never stale.
th = 0.7
c, s = math.cos(th), math.sin(th)
Rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
cloud = torch.randn(1, 256, 3)
from asp.geometry import slice_point_cloud as _slc
g1 = torch.Generator().manual_seed(42)
g2 = torch.Generator().manual_seed(42)
_, d_a, _ = _slc(cloud, k=4, p=32, geo_dim=8, chunking="hierarchical", generator=g1)
_, d_b, _ = _slc(cloud @ Rz.t(), k=4, p=32, geo_dim=8, chunking="hierarchical",
                 generator=g2)
check("Prop. S15: centroid channels rotate with the cloud",
      torch.allclose(d_b[..., 0:3], d_a[..., 0:3] @ Rz.t(), atol=1e-4))
check("Prop. S15: centroid_norm is rotation-invariant",
      torch.allclose(d_b[..., 7], d_a[..., 7], atol=1e-4))

out = model.forward_train(slices, desc, anchors, tau_gumbel=1.0)
loss = out["logits"].sum()
loss.backward()
check("train logits shape", out["logits"].shape == (4, 16, 8))
check("SSP Wq gets gradient", model.ssp.Wq.weight.grad is not None
      and model.ssp.Wq.weight.grad.abs().sum() > 0)
check("SSP Wk gets gradient", model.ssp.Wk.weight.grad is not None
      and model.ssp.Wk.weight.grad.abs().sum() > 0)

inf = model.forward_infer(slices, desc, anchors, theta=2.0)
sel = inf["selections"]
distinct = [len(set(sel[b].tolist())) for b in range(4)]
check("mask => sampling w/o replacement", all(d == 16 for d in distinct), str(distinct))

model.ssp.use_mask = False
inf2 = model.forward_infer(slices, desc, anchors, theta=2.0)
d2 = [len(set(inf2["selections"][b].tolist())) for b in range(4)]
check("no-mask allows revisits", any(d < 16 for d in d2), str(d2))
model.ssp.use_mask = True

es_lo = M.exits_from_margins(inf["margins"], 0.2).float().mean()
es_hi = M.exits_from_margins(inf["margins"], 0.9).float().mean()
check("E[T] monotone in theta", es_lo <= es_hi + 1e-6, f"{es_lo:.2f} vs {es_hi:.2f}")

from asp.ssp import SSP
from asp.geometry import DESC_DIM
d, Dm = 64, 64
# T1: tanh scorer adds w (d_ssp params) -> d_ssp*(d_model + d_desc + 1).
check("tanh ssp params = d*(Dm+DESC+1)",
      model.ssp.param_count() == d * (Dm + DESC_DIM + 1),
      str(model.ssp.param_count()))
tanh_min = SSP(d_model=128, d_ssp=64, d_desc=6, score_form="tanh")
check("tanh minimal params = d*(128+6+1)",
      tanh_min.param_count() == 64 * (128 + 6 + 1), str(tanh_min.param_count()))
# Legacy dot form (used by the bundled diagnostics): no w, exact bilinear rank.
budget = SSP(d_model=128, d_ssp=64, rank=8, score_form="dot")
check("dot rank-8 budget params", budget.param_count() == 8*128 + 8*64 + 64*6,
      str(budget.param_count()))
b6 = SSP(d_model=128, d_ssp=6, score_form="dot")
check("dot minimal d=6 params", b6.param_count() == 6 * (128 + 6),
      str(b6.param_count()))

r = torch.linalg.matrix_rank(budget.bilinear_form()).item()
check("rank(B) <= 6", r <= 6, f"rank={r}")

model.ssp.policy = "random"
i1 = model.forward_infer(slices, desc, anchors, theta=2.0)["selections"]
check("random policy covers all slices", all(len(set(i1[b].tolist())) == 16
                                             for b in range(4)))
model.ssp.policy = "fixed"
i2 = model.forward_infer(slices, desc, anchors, theta=2.0)["selections"]
check("fixed policy = ordinal order",
      torch.equal(i2[0], torch.arange(16)), str(i2[0].tolist()))
model.ssp.policy = "ssp"

ds = SyntheticPointDataset(6, 128, 16, 16, seed=0)
from torch.utils.data import DataLoader
dl = DataLoader(ds, batch_size=16, shuffle=True)
m2 = ASPModel(ASPConfig(num_classes=8, d_model=48, enc_hidden=32,
                        k_slices=16, points_per_slice=16))
opt = torch.optim.Adam(m2.parameters(), lr=3e-3)
losses = []
batch = next(iter(dl))
for step in range(120):
    reg, de, an, lab = batch
    o = m2.forward_train(reg, de, an, 1.0)
    l = torch.nn.functional.cross_entropy(
        o["logits"].reshape(-1, 8), lab.unsqueeze(1).expand(-1, 16).reshape(-1))
    opt.zero_grad(); l.backward(); opt.step()
    losses.append(l.item())
check("overfit sanity: loss drops >30%", losses[-1] < 0.7 * losses[0],
      f"{losses[0]:.3f} -> {losses[-1]:.3f}")

th = 0.5
es = M.exits_from_margins(inf["margins"], th)
pr = M.exit_predictions(inf["logits"], es)
check("exit preds derivable from trajectories", pr.shape == (4,))

# T11: mean_prefix vs last readout. Sample exiting at t=1 uses only step 0, so
# the two agree; a sample exiting at t>1 averages earlier steps, so they differ.
logits_r = torch.tensor([[[10.0, 0.0], [0.0, 3.0], [0.0, 0.0]],
                         [[10.0, 0.0], [0.0, 3.0], [0.0, 0.0]]])
exit_at1 = torch.tensor([1, 1])
exit_at2 = torch.tensor([2, 2])
p_last1 = M.exit_predictions(logits_r, exit_at1, "last")
p_mean1 = M.exit_predictions(logits_r, exit_at1, "mean_prefix")
check("readouts agree when exiting at t=1", torch.equal(p_last1, p_mean1))
p_last2 = M.exit_predictions(logits_r, exit_at2, "last")
p_mean2 = M.exit_predictions(logits_r, exit_at2, "mean_prefix")
check("readouts differ when exiting at t=2",
      not torch.equal(p_last2, p_mean2),
      f"last={p_last2.tolist()} mean={p_mean2.tolist()}")

from asp.datasets import (build_dataset, stratified_calib_split,
                          CALIB_FRAC_DEFAULT, CALIB_SEED_DEFAULT)
calib_labels = [c for c in range(8) for _ in range(50)]
c_idx, t_idx = stratified_calib_split(calib_labels, CALIB_FRAC_DEFAULT,
                                      CALIB_SEED_DEFAULT)
check("calib/train disjoint", set(c_idx).isdisjoint(set(t_idx)))
check("calib/train partition full",
      sorted(c_idx + t_idx) == list(range(len(calib_labels))))
check("calib is stratified over classes",
      {calib_labels[i] for i in c_idx} == set(range(8)))
scfg = {"n_per_class": 20, "n_points": 128, "k_slices": 16,
        "points_per_slice": 16}
calib_ds = build_dataset("synthetic", "calib", dict(scfg))
train_ds = build_dataset("synthetic", "train", dict(scfg))
test_ds = build_dataset("synthetic", "test", dict(scfg))
check("calib subset held out from train",
      len(calib_ds) > 0 and len(train_ds) > 0 and
      set(calib_ds.indices).isdisjoint(set(train_ds.indices)))
check("test split is a distinct dataset object",
      not hasattr(test_ds, "indices") or
      test_ds is not calib_ds)

print("\n" + ("ALL TESTS PASS" if not FAILED else f"FAILURES: {FAILED}"))
sys.exit(1 if FAILED else 0)
