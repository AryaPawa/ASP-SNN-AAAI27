from torch.utils.data import Subset

from .synthetic import SyntheticPointDataset, CLASSES as SYNTHETIC_CLASSES
from . import corruptions

__all__ = ["SyntheticPointDataset", "SYNTHETIC_CLASSES", "corruptions",
           "build_dataset", "stratified_calib_split",
           "CALIB_FRAC_DEFAULT", "CALIB_SEED_DEFAULT"]

# T10: the conformal guarantee of Theorem S4 requires a calibration split that
# is exchangeable with test yet never touches optimisation. We carve it from the
# TRAIN partition (never from test), deterministically and class-stratified.
CALIB_FRAC_DEFAULT = 0.1
CALIB_SEED_DEFAULT = 1234


def _dataset_labels(ds):
    if hasattr(ds, "labels"):
        return list(ds.labels)
    if hasattr(ds, "items"):
        return [label for _, label in ds.items]
    return [ds[i][-1] for i in range(len(ds))]


def stratified_calib_split(labels, calib_frac, calib_seed):
    # Deterministic, class-stratified partition of the training indices into
    # (calib, train). At least one training sample per class is always kept.
    import numpy as np
    labels = np.asarray(labels)
    rng = np.random.default_rng(calib_seed)
    calib_idx = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0].copy()
        rng.shuffle(idx)
        n_c = int(round(len(idx) * calib_frac))
        n_c = min(n_c, max(len(idx) - 1, 0))
        calib_idx.extend(int(j) for j in idx[:n_c])
    calib_set = set(calib_idx)
    train_idx = [i for i in range(len(labels)) if i not in calib_set]
    return sorted(calib_idx), train_idx


def _build_raw(name: str, split: str, cfg: dict, augment=None):
    root = cfg.get("data_root", "./data")
    corr, sev = cfg.get("_corruption_fn"), cfg.get("_severity", 0)
    geo_dim = int(cfg.get("geo_dim", 8))
    chunk_kw = dict(chunking=cfg.get("chunking", "flat"),
                    n_groups=int(cfg.get("n_groups", 128)),
                    points_per_group=int(cfg.get("points_per_group", 32)),
                    ball_radius=cfg.get("ball_radius", None),
                    overlap_factor=float(cfg.get("overlap_factor", 1.15)))
    if name == "synthetic":
        return SyntheticPointDataset(
            n_per_class=cfg.get("n_per_class", 120 if split == "train" else 30),
            n_points=cfg.get("n_points", 256), k_slices=cfg.get("k_slices", 16),
            points_per_slice=cfg.get("points_per_slice", 32),
            seed=0 if split == "train" else 1, corruption=corr, severity=sev,
            geo_dim=geo_dim, **chunk_kw)
    if name in {"modelnet40", "modelnet10"}:
        from .modelnet import ModelNetDataset
        variant = 10 if name == "modelnet10" else 40
        return ModelNetDataset(root, variant, split,
                               cfg.get("n_points", 1024), cfg.get("k_slices", 16),
                               cfg.get("points_per_slice", 128),
                               augment=augment, corruption=corr, severity=sev,
                               geo_dim=geo_dim, **chunk_kw)
    raise ValueError(f"unknown dataset {name}")


def build_dataset(name: str, split: str, cfg: dict):
    # split in {"train", "calib", "test"}. "calib" is a deterministic,
    # seed-fixed, class-stratified subset of the TRAIN partition (default 10%),
    # held out from optimisation so the conformal guarantee rests on
    # exchangeable, unseen data that never touches the reported test metric.
    if split not in {"train", "calib", "test"}:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        return _build_raw(name, "test", cfg)

    calib_frac = float(cfg.get("calib_frac", CALIB_FRAC_DEFAULT))
    calib_seed = int(cfg.get("calib_seed", CALIB_SEED_DEFAULT))
    if calib_frac <= 0.0:
        if split == "calib":
            raise ValueError("calib split requested but calib_frac <= 0")
        return _build_raw(name, "train", cfg, augment=True)

    # Calibration data is eval-like: no training augmentation on that subset.
    want_augment = split == "train"
    full = _build_raw(name, "train", cfg, augment=want_augment)
    labels = _dataset_labels(full)
    calib_idx, train_idx = stratified_calib_split(labels, calib_frac, calib_seed)
    return Subset(full, calib_idx if split == "calib" else train_idx)
