from __future__ import annotations

import os

import torch
from torch.utils.data import Dataset

from ..geometry import normalize_cloud, slice_point_cloud


class ModelNetDataset(Dataset):
    def __init__(self, root: str, variant: int = 40, split: str = "train",
                 n_points: int = 1024, k_slices: int = 16,
                 points_per_slice: int = 128, augment: bool = None,
                 corruption=None, severity: int = 0, cache: bool = True,
                 geo_dim: int = 8, chunking: str = "flat", n_groups: int = 128,
                 points_per_group: int = 32, ball_radius: float = None,
                 overlap_factor: float = 1.15):
        base = os.path.join(root, "modelnet40_normal_resampled")
        if not os.path.isdir(base):
            raise FileNotFoundError(
                f"{base} not found. Download modelnet40_normal_resampled.zip "
                "(see module docstring) and extract into the data root.")
        names_file = os.path.join(base, f"modelnet{variant}_shape_names.txt")
        split_file = os.path.join(base, f"modelnet{variant}_{split}.txt")
        self.classes = [l.strip() for l in open(names_file)]
        ids = [l.strip() for l in open(split_file)]
        self.files, self.labels = [], []
        for sid in ids:
            cls = "_".join(sid.split("_")[:-1])
            self.files.append(os.path.join(base, cls, sid + ".txt"))
            self.labels.append(self.classes.index(cls))
        self.n_points, self.k, self.p = n_points, k_slices, points_per_slice
        self.augment = (split == "train") if augment is None else augment
        self.corruption, self.severity = corruption, severity
        self.geo_dim = geo_dim
        self.slice_kw = dict(chunking=chunking, n_groups=n_groups,
                             points_per_group=points_per_group,
                             ball_radius=ball_radius,
                             overlap_factor=overlap_factor)
        self._cache = {} if cache else None

    def __len__(self):
        return len(self.files)

    def _load(self, i):
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        import numpy as np
        arr = np.loadtxt(self.files[i], delimiter=",", dtype="float32")[:, :3]
        pts = torch.from_numpy(arr)
        if self._cache is not None:
            self._cache[i] = pts
        return pts

    def __getitem__(self, i):
        pts = self._load(i)
        # T28: for TRAINING, draw from the global RNG so augmentation (and point
        # resampling / hierarchical sampling) VARIES across epochs -- the old
        # per-index seed gave every epoch the identical transform, i.e. no
        # stochastic augmentation at all. For test/calib (augment=False) keep a
        # fixed per-index generator so those splits stay reproducible.
        g = None if self.augment else torch.Generator().manual_seed(i * 6151 + 29)
        idx = torch.randperm(pts.shape[0], generator=g)[: self.n_points]
        pts = pts[idx]
        pts = normalize_cloud(pts.unsqueeze(0)).squeeze(0)
        if self.augment:
            import math
            th = torch.rand(1, generator=g).item() * 2 * math.pi
            c, s = math.cos(th), math.sin(th)
            R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            pts = (pts @ R.t()) * (0.8 + 0.4 * torch.rand(1, generator=g).item())
            pts = pts + torch.randn(pts.shape, generator=g) * 0.01
        if self.corruption is not None and self.severity > 0:
            pts = self.corruption(pts, self.severity, g)
            pts = normalize_cloud(pts.unsqueeze(0)).squeeze(0)
        slices, desc, anchors = slice_point_cloud(
            pts.unsqueeze(0), self.k, self.p, geo_dim=self.geo_dim,
            generator=g, **self.slice_kw)
        return slices.squeeze(0), desc.squeeze(0), anchors.squeeze(0), self.labels[i]
