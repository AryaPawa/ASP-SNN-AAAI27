from __future__ import annotations

import torch

# T2: paper Eq. (3) descriptor
#   g_m = [ x_bar_m ; Var[x_m] ; max_i ||x_i - x_bar_m||_2 ; ||x_bar_m||_2 ] in R^8
# = centroid (3) + per-axis variance (3) + max radial extent (1) + centroid
# distance from the origin (1). The legacy 6-D descriptor is kept only so the
# bundled seed-0 diagnostics (geo_dim: 6) still load and reproduce.
EQ3_DESC_COMPONENTS = ["cx", "cy", "cz", "var_x", "var_y", "var_z",
                       "max_radial", "centroid_norm"]
LEGACY_DESC_COMPONENTS = ["cx", "cy", "cz", "dist", "spread", "count"]
DESC_COMPONENTS = EQ3_DESC_COMPONENTS
DESC_DIM = len(DESC_COMPONENTS)


def descriptor_components(geo_dim: int = 8) -> list[str]:
    return EQ3_DESC_COMPONENTS if int(geo_dim) == 8 else LEGACY_DESC_COMPONENTS


def _descriptor_version(desc_version: str, geo_dim: int | None) -> str:
    if geo_dim is not None:
        return "eq3" if int(geo_dim) == 8 else "legacy"
    return desc_version


def farthest_point_sampling(points: torch.Tensor, k: int) -> torch.Tensor:
    B, N, _ = points.shape
    device = points.device
    idx = torch.zeros(B, k, dtype=torch.long, device=device)
    dist = torch.full((B, N), float("inf"), device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_arange = torch.arange(B, device=device)
    for i in range(k):
        idx[:, i] = farthest
        centroid = points[batch_arange, farthest].unsqueeze(1)
        d = ((points - centroid) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(-1)
    return idx


def knn_group(points: torch.Tensor, anchors_xyz: torch.Tensor, p: int) -> torch.Tensor:
    d = torch.cdist(anchors_xyz, points)
    nn_idx = d.topk(p, largest=False).indices
    B, K, P = nn_idx.shape
    flat = nn_idx.reshape(B, K * P)
    grouped = torch.gather(points, 1, flat.unsqueeze(-1).expand(-1, -1, 3))
    return grouped.reshape(B, K, P, 3)


def compute_descriptor(slices: torch.Tensor, points: torch.Tensor,
                       anchors_xyz: torch.Tensor, version: str = "eq3"
                       ) -> torch.Tensor:
    # slices: (B, M, P, 3) member points of each chunk; points: (B, N, 3).
    B, M, P, _ = slices.shape
    centroid = slices.mean(dim=2)                                # (B, M, 3)
    if version == "eq3":
        # Paper Eq. (3): centroid, per-axis variance, max radial extent,
        # centroid distance from the origin.
        var = slices.var(dim=2, unbiased=False)                  # (B, M, 3)
        rel = slices - centroid.unsqueeze(2)
        max_rad = rel.norm(dim=-1).amax(dim=-1, keepdim=True)    # (B, M, 1)
        cen_norm = centroid.norm(dim=-1, keepdim=True)           # (B, M, 1)
        return torch.cat([centroid, var, max_rad, cen_norm], dim=-1)  # (B, M, 8)
    # Legacy 6-D: centroid, distance to cloud centroid, mean spread, owned frac.
    N = points.shape[1]
    cloud_centroid = points.mean(dim=1, keepdim=True)
    dist = (centroid - cloud_centroid).norm(dim=-1, keepdim=True)
    spread = (slices - centroid.unsqueeze(2)).norm(dim=-1).mean(-1, keepdim=True)
    d_all = torch.cdist(points, anchors_xyz)
    owner = d_all.argmin(-1)
    count = torch.zeros(B, M, device=points.device, dtype=points.dtype)
    count.scatter_add_(1, owner, torch.ones_like(owner, dtype=points.dtype))
    count = (count / N).unsqueeze(-1)
    return torch.cat([centroid, dist, spread, count], dim=-1)     # (B, M, 6)


def slice_point_cloud(points: torch.Tensor, k: int = 16, p: int = 64,
                      desc_version: str = "eq3", geo_dim: int | None = None):
    version = _descriptor_version(desc_version, geo_dim)
    a_idx = farthest_point_sampling(points, k)
    anchors_xyz = torch.gather(points, 1, a_idx.unsqueeze(-1).expand(-1, -1, 3))
    slices = knn_group(points, anchors_xyz, p)
    desc = compute_descriptor(slices, points, anchors_xyz, version)
    return slices, desc, anchors_xyz


def mask_descriptor(desc: torch.Tensor, drop: list[str],
                    components: list[str] | None = None) -> torch.Tensor:
    if not drop:
        return desc
    components = components or DESC_COMPONENTS
    desc = desc.clone()
    for name in drop:
        desc[..., components.index(name)] = 0.0
    return desc


def normalize_cloud(points: torch.Tensor) -> torch.Tensor:
    points = points - points.mean(dim=-2, keepdim=True)
    scale = points.norm(dim=-1).amax(dim=-1, keepdim=True).clamp_min(1e-8)
    return points / scale.unsqueeze(-1)
