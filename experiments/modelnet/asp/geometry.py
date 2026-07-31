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


def group_tokens(points: torch.Tensor, G: int = 128, K: int = 32,
                 radius: float | None = None):
    # T3 Level 1 (main-paper problem formulation): FPS picks G group centres; a
    # ball query of `radius` collects K points about each, falling back to kNN
    # when fewer than K fall inside the ball (standard PointNet++ practice).
    # Returns (groups[B,G,K,3], centres[B,G,3]).
    B, N, _ = points.shape
    G = min(G, N)
    c_idx = farthest_point_sampling(points, G)
    centres = torch.gather(points, 1, c_idx.unsqueeze(-1).expand(-1, -1, 3))
    d = torch.cdist(centres, points)                       # (B, G, N)
    if radius is not None:
        # In-ball points sort first; the +offset demotes out-of-ball points so
        # topk fills from the ball first and only then falls back to kNN.
        d = d + (d > radius).to(d.dtype) * 1e6
    knn_idx = d.topk(K, dim=-1, largest=False).indices     # (B, G, K)
    flat = knn_idx.reshape(B, G * K)
    groups = torch.gather(points, 1, flat.unsqueeze(-1).expand(-1, -1, 3))
    return groups.reshape(B, G, K, 3), centres


def assign_chunks(centres: torch.Tensor, M: int = 4,
                  overlap_factor: float = 1.15) -> torch.Tensor:
    # T3 Level 2 (supp. B.2): FPS on the G group centres picks M chunk seeds;
    # every group token goes to its nearest seed (ties -> lower index); a token
    # whose 2nd-nearest seed is within `overlap_factor` x its nearest distance is
    # additionally assigned to that chunk, so chunks may overlap. Returns a
    # boolean membership matrix [B, M, G].
    B, G, _ = centres.shape
    M = min(M, G)
    seed_idx = farthest_point_sampling(centres, M)
    seeds = torch.gather(centres, 1, seed_idx.unsqueeze(-1).expand(-1, -1, 3))
    d = torch.cdist(centres, seeds)                        # (B, G, M)
    nearest = d.min(dim=-1, keepdim=True).values           # (B, G, 1)
    member = d <= (overlap_factor * nearest + 1e-9)        # (B, G, M)
    return member.transpose(1, 2).contiguous()             # (B, M, G)


def slice_point_cloud_hierarchical(points: torch.Tensor, k: int = 4,
                                   p: int = 128, G: int = 128, K: int = 32,
                                   radius: float | None = None,
                                   overlap_factor: float = 1.15,
                                   version: str = "eq3", generator=None):
    # Two-level construction: group tokens -> chunks. The chunk point set is
    # sampled from the member groups' points (so overlapping groups feed both
    # chunks), keeping the standard (slices, desc, anchors) interface so the
    # model is agnostic to the chunking scheme.
    B, N, _ = points.shape
    groups, centres = group_tokens(points, G, K, radius)   # (B,G,K,3),(B,G,3)
    G = centres.shape[1]
    membership = assign_chunks(centres, k, overlap_factor)  # (B, M, G)
    M = membership.shape[1]
    gp = groups.reshape(B, G * K, 3)
    mem_pts = membership.unsqueeze(-1).expand(B, M, G, K).reshape(B, M, G * K)
    w = mem_pts.reshape(B * M, G * K).to(points.dtype).clamp_min(1e-9)
    idx = torch.multinomial(w, p, replacement=True,
                            generator=generator).reshape(B, M, p)
    slices = torch.gather(gp.unsqueeze(1).expand(B, M, G * K, 3), 2,
                          idx.unsqueeze(-1).expand(B, M, p, 3))   # (B, M, p, 3)
    mem = membership.to(points.dtype)                      # (B, M, G)
    cnt = mem.sum(-1, keepdim=True).clamp_min(1.0)
    anchors = torch.bmm(mem, centres) / cnt                # (B, M, 3)
    desc = compute_descriptor(slices, points, anchors, version)
    return slices, desc, anchors


def slice_point_cloud(points: torch.Tensor, k: int = 16, p: int = 64,
                      desc_version: str = "eq3", geo_dim: int | None = None,
                      chunking: str = "flat", n_groups: int = 128,
                      points_per_group: int = 32, ball_radius: float | None = None,
                      overlap_factor: float = 1.15, generator=None):
    version = _descriptor_version(desc_version, geo_dim)
    if chunking == "hierarchical":
        return slice_point_cloud_hierarchical(
            points, k, p, n_groups, points_per_group, ball_radius,
            overlap_factor, version, generator)
    # Flat (legacy): FPS anchors on the raw points, kNN group per anchor.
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
