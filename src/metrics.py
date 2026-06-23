"""
Geometric evaluation metrics for bone reconstruction quality.
All functions accept numpy arrays.
"""
import numpy as np
from scipy.spatial import cKDTree


def chamfer_distance_np(pc1: np.ndarray, pc2: np.ndarray):
    """
    Numpy Chamfer Distance (for evaluation, not training).

    Returns
    -------
    cd  : total chamfer distance (forward + backward)
    fwd : forward term  (pc1 → pc2)
    bwd : backward term (pc2 → pc1)
    """
    tree1 = cKDTree(pc1)
    tree2 = cKDTree(pc2)

    d_fwd, _ = tree2.query(pc1, workers=-1)
    d_bwd, _ = tree1.query(pc2, workers=-1)

    fwd = float(d_fwd.mean())
    bwd = float(d_bwd.mean())
    return fwd + bwd, fwd, bwd


def volume_error(pc1: np.ndarray, pc2: np.ndarray, n_voxels: int = 32) -> float:
    """
    1 − IoU in voxel space.  0 = perfect overlap, 1 = no overlap.
    Both clouds are independently voxelized in their common bounding box.
    """
    all_pts = np.vstack([pc1, pc2])
    lo  = all_pts.min(axis=0)
    rng = (all_pts.max(axis=0) - lo).clip(min=1e-8)

    def voxelize(pts):
        idx = ((pts - lo) / rng * (n_voxels - 1)).astype(int).clip(0, n_voxels - 1)
        v = np.zeros((n_voxels,) * 3, dtype=bool)
        v[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        return v

    v1 = voxelize(pc1)
    v2 = voxelize(pc2)

    inter = (v1 & v2).sum()
    union = (v1 | v2).sum()
    return float(1.0 - inter / max(union, 1))


def axis_alignment_error_deg(pc1: np.ndarray, pc2: np.ndarray) -> float:
    """
    Angle (degrees) between the principal longitudinal axes of two point clouds.
    Uses PCA to find each axis; sign is resolved so the angle is always in [0, 90].
    """
    def principal_axis(pts):
        c = pts - pts.mean(axis=0)
        _, _, Vt = np.linalg.svd(c, full_matrices=False)
        return Vt[0]

    ax1 = principal_axis(pc1)
    ax2 = principal_axis(pc2)

    cos_a = float(np.clip(np.abs(ax1 @ ax2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def evaluate_reconstruction(predicted, healthy, fragmented=None):
    """
    Compute all geometric metrics for a single sample.

    Parameters
    ----------
    predicted  : (N, 3) predicted bone cloud
    healthy    : (N, 3) healthy reference cloud
    fragmented : (N, 3) input fragmented cloud (for baseline comparison)

    Returns
    -------
    dict with metric names → float values
    """
    import torch
    if isinstance(predicted, torch.Tensor):
        predicted = predicted.detach().cpu().numpy()
    if isinstance(healthy, torch.Tensor):
        healthy = healthy.detach().cpu().numpy()

    cd, cd_fwd, cd_bwd = chamfer_distance_np(predicted, healthy)
    results = {
        "chamfer_distance":       cd,
        "chamfer_fwd":            cd_fwd,
        "chamfer_bwd":            cd_bwd,
        "volume_error":           volume_error(predicted, healthy),
        "axis_align_error_deg":   axis_alignment_error_deg(predicted, healthy),
    }

    if fragmented is not None:
        if isinstance(fragmented, torch.Tensor):
            fragmented = fragmented.detach().cpu().numpy()
        cd_base, _, _ = chamfer_distance_np(fragmented, healthy)
        results["chamfer_baseline"]    = cd_base
        results["chamfer_improvement"] = float((cd_base - cd) / max(cd_base, 1e-8))

    return results
