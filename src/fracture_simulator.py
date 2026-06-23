"""
Synthetic fracture simulator for bone point clouds.
Cuts a bone along its principal axis and applies realistic rigid-body
displacements to each fragment, recording the ground-truth healthy positions.
"""
import numpy as np


def _rodrigues(axis, angle):
    """Rodrigues' rotation matrix."""
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    return np.array([
        [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c  ],
    ], dtype=np.float32)


def simulate_fracture(
    healthy_norm,
    n_cuts=None,
    max_rotation_deg=45.0,
    max_translation=0.15,
    seed=None,
):
    """
    Applies synthetic fractures to a normalized bone point cloud.

    Parameters
    ----------
    healthy_norm : (N, 3) normalized healthy bone
    n_cuts       : number of fracture planes (1–3, random if None)
    max_rotation_deg : max rotation per fragment (degrees)
    max_translation  : max displacement per fragment (normalized units)
    seed         : for reproducibility

    Returns
    -------
    fragmented   : (N, 3) displaced bone
    healthy      : (N, 3) original (same object as healthy_norm)
    fragment_ids : (N,) int, fragment label per point (0 = fixed reference)
    """
    rng = np.random.default_rng(seed)
    N = len(healthy_norm)
    healthy = healthy_norm  # reference

    if n_cuts is None:
        n_cuts = int(rng.integers(1, 4))

    # Principal axis via SVD
    centered = healthy - healthy.mean(axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    bone_axis = Vt[0].astype(np.float32)

    # Two perpendicular axes for realistic displacement directions
    perp = np.array([0, 0, 1], dtype=np.float32)
    if abs(np.dot(bone_axis, perp)) > 0.9:
        perp = np.array([0, 1, 0], dtype=np.float32)
    perp1 = np.cross(bone_axis, perp)
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(bone_axis, perp1)
    perp2 /= np.linalg.norm(perp2)

    # Project all points onto the bone axis
    proj = centered @ bone_axis
    p_min, p_max = proj.min(), proj.max()
    p_range = p_max - p_min

    # Random cut positions (avoid extremes so each fragment has points)
    cut_pos = np.sort(rng.uniform(0.15, 0.85, n_cuts))
    cut_thresh = p_min + cut_pos * p_range

    fragment_ids = np.zeros(N, dtype=np.int32)
    for i, thr in enumerate(cut_thresh):
        fragment_ids[proj > thr] = i + 1

    fragmented = healthy.copy()

    for fid in range(1, n_cuts + 1):
        mask = fragment_ids == fid
        if mask.sum() < 2:
            continue

        centroid = fragmented[mask].mean(axis=0)
        f_centered = fragmented[mask] - centroid

        # Tilt + axial roll within realistic bounds
        a1 = float(rng.uniform(-max_rotation_deg,       max_rotation_deg      )) * np.pi / 180
        a2 = float(rng.uniform(-max_rotation_deg * 0.5, max_rotation_deg * 0.5)) * np.pi / 180
        a3 = float(rng.uniform(-max_rotation_deg * 0.3, max_rotation_deg * 0.3)) * np.pi / 180

        R = _rodrigues(bone_axis, a3) @ _rodrigues(perp2, a2) @ _rodrigues(perp1, a1)
        f_rotated = (R @ f_centered.T).T

        # Displacement: mainly perpendicular, small axial component
        t_perp1  = float(rng.uniform(-max_translation,       max_translation      ))
        t_perp2  = float(rng.uniform(-max_translation * 0.5, max_translation * 0.5))
        t_axial  = float(rng.uniform(-max_translation * 0.4, max_translation * 0.4))
        translation = (t_perp1 * perp1 + t_perp2 * perp2 + t_axial * bone_axis)

        fragmented[mask] = f_rotated + centroid + translation

    return fragmented.astype(np.float32), healthy, fragment_ids
