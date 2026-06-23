"""
Synthetic tibia point cloud generator.
Parametric model approximating real tibial anatomy for SSM-style synthetic data.

All output bones are in canonical frame:
  - Z axis  = longitudinal axis (Z > 0 = proximal/plateau end)
  - centroid = origin
  - max norm = 1  (unit sphere)
"""
import numpy as np
from scipy.interpolate import interp1d


def _tibia_radius_profile(z_norm, proximal_r, distal_r, shaft_r):
    """
    Smooth radius profile along normalized bone axis (0=distal, 1=proximal).
    Captures: distal widening, narrow shaft, proximal plateau.
    """
    z_ctrl = np.array([0.00, 0.06, 0.20, 0.45, 0.68, 0.90, 1.00])
    r_ctrl = np.array([
        distal_r * 1.80,    # distal end (ankle region — wider)
        distal_r * 1.25,    # taper to shaft
        shaft_r  * 1.00,    # minimum shaft width
        shaft_r  * 1.05,    # mid-shaft
        shaft_r  * 1.30,    # pre-proximal widening
        proximal_r * 1.80,  # proximal flare
        proximal_r * 2.50,  # tibial plateau (largest)
    ])
    f = interp1d(z_ctrl, r_ctrl, kind="cubic")
    return f(np.clip(z_norm, 0.0, 1.0))


def sample_tibia_surface(
    n_points=1024,
    length=1.0,
    proximal_r=0.12,
    distal_r=0.08,
    shaft_r=0.048,
    bow_amplitude=0.022,
    surface_noise=0.0025,
    shape_noise=0.0,
    seed=None,
):
    """
    Samples a synthetic tibia surface as a point cloud.

    Bone axis is Z (Z=0 distal, Z=length proximal).
    Cross-section is slightly triangular (anterior tibial crest).
    A mild anterior bow is added along the sagittal (X-Z) plane.

    Returns
    -------
    points : (n_points, 3) float32 array, NOT yet normalized.
    """
    rng = np.random.default_rng(seed)

    oversample = n_points * 30
    z_norm = rng.uniform(0.0, 1.0, oversample)
    z_abs  = z_norm * length

    r_base = _tibia_radius_profile(z_norm, proximal_r, distal_r, shaft_r)
    if shape_noise > 0.0:
        r_base *= 1.0 + rng.normal(0, shape_noise, oversample)

    theta = rng.uniform(0, 2 * np.pi, oversample)

    # Anterior tibial crest: triangular cross-section, strongest at shaft
    shaft_factor = np.clip(4 * z_norm * (1 - z_norm), 0, 1)
    tri_mod = 1.0 + 0.20 * shaft_factor * np.cos(3 * theta)
    r_eff = r_base * tri_mod

    x = r_eff * np.cos(theta)
    y = r_eff * np.sin(theta)
    x += bow_amplitude * np.sin(np.pi * z_norm)   # anterior bow
    z = z_abs

    points = np.stack([x, y, z], axis=1)
    points += rng.normal(0, surface_noise, points.shape)

    idx = rng.choice(oversample, n_points, replace=False)
    return points[idx].astype(np.float32)


# ── Canonical alignment ───────────────────────────────────────────────────────

def align_bone_axis_to_z(points):
    """
    Rotates a point cloud so its principal axis aligns exactly with Z.
    Convention: the wider end (proximal plateau) is placed at Z > 0.

    Returns aligned (N, 3) float32 array, centered at origin.
    """
    pts = points.astype(np.float64)
    centered = pts - pts.mean(axis=0)

    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    principal = Vt[0]                           # unit vector of longest axis
    z_ax = np.array([0.0, 0.0, 1.0])
    dot  = float(np.clip(principal @ z_ax, -1.0, 1.0))

    if abs(dot) > 1.0 - 1e-7:
        # Already aligned (or anti-aligned)
        R = np.eye(3) if dot > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        v  = np.cross(principal, z_ax)
        s  = np.linalg.norm(v)
        vx = np.array([[ 0,     -v[2],  v[1]],
                       [ v[2],   0,    -v[0]],
                       [-v[1],  v[0],   0   ]])
        R  = np.eye(3) + vx + vx @ vx * (1.0 - dot) / (s * s)

    aligned = (R @ centered.T).T

    # Ensure the wider/proximal end is at Z > 0
    top = aligned[aligned[:, 2] > 0]
    bot = aligned[aligned[:, 2] < 0]
    if len(top) > 10 and len(bot) > 10:
        r_top = np.linalg.norm(top[:, :2], axis=1).mean()
        r_bot = np.linalg.norm(bot[:, :2], axis=1).mean()
        if r_bot > r_top:
            aligned[:, 2] *= -1         # flip: proximal goes to positive Z

    return aligned.astype(np.float32)


def normalize_to_unit_sphere(points):
    """
    Centers and scales a point cloud to zero-mean, max-norm = 1.
    Returns: normalized points, centroid, scale.
    """
    centroid = points.mean(axis=0)
    pts      = points - centroid
    scale    = float(np.linalg.norm(pts, axis=1).max())
    scale    = max(scale, 1e-8)
    return (pts / scale).astype(np.float32), centroid, scale


def generate_tibia_population(n_bones=80, n_points=1024, seed=42):
    """
    Generates a population of synthetic tibias in canonical frame:
      Z = longitudinal axis (Z > 0 = proximal)
      centroid = origin, max norm = 1

    Returns
    -------
    list of (n_points, 3) float32 arrays
    """
    rng = np.random.default_rng(seed)
    tibias = []

    for _ in range(n_bones):
        length      = float(rng.uniform(0.85, 1.15))
        proximal_r  = float(rng.uniform(0.10, 0.14))
        distal_r    = float(rng.uniform(0.065, 0.095))
        shaft_r     = float(rng.uniform(0.036, 0.058))
        bow         = float(rng.uniform(0.012, 0.035))
        shape_noise = float(rng.uniform(0.01,  0.05))

        raw = sample_tibia_surface(
            n_points    = n_points,
            length      = length,
            proximal_r  = proximal_r,
            distal_r    = distal_r,
            shaft_r     = shaft_r,
            bow_amplitude = bow,
            shape_noise = shape_noise,
            seed        = int(rng.integers(0, 99999)),
        )
        # 1. Normalize → unit sphere
        norm, _, _ = normalize_to_unit_sphere(raw)
        # 2. Canonical alignment: principal axis → Z, proximal → Z > 0
        canon = align_bone_axis_to_z(norm)
        # 3. Re-normalize after alignment (removes any residual scale drift)
        final, _, _ = normalize_to_unit_sphere(canon)
        tibias.append(final)

    return tibias
