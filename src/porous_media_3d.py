"""
porous_media_3d.py
------------------
Generates or extrudes a 3D binary voxel medium for ray tracing.

NOTE: This file is the MERGED canonical version of two divergent copies
that previously existed. It contains the well-documented generator
(production defaults 1000x1000x20) PLUS extrude_2d_to_3d(), which the
wavelength-sweep driver requires.

Convention : 0 = pore/void,  1 = solid
Domain     : 150 x 150 x 3 µm

Main functions
--------------
generate_porous_media_3d()  — full 3D with ellipsoidal pores
extrude_2d_to_3d()          — columnar extrusion of 2D medium (quasi-2D)
compute_gradient_field_3d() — surface normals for ray tracer
"""

import numpy as np
from numpy.linalg import norm
from scipy.spatial import Delaunay
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Helper: Steiner in-ellipse from one Delaunay triangle
# ---------------------------------------------------------------------------
def _steiner_ellipse(v):
    """
    Given triangle vertices v (3x2), return
    (centroid_x, centroid_y, semi_minor, semi_major, angle_deg).
    Returns None if the triangle is degenerate.
    """
    centroid = v.mean(axis=0)
    A = norm(v[0] - v[1])
    B = norm(v[1] - v[2])
    C = norm(v[2] - v[0])
    disc = A**4 + B**4 + C**4 - (A*B)**2 - (B*C)**2 - (C*A)**2
    if disc < 0:
        return None
    Z = np.sqrt(disc)
    semi_minor = (1 / 6) * np.sqrt(max(A**2 + B**2 + C**2 - 2*Z, 0))
    semi_major = (1 / 6) * np.sqrt(max(A**2 + B**2 + C**2 + 2*Z, 0))
    if semi_major < 1e-9:
        return None

    # Orientation via Steiner foci (complex arithmetic)
    z1, z2, z3 = (v[i, 0] + 1j * v[i, 1] for i in range(3))
    g = (z1 + z2 + z3) / 3
    inner = g**2 - (z1*z2 + z2*z3 + z3*z1) / 3
    foci_vec = 2 * np.sqrt(inner + 0j)
    ang_deg = np.angle(foci_vec, deg=True)
    return centroid[0], centroid[1], semi_minor, semi_major, float(ang_deg)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------
def generate_porous_media_3d(
    nx=10,           # seed-grid cols
    ny=10,           # seed-grid rows
    domain_x=150.0,  # µm
    domain_y=150.0,  # µm
    domain_z=3.0,    # µm
    voxels_x=1000,
    voxels_y=1000,
    voxels_z=20,
    pore_scale=0.9,          # scale each ellipse semiaxis (controls porosity)
    min_aspect_ratio=0.2,    # discard very needle-like pores
    pert_fact=4.0,           # spatial perturbation of seed grid
    seed=42,
):
    """
    Generate 3D solid matrix with ellipsoidal pores.

    Pore geometry derives from Delaunay triangulation of a perturbed grid
    in the x-y plane; each 2D Steiner in-ellipse is extruded into a 3D
    ellipsoid whose z semi-axis exceeds half the domain thickness, so
    every pore passes fully through the thin dimension.

    Returns
    -------
    medium : np.ndarray, shape (voxels_x, voxels_y, voxels_z), float32
             1 = solid, 0 = pore
    pore_params : list of dicts with pore geometry
    porosity : float
    """
    rng = np.random.RandomState(seed)

    # 1. Perturbed seed grid
    x, y = np.mgrid[0:domain_x:nx*1j, 0:domain_y:ny*1j]
    pts = np.hstack([x.reshape(-1, 1), y.reshape(-1, 1)])
    pts += rng.randn(*pts.shape) * pert_fact
    pts[:, 0] = np.clip(pts[:, 0], 0, domain_x)
    pts[:, 1] = np.clip(pts[:, 1], 0, domain_y)

    # 2. Delaunay triangulation → Steiner in-ellipses
    tri = Delaunay(pts)
    pore_params = []
    for simplex in tri.simplices:
        result = _steiner_ellipse(pts[simplex])
        if result is None:
            continue
        cx, cy, sm, sM, ang_deg = result
        if sm / (sM + 1e-9) < min_aspect_ratio:
            continue
        pore_params.append({
            'cx': cx, 'cy': cy, 'cz': domain_z / 2,
            'ax': sM * pore_scale,
            'ay': sm * pore_scale,
            'az': domain_z / 2 + 0.5,   # pore goes fully through z
            'angle_deg': ang_deg,
        })

    # 3. Voxelise
    medium = np.ones((voxels_x, voxels_y, voxels_z), dtype=np.float32)
    xi = np.linspace(0, domain_x, voxels_x)
    yi = np.linspace(0, domain_y, voxels_y)
    zi = np.linspace(0, domain_z, voxels_z)
    dx = xi[1] - xi[0]
    dy = yi[1] - yi[0]

    for pore in pore_params:
        cx, cy, cz = pore['cx'], pore['cy'], pore['cz']
        ax, ay, az = pore['ax'], pore['ay'], pore['az']
        ang = np.radians(pore['angle_deg'])
        cos_a, sin_a = np.cos(ang), np.sin(ang)

        # Tight bounding box to avoid iterating the whole volume
        ix0 = max(0,        int((cx - ax) / dx) - 2)
        ix1 = min(voxels_x, int((cx + ax) / dx) + 3)
        iy0 = max(0,        int((cy - ay) / dy) - 2)
        iy1 = min(voxels_y, int((cy + ay) / dy) + 3)
        if ix0 >= ix1 or iy0 >= iy1:
            continue

        XX, YY, ZZ = np.meshgrid(xi[ix0:ix1], yi[iy0:iy1], zi, indexing='ij')
        dX = XX - cx;  dY = YY - cy;  dZ = ZZ - cz
        Xr = dX * cos_a - dY * sin_a
        Yr = dX * sin_a + dY * cos_a
        inside = (Xr / ax)**2 + (Yr / ay)**2 + (dZ / az)**2 <= 1.0
        medium[ix0:ix1, iy0:iy1, :][inside] = 0.0

    porosity = float(1.0 - medium.mean())
    print(f"[porous_media_3d]  pores generated : {len(pore_params)}")
    print(f"[porous_media_3d]  porosity        : {porosity:.4f}")
    return medium, pore_params, porosity


# ---------------------------------------------------------------------------
# Columnar extrusion (quasi-2D)
# ---------------------------------------------------------------------------
def extrude_2d_to_3d(medium_2d, nz=20):
    """
    Extrude 2D cross-section through z (columnar pores).
    All z-slices identical → same porosity as 2D medium.
    Used for quasi-2D thin-film validation.
    """
    medium_3d = np.stack([medium_2d]*nz, axis=-1)
    print(f"[extrude_2d_to_3d] shape={medium_3d.shape}  "
          f"porosity={float(1-medium_3d.mean()):.4f}")
    return medium_3d


# ---------------------------------------------------------------------------
# Gradient field (surface normals for the ray tracer)
# ---------------------------------------------------------------------------
def compute_gradient_field_3d(medium, smooth_sigma=1.0):
    """Normalised gradient field. Shape: (Nx,Ny,Nz,3)."""
    smoothed = gaussian_filter(medium.astype(np.float64), sigma=smooth_sigma)
    g0, g1, g2 = np.gradient(smoothed)
    mag = np.sqrt(g0**2 + g1**2 + g2**2) + 1e-12
    return np.stack([g0/mag, g1/mag, g2/mag], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------
def plot_medium_slices(medium, domain_x=150, domain_y=150, domain_z=3,
                       title="3D Medium"):
    """XY mid-plane + XZ + YZ slices in one figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    Nx, Ny, Nz = medium.shape
    axes[0].imshow(medium[:, :, Nz//2].T, origin='lower', cmap='gray',
                   vmin=0, vmax=1, extent=[0, domain_x, 0, domain_y])
    axes[0].set_title("XY mid-plane"); axes[0].set_xlabel("x (µm)")
    axes[1].imshow(medium[:, Ny//2, :].T, origin='lower', cmap='gray',
                   vmin=0, vmax=1, aspect='auto',
                   extent=[0, domain_x, 0, domain_z])
    axes[1].set_title("XZ slice"); axes[1].set_xlabel("x (µm)")
    axes[2].imshow(medium[Nx//2, :, :].T, origin='lower', cmap='gray',
                   vmin=0, vmax=1, aspect='auto',
                   extent=[0, domain_y, 0, domain_z])
    axes[2].set_title("YZ slice"); axes[2].set_xlabel("y (µm)")
    fig.suptitle(title); plt.tight_layout()
    return fig


def plot_xy_slice(medium, z_idx=None, domain=150.0,
                  title="XY cross-section (mid-plane)"):
    """Plot a single XY slice of the 3D medium."""
    if z_idx is None:
        z_idx = medium.shape[2] // 2
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(medium[:, :, z_idx].T, origin='lower', cmap='gray',
              vmin=0, vmax=1, extent=[0, domain, 0, domain])
    ax.set_xlabel('x  (µm)'); ax.set_ylabel('y  (µm)')
    ax.set_title(title); plt.tight_layout()
    return fig


def plot_xz_slice(medium, y_idx=None, domain_x=150.0, domain_z=3.0,
                  title="XZ cross-section"):
    """Plot a single XZ slice (shows thin dimension)."""
    if y_idx is None:
        y_idx = medium.shape[1] // 2
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.imshow(medium[:, y_idx, :].T, origin='lower', cmap='gray',
              vmin=0, vmax=1, aspect='auto',
              extent=[0, domain_x, 0, domain_z])
    ax.set_xlabel('x  (µm)'); ax.set_ylabel('z  (µm)')
    ax.set_title(title); plt.tight_layout()
    return fig
