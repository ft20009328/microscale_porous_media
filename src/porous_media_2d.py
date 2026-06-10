"""
porous_media_2d.py
------------------
Generates a 2D binary pixel grid: solid matrix with elliptical pores.
Can also load a porous medium directly from a microscopy image.

Convention : 0 = pore/void,  1 = solid
Domain     : 150 x 150 µm  →  voxels x voxels pixels (default 300x300)

Main functions
--------------
generate_porous_media_2d()   — Delaunay/Steiner triangulation approach
compute_gradient_field_2d()  — surface normals for ray tracer
load_medium_from_image()     — extract binary medium from image file
"""

import numpy as np
from numpy.linalg import norm
from scipy.spatial import Delaunay
from scipy.ndimage import gaussian_filter, binary_fill_holes, label
from skimage.color import rgb2gray
from skimage.transform import resize
from PIL import Image
import matplotlib.pyplot as plt


# ── Steiner in-ellipse ────────────────────────────────────────────────────────
def _steiner_ellipse_2d(v):
    centroid = v.mean(axis=0)
    A = norm(v[0]-v[1]); B = norm(v[1]-v[2]); C = norm(v[2]-v[0])
    disc = A**4 + B**4 + C**4 - (A*B)**2 - (B*C)**2 - (C*A)**2
    if disc < 0: return None
    Z = np.sqrt(disc)
    sm = (1/6)*np.sqrt(max(A**2+B**2+C**2 - 2*Z, 0))
    sM = (1/6)*np.sqrt(max(A**2+B**2+C**2 + 2*Z, 0))
    if sM < 1e-9: return None
    z1,z2,z3 = (v[i,0]+1j*v[i,1] for i in range(3))
    g = (z1+z2+z3)/3
    foci_vec = 2*np.sqrt(g**2-(z1*z2+z2*z3+z3*z1)/3+0j)
    ang = np.angle(foci_vec, deg=True)
    return centroid[0], centroid[1], sm, sM, float(ang)


# ── Delaunay-based generation ─────────────────────────────────────────────────
def generate_porous_media_2d(
    nx=10, ny=10,
    domain=150.0,
    voxels=300,
    pore_scale=0.9,
    min_aspect=0.2,
    pert_fact=4.0,
    seed=42,
):
    """
    Generate 2D solid matrix with elliptical pores via Delaunay triangulation.

    Returns
    -------
    medium   : np.ndarray (voxels, voxels) float32  — 0=pore, 1=solid
    pores    : list of dicts with pore geometry
    porosity : float
    """
    rng = np.random.RandomState(seed)
    x, y = np.mgrid[0:domain:nx*1j, 0:domain:ny*1j]
    pts = np.hstack([x.reshape(-1,1), y.reshape(-1,1)])
    pts += rng.randn(*pts.shape) * pert_fact
    pts[:,0] = np.clip(pts[:,0], 0, domain)
    pts[:,1] = np.clip(pts[:,1], 0, domain)

    tri = Delaunay(pts)
    pores = []
    for s in tri.simplices:
        r = _steiner_ellipse_2d(pts[s])
        if r is None: continue
        cx, cy, sm, sM, ang = r
        if sm/(sM+1e-9) < min_aspect: continue
        pores.append({'cx':cx,'cy':cy,
                      'ax':sM*pore_scale,'ay':sm*pore_scale,
                      'angle_deg':ang})

    medium = np.ones((voxels, voxels), dtype=np.float32)
    xi = np.linspace(0, domain, voxels)
    dx = xi[1] - xi[0]

    for p in pores:
        cx,cy,ax,ay = p['cx'],p['cy'],p['ax'],p['ay']
        ang = np.radians(p['angle_deg'])
        ca,sa = np.cos(ang),np.sin(ang)
        ix0=max(0,int((cx-ax)/dx)-2); ix1=min(voxels,int((cx+ax)/dx)+3)
        iy0=max(0,int((cy-ay)/dx)-2); iy1=min(voxels,int((cy+ay)/dx)+3)
        if ix0>=ix1 or iy0>=iy1: continue
        XX,YY = np.meshgrid(xi[ix0:ix1],xi[iy0:iy1],indexing='ij')
        dX=XX-cx; dY=YY-cy
        Xr= dX*ca - dY*sa
        Yr= dX*sa + dY*ca
        inside = (Xr/ax)**2 + (Yr/ay)**2 <= 1.0
        medium[ix0:ix1,iy0:iy1][inside] = 0.0

    porosity = float(1.0 - medium.mean())
    print(f"[porous_media_2d] pores={len(pores)}  porosity={porosity:.4f}")
    return medium, pores, porosity


# ── Load medium from image ────────────────────────────────────────────────────
def load_medium_from_image(
    image_path,
    voxels=300,
    domain=150.0,
    threshold=0.55,
    bg_low=0.19,
    bg_high=0.30,
):
    """
    Extract binary porous medium from a grayscale microscopy image.

    The function isolates the sample region by finding the largest connected
    area with solid-background intensity (bg_low–bg_high), then thresholds
    at `threshold` to separate pores (bright) from solid (dark).

    Parameters
    ----------
    image_path : str   — path to image file
    voxels     : int   — output resolution
    threshold  : float — intensity threshold (above = pore)
    bg_low/high: float — intensity range of solid background pixels

    Returns
    -------
    medium   : np.ndarray (voxels, voxels) float32  — 0=pore, 1=solid
    porosity : float
    """
    img  = np.array(Image.open(image_path))
    gray = rgb2gray(img[:,:,:3]) if img.ndim==3 else img.astype(float)/255.0

    # isolate sample region
    sample_bg = (gray > bg_low) & (gray < bg_high)
    filled    = binary_fill_holes(sample_bg)
    labeled_arr, n = label(filled)
    sizes     = [np.sum(labeled_arr==i) for i in range(1,n+1)]
    main_lbl  = np.argmax(sizes)+1
    sample_region = binary_fill_holes(labeled_arr==main_lbl)

    # threshold within sample
    pore_mask = (gray > threshold) & sample_region

    # crop to bounding box
    rows = np.where(sample_region.any(axis=1))[0]
    cols = np.where(sample_region.any(axis=0))[0]
    r0,r1,c0,c1 = rows[0],rows[-1],cols[0],cols[-1]
    pore_crop   = pore_mask[r0:r1+1,c0:c1+1].astype(float)
    region_crop = sample_region[r0:r1+1,c0:c1+1]
    pore_crop[~region_crop] = 0

    # resize
    pore_resized = resize(pore_crop,(voxels,voxels),anti_aliasing=True)
    pore_resized = (pore_resized > 0.5).astype(np.float32)
    medium   = 1.0 - pore_resized
    porosity = float(pore_resized.mean())
    print(f"[load_medium_from_image] shape={medium.shape}  porosity={porosity:.4f}")
    return medium, porosity


# ── Gradient field ────────────────────────────────────────────────────────────
def compute_gradient_field_2d(medium, smooth_sigma=1.0):
    """Normalised gradient field for surface normals. Shape: (Nx,Ny,2)."""
    sm  = gaussian_filter(medium.astype(np.float64), sigma=smooth_sigma)
    g0,g1 = np.gradient(sm)
    mag = np.sqrt(g0**2+g1**2) + 1e-12
    return np.stack([g0/mag, g1/mag], axis=-1).astype(np.float32)


# ── Visualisation ─────────────────────────────────────────────────────────────
def plot_medium_2d(medium, domain=150.0, title="2D Porous Medium"):
    fig, ax = plt.subplots(figsize=(6,6))
    ax.imshow(medium.T, origin='lower', cmap='gray', vmin=0, vmax=1,
              extent=[0,domain,0,domain])
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title(title); plt.tight_layout()
    return fig
