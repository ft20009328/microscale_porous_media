"""
generate_elliptical_medium.py
-----------------------------
Generates the synthetic ELLIPTICAL pore medium (Delaunay/Steiner ellipses)
using src/porous_media_2d.py. Deterministic: seed=42 always reproduces
the identical medium.

Usage (from repo root):
    python scripts/generate_elliptical_medium.py

Output:
    data/media/medium_elliptical.npy   (1000x1000, float32, 0=pore 1=solid)
    results/medium_elliptical_preview.png
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from src.porous_media_2d import generate_porous_media_2d

# ── Settings (deterministic) ──────────────────────────────────────────────────
OUTPUT  = REPO_ROOT / "data" / "media" / "medium_elliptical.npy"
PREVIEW = REPO_ROOT / "results" / "medium_elliptical_preview.png"
VOXELS  = 1000      # native production resolution (no resize artifacts)
SEED    = 42

medium, pores, porosity = generate_porous_media_2d(
    nx=10, ny=10,
    domain=150.0,
    voxels=VOXELS,
    pore_scale=0.9,
    min_aspect=0.2,
    pert_fact=4.0,
    seed=SEED,
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
np.save(OUTPUT, medium)
print(f"Saved: {OUTPUT}  ({medium.nbytes/1e6:.1f} MB)")

fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(medium.T, origin='lower', cmap='gray', vmin=0, vmax=1,
          extent=[0, 150, 0, 150], interpolation='nearest')
ax.set_title(f"Elliptical pore medium (Delaunay/Steiner)\n"
             f"{VOXELS}x{VOXELS}  |  {len(pores)} pores  |  "
             f"porosity={porosity:.3f}  |  seed={SEED}")
ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
plt.tight_layout()
PREVIEW.parent.mkdir(exist_ok=True)
plt.savefig(PREVIEW, dpi=150, bbox_inches='tight')
print(f"Preview: {PREVIEW}")
