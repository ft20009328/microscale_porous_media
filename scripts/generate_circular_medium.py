"""
generate_circular_medium.py
---------------------------
Run ONCE to generate data/media/medium_circular.npy from a microscopy image.

Usage (from repo root):
    python scripts/generate_circular_medium.py path/to/your_image.png

Output:
    data/media/medium_circular.npy   ← used by run_wavelength_sweep.py
    results/medium_circular_preview.png
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.transform import resize
from scipy.ndimage import binary_fill_holes, label
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── Settings ──────────────────────────────────────────────────────────────────
IMAGE_FILE  = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "circular_pores.png"
OUTPUT_FILE = REPO_ROOT / "data" / "media" / "medium_circular.npy"
PREVIEW     = REPO_ROOT / "results" / "medium_circular_preview.png"
VOXELS      = 1000      # resolution (300 = fast, 1000 = production)
THRESHOLD   = 0.70      # intensity above this = pore (white)
BG_LOW      = 0.35      # solid background intensity lower bound
BG_HIGH     = 0.65      # solid background intensity upper bound

if not IMAGE_FILE.exists():
    sys.exit(f"ERROR: image not found: {IMAGE_FILE}\n"
             f"Usage: python scripts/generate_circular_medium.py path/to/image.png")

# ── Load image ────────────────────────────────────────────────────────────────
print(f"Loading: {IMAGE_FILE}")
img  = np.array(Image.open(IMAGE_FILE))
gray = rgb2gray(img[:,:,:3]) if img.ndim==3 else img.astype(float)/255.0
print(f"  Image shape: {img.shape}  gray range: {gray.min():.3f}-{gray.max():.3f}")

# ── Isolate sample region ─────────────────────────────────────────────────────
sample_bg      = (gray > BG_LOW) & (gray < BG_HIGH)
filled         = binary_fill_holes(sample_bg)
labeled_arr, n = label(filled)
sizes          = [np.sum(labeled_arr==i) for i in range(1, n+1)]
main_lbl       = np.argmax(sizes) + 1
sample_region  = binary_fill_holes(labeled_arr == main_lbl)
print(f"  Sample region: {sample_region.sum()} px  ({sample_region.mean()*100:.1f}%)")

# ── Threshold pores ───────────────────────────────────────────────────────────
pore_mask    = (gray > THRESHOLD) & sample_region
porosity_raw = pore_mask.sum() / sample_region.sum()
print(f"  Porosity from image: {porosity_raw:.4f}")

# ── Crop to bounding box ──────────────────────────────────────────────────────
rows = np.where(sample_region.any(axis=1))[0]
cols = np.where(sample_region.any(axis=0))[0]
r0,r1,c0,c1 = rows[0],rows[-1],cols[0],cols[-1]
pore_crop    = pore_mask[r0:r1+1, c0:c1+1].astype(float)
region_crop  = sample_region[r0:r1+1, c0:c1+1]
pore_crop[~region_crop] = 0
print(f"  Cropped region: {r1-r0}x{c1-c0} pixels")

# ── Resize & save ─────────────────────────────────────────────────────────────
pore_res  = resize(pore_crop, (VOXELS, VOXELS), anti_aliasing=True)
pore_res  = (pore_res > 0.5).astype(np.float32)
medium    = 1.0 - pore_res     # 1=solid  0=pore
porosity  = float(pore_res.mean())
print(f"  Final medium: {medium.shape}  porosity={porosity:.4f}")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
np.save(OUTPUT_FILE, medium)
print(f"\nSaved: {OUTPUT_FILE}")

# ── Preview ───────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(gray, cmap='gray')
axes[0].set_title(f"Original image: {IMAGE_FILE.name}")
axes[0].axis('off')
axes[1].imshow(medium.T, origin='lower', cmap='gray', vmin=0, vmax=1,
               extent=[0,150,0,150], interpolation='nearest')
axes[1].set_title(f"Generated medium  (porosity={porosity:.3f})\n"
                  f"{VOXELS}x{VOXELS} pixels  |  0=pore  1=solid")
axes[1].set_xlabel("x (µm)"); axes[1].set_ylabel("y (µm)")
plt.tight_layout()
PREVIEW.parent.mkdir(exist_ok=True)
plt.savefig(PREVIEW, dpi=150, bbox_inches='tight')
print(f"Preview saved: {PREVIEW}")
print("\nDone! Now run: python scripts/run_wavelength_sweep.py")
