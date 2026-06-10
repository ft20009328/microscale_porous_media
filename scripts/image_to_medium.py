"""
image_to_medium.py
------------------
Converts a microscopy image of a porous medium into a binary numpy array.

Usage (from repo root):
    python scripts/image_to_medium.py path/to/your_image.png

Output:
    data/media/medium_image.npy
    results/medium_reconstruction.png

Parameters to tune
------------------
THRESHOLD  : 0.55  — raise if too many pores detected, lower if too few
BG_LOW/HIGH: 0.19/0.30 — intensity range of solid background in your image
             (solid is typically dark gray; check histogram in output figure)
VOXELS     : 300 for fast, 1000 for production
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.color import rgb2gray
from skimage.transform import resize
from scipy.ndimage import binary_fill_holes, label

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── Settings ──────────────────────────────────────────────────────────────────
IMAGE_PATH  = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "porous_media_image.png"
OUTPUT_PATH = REPO_ROOT / "data" / "media" / "medium_image.npy"
FIG_PATH    = REPO_ROOT / "results" / "medium_reconstruction.png"
VOXELS      = 300
DOMAIN      = 150.0
THRESHOLD   = 0.55
BG_LOW      = 0.19
BG_HIGH     = 0.30

if not IMAGE_PATH.exists():
    sys.exit(f"ERROR: image not found: {IMAGE_PATH}\n"
             f"Usage: python scripts/image_to_medium.py path/to/image.png")

# ── Load ──────────────────────────────────────────────────────────────────────
print(f"Loading: {IMAGE_PATH}")
img  = np.array(Image.open(IMAGE_PATH))
gray = rgb2gray(img[:,:,:3]) if img.ndim==3 else img.astype(float)/255.0
print(f"  shape={img.shape}  gray range={gray.min():.3f}-{gray.max():.3f}")

# ── Isolate sample region ─────────────────────────────────────────────────────
sample_bg   = (gray>BG_LOW) & (gray<BG_HIGH)
filled      = binary_fill_holes(sample_bg)
labeled_arr, n = label(filled)
sizes       = [np.sum(labeled_arr==i) for i in range(1,n+1)]
main_lbl    = np.argmax(sizes)+1
sample_region = binary_fill_holes(labeled_arr==main_lbl)

# ── Threshold ─────────────────────────────────────────────────────────────────
pore_mask = (gray>THRESHOLD) & sample_region
porosity_raw = pore_mask.sum()/sample_region.sum()
print(f"  Porosity from image: {porosity_raw:.4f}")

# ── Crop ──────────────────────────────────────────────────────────────────────
rows=np.where(sample_region.any(axis=1))[0]
cols=np.where(sample_region.any(axis=0))[0]
r0,r1,c0,c1=rows[0],rows[-1],cols[0],cols[-1]
pore_crop=pore_mask[r0:r1+1,c0:c1+1].astype(float)
region_crop=sample_region[r0:r1+1,c0:c1+1]
pore_crop[~region_crop]=0
print(f"  Cropped: {r1-r0}x{c1-c0} pixels")

# ── Resize & save ─────────────────────────────────────────────────────────────
pore_res = resize(pore_crop,(VOXELS,VOXELS),anti_aliasing=True)
pore_res = (pore_res>0.5).astype(np.float32)
medium   = 1.0-pore_res
porosity = float(pore_res.mean())
print(f"  Final: {medium.shape}  porosity={porosity:.4f}")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
np.save(OUTPUT_PATH, medium)
print(f"  Saved: {OUTPUT_PATH}")

# ── Visualise ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1,3,figsize=(15,5))
fig.patch.set_facecolor('#0d0d0d')
axes[0].imshow(gray,cmap='gray'); axes[0].set_title("Original",color='white')
axes[0].axis('off')
axes[1].hist(gray[sample_region].ravel(),bins=80,color='#3498db',edgecolor='white',lw=0.3)
axes[1].axvline(THRESHOLD,color='#e74c3c',lw=2,label=f'threshold={THRESHOLD}')
axes[1].set_title("Histogram (sample region)",color='white')
axes[1].set_facecolor('#111111'); axes[1].tick_params(colors='white')
axes[1].legend(labelcolor='white',facecolor='#1a1a1a')
for sp in axes[1].spines.values(): sp.set_edgecolor('#444')
axes[2].imshow(medium.T,origin='lower',cmap='gray',vmin=0,vmax=1,
               extent=[0,DOMAIN,0,DOMAIN],interpolation='nearest')
axes[2].set_title(f"Binary medium  porosity={porosity:.3f}",color='white')
axes[2].set_xlabel("x (µm)",color='white'); axes[2].set_ylabel("y (µm)",color='white')
axes[2].tick_params(colors='white')
for ax in [axes[0],axes[2]]: ax.set_facecolor('#111111')
for sp in axes[2].spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
FIG_PATH.parent.mkdir(exist_ok=True)
plt.savefig(FIG_PATH,dpi=150,bbox_inches='tight',facecolor='#0d0d0d')
print(f"Saved: {FIG_PATH}")
