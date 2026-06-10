# Data Directory

## media/
Binary voxelised porous media (`.npy`, float32). Convention: **0 = pore/void, 1 = solid**.
Physical domain: 150 × 150 µm (×3 µm thickness when extruded to 3D).

### Measured morphology
Per-pore ellipse fits (skimage regionprops); b/a = minor/major axis ratio
(1.0 = circle). "Elongated" = b/a < 0.8; "circular" = b/a > 0.9.
See `docs/media_morphology.png` for the full comparison figure.

| File | Shape | Porosity | Pores | Median b/a | Median ecc. | Elongated | Morphology |
|------|-------|----------|-------|-----------|-------------|-----------|------------|
| `medium_elliptical.npy` | 1000×1000 | 0.410 | 106 | 0.46 | 0.89 | 83% | Strongly elliptical, random orientation |
| `medium_circular.npy` | 300×300 | 0.241 | 31 | 0.86 | 0.50 | 6% | Near-circular |
| `medium_image.npy` | 300×300 | 0.308 | 27 | 0.64 | 0.77 | 70% | Mixed: ~70% ellipses + ~30% circles |

### Provenance
- `medium_elliptical.npy` — synthetic Delaunay/Steiner ellipses, **seed=42**, fully
  reproducible via `scripts/generate_elliptical_medium.py`. Formerly `medium_new.npy`.
- `medium_circular.npy` — extracted from microscopy image via
  `scripts/generate_circular_medium.py` (VOXELS=300 run).
- `medium_image.npy` — extracted from microscopy image via
  `scripts/image_to_medium.py`.

To select which medium the main driver uses, edit `MEDIUM_NPY` in
`scripts/run_wavelength_sweep.py`.

Raw microscopy images are **not** committed (size/ownership) — regenerate media
from your images using the scripts above.
