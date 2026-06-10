# Monte Carlo Ray Tracing of Light Transport in Porous Thin Films

Voxel-based Monte Carlo ray tracing (MCRT) of radiative transport through
micro-scale porous polymer thin films, with full **Fresnel reflection /
Snell refraction / Beer–Lambert absorption** physics at every pore–matrix
interface.

**Key scientific result:** the quasi-2D theorem — for columnar (extruded)
pore morphologies with periodic z boundary conditions, the full 3D
simulation matches the 2D simulation within **±1.24%** across 350–700 nm,
validating the use of fast 2D solvers for thin-film transmittance.

## Physics

- Spectral sweep: 380–720 nm (10 nm steps)
- Matrix optics: Cauchy dispersion `n(λ) = 1.4831 + 0.00354/λ²`, k = 0 (transparent)
- Domain: 150 × 150 µm film, 3 µm thick; voxel resolution up to 1000×1000×20
- Interface physics: stochastic Fresnel (unpolarised ρ = ½(r_s² + r_p²)),
  Snell refraction, total internal reflection
- Boundary conditions: lateral entry (4 faces), periodic z (quasi-2D),
  plus CRAIC-geometry top-illumination mode (NA cone)
- Transmittance T = (rays exiting a different wall) / (total rays)

## Repository Structure

```
src/                  Library modules (import these, don't run them)
  porous_media_2d.py    2D medium generation (Delaunay/Steiner ellipses) + image loading
  porous_media_3d.py    3D ellipsoidal pores, 2D→3D columnar extrusion, gradient fields
  ray_trace_2d.py       2D MCMC ray tracer
  ray_trace_3d.py       3D MCMC ray tracer (quasi-2D, case B/D, CRAIC runners)
scripts/              Executable drivers (run these)
  generate_circular_medium.py   image → medium_circular.npy
  image_to_medium.py            image → medium_image.npy
  run_wavelength_sweep.py       MAIN: 2D vs 3D transmission study
data/media/           Committed binary media (.npy) — see data/README.md
notebooks/            Jupyter exploration (outputs stripped before commit)
results/              Generated figures + CSV (gitignored, regenerable)
docs/                 Physics derivations and references
tests/                Validation cases (planned)
```

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/porous-film-mcrt.git
cd porous-film-mcrt
pip install -r requirements.txt

# Main study (2D vs 3D transmission, full visible spectrum)
python scripts/run_wavelength_sweep.py
```

Outputs land in `results/`: nine publication figures + `transmission_results.csv`
with T, R, ΔT%, Fresnel-excess reflectance, and mean interface counts per wavelength.

To build a medium from your own microscopy image:

```bash
python scripts/generate_circular_medium.py path/to/image.png
```

## Conventions

- Binary media: **0 = pore/void, 1 = solid matrix**
- Walls: 1 = −x, 2 = +x, 3 = −y, 4 = +y, 5 = −z, 6 = +z
- All lengths in µm; wavelengths in nm at the interface, µm internally

## Citation

If you use this code, please cite: *(add your paper here once published)*

## License

MIT (see LICENSE)
