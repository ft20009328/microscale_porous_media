#!/usr/bin/env python
"""
run_wavelength_sweep.py
-----------------------
Main driver: 2D vs 3D quasi-2D MCMC transmission study across the
visible spectrum (380-720 nm) for a porous thin film.

Run from the repository root:
    python scripts/run_wavelength_sweep.py
"""

import sys
from pathlib import Path

# ── Repo-relative paths (works no matter where you run from) ──
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import csv

from src.porous_media_2d import compute_gradient_field_2d
from src.porous_media_3d import extrude_2d_to_3d, compute_gradient_field_3d
from src.ray_trace_2d    import run_mcmc_2d
from src.ray_trace_3d    import run_mcmc_3d_quasi2d


# ── Medium file & output directory ────────────────────────────
MEDIUM_NPY = REPO_ROOT / "data" / "media" / "medium_elliptical.npy"   # or medium_circular.npy / medium_image.npy
RESULTS    = REPO_ROOT / "results"
RESULTS.mkdir(exist_ok=True)
TARGET_VOXELS = 1000




#final

"""
run_circular_study.py
---------------------
2D and 3D quasi-2D simulation for the circular pore medium.

Settings:
  - Refractive index  : Cauchy dispersion  n(λ) = 1.4831 + 0.00354/λ²  (varies ~1.49)
  - Extinction coeff  : k = 0  (transparent, no absorption)
  - Entry             : 4 lateral faces, 500 rays each
  - 3D BC             : periodic z (walls 5 & 6 wrap)
  - Output            : PNG figure + CSV file

Dependencies (same folder):
    porous_media_2d.py
    porous_media_3d.py
    ray_trace_2d.py
    ray_trace_3d.py
    medium_circular.npy

Run:
    python run_circular_study.py
"""


# ── Wavelengths (nm) ──────────────────────────────────────────
WAVELENGTHS_NM = list(range(380, 721, 10))   # 350–730 nm, every 10 nm

# ── Rays per face (× 4 faces = total per wavelength) ──────────
RAYS_PER_FACE = 500

# ── Domain / grid ─────────────────────────────────────────────
DOMAIN = 150.0   # µm
NZ     = 20      # z-layers (3 µm thickness)

# ── Refractive index — Cauchy dispersion (varies close to 1.49)
# n(λ) = A + B/λ²   (λ in µm)
A_CAUCHY = 1.4831
B_CAUCHY = 0.00354
def n_polymer(wl_nm):
    return A_CAUCHY + B_CAUCHY / (wl_nm / 1000.0)**2

# ── Extinction coefficient — k = 0 (fully transparent) ────────
K_MATTER = 0.0

# ── Load medium ───────────────────────────────────────────────
print("=" * 60)
print("  Circular Pore Medium — MCMC Simulation")
print(f"  n(λ): Cauchy  A={A_CAUCHY}  B={B_CAUCHY}  k={K_MATTER}")
print("=" * 60)
np.random.seed(0)

from skimage.transform import resize as sk_resize

print(f"\nLoading: {MEDIUM_NPY}")
med2_raw = np.load(MEDIUM_NPY)
print(f"  Loaded shape = {med2_raw.shape}")

# Resize to TARGET_VOXELS if different from loaded size
if med2_raw.shape[0] != TARGET_VOXELS:
    print(f"  Resizing {med2_raw.shape[0]}×{med2_raw.shape[0]}"
          f" → {TARGET_VOXELS}×{TARGET_VOXELS} ...")
    pore_map    = 1.0 - med2_raw
    pore_resized = sk_resize(pore_map,
                             (TARGET_VOXELS, TARGET_VOXELS),
                             anti_aliasing=True)
    pore_resized = (pore_resized > 0.5).astype(np.float32)
    med2         = 1.0 - pore_resized
else:
    med2 = med2_raw.copy()

VOXELS   = med2.shape[0]
VOXEL    = DOMAIN / VOXELS
porosity = float(1 - med2.mean())
print(f"  Active shape = {med2.shape}")
print(f"  Voxel size   = {VOXEL:.4f} µm")
print(f"  Porosity     = {porosity:.4f}  ({porosity*100:.1f}%)")

# ── Gradient fields ───────────────────────────────────────────
print("\nComputing gradient fields ...")
grd2 = compute_gradient_field_2d(med2, smooth_sigma=1.0)
print(f"Extruding 2D → 3D ({NZ} z-layers = 3 µm) ...")
med3 = extrude_2d_to_3d(med2, nz=NZ)
grd3 = compute_gradient_field_3d(med3, smooth_sigma=1.0)
Nx, Ny, Nz = med3.shape

# ── Print n(λ) table ──────────────────────────────────────────
print(f"\nn(λ) preview  [k = {K_MATTER} at all wavelengths]:")
for wl in [350, 400, 450, 500, 550, 600, 650, 700, 730]:
    print(f"  λ={wl} nm   n={n_polymer(wl):.4f}")

# ── Wavelength sweep ──────────────────────────────────────────
T2_all = []; T2_std_all = []
T3_all = []; T3_std_all = []
ni2_all = []; ni3_all = []
n_vals  = []

print(f"\n{'λ(nm)':>7}  {'n(λ)':>7}  {'T_2D':>8}  {'T_3D':>8}  {'ΔT%':>8}")
print("-" * 50)
t0 = time.time()

for wl in WAVELENGTHS_NM:
    nm    = n_polymer(wl)
    wl_um = wl / 1000.0
    n_vals.append(nm)

    # ── T_2D: 4 lateral faces ─────────────────────────────────
    face_T2 = []; ni2_list = []
    for fid in [1, 2, 3, 4]:
        _, rec = run_mcmc_2d(
            med2, grd2,
            n_void    = 1.0,
            n_matter  = nm,
            k_matter  = K_MATTER,
            wvlen     = wl_um,
            voxel_size = VOXEL,
            num_rays   = RAYS_PER_FACE,
            entry_faces = [fid],
            max_itr    = 25000,
            power_tol  = 1e-8,
            seed       = int(wl) + fid
        )
        face_T2.append(
            (RAYS_PER_FACE - sum(r['reflected'] for r in rec))
            / RAYS_PER_FACE
        )
        ni2_list.extend([r['n_interfaces'] for r in rec])

    T2_all.append(np.mean(face_T2))
    T2_std_all.append(np.std(face_T2))
    ni2_all.append(np.mean(ni2_list))

    # ── T_3D: 4 lateral faces, periodic z-BC ─────────────────
    face_T3 = []; ni3_list = []
    for fid in [1, 2, 3, 4]:
        _, rec = run_mcmc_3d_quasi2d(
            med3, grd3,
            n_void    = 1.0,
            n_matter  = nm,
            k_matter  = K_MATTER,
            wvlen     = wl_um,
            voxel_size = VOXEL,
            num_rays   = RAYS_PER_FACE,
            entry_faces = [fid],
            max_itr    = 25000,
            power_tol  = 1e-8,
            seed       = int(wl) + fid + 100
        )
        face_T3.append(
            (RAYS_PER_FACE - sum(r['reflected'] for r in rec))
            / RAYS_PER_FACE
        )
        ni3_list.extend([r['n_interfaces'] for r in rec])

    T3_all.append(np.mean(face_T3))
    T3_std_all.append(np.std(face_T3))
    ni3_all.append(np.mean(ni3_list))

    dv = ((T3_all[-1] - T2_all[-1])
          / ((T2_all[-1] + T3_all[-1]) / 2) * 100)
    print(f"{wl:>7}  {nm:>7.4f}  {T2_all[-1]:>8.4f}  "
          f"{T3_all[-1]:>8.4f}  {dv:>+8.2f}%")

print("-" * 50)
print(f"Total time: {time.time()-t0:.1f} s")

# ── Arrays & deviations ───────────────────────────────────────
T2     = np.array(T2_all);  T2_std = np.array(T2_std_all)
T3     = np.array(T3_all);  T3_std = np.array(T3_std_all)
n_vals = np.array(n_vals)

abs_dev = T3 - T2
rel_dev = (T3 - T2) / ((T2 + T3) / 2) * 100
mean2   = T2.mean()
in5     = sum(1 for v in rel_dev if abs(v) <= 5)

# ── Summary ───────────────────────────────────────────────────
print(f"\n── Summary ──────────────────────────────────────────────")
print(f"  Porosity          = {porosity:.4f}")
print(f"  n(λ) range        = {n_vals.min():.4f} – {n_vals.max():.4f}")
print(f"  k                 = {K_MATTER}")
print(f"  T_2D mean         = {T2.mean():.4f}  ({T2.mean()*100:.2f}%)")
print(f"  T_3D mean         = {T3.mean():.4f}  ({T3.mean()*100:.2f}%)")
print(f"  Mean ΔT%          = {rel_dev.mean():+.2f}%")
print(f"  Within ±5%        = {in5}/{len(WAVELENGTHS_NM)}")

print(f"\n── Per-wavelength table ─────────────────────────────────")
print(f"{'λ(nm)':>7}  {'n(λ)':>7}  {'T_2D':>8}  {'T_3D':>8}  "
      f"{'ΔT':>8}  {'ΔT%':>8}  {'✓/✗':>5}")
for i, wl in enumerate(WAVELENGTHS_NM):
    flag = '✓' if abs(rel_dev[i]) <= 5 else '✗'
    print(f"{wl:>7}  {n_vals[i]:>7.4f}  {T2[i]:>8.4f}  {T3[i]:>8.4f}  "
          f"{abs_dev[i]:>+8.4f}  {rel_dev[i]:>+7.2f}%  {flag:>5}")

# ── Save CSV ──────────────────────────────────────────────────

csv_file = RESULTS / "transmission_results.csv"

# Pre-compute all derived quantities for CSV
T2_norm  = T2 / T2.mean()
T3_norm  = T3 / T3.mean()
R2       = 1.0 - T2
R3       = 1.0 - T3
n_fresnel = 1.49
R_fresnel = ((n_fresnel - 1) / (n_fresnel + 1))**2
R_excess  = R2 - R_fresnel

with open(csv_file, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow([
        'Wavelength_nm', 'n_lambda', 'k',
        'T_2D', 'T_2D_std', 'T_3D', 'T_3D_std',
        'T_2D_pct', 'T_3D_pct',
        'delta_T', 'delta_T_pct', 'within_5pct',
        'R_2D', 'R_3D', 'R_2D_pct', 'R_3D_pct',
        'R_fresnel_pct', 'R_excess_pct',
        'T_2D_norm', 'T_3D_norm',
        'avg_interfaces_2D', 'avg_interfaces_3D',
    ])
    for i, wl in enumerate(WAVELENGTHS_NM):
        w.writerow([
            wl,
            round(float(n_vals[i]),  4),
            K_MATTER,
            round(float(T2[i]),         4),
            round(float(T2_std[i]),     4),
            round(float(T3[i]),         4),
            round(float(T3_std[i]),     4),
            round(float(T2[i]*100),     3),
            round(float(T3[i]*100),     3),
            round(float(abs_dev[i]),    4),
            round(float(rel_dev[i]),    2),
            'YES' if abs(rel_dev[i]) <= 5 else 'NO',
            round(float(R2[i]),         4),
            round(float(R3[i]),         4),
            round(float(R2[i]*100),     3),
            round(float(R3[i]*100),     3),
            round(R_fresnel*100,        4),
            round(float(R_excess[i]*100), 4),
            round(float(T2_norm[i]),    4),
            round(float(T3_norm[i]),    4),
            round(float(ni2_all[i]),    3),
            round(float(ni3_all[i]),    3),
        ])
    w.writerow([])
    w.writerow(['MEAN',
        round(float(n_vals.mean()),   4), K_MATTER,
        round(float(T2.mean()),       4), round(float(T2_std.mean()),  4),
        round(float(T3.mean()),       4), round(float(T3_std.mean()),  4),
        round(float(T2.mean()*100),   3), round(float(T3.mean()*100),  3),
        round(float(abs_dev.mean()),  4), round(float(rel_dev.mean()), 2),
        f"{in5}/{len(WAVELENGTHS_NM)}",
        round(float(R2.mean()),       4), round(float(R3.mean()),      4),
        round(float(R2.mean()*100),   3), round(float(R3.mean()*100),  3),
        round(R_fresnel*100,          4), round(float(R_excess.mean()*100), 4),
        '1.0000', '1.0000',
        round(float(np.mean(ni2_all)), 3), round(float(np.mean(ni3_all)), 3),
    ])

print(f"\nCSV saved: {csv_file}")




# ── Plot ──────────────────────────────────────────────────────
wv = WAVELENGTHS_NM
C2 = '#3498db'; C3 = '#e74c3c'; CDEV = '#f39c12'

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0d0d0d')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.46, wspace=0.34)

def sa(ax, title, xl, yl, xlim=(340, 740)):
    ax.set_facecolor('#111111')
    ax.set_title(title, color='white', fontsize=10, pad=7)
    ax.set_xlabel(xl, color='white', fontsize=9)
    ax.set_ylabel(yl, color='white', fontsize=9)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#444')
    ax.grid(True, color='#2a2a2a', lw=0.7, ls='--')
    if xlim: ax.set_xlim(*xlim)

# Row 0: medium + XZ + n(λ)
ax = fig.add_subplot(gs[0, 0]); ax.set_facecolor('#111111')
ax.imshow(med2.T, origin='lower', cmap='gray', vmin=0, vmax=1,
          extent=[0, 150, 0, 150], interpolation='nearest')
ax.set_title(f"Circular pore medium  (porosity={porosity:.3f})",
             color='white', fontsize=10)
ax.set_xlabel("x (µm)", color='white')
ax.set_ylabel("y (µm)", color='white')
ax.tick_params(colors='white')
for sp in ax.spines.values(): sp.set_edgecolor('#444')

ax = fig.add_subplot(gs[0, 1]); ax.set_facecolor('#111111')
ax.imshow(med3[:, Ny//2, :].T, origin='lower', cmap='gray', vmin=0, vmax=1,
          aspect='auto', extent=[0, 150, 0, 3], interpolation='nearest')
ax.set_title("3D XZ slice  (columnar, 3 µm)\nPeriodic z-BC on walls 5 & 6",
             color='white', fontsize=10)
ax.set_xlabel("x (µm)", color='white')
ax.set_ylabel("z (µm)", color='white')
ax.tick_params(colors='white')
for sp in ax.spines.values(): sp.set_edgecolor('#444')

ax = fig.add_subplot(gs[0, 2])
sa(ax, "Refractive index  n(λ)  —  Cauchy dispersion\n"
       "n = 1.4831 + 0.00354/λ²  (k = 0 everywhere)",
   "Wavelength (nm)", "n(λ)")
ax.plot(wv, n_vals, color='#00d2ff', lw=2.5, marker='o', ms=4)
ax.set_ylim(1.48, 1.52)
ax.axhline(1.49, color='white', lw=1, ls='--', alpha=0.4, label='n = 1.49')
ax.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)
ax.text(360, 1.515,
        f"Range: {n_vals.min():.4f} – {n_vals.max():.4f}",
        color='white', fontsize=9)

# Row 1: Transmittance + absolute dev + relative dev
ax1 = fig.add_subplot(gs[1, 0])
sa(ax1, "Transmittance  —  T_2D vs T_3D (quasi-2D)\n"
        "Cauchy n(λ)  |  k = 0  (transparent)",
   "Wavelength (nm)", "Transmittance T")
ax1.fill_between(wv, T2-T2_std, T2+T2_std, color=C2, alpha=0.18)
ax1.fill_between(wv, T3-T3_std, T3+T3_std, color=C3, alpha=0.18)
ax1.plot(wv, T2, color=C2, lw=2.5, marker='o', ms=5,
         label=f'T_2D  μ={T2.mean():.3f}')
ax1.plot(wv, T3, color=C3, lw=2.5, marker='s', ms=5,
         label=f'T_3D  μ={T3.mean():.3f}')
ax1.set_ylim(0, 1.05)
ax1.axhspan(mean2*0.95, mean2*1.05, color=C2, alpha=0.07)
ax1.text(705, mean2*1.08, "±5%", color=C2, fontsize=8, ha='right')
ax1.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)

ax2 = fig.add_subplot(gs[1, 1])
sa(ax2, "Absolute Deviation  ΔT = T_3D − T_2D",
   "Wavelength (nm)", "ΔT")
bc = ['#2ecc71' if abs(v) <= 0.05*mean2 else CDEV for v in abs_dev]
bars = ax2.bar(wv, abs_dev, width=8, color=bc, edgecolor='none', alpha=0.9)
ax2.axhline(0, color='white', lw=1)
ax2.axhline( 0.05*mean2, color='#2ecc71', lw=1.5, ls='--',
             label=f'±5% = ±{0.05*mean2:.4f}')
ax2.axhline(-0.05*mean2, color='#2ecc71', lw=1.5, ls='--')
ax2.axhline(abs_dev.mean(), color=CDEV, lw=1.5, ls=':',
            label=f'mean = {abs_dev.mean():+.4f}')
for bar, v in zip(bars, abs_dev):
    if abs(v) > 0.02:
        ax2.text(bar.get_x()+bar.get_width()/2,
                 v+0.002 if v >= 0 else v-0.005,
                 f'{v:+.3f}', ha='center', color='white', fontsize=7)
ax2.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=8)

ax3 = fig.add_subplot(gs[1, 2])
sa(ax3, f"Relative Deviation  ({in5}/{len(WAVELENGTHS_NM)} within ±5%)\n"
        f"mean ΔT = {rel_dev.mean():+.2f}%",
   "Wavelength (nm)", "ΔT (%)")
rc = ['#2ecc71' if abs(v) <= 5 else CDEV for v in rel_dev]
ax3.bar(wv, rel_dev, width=8, color=rc, edgecolor='none', alpha=0.9)
ax3.axhline(0,  color='white',   lw=1)
ax3.axhline( 5, color='#2ecc71', lw=1.5, ls='--', label='+5%')
ax3.axhline(-5, color='#2ecc71', lw=1.5, ls='--', label='-5%')
ax3.axhline(rel_dev.mean(), color=CDEV, lw=1.5, ls=':',
            label=f'mean={rel_dev.mean():+.1f}%')
ax3.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=8)

# Row 2: Interfaces + normalised shape + summary table
ax4 = fig.add_subplot(gs[2, 0])
sa(ax4, "Avg Interfaces per Ray  —  2D vs 3D",
   "Wavelength (nm)", "Avg # interfaces")
ax4.plot(wv, ni2_all, color=C2, lw=2.2, marker='o', ms=5,
         label=f'2D  μ={np.mean(ni2_all):.2f}')
ax4.plot(wv, ni3_all, color=C3, lw=2.2, marker='s', ms=5,
         label=f'3D  μ={np.mean(ni3_all):.2f}')
ax4.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)

ax5 = fig.add_subplot(gs[2, 1])
sa(ax5, "Normalised spectral shape  T(λ)/T̄\n(flat = no absorption band → transparent polymer)",
   "Wavelength (nm)", "T / T̄")
ax5.plot(wv, T2/T2.mean(), color=C2, lw=2.5, marker='o', ms=4, label='T_2D')
ax5.plot(wv, T3/T3.mean(), color=C3, lw=2.5, marker='s', ms=4, label='T_3D')
ax5.axhline(1.0, color='white', ls='--', lw=1, alpha=0.4)
ax5.axhspan(0.95, 1.05, color='white', alpha=0.04, label='±5% band')
ax5.set_ylim(0.88, 1.12)
ax5.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)

ax6 = fig.add_subplot(gs[2, 2]); ax6.set_facecolor('#111111'); ax6.axis('off')
hdr = ['λ(nm)', 'n(λ)', 'T_2D', 'T_3D', 'ΔT%', '✓/✗']
# show every 4th wavelength to fit
disp_wl = WAVELENGTHS_NM[::4]
rows = []
for wl in disp_wl:
    i = WAVELENGTHS_NM.index(wl)
    rows.append([str(wl), f"{n_vals[i]:.4f}",
                 f"{T2[i]:.4f}", f"{T3[i]:.4f}",
                 f"{rel_dev[i]:+.1f}%",
                 '✓' if abs(rel_dev[i]) <= 5 else '✗'])
rows.append(['MEAN', f"{n_vals.mean():.4f}",
             f"{T2.mean():.4f}", f"{T3.mean():.4f}",
             f"{rel_dev.mean():+.1f}%", f"{in5}/{len(WAVELENGTHS_NM)}"])
tbl = ax6.table(cellText=rows, colLabels=hdr, loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.52)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:              cell.set_facecolor('#2c3e50')
    elif r == len(rows):    cell.set_facecolor('#1e2d3d')
    elif c == 5 and 0 < r <= len(disp_wl):
        cell.set_facecolor('#1a3a1a' if rows[r-1][5]=='✓' else '#3a1a1a')
    else:                   cell.set_facecolor('#1a1a1a')
    cell.set_text_props(color='white'); cell.set_edgecolor('#333')
ax6.set_title(
    f"Results  |  k=0  |  Cauchy n(λ)\n"
    f"mean ΔT={rel_dev.mean():+.2f}%  |  {in5}/{len(WAVELENGTHS_NM)} within ±5%",
    color='white', fontsize=9, pad=8)

fig.suptitle(
    f"Circular Pore Medium  —  Polymer (Cauchy n≈1.49) / Air  |  k=0  |  "
    f"150×150×3 µm  |  porosity={porosity:.3f}\n"
    f"{RAYS_PER_FACE} rays × 4 faces = {RAYS_PER_FACE*4}/λ  |  "
    f"{len(WAVELENGTHS_NM)} wavelengths (350–730 nm, every 10 nm)",
    color='white', fontsize=11, y=0.99)

plt.savefig(RESULTS / "full_study_results.png", dpi=155,
            bbox_inches='tight', facecolor='#0d0d0d')
plt.show()
print("Figure saved: full_study_results.png")

# ── Save each panel as individual PNG ─────────────────────────
print("\nSaving individual figures ...")

# 1 — 2D medium
fig_i, ax_i = plt.subplots(figsize=(6, 6), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
ax_i.imshow(med2.T, origin='lower', cmap='gray', vmin=0, vmax=1,
            extent=[0, 150, 0, 150], interpolation='nearest')
ax_i.set_title(f"Circular pore medium  (porosity={porosity:.3f})", color='white')
ax_i.set_xlabel("x (µm)", color='white')
ax_i.set_ylabel("y (µm)", color='white')
ax_i.tick_params(colors='white')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "01_medium_2D.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 01_medium_2D.png")

# 2 — 3D XZ slice
fig_i, ax_i = plt.subplots(figsize=(8, 3), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
ax_i.imshow(med3[:, Ny//2, :].T, origin='lower', cmap='gray', vmin=0, vmax=1,
            aspect='auto', extent=[0, 150, 0, 3], interpolation='nearest')
ax_i.set_title("3D XZ slice  (columnar, 3 µm)  —  Periodic z-BC", color='white')
ax_i.set_xlabel("x (µm)", color='white')
ax_i.set_ylabel("z (µm)", color='white')
ax_i.tick_params(colors='white')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "02_medium_3D_XZ.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 02_medium_3D_XZ.png")

# 3 — Refractive index
fig_i, ax_i = plt.subplots(figsize=(6, 5), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
ax_i.plot(wv, n_vals, color='#00d2ff', lw=2.5, marker='o', ms=5)
ax_i.axhline(1.49, color='white', lw=1, ls='--', alpha=0.4, label='n = 1.49')
ax_i.set_ylim(1.48, 1.52)
ax_i.set_title("Refractive index  n(λ)  —  Cauchy dispersion\nn = 1.4831 + 0.00354/λ²",
               color='white')
ax_i.set_xlabel("Wavelength (nm)", color='white')
ax_i.set_ylabel("n(λ)", color='white')
ax_i.tick_params(colors='white')
ax_i.legend(facecolor='#1a1a1a', labelcolor='white')
ax_i.grid(True, color='#2a2a2a', lw=0.7, ls='--')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "03_refractive_index.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 03_refractive_index.png")

# 4 — Transmittance
fig_i, ax_i = plt.subplots(figsize=(7, 5), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
ax_i.fill_between(wv, T2-T2_std, T2+T2_std, color=C2, alpha=0.18)
ax_i.fill_between(wv, T3-T3_std, T3+T3_std, color=C3, alpha=0.18)
ax_i.plot(wv, T2, color=C2, lw=2.5, marker='o', ms=5,
          label=f'T_2D  μ={T2.mean():.3f}')
ax_i.plot(wv, T3, color=C3, lw=2.5, marker='s', ms=5,
          label=f'T_3D  μ={T3.mean():.3f}')
ax_i.set_ylim(0, 1.05)
ax_i.axhspan(mean2*0.95, mean2*1.05, color=C2, alpha=0.07)
ax_i.set_title("Transmittance  —  T_2D vs T_3D (quasi-2D)\nCauchy n(λ)  |  k = 0",
               color='white')
ax_i.set_xlabel("Wavelength (nm)", color='white')
ax_i.set_ylabel("Transmittance T", color='white')
ax_i.tick_params(colors='white')
ax_i.legend(facecolor='#1a1a1a', labelcolor='white')
ax_i.grid(True, color='#2a2a2a', lw=0.7, ls='--')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "04_transmittance.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 04_transmittance.png")

# 5 — Absolute deviation
fig_i, ax_i = plt.subplots(figsize=(7, 5), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
bc = ['#2ecc71' if abs(v) <= 0.05*mean2 else CDEV for v in abs_dev]
ax_i.bar(wv, abs_dev, width=8, color=bc, edgecolor='none', alpha=0.9)
ax_i.axhline(0, color='white', lw=1)
ax_i.axhline( 0.05*mean2, color='#2ecc71', lw=1.5, ls='--',
              label=f'±5% = ±{0.05*mean2:.4f}')
ax_i.axhline(-0.05*mean2, color='#2ecc71', lw=1.5, ls='--')
ax_i.axhline(abs_dev.mean(), color=CDEV, lw=1.5, ls=':',
             label=f'mean = {abs_dev.mean():+.4f}')
ax_i.set_title("Absolute Deviation  ΔT = T_3D − T_2D", color='white')
ax_i.set_xlabel("Wavelength (nm)", color='white')
ax_i.set_ylabel("ΔT", color='white')
ax_i.tick_params(colors='white')
ax_i.legend(facecolor='#1a1a1a', labelcolor='white')
ax_i.grid(True, color='#2a2a2a', lw=0.7, ls='--')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "05_absolute_deviation.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 05_absolute_deviation.png")

# 6 — Relative deviation
fig_i, ax_i = plt.subplots(figsize=(7, 5), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
rc = ['#2ecc71' if abs(v) <= 5 else CDEV for v in rel_dev]
ax_i.bar(wv, rel_dev, width=8, color=rc, edgecolor='none', alpha=0.9)
ax_i.axhline(0,  color='white',   lw=1)
ax_i.axhline( 5, color='#2ecc71', lw=1.5, ls='--', label='+5%')
ax_i.axhline(-5, color='#2ecc71', lw=1.5, ls='--', label='-5%')
ax_i.axhline(rel_dev.mean(), color=CDEV, lw=1.5, ls=':',
             label=f'mean = {rel_dev.mean():+.1f}%')
ax_i.set_title(f"Relative Deviation  ({in5}/{len(WAVELENGTHS_NM)} within ±5%)",
               color='white')
ax_i.set_xlabel("Wavelength (nm)", color='white')
ax_i.set_ylabel("ΔT (%)", color='white')
ax_i.tick_params(colors='white')
ax_i.legend(facecolor='#1a1a1a', labelcolor='white')
ax_i.grid(True, color='#2a2a2a', lw=0.7, ls='--')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "06_relative_deviation.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 06_relative_deviation.png")

# 7 — Interfaces per ray
fig_i, ax_i = plt.subplots(figsize=(7, 5), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
ax_i.plot(wv, ni2_all, color=C2, lw=2.2, marker='o', ms=5,
          label=f'2D  μ={np.mean(ni2_all):.2f}')
ax_i.plot(wv, ni3_all, color=C3, lw=2.2, marker='s', ms=5,
          label=f'3D  μ={np.mean(ni3_all):.2f}')
ax_i.set_title("Avg Interfaces per Ray  —  2D vs 3D", color='white')
ax_i.set_xlabel("Wavelength (nm)", color='white')
ax_i.set_ylabel("Avg # interfaces", color='white')
ax_i.tick_params(colors='white')
ax_i.legend(facecolor='#1a1a1a', labelcolor='white')
ax_i.grid(True, color='#2a2a2a', lw=0.7, ls='--')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "07_interfaces.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 07_interfaces.png")

# 8 — Normalised spectral shape
fig_i, ax_i = plt.subplots(figsize=(7, 5), facecolor='#0d0d0d')
ax_i.set_facecolor('#111111')
ax_i.plot(wv, T2/T2.mean(), color=C2, lw=2.5, marker='o', ms=4, label='T_2D')
ax_i.plot(wv, T3/T3.mean(), color=C3, lw=2.5, marker='s', ms=4, label='T_3D')
ax_i.axhline(1.0, color='white', ls='--', lw=1, alpha=0.4)
ax_i.axhspan(0.95, 1.05, color='white', alpha=0.04, label='±5% band')
ax_i.set_ylim(0.88, 1.12)
ax_i.set_title("Normalised spectral shape  T(λ)/T̄\n(flat = no absorption band)",
               color='white')
ax_i.set_xlabel("Wavelength (nm)", color='white')
ax_i.set_ylabel("T / T̄", color='white')
ax_i.tick_params(colors='white')
ax_i.legend(facecolor='#1a1a1a', labelcolor='white')
ax_i.grid(True, color='#2a2a2a', lw=0.7, ls='--')
for sp in ax_i.spines.values(): sp.set_edgecolor('#444')
plt.tight_layout()
plt.savefig(RESULTS / "08_normalised_shape.png", dpi=155, bbox_inches='tight', facecolor='#0d0d0d')
plt.close()
print("  Saved: 08_normalised_shape.png")

print("\n── All files saved ──────────────────────────────────────")
print("  full_study_results.png      ← all 9 panels combined")
print("  01_medium_2D.png")
print("  02_medium_3D_XZ.png")
print("  03_refractive_index.png")
print("  04_transmittance.png")
print("  05_absolute_deviation.png")
print("  06_relative_deviation.png")
print("  07_interfaces.png")
print("  08_normalised_shape.png")

