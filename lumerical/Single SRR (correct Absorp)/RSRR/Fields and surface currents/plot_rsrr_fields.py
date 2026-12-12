#!/usr/bin/env python3
"""Spectrum, RSRR surface currents and field cross-sections at the ~49.6 THz peak, from rsrr_fields.mat.

  <out>.png            2 x 3 panels: A/R/T spectrum | |K| with Re(K) arrows | Re(Kz)
                                     |E| in the RSRR plane | |E| x-z section (y = 0) | |E| y-z section (x = 0)
  <out>_currents.png   Re(Kz) and Re(Kx) side by side

Usage:  python plot_rsrr_fields.py [rsrr_fields.mat] [out_prefix]
Needs: numpy, scipy, matplotlib  (+ h5py if Lumerical saved a v7.3 file:  pip install h5py)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def load_mat(path):
    """loadmat, falling back to h5py for MATLAB v7.3 (HDF5) files, which Lumerical writes for big data."""
    try:
        return loadmat(path)
    except (NotImplementedError, ValueError):
        import h5py
        out = {}
        with h5py.File(path, "r") as h:
            for k, v in h.items():
                if isinstance(v, h5py.Dataset):
                    a = np.array(v)
                    if a.dtype.names and {"real", "imag"} <= set(a.dtype.names):
                        a = a["real"] + 1j * a["imag"]          # complex data in v7.3 files
                    out[k] = a.T                                # v7.3 stores arrays with reversed dimensions
        return out


mat_file = sys.argv[1] if len(sys.argv) > 1 else "rsrr_fields.mat"
prefix = sys.argv[2] if len(sys.argv) > 2 else "rsrr_fields"
d = load_mat(mat_file)
get = lambda k: np.squeeze(np.asarray(d[k]))
num = lambda k: float(np.real(get(k)))
um = 1e6

f = np.real(get("f_THz"))
f_used, f_peak = num("f_used_THz"), num("f_peak_THz")
Px, Py, wt, wh, fsi = (num(k) * um for k in ("Px", "Py", "wall_t", "wall_h", "floor_si"))
rw, rh, rt, rg, ra = (num(k) * um for k in ("rsrr_w", "rsrr_h", "rsrr_t", "rsrr_g", "rsrr_arm_w"))
tag = f"{f_used:.2f} THz"


def outline_rsrr(ax):
    """RSRR outline in the x-z plane."""
    kw = dict(color="w", lw=0.6, alpha=0.7)
    x0, x1, z0, z1 = -rw / 2, rw / 2, -rh / 2, rh / 2
    ax.plot([x0, x1, x1, rg / 2, rg / 2, x1 - ra, x1 - ra, x0 + ra, x0 + ra, -rg / 2, -rg / 2, x0, x0],
            [z1, z1, z0, z0, z0 + ra, z0 + ra, z1 - ra, z1 - ra, z0 + ra, z0 + ra, z0, z0, z1], **kw)


def outline_cell(ax, span):
    """Walls (half-walls at both edges) and the Si floor in a section through the cell centre."""
    kw = dict(color="c", lw=0.6, alpha=0.8)
    ax.axhline(-wh / 2, **kw)                       # top of the Si floor
    ax.axhline(-wh / 2 - fsi, **kw)                 # Si / Au interface
    for x in (-span / 2 + wt / 2, span / 2 - wt / 2):
        ax.plot([x, x], [-wh / 2, wh / 2], **kw)
    ax.plot([-span / 2 + wt / 2, span / 2 - wt / 2], [wh / 2, wh / 2], ls=":", **kw)


def show(ax, x, z, data, title, cmap="magma", sym=False):
    data = np.asarray(data, float)
    if sym:
        v = np.nanmax(np.abs(data)) or 1
        im = ax.pcolormesh(x * um, z * um, data.T, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
    else:
        im = ax.pcolormesh(x * um, z * um, data.T, cmap=cmap, shading="auto")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.85)
    return im


fig, axs = plt.subplots(2, 3, figsize=(15, 9.5), layout="constrained")

# spectrum
ax = axs[0, 0]
for k, c in (("R", "C0"), ("T", "0.5"), ("A", "C3")):
    ax.plot(f, np.real(get(k)), color=c, lw=1.5, label=k)
ax.axvspan(num("f_band_min_THz"), num("f_band_max_THz"), color="0.85", label="current/field band")
ax.axvline(f_used, color="k", ls=":", lw=1, label=f"maps at {tag}")
ax.set_xlim(f.min(), f.max()); ax.set_ylim(0, 1.02)
ax.set_xlabel("Frequency (THz)"); ax.set_ylabel("Fraction")
ax.set_title(f"RSRR alone, E along y: peak A in band at {f_peak:.2f} THz", fontsize=9)
ax.legend(fontsize=8)

# surface currents
x, z = get("x_m"), get("z_m")
Kx, Kz = get("Kx"), get("Kz")
ax = axs[0, 1]
show(ax, x, z, np.abs(get("Kmag")), f"|K| on the RSRR, {tag}")
step = max(1, len(x) // 18)
X, Z = np.meshgrid(x[::step] * um, z[::step] * um, indexing="ij")
U, W = np.real(Kx)[::step, ::step], np.real(Kz)[::step, ::step]
mag = np.hypot(U, W); keep = mag > 0.15 * (mag.max() or 1)
ax.quiver(X[keep], Z[keep], U[keep], W[keep], color="c", scale_units="xy", angles="xy",
          scale=(mag.max() or 1) / 0.25, width=0.004)
outline_rsrr(ax); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

ax = axs[0, 2]
show(ax, x, z, np.real(Kz), f"Re(Kz): vertical current (legs), {tag}", sym=True)
outline_rsrr(ax); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

# fields
ax = axs[1, 0]
show(ax, get("xE"), get("zE"), get("Emid"), f"|E| in the RSRR plane, {tag}")
outline_rsrr(ax); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

ax = axs[1, 1]
E = np.sqrt(sum(np.abs(get(k)) ** 2 for k in ("Ex_xz", "Ey_xz", "Ez_xz")))
show(ax, get("x_xz"), get("z_xz"), E, f"|E|, x-z section at y = 0, {tag}")
outline_cell(ax, Px); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

ax = axs[1, 2]
E = np.sqrt(sum(np.abs(get(k)) ** 2 for k in ("Ex_yz", "Ey_yz", "Ez_yz")))
show(ax, get("y_yz"), get("z_yz"), E, f"|E|, y-z section at x = 0 (RSRR on the +y wall), {tag}")
outline_cell(ax, Py)
ax.plot([Py / 2 - wt / 2 - rt] * 2, [-rh / 2, rh / 2], color="w", lw=1.2)   # RSRR film in section
ax.set_xlabel("y (µm)"); ax.set_ylabel("z (µm)")

fig.savefig(f"{prefix}.png", dpi=200)
print("wrote", f"{prefix}.png")

# horizontal currents on their own, so both components can be compared side by side
fig2, ax2 = plt.subplots(1, 2, figsize=(10, 5.5), layout="constrained")
show(ax2[0], x, z, np.real(Kz), f"Re(Kz): vertical current (legs), {tag}", sym=True)
show(ax2[1], x, z, np.real(Kx), f"Re(Kx): horizontal current (arms), {tag}", sym=True)
for a in ax2:
    outline_rsrr(a); a.set_xlabel("x (µm)"); a.set_ylabel("z (µm)")
fig2.savefig(f"{prefix}_currents.png", dpi=200)
print("wrote", f"{prefix}_currents.png")
plt.show()
