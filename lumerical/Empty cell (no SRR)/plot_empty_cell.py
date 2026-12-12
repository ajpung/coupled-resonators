#!/usr/bin/env python3
"""Empty cell (no SRR) vs the RSRR cell near the ~49.6 THz floor mode, from empty_cell_fields.mat.

  <out>.png   2 x 3 panels: A and R spectra, empty vs RSRR | |E| x-z section (y = 0) | Re(Ey) x-z section (standing wave)
                            |E| where the RSRR film would be | |E| y-z section (x = 0) | |Ey| along x in the Si floor, empty vs RSRR

The RSRR comparison is drawn only if the RSRR fields file is found (default path below, or the 2nd argument).
Note: each file's maps are at its own map frequency (f_used_THz), printed in the titles.

Usage:  python plot_empty_cell.py [empty_cell_fields.mat] [rsrr_fields.mat] [out_prefix]
Needs: numpy, scipy, matplotlib  (+ h5py if Lumerical saved a v7.3 file:  pip install h5py)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
RSRR_DEFAULT = os.path.join(HERE, "..", "Single SRR (correct Absorp)", "RSRR", "Fields and surface currents", "rsrr_fields.mat")


def load_mat(path):
    """loadmat, falling back to h5py for MATLAB v7.3 (HDF5) files, which Lumerical writes for big data."""
    try:
        return loadmat(path)
    except Exception:                                   # v7.3 file (or no MATLAB header): read it as HDF5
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


class Run:
    def __init__(self, path):
        self.d = load_mat(path)

    def get(self, k):
        return np.squeeze(np.asarray(self.d[k]))

    def num(self, k):
        return float(np.real(self.get(k)))


empty_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "empty_cell_fields.mat")
rsrr_file = sys.argv[2] if len(sys.argv) > 2 else RSRR_DEFAULT
prefix = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "empty_cell_fields")

e = Run(empty_file)
r = Run(rsrr_file) if os.path.exists(rsrr_file) else None
if r is None:
    print("RSRR fields file not found, plotting the empty cell alone:", rsrr_file)

um = 1e6
Px, Py, wt, wh, fsi = (e.num(k) * um for k in ("Px", "Py", "wall_t", "wall_h", "floor_si"))
rw, rh, rt, rg, ra = (e.num(k) * um for k in ("rsrr_w", "rsrr_h", "rsrr_t", "rsrr_g", "rsrr_arm_w"))
tag = f"{e.num('f_used_THz'):.2f} THz"
z_floor_mid = -wh / 2 - fsi / 2                   # middle of the Si floor


def outline_rsrr(ax):
    """Where the RSRR sits in the RSRR run (dashed: it is not in this simulation)."""
    kw = dict(color="w", lw=0.6, alpha=0.6, ls="--")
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


def show(ax, x, z, data, title, sym=False):
    data = np.asarray(data, float)
    if sym:
        v = np.nanmax(np.abs(data)) or 1
        im = ax.pcolormesh(x * um, z * um, data.T, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
    else:
        im = ax.pcolormesh(x * um, z * um, data.T, cmap="magma", shading="auto")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.85)


def ey_along_x(run, z0):
    """|Ey|(x) in the x-z section at the row nearest z0 (um), and that row's z."""
    x, z = run.get("x_xz"), run.get("z_xz")
    k = int(np.argmin(np.abs(z * um - z0)))
    return x * um, np.abs(run.get("Ey_xz")[:, k]), z[k] * um


fig, axs = plt.subplots(2, 3, figsize=(15, 9.5), layout="constrained")

# spectra
ax = axs[0, 0]
f = np.real(e.get("f_THz"))
ax.plot(f, np.real(e.get("A")), color="C3", lw=1.6, label="A, empty cell")
ax.plot(f, np.real(e.get("R")), color="C0", lw=1.0, label="R, empty cell")
if r is not None:
    fr = np.real(r.get("f_THz"))
    ax.plot(fr, np.real(r.get("A")), color="C3", lw=1.0, ls="--", label="A, RSRR cell")
    ax.plot(fr, np.real(r.get("R")), color="C0", lw=0.8, ls="--", label="R, RSRR cell")
ax.axvspan(e.num("f_band_min_THz"), e.num("f_band_max_THz"), color="0.88", label="field band")
ax.set_xlim(f.min(), f.max()); ax.set_ylim(0, 1.02)
ax.set_xlabel("Frequency (THz)"); ax.set_ylabel("Fraction")
ax.set_title(f"Empty cell: peak A in band = {np.real(e.get('A'))[np.argmin(abs(f - e.num('f_peak_THz')))]:.2f}"
             f" at {e.num('f_peak_THz'):.2f} THz", fontsize=9)
ax.legend(fontsize=7)

# x-z section: |E| and Re(Ey)
x, z = e.get("x_xz"), e.get("z_xz")
ax = axs[0, 1]
E = np.sqrt(sum(np.abs(e.get(k)) ** 2 for k in ("Ex_xz", "Ey_xz", "Ez_xz")))
show(ax, x, z, E, f"Empty cell: |E|, x-z section at y = 0, {tag}")
outline_cell(ax, Px); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

ax = axs[0, 2]
Ey = e.get("Ey_xz")
k0 = np.unravel_index(np.argmax(np.abs(Ey)), Ey.shape)
Ey = Ey * np.exp(-1j * np.angle(Ey[k0]))          # phase reference: the strongest point
show(ax, x, z, np.real(Ey), f"Empty cell: Re(Ey), x-z section at y = 0, {tag}", sym=True)
outline_cell(ax, Px); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

# field where the RSRR would be
ax = axs[1, 0]
show(ax, e.get("xE"), e.get("zE"), e.get("Emid"), f"Empty cell: |E| at the back-wall face, {tag}")
outline_rsrr(ax); ax.set_xlabel("x (µm)"); ax.set_ylabel("z (µm)")

ax = axs[1, 1]
E = np.sqrt(sum(np.abs(e.get(k)) ** 2 for k in ("Ex_yz", "Ey_yz", "Ez_yz")))
show(ax, e.get("y_yz"), e.get("z_yz"), E, f"Empty cell: |E|, y-z section at x = 0, {tag}")
outline_cell(ax, Py); ax.set_xlabel("y (µm)"); ax.set_ylabel("z (µm)")

# |Ey| along x in the Si floor
ax = axs[1, 2]
xe, ye, ze = ey_along_x(e, z_floor_mid)
ax.plot(xe, ye, color="C3", lw=1.6, label=f"empty cell, {tag}")
if r is not None:
    xr, yr, zr = ey_along_x(r, z_floor_mid)
    ax.plot(xr, yr, color="k", lw=1.0, ls="--", label=f"RSRR cell, {r.num('f_used_THz'):.2f} THz")
ax.axvline(-Px / 4, color="0.6", lw=0.8, ls=":"); ax.axvline(Px / 4, color="0.6", lw=0.8, ls=":", label="±Px/4")
ax.set_xlabel("x (µm)"); ax.set_ylabel("|Ey| (source-normalised)")
ax.set_title(f"|Ey| along x in the middle of the Si floor (z = {ze:.2f} µm)", fontsize=9)
ax.legend(fontsize=7)

fig.savefig(f"{prefix}.png", dpi=200)
print("wrote", f"{prefix}.png")
plt.show()
