#!/usr/bin/env python
"""Plot force and crack length versus displacement from one or more <out>_history.csv files.

    python scripts/plot_history.py results/fe_*_history.csv
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

files = sys.argv[1:]
if not files:
    sys.exit(__doc__)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
for f in sorted(files):
    h = np.atleast_2d(np.loadtxt(f, delimiter=",", skiprows=1))
    u = np.r_[0.0, h[:, 1]]; F = np.r_[0.0, h[:, 2]]; a = np.r_[h[0, 4], h[:, 4]]
    lab = Path(f).name.replace("_history.csv", "")
    ax1.plot(u, F, "o-", ms=3, label=lab)
    ax2.plot(u, a, "o-", ms=3, label=lab)
ax1.set_xlabel(r"$u$ [$\mu$m]"); ax1.set_ylabel(r"$F$ [N/mm]")
ax2.set_xlabel(r"$u$ [$\mu$m]"); ax2.set_ylabel(r"crack length $a$ [mm]")
ax1.legend(frameon=False, fontsize=7)
fig.tight_layout()
out = Path(files[0]).parent / "force_crack_length.png"
fig.savefig(out, dpi=200)
print("wrote", out)
