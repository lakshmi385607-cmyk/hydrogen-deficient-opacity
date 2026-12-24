"""Compare the continuum opacity of solar and hydrogen-deficient gas."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .eos import H_DEFICIENT, SOLAR, solve
from .opacity import components, rosseland, total

parser = argparse.ArgumentParser(prog="hdopacity")
parser.add_argument("-T", type=float, default=7000, help="temperature, K")
parser.add_argument("-P", type=float, default=1e4, help="gas pressure, dyn/cm^2")
args = parser.parse_args()

wave = np.linspace(2600, 11000, 1500)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True)
mixes = (("Solar-like", SOLAR), ("Hydrogen-deficient", H_DEFICIENT))
for ax, (name, mix) in zip(axes, mixes, strict=True):
    state = solve(args.T, args.P, mix)
    parts = components(state, wave)
    main = max(parts, key=lambda k: np.interp(5000, wave, parts[k]))
    print(f"{name:20s} n_e={state.ne:.2e}  kappa_R={rosseland(state):.3e}  5000 A: {main}")
    ax.semilogy(wave, total(state, wave), "k", lw=2, label="total")
    for label, k in parts.items():
        ax.semilogy(wave, k, lw=1, label=label)
    title = f"{name}: T={args.T:g} K, P={args.P:g}"
    ax.set(title=title, xlabel=r"Wavelength [$\AA$]", ylim=(1e-7, 1e1))
axes[0].set_ylabel(r"$\kappa$ [cm$^2$ g$^{-1}$]")
axes[1].legend(frameon=False, ncols=2, fontsize=8)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/opacity_comparison.png", dpi=140)
