"""LTE ionisation balance for a H, He, C, N, O mixture (cgs units)."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

KB = 1.380649e-16
KB_EV = 8.617333e-5

# Ionisation energies (eV) and constant statistical weights of successive stages.
# Weights are ground-term values, a good approximation for cool stars.
SPECIES = {
    "H": ([13.598], [2, 1]),
    "He": ([24.587, 54.418], [1, 2, 1]),
    "C": ([11.260, 24.383], [9, 6, 1]),
    "N": ([14.534, 29.601], [4, 9, 6]),
    "O": ([13.618, 35.117], [9, 4, 9]),
}

# Illustrative number fractions, not fitted to any star.
SOLAR = {"H": 0.92, "He": 0.078, "C": 2.5e-4, "N": 6e-5, "O": 4.5e-4}
H_DEFICIENT = {"H": 1e-5, "He": 0.98, "C": 0.01, "N": 0.003, "O": 0.006}


def saha(T, ne, chi, g_low, g_up):
    """n(i+1) / n(i)."""
    return 4.8294e15 * T**1.5 / ne * g_up / g_low * np.exp(-chi / (KB_EV * T))


def stage_fractions(element, T, ne):
    chis, g = SPECIES[element]
    pops = [1.0]
    for i, chi in enumerate(chis):
        pops.append(pops[-1] * saha(T, ne, chi, g[i], g[i + 1]))
    return np.array(pops) / sum(pops)


@dataclass(frozen=True)
class State:
    T: float
    ne: float
    n: dict[str, np.ndarray]  # number density of each ionisation stage
    rho: float


MASS = {"H": 1.008, "He": 4.0026, "C": 12.011, "N": 14.007, "O": 15.999}


def solve(T: float, p_gas: float, mix: dict[str, float]) -> State:
    """Find the electron density from charge conservation at fixed T and gas pressure."""
    total = sum(mix.values())
    mix = {k: v / total for k, v in mix.items()}
    n_tot = p_gas / (KB * T)

    def charge(ne):
        return sum(
            x * float(np.dot(stage_fractions(el, T, ne), range(len(SPECIES[el][1]))))
            for el, x in mix.items()
        )

    def balance(log_ne):
        ne = np.exp(log_ne)
        return np.log(charge(ne) * (n_tot - ne)) - log_ne

    log_ne = brentq(balance, np.log(n_tot * 1e-20), np.log(n_tot * (1 - 1e-9)), xtol=1e-12)
    ne = np.exp(log_ne)
    n = {el: x * (n_tot - ne) * stage_fractions(el, T, ne) for el, x in mix.items()}
    rho = 1.66054e-24 * sum(MASS[el] * v.sum() for el, v in n.items())
    return State(T, float(ne), n, float(rho))
