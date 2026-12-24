"""Continuum opacity in cm^2/g, including stimulated emission.

Bound-free absorption uses the hydrogenic (Kramers) cross-section with an effective quantum
number per level, and free-free uses Gaunt factors of 1. This gives the right edges and trends;
resonances and detailed cross-sections of He I and C I are not reproduced.
"""

import numpy as np

from .eos import KB, KB_EV, State

C = 2.99792458e10
HC_EV_A = 12398.42
SIGMA_T = 6.6524587e-25

# (excitation energy eV, statistical weight), grouped by term.
LEVELS = {
    "H": [(13.598 * (1 - 1 / n**2), 2 * n**2) for n in range(1, 8)],
    "He": [
        (0.0, 1), (19.820, 3), (20.616, 1), (20.964, 9), (21.218, 3),
        (22.719, 3), (22.920, 1), (23.007, 9), (23.074, 15), (23.074, 5), (23.087, 3),
    ],
    "C": [
        (0.0, 9), (1.264, 5), (2.684, 1), (7.486, 9), (7.685, 3),
        (8.537, 3), (8.647, 15), (8.771, 3), (8.850, 9), (9.003, 5), (9.172, 1),
    ],
}
GROUND_G = {"H": 2, "He": 1, "C": 9}
CHI = {"H": 13.598, "He": 24.587, "C": 11.260}


def _stim(nu, T):
    return -np.expm1(-6.62607e-27 * nu / (KB * T))


def bound_free(state: State, wave, element: str):
    """Absorption coefficient (cm^-1) from the neutral stage of `element`."""
    wave = np.asarray(wave, float)
    energy = HC_EV_A / wave
    total = np.zeros_like(wave)
    n0 = state.n[element][0]
    for excitation, g in LEVELS[element]:
        edge = CHI[element] - excitation
        n_eff = np.sqrt(13.598 / edge)
        sigma = 7.91e-18 * n_eff * (edge / energy) ** 3 * (energy >= edge)
        total += n0 * g / GROUND_G[element] * np.exp(-excitation / (KB_EV * state.T)) * sigma
    return total * _stim(C / (wave * 1e-8), state.T)


def free_free(state: State, wave):
    """Bremsstrahlung absorption (cm^-1) by electrons on all positive ions."""
    nu = C / (np.asarray(wave, float) * 1e-8)
    z2n = sum(sum(z**2 * n for z, n in enumerate(v)) for v in state.n.values())
    return 3.692e8 * state.ne * z2n * state.T**-0.5 * nu**-3 * _stim(nu, state.T)


def he_minus_ff(state: State, wave):
    """He- free-free (cm^-1), polynomial fit from Kurucz (1970). Includes stimulated emission."""
    nu = C / (np.asarray(wave, float) * 1e-8)
    a = 3.397e-46 + (-5.216e-31 + 7.039e-15 / nu) / nu
    b = -4.116e-42 + (1.067e-26 + 8.135e-11 / nu) / nu
    c = 5.081e-37 + (-8.724e-23 - 5.659e-8 / nu) / nu
    return np.clip(a * state.T + b + c / state.T, 0, None) * state.ne * state.n["He"][0]


def h_minus(state: State, wave):
    """H- bound-free and free-free (cm^-1), fits from Gray, valid for about 2600-11300 A."""
    w = np.asarray(wave, float)
    theta, pe = 5040 / state.T, state.ne * KB * state.T
    poly = [1.99654, -1.18267e-5, 2.64243e-6, -4.40524e-10, 3.23992e-14, -1.39568e-18, 2.78701e-23]
    sigma = np.clip(sum(c * w**i for i, c in enumerate(poly)), 0, None) * 1e-18 * (w < 16400)
    bf = 4.158e-10 * sigma * pe * theta**2.5 * 10 ** (0.754 * theta)
    bf = bf * _stim(C / (w * 1e-8), state.T)
    x = np.log10(w)
    f0 = -2.2763 - 1.6850 * x + 0.76661 * x**2 - 0.053346 * x**3
    f1 = 15.2827 - 9.2846 * x + 1.99381 * x**2 - 0.142631 * x**3
    f2 = -197.789 + 190.266 * x - 67.9775 * x**2 + 10.6913 * x**3 - 0.625151 * x**4
    t = np.log10(theta)
    ff = 1e-26 * pe * 10 ** (f0 + f1 * t + f2 * t**2)
    return (bf + ff) * state.n["H"][0]


def components(state: State, wave) -> dict[str, np.ndarray]:
    """Mass opacity (cm^2/g) from each source."""
    wave = np.asarray(wave, float)
    parts = {
        "H bf": bound_free(state, wave, "H"),
        "H-": h_minus(state, wave),
        "He I bf": bound_free(state, wave, "He"),
        "He- ff": he_minus_ff(state, wave),
        "C I bf": bound_free(state, wave, "C"),
        "ion ff": free_free(state, wave),
        "e- scattering": np.full_like(wave, SIGMA_T * state.ne),
    }
    return {k: v / state.rho for k, v in parts.items()}


def total(state: State, wave):
    return sum(components(state, wave).values())


def rosseland(state: State, wave=None) -> float:
    """Rosseland mean of the continuum (no lines), over 2600-11300 A by default."""
    wave = np.linspace(2600, 11300, 3000) if wave is None else np.asarray(wave, float)
    x = 1.438777e8 / (wave * state.T)
    weight = wave**-6 * np.exp(-x) / np.expm1(-x) ** 2  # dB_lambda/dT, up to a constant
    return float(np.trapezoid(weight, wave) / np.trapezoid(weight / total(state, wave), wave))
