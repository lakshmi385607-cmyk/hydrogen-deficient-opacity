import numpy as np
import pytest

from hdopacity.eos import H_DEFICIENT, KB, SOLAR, saha, solve
from hdopacity.opacity import SIGMA_T, bound_free, components, he_minus_ff, rosseland, total


def test_saha_hydrogen_half_ionised():
    # At n_e = 1e13 hydrogen is half ionised just below 1e4 K.
    assert saha(8000, 1e13, 13.598, 2, 1) < 1 < saha(10000, 1e13, 13.598, 2, 1)


@pytest.mark.parametrize("mix", [SOLAR, H_DEFICIENT])
@pytest.mark.parametrize("T", [5000, 9000, 20000, 40000])
def test_charge_and_pressure_balance(mix, T):
    s = solve(T, 1e4, mix)
    charge = sum(z * n for v in s.n.values() for z, n in enumerate(v))
    nuclei = sum(v.sum() for v in s.n.values())
    assert charge == pytest.approx(s.ne, rel=1e-6)
    assert (nuclei + s.ne) * KB * T == pytest.approx(1e4, rel=1e-6)


def test_carbon_supplies_electrons_in_cool_h_deficient_gas():
    s = solve(7000, 1e4, H_DEFICIENT)
    assert s.n["C"][1] / s.ne > 0.9


def test_h_minus_dominates_solar_optical():
    parts = components(solve(6000, 1e5, SOLAR), np.array([5000.0]))
    assert max(parts, key=lambda k: parts[k][0]) == "H-"


def test_removing_hydrogen_lowers_opacity():
    assert rosseland(solve(6000, 1e4, H_DEFICIENT)) < rosseland(solve(6000, 1e4, SOLAR))


def test_hydrogen_edges():
    s = solve(10000, 1e3, SOLAR)
    blue, red = bound_free(s, [3640.0, 3655.0], "H")
    assert blue > 5 * red  # Balmer jump
    lyman = bound_free(s, [911.0], "H")[0] / s.n["H"][0]
    assert lyman == pytest.approx(7.9e-18, rel=0.02)


def test_he_minus_magnitude_and_trend():
    s = solve(5040, 1e4, H_DEFICIENT)
    k = he_minus_ff(s, [5000.0, 10000.0]) / (s.ne * s.n["He"][0] * KB * s.T)
    assert 2e-28 < k[0] < 1e-27  # cm^4/dyn
    assert k[1] > 3 * k[0]


def test_scattering_limit():
    s = solve(40000, 1.0, H_DEFICIENT)
    assert total(s, [5000.0])[0] == pytest.approx(SIGMA_T * s.ne / s.rho, rel=0.2)


def test_opacity_is_positive():
    wave = np.linspace(2600, 11000, 200)
    for v in components(solve(8000, 1e3, H_DEFICIENT), wave).values():
        assert np.isfinite(v).all() and (v >= 0).all()
