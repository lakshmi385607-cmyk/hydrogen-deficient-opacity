# Continuum Opacity in Hydrogen-Deficient Stars

Calculates which processes set the continuum opacity when a stellar atmosphere has almost no
hydrogen, as in R Coronae Borealis and extreme helium stars. This is the topic of my BSc (Research)
thesis at IISc Bangalore, advised by Gajendra Pandey (Indian Institute of Astrophysics).

> Re-implementation. My original thesis files were lost in a drive failure. This code was written
> afresh from standard formulae. It does not reproduce thesis results, and the abundances are
> illustrative rather than fitted to any star.

## What it does

1. Solves the Saha equations for H, He, C, N and O with charge conservation, at a given
   temperature and gas pressure.
2. Adds up H, He I and C I bound-free, H⁻, He⁻ free-free, ion free-free and electron scattering.
3. Computes the Rosseland mean of the continuum over 2600-11300 Å.

```bash
pip install -e ".[dev]"
python -m hdopacity -T 7000 -P 1e4
pytest
```

![Opacity sources in solar-like and hydrogen-deficient gas](figures/opacity_comparison.png)

## What the model shows at 7000 K and 1e4 dyn/cm²

- With solar-like composition, H⁻ dominates the optical continuum.
- Without hydrogen, the opacity is far lower. C I bound-free dominates in the blue and He⁻
  free-free in the red.
- Carbon supplies most of the free electrons, so the carbon abundance affects both sources.

## Limitations

- Bound-free cross-sections are hydrogenic with effective quantum numbers. Quantitative work needs
  detailed He I and C I data, for example from TOPbase.
- N I and O I bound-free, molecules and spectral lines are left out.
- Partition functions are constants, and the gas is in LTE.
- This gives local opacity at one T and P. It is not a model atmosphere.

## References

- Gray, *The Observation and Analysis of Stellar Photospheres* (H⁻ fits)
- Kurucz 1970, SAO Special Report 309 (He⁻ free-free fit)
- Asplund et al. 2000, A&A 353, 287 (abundances of R CrB stars)
