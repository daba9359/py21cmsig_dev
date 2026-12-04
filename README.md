# py21cmsig

A modular Python package for global 21-cm cosmological
signal modeling, with an emphasis on the cosmic Dark Ages
and exotic physical processes.

## Development status

Early development. The cosmological foundation is being
implemented and validated.

## Installation

For local development:

    python -m pip install -e ".[dev]"

## Design principles

- Consistent physical units.
- Explicit cosmological configurations.
- Independent numerical configurations.
- No expensive scientific calculations during import.
- No machine-specific data paths.
- Reproducible numerical calculations.
- Literature-based verification of exotic physics models.
- Compatibility with Perses and Pylinex.

## Internal units

The physical evolution engine predominantly uses CGS units.
Observed frequencies are expressed in MHz and temperatures
in Kelvin.

The archived legacy implementation is retained separately
for numerical and scientific comparison.
