"""Fire-engineering correlations and fire-test analysis.

- ``fire.plume``     : D*, plume resolution index D*/dx, flame height, Heskestad / McCaffrey plume
                       centreline temperature and velocity, puffing frequency, ambient air density,
                       heat release from fuel mass loss, t-squared fires.
- ``fire.smoke``     : Alpert ceiling jet, NFPA 92 smoke-layer filling, plume mass flow,
                       plugholing.
- ``fire.fire_tests``: ASTM E119 / UL 263, ISO 834 and EN 1991-1-2 time-temperature curves, E119
                       acceptance criteria, threshold-crossing and time-to-failure from
                       thermocouple traces.

Validation (ASME V&V 20) and CFD numerics live in ``plephys.numerics``.
"""
