"""Civil: hydrology, open-channel / storm-drain hydraulics, hydraulic structures, detention routing.

Modules
- hydrology  : rational method, Tc (Kirpich, FAA, kinematic wave, TR-55 segmental, NRCS lag), IDF/DDF
               tables, NRCS CN runoff, NRCS unit hydrograph + convolution, alternating-block storms,
               Green-Ampt.
- hydraulics : sections (rectangular, trapezoidal, triangular, circular, irregular w/ subdivided n),
               Manning normal depth, critical depth, Froude, specific energy, hydraulic jump, GVF
               (direct step, standard step, ODE), pipe full flow, storm-drain HGL/EGL with junction losses.
- structures : weirs (sharp, Kindsvater-Carter, V-notch, broad-crested, ogee, Villemonte submergence),
               orifices, combined rating curves, HDS-5 culverts, riprap (Isbash, HEC-11, USACE, HEC-14).
- routing    : stage-storage (average-end / conic), modified Puls, ODE routing check, freeboard and
               spillway checks.
"""

from . import hydraulics, hydrology, routing, structures  # noqa: F401
