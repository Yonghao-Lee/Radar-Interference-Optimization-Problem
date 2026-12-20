"""Unimodular radar waveform design under interference.

    minimize  f(x) = (1/N) x^H A x   subject to  |x_n| = 1,  n = 1, ..., N.

`radar_waveform.problem` builds instances and evaluates solutions; `radar_waveform.solvers` holds the
methods (see `radar_waveform.solvers.SOLVERS`).
"""
from .problem import Instance, generate, load, objective, project, SCENARIOS  # noqa: F401
