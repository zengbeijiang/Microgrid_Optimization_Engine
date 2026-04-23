"""Operational & economic simulation of Microgrid projects
"""
# Copyright (c) 2022, Evelise de G. Antunes, Nabil Sadou and Pierre Haessig
# Distributed under the terms of the MIT License.
# The full license is in the file LICENSE.txt, distributed with this software.

__version__ = '0.3.1'

from . import components
from . import operation
from . import economics

from .components import *
from .operation import *
from .economics import *

# Microgrid simulation function.
def simulate(mg: Microgrid) -> tuple[
    operation.OperationStats, economics.MicrogridCosts]:
    """Simulate the technical and economic performance of the Microgrid `mg`.

    Returns:
    - Operational statistics from `sim_operation`
    - Microgrid project costs from `sim_economics`
    """
    oper_stats = sim_operation(mg)
    mg_costs = sim_economics(mg, oper_stats)
    return oper_stats, mg_costs

# add as Microgrid's method for convenience
setattr(Microgrid, 'simulate', simulate)