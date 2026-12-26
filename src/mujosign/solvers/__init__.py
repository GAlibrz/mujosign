# SPDX-License-Identifier: MIT
from .fastpath import optimize as fastpath_opt
from .cem import optimize as cem_opt

SOLVERS = {
    "fastpath": fastpath_opt,
    "cem": cem_opt,
}

def get_solver(name: str):
    try:
        return SOLVERS[name]
    except KeyError:
        raise ValueError(f"Unknown solver '{name}'. Options: {list(SOLVERS)}")
