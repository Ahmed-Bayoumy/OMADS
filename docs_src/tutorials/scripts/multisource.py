"""Multisource optimization: three fidelities of a constrained Rosenbrock problem.

Requires the UARAF package (https://github.com/Ahmed-Bayoumy/UARAF).
"""
import copy

import numpy as np
from OMADS import mads


def rosen(x):
  return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def disk(x):
  return x[0] ** 2 + x[1] ** 2 - 2.0      # feasible inside the disk of radius sqrt(2)


# Module-level sources (picklable, so they also work with "parallel_mode": True).
# Each returns [[objectives], [constraints]].
def high(x):                               # reference: the "true" analysis
  return [[rosen(x)], [disk(x)]]


def medium(x):                             # biased, cheaper approximation
  return [[rosen(x) + 2.0 * np.sin(0.5 * x[0]) * np.cos(0.5 * x[1])],
          [disk(x) + 0.02 * x[0]]]


def low(x):                                # cruder and much cheaper
  return [[rosen(x) - 3.0 * np.cos(0.7 * x[0]) * np.cos(0.3 * x[1]) + 1.0],
          [disk(x) - 0.05]]


data = {
    "evaluator": {"blackbox": high},       # the main evaluator is the reference
    "param": {
        "name": "rosen_ms",
        "baseline": [-1.5, 1.5],
        "lb": [-2.0, -2.0],
        "ub": [2.0, 2.0],
        "var_names": ["x1", "x2"],
        "scaling": [4.0, 4.0],
        "constraints_type": ["PB"],
        "h_max": np.inf,
        "post_dir": "./post",
    },
    "options": {"seed": 1, "budget": 120, "tol": 1e-9, "psize_init": 1,
                "check_cache": True, "store_cache": True, "rich_direction": True,
                "opportunistic": False, "display": False, "save_results": False},
    "search": {"type": "sampling", "s_method": "LH", "ns": 8},
    "multisource": {
        "sources": {"high": {"blackbox": high},
                    "medium": {"blackbox": medium},
                    "low": {"blackbox": low}},
        "conf": {
            "reference": "high",
            "levels": {"high": 3, "medium": 2, "low": 1},
            "costs": {"high": 1.0, "medium": 0.2, "low": 0.05},
            "n_warmup": 8,
            "budget_mode": "cost",
            "save_dir": "./post",
        },
    },
}

if __name__ == "__main__":
  # Reference only, with the same budget (120 reference evaluations)
  single = copy.deepcopy(data)
  del single["multisource"]
  out1, *_ = mads.main(single)
  print(f"single source : fmin = {out1['fmin'][0]:.3e}  hmin = {out1['hmin']:.1e}  "
        f"reference runs = {out1['nbb_evals']}")

  # Multisource, with the budget counted in reference-cost units
  out, *_ = mads.main(data)
  ms = out["multisource"]
  print(f"multisource   : fmin = {out['fmin'][0]:.3e}  hmin = {out['hmin']:.1e}  "
        f"cost = {ms['cost_reference_units']:.1f} reference units")
  print("evaluations per source:", ms["evaluations"])
  print("decisions:", ms["decisions"])
  print("calibration:", {k: round(v, 3) if isinstance(v, float) else v
                         for k, v in ms["calibration"].items()})
