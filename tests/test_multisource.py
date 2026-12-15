"""
Multisource (UARAF) evaluation through mads.main.
"""
import numpy as np
import pytest

pytest.importorskip("UARAF")

from OMADS import mads  # noqa: E402
from OMADS._include import BARRIER_TYPES  # noqa: E402
from OMADS._multisource._multisource import MultiSource, _make_violation  # noqa: E402
from OMADS._evaluator._evaluator import Evaluator  # noqa: E402


def rosen(x):
  x = np.asarray(x, float)
  return float(100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2)


def disk(x):
  return float(x[0] ** 2 + x[1] ** 2 - 2.0)


def make_problem(tmp_path, calls, budget=120, opts=None):
  def hf(x):
    calls["hf"] += 1
    return [[rosen(x)], [disk(x)]]

  def mf(x):
    calls["mf"] += 1
    return [[rosen(x) + 2 * np.sin(.5 * x[0]) * np.cos(.5 * x[1])], [disk(x) + 0.02 * x[0]]]

  def lf(x):
    calls["lf"] += 1
    return [[rosen(x) - 3 * np.cos(.7 * x[0]) * np.cos(.3 * x[1]) + 1], [disk(x) - 0.05]]

  conf = {"reference": "hf", "levels": {"hf": 3, "mf": 2, "lf": 1},
          "costs": {"hf": 1.0, "mf": 0.2, "lf": 0.05}, "n_warmup": 8,
          "save_dir": str(tmp_path)}
  conf.update(opts or {})
  return {
      "evaluator": {"blackbox": hf},
      "param": {"name": "RBms", "baseline": [-1.5, 1.5], "lb": [-2, -2], "ub": [2, 2],
                "var_names": ["x1", "x2"], "constraints_type": ["PB"], "scaling": [4, 4],
                "post_dir": str(tmp_path), "h_max": np.inf},
      "options": {"seed": 1, "budget": budget, "tol": 1e-9, "display": False,
                  "check_cache": True, "store_cache": True, "rich_direction": True,
                  "opportunistic": False, "save_results": False, "is_verbose": False,
                  "precision": "high", "psize_init": 1},
      "search": {"type": "sampling", "s_method": "LH", "ns": 8, "visualize": False},
      "multisource": {"sources": {"hf": {"blackbox": hf}, "mf": {"blackbox": mf},
                                  "lf": {"blackbox": lf}},
                      "conf": conf},
  }


def test_multisource_run_keeps_reference_incumbent_and_budget(tmp_path):
  calls = {"hf": 0, "mf": 0, "lf": 0}
  out = mads.main(make_problem(tmp_path, calls))[0]
  ms = out["multisource"]
  assert ms is not None and ms["reference"] == "hf" and ms["edges"] == 3
  # the incumbent is a reference value
  assert out["fmin"][0] == pytest.approx(rosen(out["xmin"]), abs=1e-12)
  assert out["fmin"][0] < 1.0 and out["hmin"] <= 1e-12  # from f = 62.5 at the start
  # UARAF rejected candidates without a reference run, and the cost-based
  # budget accounts for every source evaluation
  assert ms["decisions"].get("reject", 0) > 0
  assert ms["evaluations"]["lf"] == calls["lf"] and ms["evaluations"]["mf"] == calls["mf"]
  assert out["nbb_evals"] <= 120
  assert ms["calibration"]["miss_rate"] in (0.0,) or np.isnan(ms["calibration"]["miss_rate"])
  assert (tmp_path / "UARAF_decisions.csv").exists()


def test_reference_budget_mode_counts_reference_runs_only(tmp_path):
  calls = {"hf": 0, "mf": 0, "lf": 0}
  out = mads.main(make_problem(tmp_path, calls, budget=60,
                               opts={"budget_mode": "reference"}))[0]
  assert out["nbb_evals"] <= 60
  assert calls["lf"] > 0


def test_conf_validation():
  srcs = {"a": Evaluator(blackbox=rosen), "b": Evaluator(blackbox=rosen)}
  with pytest.raises(ValueError):
    MultiSource(sources=srcs, conf={"bogus": 1})
  with pytest.raises(ValueError):
    MultiSource(sources=srcs, conf={"costs": {"a": 1.0}})
  with pytest.raises(ValueError):
    MultiSource(sources=srcs, conf={"reference": "zz"})
  with pytest.raises(ValueError):
    MultiSource(sources={"a": srcs["a"]}, conf={})
  assert MultiSource(sources=srcs, conf={"u_min": 0.1}).conf["u_min"] == 0.1


def test_violation_matches_omads_barrier_types():
  h = _make_violation([BARRIER_TYPES.PB, BARRIER_TYPES.EB])
  G = np.array([[0.5, -1.0], [-0.1, -1.0], [0.0, 0.2]])
  np.testing.assert_allclose(h(G), [0.25, 0.0, np.inf])


# --- module-level (picklable) sources for parallel mode ---------------------
def _hf(x):
  return [[rosen(x)], [disk(x)]]


def _mf(x):
  return [[rosen(x) + 2 * np.sin(.5 * x[0]) * np.cos(.5 * x[1])], [disk(x) + 0.02 * x[0]]]


def _lf(x):
  return [[rosen(x) - 3 * np.cos(.7 * x[0]) * np.cos(.3 * x[1]) + 1], [disk(x) - 0.05]]


def picklable_problem(tmp_path, parallel, budget=80):
  calls = {"hf": 0, "mf": 0, "lf": 0}
  data = make_problem(tmp_path, calls, budget=budget)
  data["evaluator"] = {"blackbox": _hf}
  data["multisource"]["sources"] = {"hf": {"blackbox": _hf}, "mf": {"blackbox": _mf},
                                    "lf": {"blackbox": _lf}}
  data["options"]["parallel_mode"] = parallel
  data["options"]["np"] = 3
  return data


@pytest.mark.parametrize("which", ["poll", "search"])
def test_poll_and_search_mains_use_multisource(tmp_path, which):
  from OMADS import poll, search
  main = {"poll": poll.main, "search": search.main}[which]
  out = main(picklable_problem(tmp_path, parallel=False))[0]
  ms = out["multisource"]
  assert ms is not None and ms["edges"] == 3
  assert ms["decisions"].get("reject", 0) > 0
  assert out["fmin"][0] == pytest.approx(rosen(out["xmin"]), abs=1e-12)


def test_parallel_multisource(tmp_path):
  out = mads.main(picklable_problem(tmp_path, parallel=True))[0]
  ms = out["multisource"]
  assert ms is not None and ms["edges"] == 3
  assert 0.0 < ms["parallel_utilization"] <= 1.0
  assert out["fmin"][0] == pytest.approx(rosen(out["xmin"]), abs=1e-12)
  assert out["fmin"][0] < 62.5 and out["nbb_evals"] <= 80
  assert ms["decisions"].get("reject", 0) + ms["decisions"].get("audit", 0) > 0
