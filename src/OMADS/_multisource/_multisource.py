"""
# ------------------------------------------------------------------------------------#
#  Mesh Adaptive Direct Search - (MADS)                                               #
#                                                                                     #
#  Author: Ahmed H. Bayoumy                                                           #
#  email: ahmed.bayoumy@mail.mcgill.ca                                                #
#                                                                                     #
#  This program is free software: you can redistribute it and/or modify it under the  #
#  terms of the GNU General Public License as published by the Free Software          #
#  Foundation, either version 3 of the License, or (at your option) any later         #
#  version.                                                                           #
#                                                                                     #
#  This program is distributed in the hope that it will be useful, but WITHOUT ANY    #
#  WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A    #
#  PARTICULAR PURPOSE.  See the GNU General Public License for more details.          #
#                                                                                     #
#  You should have received a copy of the GNU General Public License along            #
#  with this program. If not, see <https://www.gnu.org/licenses/>.                    #
#                                                                                     #
#  You can find information on OMADS at                                               #
#  https://github.com/Ahmed-Bayoumy/OMADS                                             #
#  Copyright (C) 2026  Ahmed H. Bayoumy                                               #
# ------------------------------------------------------------------------------------#

Multisource evaluation managed by UARAF (uncertainty-aware relative adequacy).

Several evaluators ("sources", e.g. MDA variants of different fidelity) return
the same objectives and constraints; one of them is the reference. For every
candidate UARAF chooses the source to run, rectifies its outputs toward the
reference and estimates the probability that the candidate improves the
search. A candidate that very likely does not improve it is rejected without
running the reference; every other candidate is evaluated by the reference.
Only reference evaluations enter the cache and the barrier, so incumbents and
Pareto points are always reference values.

The first evaluations of a run (warm-up) are made by every source; UARAF
starts deciding once `n_warmup` reference points exist and every source has a
learned path to the reference.

Parallel mode uses an asynchronous, cost-aware task pool: each candidate is a
small chain of tasks (decision source -> UARAF decision -> reference and
companions) that workers take as soon as they are free, reference runs first.
When no candidate work is left while reference runs are still in flight,
idle workers are backfilled, as in EASY backfilling: first with paired-data
evaluations (cheaper sources at reference points) expected to finish before
the last reference run, then with reference audits of the candidates UARAF
rejected in the step (highest probability of usefulness first). An audit is
a true reference evaluation: it enters the cache and barrier like any other
and measures the miss rate of the decision rule. An audit may extend the step
by at most `backfill_slack` reference runtimes (0: never extend).
The incumbents used for the decisions are frozen at the start of each step.

Input dictionary block::

    "multisource": {
        "sources": {"mda3": {"blackbox": f3}, "mda2": {"blackbox": f2}, ...},
        "conf": {
            "reference": "mda3",                 # default: highest level
            "levels": {"mda3": 3, "mda2": 2, ...},
            "costs": {"mda3": 1.0, "mda2": 0.2, ...},
            "n_warmup": 10,                      # reference points before UARAF decides
            "budget_mode": "cost",               # or "reference"
            "backfill": True,                    # parallel mode only
            "backfill_charges_budget": False,    # paired-data fill tasks
            "audit_backfill": True,              # reference audits of rejected candidates
            "backfill_slack": 0.25,              # step may extend by this x reference runtime
            "uaraf": {"u_min": 0.05, ...},       # UARAFOptions
            "save_dir": "./post"                 # optional decision log (CSV)
        }
    }

The main ``evaluator`` should be the reference: it evaluates the starting
point. In parallel mode the source blackboxes must be picklable (module-level
callables or executables). UARAF is imported only when this block is used.
"""
import concurrent.futures
import csv
import heapq
import itertools
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, PrivateAttr, field_validator, model_validator

from .._include import Cache, logger, MSG_TYPE
from .._include import CandidatePoint, DESIGN_STATUS, INSERTION_FLAG, BARRIER_TYPES
from .._setup._options import Options
from .._include import AdaptiveBarrier
from .._evaluator._evaluator import Evaluator
from .._templates._optimizer import GenericSamplerBase
from .._post._postprocess import PostMADS, Output

_UARAF_TOP_KEYS = {"relevance", "confidence", "acceleration", "u_min", "n_samples",
                   "max_hops", "members", "retrain_every", "seed"}
ALLOWED_CONF = {
    "reference", "levels", "costs", "descriptions", "n_warmup", "budget_mode",
    "start_from_reference", "companions", "uaraf", "save_dir", "backfill",
    "backfill_charges_budget", "audit_backfill", "backfill_slack"} | _UARAF_TOP_KEYS

# task priorities of the parallel scheduler (lower runs first)
_P_REF, _P_SRC, _P_WARM, _P_COMP, _P_FILL = 0, 1, 2, 3, 4


def _ms_worker_eval(evaluator: Evaluator, coords) -> Tuple[Any, bool, float]:
  """Worker-side evaluation: (output, error flag, wall time)."""
  tic = time.perf_counter()
  out, err = evaluator.eval(coords)
  return out, err, time.perf_counter() - tic


def _make_violation(types: List[Any]) -> Callable[[np.ndarray], np.ndarray]:
  """OMADS constraint violation, vectorized over samples: sum of squared
  positive parts of the progressive/relaxable constraints, infinite when an
  extreme-barrier constraint is violated."""
  eb = np.array([t in (BARRIER_TYPES.EB, "EB") for t in types], dtype=bool)

  def violation(G: np.ndarray) -> np.ndarray:
    G = np.atleast_2d(np.asarray(G, float))
    m = G.shape[1]
    e = eb[:m] if eb.size >= m else np.r_[eb, np.ones(m - eb.size, bool)]
    pos = np.maximum(G, 0.0)
    h = np.sum(np.where(e[None, :], 0.0, pos) ** 2, axis=1)
    if np.any(e):
      h = np.where(np.any(pos[:, e] > 0, axis=1), np.inf, h)
    return h
  return violation


class MultiSource(BaseModel):
  model_config = {"arbitrary_types_allowed": True}
  sources: Dict[str, Evaluator]
  conf: Dict = {}

  _uaraf: Any = PrivateAttr(default=None)
  _initialized: bool = PrivateAttr(default=False)
  _ready: bool = PrivateAttr(default=False)
  _reference: str = PrivateAttr(default="")
  _costs: Dict[str, float] = PrivateAttr(default_factory=dict)
  _fnames: List[str] = PrivateAttr(default_factory=list)
  _cnames: List[str] = PrivateAttr(default_factory=list)
  _frac_budget: float = PrivateAttr(default=0.0)
  _counts: Dict[str, int] = PrivateAttr(default_factory=dict)
  _cost_used: float = PrivateAttr(default=0.0)
  _backfill_cost: float = PrivateAttr(default=0.0)
  _records: List[Dict[str, Any]] = PrivateAttr(default_factory=list)
  _log: Any = PrivateAttr(default=None)
  _is_pareto: bool = PrivateAttr(default=False)
  _pool: Any = PrivateAttr(default=None)
  _pool_workers: int = PrivateAttr(default=0)
  _runtime: Dict[str, Tuple[float, int]] = PrivateAttr(default_factory=dict)
  _busy: float = PrivateAttr(default=0.0)
  _capacity: float = PrivateAttr(default=0.0)
  _np_hinted: set = PrivateAttr(default_factory=set)

  @field_validator("conf", mode="before")
  @classmethod
  def validate_keys(cls, v):
    v = v or {}
    for key in v:
      if key not in ALLOWED_CONF:
        raise ValueError(
            f"Invalid MultiSource::conf key '{key}'. Allowed: {sorted(ALLOWED_CONF)}")
    if v.get("budget_mode", "cost") not in ("cost", "reference"):
      raise ValueError("MultiSource::conf budget_mode must be 'cost' or 'reference'")
    return v

  @model_validator(mode='after')
  def validate_sources(self) -> 'MultiSource':
    if len(self.sources) < 2:
      raise ValueError("MultiSource needs at least two sources")
    for key, evaluator in self.sources.items():
      if not key.strip():
        raise ValueError("Source names must be non-empty")
      if not evaluator.blackbox:
        raise ValueError(f"Source '{key}' needs a blackbox callable or executable")
    for k in ("levels", "costs"):
      d = self.conf.get(k)
      if d is not None and set(d) != set(self.sources):
        raise ValueError(f"MultiSource::conf '{k}' must name every source exactly once")
    ref = self.conf.get("reference")
    if ref is not None and ref not in self.sources:
      raise ValueError(f"Unknown reference source '{ref}'")
    return self

  # ------------------------------------------------------------------ setup
  @property
  def reference(self) -> str:
    return self._reference

  @property
  def initialized(self) -> bool:
    return self._initialized

  @property
  def manager(self):
    """The UARAF manager (None before initialization)."""
    return self._uaraf

  def _build_manager(self, active_barrier: AdaptiveBarrier, start: CandidatePoint):
    from UARAF import UARAF, MultisourceDataset, Source, UARAFOptions
    names = list(self.sources)
    levels = self.conf.get("levels") or {n: len(names) - i for i, n in enumerate(names)}
    costs = self.conf.get("costs") or {n: 1.0 for n in names}
    desc = self.conf.get("descriptions") or {}
    ref = self.conf.get("reference") or max(names, key=lambda n: levels[n])
    self._reference = ref
    self._costs = {n: float(costs[n]) for n in names}
    self._counts = {n: 0 for n in names}
    srcs = [Source(n, float(levels[n]), float(costs[n]), str(desc.get(n, ""))) for n in names]
    param = active_barrier.param
    nobj = int(param.nobj)
    ncon = len(start.c_ineq) if start.c_ineq is not None else 0
    self._fnames = [f"f{i}" for i in range(nobj)]
    self._cnames = [f"c{j}" for j in range(ncon)]
    self._is_pareto = bool(param.is_pareto) or nobj > 1
    var_names = list(param.var_names) if param.var_names else [
        f"x{i}" for i in range(len(start.coordinates))]
    data = MultisourceDataset(srcs, var_names, self._fnames + self._cnames, reference=ref)
    opts = dict(self.conf.get("uaraf") or {})
    for k in _UARAF_TOP_KEYS:
      if k in self.conf:
        opts.setdefault(k, self.conf[k])
    if "members" in opts:
      opts["members"] = tuple(opts["members"])
    types = list(start.constraints_type) if start.constraints_type else [BARRIER_TYPES.EB] * ncon
    lb = np.asarray(param.lb, float) if param.lb is not None else None
    ub = np.asarray(param.ub, float) if param.ub is not None else None
    self._uaraf = UARAF(data, self._fnames, self._cnames, lower=lb, upper=ub,
                        options=UARAFOptions(**opts), violation=_make_violation(types))

  def _values(self, out) -> Dict[str, float]:
    """Blackbox output [[f...], [c...]] -> {name: value}."""
    f = out[0]
    f = list(f) if isinstance(f, (list, tuple, np.ndarray)) else [f]
    c = out[1] if len(out) > 1 else []
    c = list(c) if isinstance(c, (list, tuple, np.ndarray)) else [c]
    if len(f) != len(self._fnames) or len(c) != len(self._cnames):
      raise ValueError("Source output has the wrong number of objectives or constraints")
    vals = {q: float(v) for q, v in zip(self._fnames, f)}
    vals.update({q: float(v) for q, v in zip(self._cnames, c)})
    return vals

  def _as_output(self, vals: Dict[str, float]):
    return [[vals[q] for q in self._fnames], [vals[q] for q in self._cnames]]

  def _charge(self, source: str, stats: Any, budget: bool = True):
    """Account one evaluation of `source`; with `budget`, also in the OMADS
    budget (in cost mode: reference-equivalent evaluations)."""
    self._counts[source] += 1
    rel = self._costs[source] / self._costs[self._reference]
    self._cost_used += rel
    if not budget:
      self._backfill_cost += rel
      return
    if self.conf.get("budget_mode", "cost") == "reference":
      inc = 1 if source == self._reference else 0
    else:
      self._frac_budget += rel
      inc = int(np.floor(self._frac_budget + 1e-12))
      self._frac_budget -= inc
    stats.neval_bb += inc

  def _stored(self, source: str, x: np.ndarray) -> Optional[Dict[str, float]]:
    data = self._uaraf.data
    pid = data.point_id(x)
    if pid is not None and all(data.has(pid, source, q) for q in self._uaraf.outputs):
      return {q: data.value(pid, source, q) for q in self._uaraf.outputs}
    return None

  def _store(self, source: str, x: np.ndarray, out, err: bool) -> Optional[Dict[str, float]]:
    """Validate a blackbox output and add it to the UARAF data."""
    if err:
      return None
    try:
      vals = self._values(out)
    except (TypeError, ValueError, IndexError):
      return None
    if not all(np.isfinite(v) for v in vals.values()):
      return None
    self._uaraf.update(x, source, vals)
    return vals

  def _note_runtime(self, source: str, dt: float):
    m, n = self._runtime.get(source, (0.0, 0))
    self._runtime[source] = ((m * n + dt) / (n + 1), n + 1)

  def _expected_runtime(self, source: str) -> Optional[float]:
    if source in self._runtime:
      return self._runtime[source][0]
    ref = self._runtime.get(self._reference)
    if ref is None:
      return None
    return ref[0] * self._costs[source] / self._costs[self._reference]

  def _run(self, source: str, cand: CandidatePoint, stats: Any):
    """Serial: evaluate `source` at the candidate unless its values are
    stored. Returns (blackbox output, values or None, failed flag)."""
    x = np.asarray(cand.coordinates, float)
    vals = self._stored(source, x)
    if vals is not None:
      return self._as_output(vals), vals, False
    tic = time.perf_counter()
    out, err = self.sources[source].eval(cand.mapped_coords)
    self._note_runtime(source, time.perf_counter() - tic)
    self._charge(source, stats)
    vals = self._store(source, x, out, err)
    return out, vals, vals is None

  def _companions(self) -> List[str]:
    if self.conf.get("companions", True) is False:
      return []
    return self._uaraf.companions()

  def collect_training_data(
          self, sampler: GenericSamplerBase, centers: List[int],
          options: Options, stats: Any, active_barrier: AdaptiveBarrier,
          post: PostMADS, step_name: str, parent_indices: List[int],
          out: Output, hashtable=None, data_dict: Dict = None,
          output_crit=None):
    """Pair the evaluated starting points (reference values from the main
    evaluator) with every other source."""
    if not self.conf.get("start_from_reference", True):
      return
    for i in range(active_barrier.last_index + 1):
      x = active_barrier.elements.get_raw(i)
      if x is None or not x.evaluated or x.status == DESIGN_STATUS.ERROR:
        continue
      try:
        vals = self._values([x.fobj, x.c_ineq])
      except ValueError:
        continue
      if not all(np.isfinite(v) for v in vals.values()):
        continue
      self._uaraf.update(np.asarray(x.coordinates, float), self._reference, vals)
      for s in self.sources:
        if s != self._reference and stats.neval_bb < options.budget:
          self._run(s, x, stats)

  def initialize_multisource_manager(
          self, sampler: GenericSamplerBase, centers: List[int],
          options: Options, stats: Any, active_barrier: AdaptiveBarrier,
          post: PostMADS, step_name: str, parent_indices: List[int],
          out: Output, hashtable: Cache = None, log: logger = None):
    """Create the UARAF manager once per run."""
    if log is not None:
      self._log = log
    if self._initialized:
      return
    start = active_barrier.elements.get_raw(0)
    if start is None or not start.evaluated:
      raise RuntimeError("MultiSource needs an evaluated starting point")
    self._build_manager(active_barrier, start)
    self.collect_training_data(
        sampler=sampler, centers=centers, options=options, stats=stats,
        active_barrier=active_barrier, post=post, step_name=step_name,
        parent_indices=parent_indices, out=out, hashtable=hashtable)
    self._initialized = True
    self._msg(f"UARAF multisource manager: sources {list(self.sources)}, "
              f"reference '{self._reference}'")

  def _msg(self, text: str):
    if self._log is not None:
      self._log.log_msg(msg=text, msg_type=MSG_TYPE.INFO)

  @property
  def train(self) -> bool:
    return self._uaraf is not None and self._uaraf.needs_refit()

  def _check_ready(self):
    """End the warm-up once enough reference points exist and every source
    has a learned path to the reference."""
    if self._ready:
      return
    u = self._uaraf
    n_ref = len(u.data.evaluated(self._reference, u.outputs[0])[1])
    n_warm = int(self.conf.get("n_warmup", 2 * (u.data.n_inputs + 1)))
    if n_ref < n_warm:
      return
    u.fit()
    self._ready = all(len(u.paths(s)) > 0 for s in self.sources if s != self._reference)
    if self._ready:
      self._msg(f"UARAF warm-up complete with {n_ref} reference points, "
                f"{len(u.edges)} edges")

  # --------------------------------------------------------------- references
  def _references(self, active_barrier: AdaptiveBarrier):
    """Reference-verified incumbents (SO) or non-dominated list (MO)."""
    from UARAF import MOReference, SOReference
    fk = list(active_barrier.get_fk())
    ik = list(active_barrier.get_ik())
    h_max = float(active_barrier.h_max)
    if not self._is_pareto:
      f_feas = min((float(x.fobj[0]) for x in fk), default=np.inf)
      if ik:
        # the most lenient infeasible incumbent: best objective on the filter
        xi = min(ik, key=lambda x: float(x.fobj[0]))
        return SOReference(f_feasible=f_feas, f_infeasible=float(xi.fobj[0]),
                           h_infeasible=float(xi.h), h_max=h_max)
      return SOReference(f_feasible=f_feas, h_max=h_max)
    p = len(self._fnames)
    front = np.array([[float(v) for v in x.fobj] for x in fk]).reshape(-1, p)
    if ik:
      xi = max(ik, key=lambda x: float(x.h))
      return MOReference(front=front, f_infeasible=np.array([float(v) for v in xi.fobj]),
                         h_infeasible=float(xi.h), h_max=h_max)
    return MOReference(front=front, h_max=h_max)

  def query_adequate_evaluators(self, x, output_name=None) -> Tuple[List[Evaluator], Any]:
    """The evaluator UARAF selects at x, and the selection details."""
    sel = self._uaraf.select(np.asarray(x, float))
    return [self.sources[sel.source]], sel

  def _decide(self, x: np.ndarray, source: str, vals: Dict[str, float], sel, references,
              rec: Dict[str, Any]):
    """UARAF decision for a candidate evaluated by a non-reference source."""
    dec = self._uaraf.assess(x, source, vals, references, selection=sel, keep_samples=True)
    rec.update(u=dec.u, guards=";".join(dec.guards), verdict=dec.verdict)
    if dec.verdict == "reject":
      self._uaraf.record_prediction(dec)
      dec.samples = None
    return dec

  def _outcome(self, dec, vals, references, rec):
    if dec is not None and vals is not None:
      rec["useful"] = self._uaraf.register_outcome(dec, vals, references)["useful"]
      dec.samples = None

  # ---------------------------------------------------------- bookkeeping
  def _finalize(self, index: int, cand: CandidatePoint, bb_out, failed: bool, tic: float,
                sampler, centers, stats, active_barrier, post, step_name, parent_indices,
                hashtable, insertion_flag, rec):
    """Enter a reference-evaluated candidate in the cache, barrier and post."""
    cand.__eval__(bb_out)
    if failed:
      cand.status = DESIGN_STATUS.ERROR
    cand.model = self._reference
    cand.fc_index = parent_indices[index]
    cand.eval_time = time.perf_counter() - tic
    cand.eval_no = stats.neval_bb
    rec["eval_no"] = stats.neval_bb
    hashtable.add_to_cache(cand)
    if cand.status == DESIGN_STATUS.ERROR:
      active_barrier.add_failed(cand, sampler.mesh)
    elif cand.is_feasible():
      insertion_flag[index] = active_barrier.add_feasible(cand, sampler.mesh)
      stats.neval_bb_feasible += 1
    elif cand.status == DESIGN_STATUS.INFEASIBLE:
      insertion_flag[index] = active_barrier.add_infeasible(cand, sampler.mesh)
      stats.neval_bb_infeasible += 1
    else:
      active_barrier.add_failed(cand, sampler.mesh)
    active_barrier.parent_indexes[active_barrier.last_index] = parent_indices[index]
    post.bb_eval.append(stats.neval_bb)
    post.iter.append(sampler._iter)
    if post.step_name is None:
      post.step_name = []
    post.step_name.append(step_name)
    post.psize.append(sampler.mesh.get_delta_frame_size().coordinates)
    post.x_incumbent.append(active_barrier.elements[centers[index]])
    post.poll_dirs.append(cand)
    if self._ready:
      self._uaraf.maybe_refit(new_incumbent=insertion_flag[index] in (
          INSERTION_FLAG.DOMINATES, INSERTION_FLAG.EXTENDS))

  def _stops(self, options, cand, incumbent, flag, full_success, stats) -> bool:
    if options.opportunistic and (
            cand < incumbent if full_success is None else full_success(cand, flag)):
      stats.nopportunistic_triggers += 1
      return True
    return False

  def _close_step(self, sampler, centers, options, active_barrier, post, out, cands):
    sampler._candidate_points_set = cands
    if options.save_coordinates:
      post.coords.append(sampler._candidate_points_set)
      post.coords_centers.append(
          active_barrier.elements[centers[0]] if centers else None)
    post.output_results(out=out, all_res=False)
    self._write_log()

  def _ensure_initialized(self, sampler, centers, options, stats, active_barrier, post,
                          step_name, parent_indices, out, hashtable):
    if not self._initialized:
      self.initialize_multisource_manager(
          sampler=sampler, centers=centers, options=options, stats=stats,
          active_barrier=active_barrier, post=post, step_name=step_name,
          parent_indices=parent_indices, out=out, hashtable=hashtable)

  # ------------------------------------------------------------------ serial
  def _run_within_budget(self, sources, cand: CandidatePoint, stats: Any, options: Options):
    """Serial: evaluate each of `sources` at the candidate while budget is left."""
    for s in sources:
      if stats.neval_bb < options.budget:
        self._run(s, cand, stats)

  def _process_warmup(self, cand: CandidatePoint, stats: Any, options: Options, rec):
    """Serial warm-up: the reference, then every other source, at the candidate."""
    ref = self._reference
    out, _, failed = self._run(ref, cand, stats)
    if not failed:
      self._run_within_budget([s for s in self.sources if s != ref], cand, stats, options)
    self._check_ready()
    return out, failed, rec

  def _process(self, cand: CandidatePoint, stats: Any, options: Options, references):
    """Serial: decide on and evaluate one candidate. Returns (reference
    output, failed, record); the output is None when the candidate was not
    evaluated by the reference (rejected, or out of budget)."""
    ref = self._reference
    x = np.asarray(cand.coordinates, float)
    rec: Dict[str, Any] = {"x": x.tolist(), "verdict": "warmup", "source": ref,
                           "u": float("nan"), "guards": "", "eval_no": None}
    if not self._ready:
      return self._process_warmup(cand, stats, options, rec)
    _, sel = self.query_adequate_evaluators(x)
    rec["source"] = sel.source
    dec = None
    if sel.source == ref:
      rec["verdict"] = "reference"
    else:
      _, vals_s, failed_s = self._run(sel.source, cand, stats)
      if failed_s:
        rec["verdict"] = "source_failed"
      else:
        dec = self._decide(x, sel.source, vals_s, sel, references, rec)
        if dec.verdict == "reject":
          return None, False, rec
      if stats.neval_bb >= options.budget:
        rec["verdict"] = "budget"
        return None, False, rec
    out, vals, failed = self._run(ref, cand, stats)
    if not failed:
      self._run_within_budget(self._companions(), cand, stats, options)
      self._outcome(dec, vals, references, rec)
    return out, failed, rec

  def ms_serial_evaluation(
          self, sampler: GenericSamplerBase, centers: List[int],
          options: Options, stats: Any, active_barrier: AdaptiveBarrier,
          post: PostMADS, step_name: str, parent_indices: List[int],
          out: Output, hashtable=None,
          full_success: Optional[Callable[[CandidatePoint, Any], bool]] = None):
    """Evaluate the sampler's candidates through UARAF, with the contract of
    `Evaluator.run_callable_serial_local`: one insertion flag per candidate,
    None for candidates that were rejected or not evaluated."""
    self._ensure_initialized(sampler, centers, options, stats, active_barrier, post,
                             step_name, parent_indices, out, hashtable)
    cands = sampler._candidate_points_set
    insertion_flag = [None] * len(cands)
    references = self._references(active_barrier) if self._ready else None
    for index, cand in enumerate(cands):
      if stats.neval_bb >= options.budget:
        break
      tic = time.perf_counter()
      incumbent = active_barrier.elements[parent_indices[index]]
      if references is None and self._ready:
        references = self._references(active_barrier)
      bb_out, failed, rec = self._process(cand, stats, options, references)
      self._records.append(rec)
      if bb_out is None:
        continue  # no reference value: kept out of the cache and the barrier
      self._finalize(index, cand, bb_out, failed, tic, sampler, centers, stats,
                     active_barrier, post, step_name, parent_indices, hashtable,
                     insertion_flag, rec)
      if self._stops(options, cand, incumbent, insertion_flag[index], full_success, stats):
        break
    self._close_step(sampler, centers, options, active_barrier, post, out, cands)
    return insertion_flag, post

  # ---------------------------------------------------------------- parallel
  def _get_pool(self, workers: int):
    workers = max(int(workers or 1), 1)
    if self._pool is not None and self._pool_workers != workers:
      self._pool.shutdown(wait=True)
      self._pool = None
    if self._pool is None:
      self._pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
      self._pool_workers = workers
    return self._pool

  def shutdown(self):
    """Tear down the worker pool (once the run's main loop has ended)."""
    if self._pool is not None:
      self._pool.shutdown(wait=True)
      self._pool = None
      self._pool_workers = 0

  def _backfill_candidates(self, residual: float, busy_keys, limit: int) -> List[Tuple[str, np.ndarray, Any]]:
    """Paired-data tasks expected to finish within `residual` seconds:
    a cheaper source at a reference point where it is missing, the most
    recent reference points and the cheapest sources first."""
    u = self._uaraf
    data = u.data
    ref = self._reference
    q0 = u.outputs[0]
    ref_ids = sorted(data._values[ref][q0].keys(), reverse=True)
    sources = sorted((s for s in self.sources if s != ref), key=lambda s: self._costs[s])
    out = []
    for s in sources:
      t = self._expected_runtime(s)
      if t is None or t > residual:
        continue
      for pid in ref_ids:
        if (s, pid) in busy_keys or all(data.has(pid, s, q) for q in u.outputs):
          continue
        out.append((s, data.x(pid), pid))
        if len(out) >= limit:
          return out
    return out

  def ms_parallel_evaluation(  # noqa: C901
          self, sampler: GenericSamplerBase, centers: List[int],
          options: Options, stats: Any, active_barrier: AdaptiveBarrier,
          post: PostMADS, step_name: str, parent_indices: List[int],
          out: Output, hashtable=None,
          full_success: Optional[Callable[[CandidatePoint, Any], bool]] = None):
    """Asynchronous, cost-aware parallel evaluation through UARAF, with the
    contract of `Evaluator.run_callable_parallel_local`."""
    self._ensure_initialized(sampler, centers, options, stats, active_barrier, post,
                             step_name, parent_indices, out, hashtable)
    cands = sampler._candidate_points_set
    insertion_flag = [None] * len(cands)
    ref = self._reference
    nworkers = max(int(getattr(options, "np", 1) or 1), 1)
    pool = self._get_pool(nworkers)
    key = (step_name, len(cands))
    if len(cands) % nworkers and key not in self._np_hinted:
      self._np_hinted.add(key)
      self._msg(f"Parallel efficiency hint: the {step_name} step has {len(cands)} candidates "
                f"for np = {nworkers} workers; choose np dividing the poll size (2n) or the "
                f"search size ns, or raise conf 'backfill_slack' if longer steps are acceptable.")
    references = self._references(active_barrier) if self._ready else None
    backfill = self.conf.get("backfill", True)
    fill_budget = self.conf.get("backfill_charges_budget", False)
    audits = self.conf.get("audit_backfill", True)
    slack = float(self.conf.get("backfill_slack", 0.25))
    rejected: List[int] = []

    queue: List[Tuple[int, int, Dict[str, Any]]] = []
    seq = itertools.count()
    in_flight: Dict[Any, Dict[str, Any]] = {}
    state: List[Dict[str, Any]] = []
    stop = False
    t_start = time.perf_counter()

    def push(prio, task):
      heapq.heappush(queue, (prio, next(seq), task))

    def pending_refs() -> bool:
      return any(t["kind"] == "ref" for t in in_flight.values()) or any(
          t["kind"] == "ref" for _, _, t in queue)

    def plan(i):
      """Queue the first tasks of candidate i."""
      st = state[i]
      x = st["x"]
      if not self._ready:
        st["rec"]["verdict"] = "warmup"
        stored = self._stored(ref, x)
        if stored is None:
          push(_P_REF, {"kind": "ref", "i": i, "source": ref})
        else:
          st["ref_out"] = (self._as_output(stored), False)
        for s in self.sources:
          if s != ref and self._stored(s, x) is None:
            push(_P_WARM, {"kind": "warm", "i": i, "source": s})
        if stored is not None:
          complete_ref(i)
        return
      _, sel = self.query_adequate_evaluators(x)
      st["sel"] = sel
      st["rec"]["source"] = sel.source
      if sel.source == ref:
        st["rec"]["verdict"] = "reference"
        push(_P_REF, {"kind": "ref", "i": i, "source": ref})
        return
      stored = self._stored(sel.source, x)
      if stored is None:
        push(_P_SRC, {"kind": "src", "i": i, "source": sel.source})
      else:
        decide(i, stored)

    def decide(i, vals):
      st = state[i]
      nonlocal references
      if references is None:
        references = self._references(active_barrier)
      st["dec"] = self._decide(st["x"], st["sel"].source, vals, st["sel"], references, st["rec"])
      if st["dec"].verdict == "reject":
        st["done"] = True
        rejected.append(i)
        return
      push(_P_REF, {"kind": "ref", "i": i, "source": ref})

    def complete_ref(i):
      """Reference values known: enter the candidate in OMADS."""
      nonlocal stop
      st = state[i]
      bb_out, failed = st["ref_out"]
      vals = None if failed else self._stored(ref, st["x"])
      if references is not None:
        self._outcome(st.get("dec"), vals, references, st["rec"])
      incumbent = active_barrier.elements[parent_indices[i]]
      self._finalize(i, cands[i], bb_out, failed, st["tic"], sampler, centers, stats,
                     active_barrier, post, step_name, parent_indices, hashtable,
                     insertion_flag, st["rec"])
      st["done"] = True
      if not failed and self._ready and st["rec"]["verdict"] != "warmup":
        for s in self._companions():
          if self._stored(s, st["x"]) is None:
            push(_P_COMP, {"kind": "comp", "i": i, "source": s})
      if self._stops(options, cands[i], incumbent, insertion_flag[i], full_success, stats) \
              or stats.neval_bb >= options.budget:
        stop = True

    for i, c in enumerate(cands):
      x = np.asarray(c.coordinates, float)
      state.append({"x": x, "tic": time.perf_counter(), "done": False,
                    "rec": {"x": x.tolist(), "verdict": "warmup", "source": ref,
                            "u": float("nan"), "guards": "", "eval_no": None}})
    next_plan = 0

    def submit(task, charge=True):
      i = task.get("i")
      coords = cands[i].mapped_coords if i is not None else task["coords"]
      fut = pool.submit(_ms_worker_eval, self.sources[task["source"]], coords)
      self._charge(task["source"], stats, budget=charge)
      task["t0"] = time.perf_counter()
      in_flight[fut] = task

    while True:
      # plan candidates lazily so decisions use the most recent models
      while not stop and next_plan < len(cands) and len(queue) + len(in_flight) < 2 * nworkers:
        plan(next_plan)
        next_plan += 1
      # dispatch ready tasks while workers are free
      while not stop and queue and len(in_flight) < nworkers:
        _, _, task = heapq.heappop(queue)
        if task["kind"] != "fill" and stats.neval_bb >= options.budget:
          continue
        submit(task)
      # backfill idle workers while reference runs are still in flight
      if not stop and backfill and self._ready and not queue and next_plan >= len(cands) \
              and len(in_flight) < nworkers and pending_refs():
        now = time.perf_counter()
        residual = 0.0
        for t in in_flight.values():
          if t["kind"] == "ref":
            exp = self._expected_runtime(ref) or 0.0
            residual = max(residual, exp - (now - t["t0"]))
        busy = {(t["source"], t.get("pid")) for t in in_flight.values() if t["kind"] == "fill"}
        for s, xf, pid in self._backfill_candidates(residual, busy, nworkers - len(in_flight)):
          submit({"kind": "fill", "i": None, "source": s, "coords": xf.tolist(),
                  "x": xf, "pid": pid}, charge=fill_budget)
        exp_ref = self._expected_runtime(ref)
        if audits and exp_ref is not None and exp_ref <= residual + slack * exp_ref:
          rejected.sort(key=lambda j: state[j]["rec"]["u"])
          while rejected and len(in_flight) < nworkers and stats.neval_bb < options.budget:
            j = rejected.pop()
            state[j]["rec"]["verdict"] = "audit"
            submit({"kind": "audit", "i": j, "source": ref})
      if not in_flight:
        if stop or (not queue and next_plan >= len(cands)):
          break
        continue
      done, _ = concurrent.futures.wait(list(in_flight), return_when=concurrent.futures.FIRST_COMPLETED)
      for fut in done:
        task = in_flight.pop(fut)
        try:
          bb, err, dt = fut.result()
        except Exception as exc:  # pylint: disable=broad-except
          self._msg(f"Multisource task failed: {exc!r}")
          bb, err, dt = self.sources[task["source"]]._failed_output(), True, 0.0
        self._busy += dt
        self._note_runtime(task["source"], dt)
        i = task.get("i")
        x = state[i]["x"] if i is not None else task["x"]
        vals = self._store(task["source"], x, bb, err)
        if task["kind"] == "fill" or task["kind"] == "comp":
          continue
        st = state[i]
        if task["kind"] == "warm":
          if not self._ready:
            self._check_ready()
          continue
        if task["kind"] == "audit":
          st["ref_out"] = (bb, vals is None)
          st["ref_done"] = True
          complete_ref(i)
          continue
        if st["done"]:
          continue
        if task["kind"] == "src":
          if vals is None:
            st["rec"]["verdict"] = "source_failed"
            push(_P_REF, {"kind": "ref", "i": i, "source": ref})
          elif not stop:
            decide(i, vals)
          continue
        # reference result
        st["ref_out"] = (bb, vals is None)
        st["ref_done"] = True
        complete_ref(i)
        if not self._ready:
          self._check_ready()
      if stop:
        # drop queued work; let running tasks finish and record them
        queue.clear()
    self._capacity += nworkers * (time.perf_counter() - t_start)
    for st in state:
      if st["done"]:
        self._records.append(st["rec"])
    self._close_step(sampler, centers, options, active_barrier, post, out, cands)
    return insertion_flag, post

  # ---------------------------------------------------------------- reporting
  def summary(self) -> Dict[str, Any]:
    """Evaluations per source, cost in reference units, decisions and, in
    parallel mode, the worker utilization."""
    verdicts: Dict[str, int] = {}
    for r in self._records:
      verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    out: Dict[str, Any] = {
        "reference": self._reference, "evaluations": dict(self._counts),
        "cost_reference_units": self._cost_used,
        "backfill_cost_reference_units": self._backfill_cost, "decisions": verdicts}
    if self._capacity > 0:
      out["parallel_utilization"] = self._busy / self._capacity
    if self._uaraf is not None:
      out["calibration"] = self._uaraf.calibration_summary()
      out["edges"] = len(self._uaraf.edges)
    return out

  def _write_log(self):
    path = self.conf.get("save_dir")
    if not path or not self._records:
      return
    os.makedirs(path, exist_ok=True)
    keys = ["eval_no", "verdict", "source", "u", "guards", "useful", "x"]
    with open(os.path.join(path, "UARAF_decisions.csv"), "w", newline="",
              encoding="utf-8") as fh:
      w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
      w.writeheader()
      for r in self._records:
        w.writerow({k: r.get(k, "") for k in keys})
