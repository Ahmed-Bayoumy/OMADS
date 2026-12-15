---
title: 'OMADS: Mesh Adaptive Direct Search in Python for Constrained Single-Objective, Multiobjective and Multisource Blackbox Optimization'
tags:
  - Python
  - derivative-free optimization
  - blackbox optimization
  - mesh adaptive direct search
  - single-objective optimization
  - multiobjective optimization
  - multisource optimization
  - multifidelity optimization
  - engineering design
authors:
  - name: Ahmed H. Bayoumy
    orcid: 0000-0002-4874-7838
    affiliation: 1
affiliations:
  - name: McGill University, Montréal, Québec, Canada
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

Engineering design and model calibration often rely on a computer code that maps design
variables to a few output quantities. Such a code is a *blackbox*. Its derivatives are
unavailable, its outputs may be nonsmooth or noisy, a single run can take minutes or
hours, and some inputs make it crash. `OMADS` is a pure-Python package that solves
problems of the form
$$
\min_{x \in X} f(x) = \bigl(f_1(x), \dots, f_p(x)\bigr)
\quad \text{subject to} \quad c_j(x) \le 0,\; j \in J,
$$
where $X$ is a box and $p \ge 1$, with the mesh adaptive direct search (MADS) algorithm
[@audet2006mesh]. Under standard assumptions and from any starting point, MADS
generates a subsequence of iterates that converges to a point satisfying optimality
conditions based on the Clarke generalized derivative
[@clarke1983; @audet2017derivative]. `OMADS` provides orthogonal $2n$ and minimal
$n{+}1$ Householder poll directions [@audet2014orthon1], orthogonal and anisotropic
granular meshes [@audet2019granular], the progressive and extreme barriers for
constraints [@audet2009progressive], and multiobjective optimization following
DMulti-MADS [@bigeon2021dmulti; @salomon2024constraints]. Every problem class is set up
through one Python dictionary or JSON file. The blackbox may be any Python callable or
external executable and can be evaluated serially or in parallel.

Version 2612 introduces *multisource* evaluation for cases where several codes return
the same objectives and constraints at different costs and levels of fidelity, such as
multidisciplinary analyses assembled from discipline models of varying fidelity. At each
trial point, the companion package `UARAF` [@uaraf] chooses which code to run. A point
that is unlikely to improve the search is discarded without a run of the most expensive
code, called the reference, and incumbents and Pareto points always carry reference
values.

# Statement of need

Direct-search methods suit blackbox problems well because they compare function values
only, which makes them robust to nonsmoothness and to failed evaluations
[@kolda2003; @larson2019]. NOMAD, written in C++, is the reference implementation of
MADS and of most of its extensions [@nomad3paper; @nomad4paper]. Engineers and
researchers working in Python, however, often want a solver that installs with `pip`
and needs no compiler, that fits into Python simulation workflows, and whose meshes,
poll directions, barriers, search steps and evaluators can be read, subclassed or
replaced in Python. `OMADS` was written with these users in mind.

Multidisciplinary design raises a further need. Design teams typically work with a
hierarchy of analysis codes, ranging from fast low-fidelity models to an expensive
high-fidelity analysis. Multifidelity methods exploit such hierarchies, yet those
available in Python are mostly surrogate-based Bayesian optimizers, which lose the
convergence properties of direct search and its handling of hidden constraints. In
`OMADS`, the MADS iteration is left unchanged in multisource mode. The only decision made
for each trial point is whether the reference evaluation is worth its cost, and the
barrier and mesh therefore only ever see reference values.

# State of the field

NOMAD 4 [@nomad4paper] comes with PyNomad, a Python interface to the compiled library
that takes NOMAD's text parameters. Other derivative-free packages usable from Python
include the model-based trust-region solvers Py-BOBYQA and DFO-LS
[@cartis2019pybobyqa], PDFO with its interface to Powell's COBYLA for general
constraints [@powell1994cobyla; @ragonneau2024pdfo], the derivative-free methods in
SciPy [@virtanen2020scipy], CMA-ES [@hansen2001cma], and population-based platforms such
as Nevergrad [@nevergrad] and pymoo [@blank2020pymoo]. Of these, NOMAD and `OMADS` are the
only ones that pair a convergence analysis for nonsmooth functions with the progressive
barrier, multiple objectives and tolerance to failed evaluations. `OMADS` is not meant
as a replacement for NOMAD. With about 13,000 lines of Python, it is a smaller code that
tries different designs for the search step and adds multisource evaluation.

\autoref{fig:ecdf} gives the runtime distributions of `OMADS` on the 54 constrained
functions of the COCO `bbob-constrained` suite in dimensions 2 to 10
[@coco2021; @dufosse2022bbobconstrained]. In dimension 2, the published configuration
solves about 61% of the (function, target) pairs within $100n$ evaluations and 97% when
the restarts simulated by COCO are included. For comparison, fmincon reaches 92%, and
COBYLA and AL1-CMA-ES reach 100% with budgets of up to $10^7 n$ evaluations.
\autoref{fig:dms} gives hypervolume data profiles on the 100 bound-constrained
multiobjective problems of @custodio2011dms, obtained with the protocol of the
DMulti-MADS article. Early in the budget, both `OMADS` solvers solve far more problems
than NSGA-II [@deb2002nsga2] as implemented in pymoo, and on the problems solved by both,
they reach the targets with about five times fewer evaluations. The fronts returned by
`OMADS` also have higher purity on about 72% of the problems.

![Runtime distributions on COCO `bbob-constrained` (54 functions, 41 targets) in
dimensions 2, 3, 5 and 10. The shaded band marks the `OMADS` budget of $100n$ objective
evaluations, or about $200n$ COCO evaluations since COCO also counts constraint
evaluations. Dotted segments are restarts simulated by COCO. The reference algorithms
were run with up to $10^7 n$ evaluations.\label{fig:ecdf}](figures/ecdf_grid.png){ width=100% }

![Hypervolume data profiles on the 100 problems of @custodio2011dms for tolerances
$\varepsilon \in \{10^{-2}, 5\cdot10^{-2}, 10^{-1}\}$. Lines give the mean over 10 runs
of each `OMADS` solver and 50 runs of NSGA-II, and bands span the lowest to the highest
run.\label{fig:dms}](figures/dms_data_profiles_all.png){ width=100% }

# Software design

`OMADS` offers three solvers that share the same input and output format: full MADS
(`mads.main`), poll only (`poll.main`) and search only (`search.main`). The input
dictionary is split into four sections. The `evaluator` section names the blackbox, or
an executable together with its input and output files. The `param` section holds the
bounds, starting point, scaling, constraint types and number of objectives, and the
`options` section sets the budget, tolerance, seed, poll directions and parallelism. The
fourth section, `search`, configures the search step. Pydantic models validate the input
and report unknown or inconsistent keys.

The main loop is built around an *adaptive barrier* that keeps one mesh for each
non-dominated point, so that single-objective and multiobjective problems run through
the same code. Every iteration begins with an inexpensive model search. It consists of a
speculative step and of the minimizer, within a trust region, of quadratic models of the
objectives and constraints [@conn2013quadratic]. When there are several objectives, the
models also propose points expected to dominate the frame centre, points that extend the
front beyond its extremes, and a point in its largest gap. An optional `ACTIVE` sampling
search based on `samplersLib` [@samplerslib] follows. Using the data cached so far, it
selects among TPE-like density-ratio sampling [@bergstra2011tpe], Halton and Latin
hypercube designs [@halton1960; @mckay1979], and global heuristics. Since every trial
point is projected onto the mesh, the convergence analysis of MADS continues to hold.
Evaluations pass through a cache indexed by mesh-rounded coordinates, and the extreme
barrier assigns failed evaluations an infinite value so that the search can go on.

Multisource mode is turned on by adding a `multisource` block to the input dictionary.
The block lists the sources, each with its own blackbox, along with their fidelity
levels, relative costs and the reference source.

```python
data["multisource"] = {
    "sources": {"hf": {"blackbox": hf}, "mf": {"blackbox": mf}, "lf": {"blackbox": lf}},
    "conf": {"reference": "hf", "levels": {"hf": 3, "mf": 2, "lf": 1},
             "costs": {"hf": 1.0, "mf": 0.2, "lf": 0.05},
             "n_warmup": 10, "budget_mode": "cost"}}
out = mads.main(data)[0]
out["multisource"]  # evaluations per source, cost, decisions, calibration
```

A warm-up phase evaluates the same points with every source, from which `UARAF` learns
how each pair of sources differs. For each later trial point, `UARAF` picks the cheapest
adequate source, corrects its outputs toward the reference with calibrated uncertainty,
and estimates the probability that the point is useful. In the single-objective case, a
useful point lowers the objective or the constraint violation used by the progressive
barrier. With several objectives, it dominates the current front, extends it, or fills
one of its gaps. Points with a low probability are discarded, all others are evaluated
with the reference, and only reference values are stored in the cache and the barrier.
`UARAF` measures constraint violation exactly as `OMADS` does, so a predicted violation
of an extreme-barrier constraint counts as infinite. The budget is counted either in
reference-cost units summed over all sources or in reference runs alone, and each
decision is written to a CSV log.

In parallel mode, multisource evaluation runs on an asynchronous task pool that takes
evaluation costs into account. Each trial point is turned into a short chain of tasks,
namely a run of the decision source, the `UARAF` decision, the reference run and any
companion runs. Free workers pick up the next task, with reference runs given priority.
If reference runs are still underway and no trial-point task is waiting, idle workers
are backfilled in the manner of EASY backfilling. They first receive cheap paired runs
that add training data and should finish before the last reference run, and then
reference *audits* of points rejected during the step. An audit is a genuine reference
evaluation that may improve the incumbent, and audits together estimate how often the
decision rule discards a useful point. The run summary reports worker utilization next
to the number of evaluations per source and the counts of each decision.

Each published benchmark can be reproduced with a single command, either
`benchmarks/coco/reproduce_results.py` or `benchmarks/dms/run_dms_benchmark.py`. A pytest
suite, which includes serial and parallel multisource tests for all three solvers, runs
on Linux, Windows and macOS under continuous integration. Documentation, tutorials and a
configuration reference are available at <https://ahmed-bayoumy.github.io/OMADS/>.

# Research impact statement

`OMADS` is distributed through PyPI and archived on Zenodo [@omads_zenodo]. PyPI Stats,
which keeps records for about six months, counts roughly 2,500 downloads between 18 June
and 14 December 2026, excluding mirrors, with peaks around releases [@pypistats_omads].
@grbcic2025alps used `OMADS` as the direct-search baseline when evaluating their
AI-driven search for femtosecond-laser parameters that give photonic surfaces a target
optical response. `OMADS` is also the default subproblem solver in `DMDO` [@dmdo], a
Python implementation of nonhierarchical analytical target cascading for distributed
multidisciplinary design optimization, where each discipline's subproblem can be solved
with any of the three `OMADS` solvers. `UARAF` [@uaraf] relies on `OMADS` as the
optimizer whose evaluations it manages. Finally, the benchmark pipelines of `OMADS` make
its results directly comparable with those of other solvers on COCO and on the
multiobjective collection of @custodio2011dms.

# AI usage disclosure

AI tools (Claude Opus 5.5, Anthropic) were used to automate the benchmarking and testing processes of this package. The author reviewed, edited and validated all AI-assisted outputs.

# Acknowledgements

This work received no funding.

# References
