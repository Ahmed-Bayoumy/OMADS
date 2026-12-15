Multisource optimization
########################

Engineering problems often come with several codes that compute the same quantities at
different costs, for example a high-fidelity analysis and cheaper approximations built
from simpler discipline models. OMADS can use all of them in one run. You declare the
codes as *sources* and choose the most trusted one as the *reference*. For each trial
point, the companion package `UARAF <https://github.com/Ahmed-Bayoumy/UARAF>`_ decides
whether the reference evaluation is worth its cost. Points that are unlikely to improve the
search are discarded after a cheap evaluation. Every other point is evaluated by the
reference.

Only reference values enter the cache and the barrier, so the MADS iteration is
unchanged. The incumbent, ``xmin``, ``fmin`` and the points of a Pareto front are always
reference values.

Installation
============

Multisource mode needs UARAF, which OMADS imports only when the input has a
``multisource`` block. UARAF is not on PyPI yet; install it from GitHub:

.. code-block:: console

   pip install git+https://github.com/Ahmed-Bayoumy/UARAF.git

How it works
============

#. **Warm-up.** Every source evaluates the same points, starting from the baseline. UARAF
   learns how each pair of sources differs and how much uncertainty that difference
   carries. The warm-up ends once the reference has evaluated ``n_warmup`` points and every
   source has a learned path to the reference.
#. **Selection.** For each later trial point, UARAF picks the cheapest source that is
   adequate at that point, given the cost ratios and the learned agreement with the
   reference.
#. **Decision.** The selected source is evaluated, its outputs are corrected toward the
   reference, and UARAF estimates the probability :math:`u` that the point is useful.
   In a single-objective run, a useful point lowers the objective or the constraint
   violation of the progressive barrier. With several objectives, it dominates the current
   front, extends it, or fills one of its gaps. When :math:`u` is below ``u_min`` (and no
   safety guard is raised), the point is rejected without a reference run. Otherwise the
   reference evaluates it.
#. **Learning.** Each reference evaluation, together with runs of cheaper *companion*
   sources at the same point, adds paired data, and the models are refitted periodically.

UARAF uses the constraint violation of OMADS, so a predicted violation of an
extreme-barrier (``"EB"``) constraint counts as infinite.

Example: three fidelities of a constrained Rosenbrock problem
=============================================================

The reference ``high`` is the Rosenbrock function inside the disk
:math:`x_1^2 + x_2^2 \le 2`, whose solution is :math:`x^* = (1, 1)` with :math:`f^* = 0`.
``medium`` and ``low`` add smooth, position-dependent errors to the objective and the
constraint, and cost 0.2 and 0.05 times a reference run.

.. literalinclude:: scripts/multisource.py
   :language: python
   :caption: multisource.py

.. code-block:: text

   single source : fmin = 1.595e+00  hmin = 1.0e-15  reference runs = 120
   multisource   : fmin = 5.302e-02  hmin = 1.0e-15  cost = 119.1 reference units
   evaluations per source: {'high': 81, 'medium': 82, 'low': 434}
   decisions: {'warmup': 7, 'reject': 377, 'verify': 74}
   calibration: {'n_outcomes': 74, 'n_useful': 34, 'miss_rate': 0.0, 'coverage_2sigma': 1.0}

Both runs spend the same budget of 120 reference-equivalent evaluations. With the
reference alone, OMADS stops at :math:`f = 1.6`. In multisource mode, 434 runs of ``low``
screen the trial points: UARAF rejects 377 of them without a reference run and sends 74 to
the reference, and the run reaches :math:`f = 0.053`. The calibration entry compares
UARAF's predictions with the reference values of the verified points: 34 of the 74 were
useful, and all corrected predictions fell within two standard deviations of the reference
values (``coverage_2sigma``). ``miss_rate`` is the fraction of useful verified points that
had been given a probability below ``u_min``. In serial mode the reference only evaluates
points above ``u_min`` or flagged by a guard, so this check is partial; the audits of
parallel mode measure misses among rejected points directly.

Every decision is written to ``UARAF_decisions.csv`` in ``save_dir``:

.. code-block:: text

   eval_no,verdict,source,u,guards,useful,x
   2,warmup,high,nan,,,"[-1.5, -1.5]"
   3,warmup,high,nan,,,"[-1.5, -0.5]"
   ...

Budget
======

``budget_mode`` sets what ``options["budget"]`` counts.

``"cost"`` (default)
   Every evaluation of every source is charged its cost relative to the reference, so a
   budget of 120 means 120 reference-equivalent evaluations. ``nbb_evals`` and the stopping
   test use this count. Choose it when the cheaper sources are not free.

``"reference"``
   Only reference runs are counted. Choose it when the cheaper sources cost little next to
   the reference, or when the budget is the number of reference runs you can afford.

Parallel mode
=============

With ``"parallel_mode": True`` and ``np`` workers, multisource evaluation runs on an
asynchronous task pool that takes the cost of each source into account. Each trial point
becomes a short chain of tasks: the run of the selected source, the UARAF decision, the
reference run and any companion runs. Free workers take the next task, with reference runs
first.

When reference runs are still underway and no trial-point task is waiting, idle workers
are backfilled:

* first with paired-data runs, a cheaper source at a reference point where it is missing,
  expected to finish before the last reference run (``backfill``);
* then with reference *audits* of points rejected in the step, the most promising first
  (``audit_backfill``). An audit is a genuine reference evaluation: it enters the cache and
  the barrier, may improve the incumbent, and measures how often the decision rule discards
  a useful point. An audit may extend the step by at most ``backfill_slack`` times the
  expected reference runtime.

``out["multisource"]["parallel_utilization"]`` reports the fraction of worker time spent
on evaluations. The incumbents used for the decisions are frozen at the start of each step.

.. important::

   As for any parallel run, the source blackboxes must be **picklable** (module-level
   functions or executables), and the script must be guarded with
   ``if __name__ == "__main__":``.

Tips
====

* Make the main ``evaluator`` the same code as the reference source: it evaluates the
  baseline, which becomes the first warm-up point.
* Give realistic ``costs``. They drive both the selection of the source and the budget.
* ``n_warmup`` defaults to :math:`2(n+1)` reference points. Increase it if the sources
  disagree strongly, so that UARAF has enough paired data before it starts rejecting
  points.
* ``u_min`` (default 0.05) is the main trade-off. A larger value rejects more points and
  saves more reference runs, at a higher risk of discarding a useful one. Watch
  ``miss_rate`` in the calibration summary, and audits in parallel mode, to check it.
* Multisource mode works with ``mads.main``, ``poll.main`` and ``search.main``, and with
  single- and multi-objective problems.

All keys of the ``multisource`` block are listed in the
:ref:`configuration reference <config-multisource>`.

.. note::

   The output above was produced on Windows with the development version of OMADS that
   follows release 2612.1, and with UARAF from its GitHub repository. Multisource mode
   requires a release of OMADS that includes it.
