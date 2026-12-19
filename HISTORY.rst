=======
History
=======

This changelog was restarted; for releases before the first entry below, see the
git history and the release tags.

Unreleased
----------

New features
~~~~~~~~~~~~

* **Fixed probes for the stochastic log-determinant.** ``args["random_logdet_fixed_probes"] = m``
  uses the same m Hutchinson probes at every evaluation (common random numbers) instead of
  drawing new ones until the error target is met. Most of the estimator's error is then
  common to all evaluations and cancels in the likelihood differences MCMC decides on. On a
  gp2Scale GP with 3000 points, two 1500-step chains with fresh probes at the default 1%
  target accepted 6 and 23 proposals, none in the second half; with 10 fixed probes the chain
  accepted 382, about as many as with the exact log-determinant (374), and found the same
  posterior.
  ``args["random_logdet_seed"]`` (default 0) selects the probes. The likelihood is then
  deterministic, so ``log_likelihood_variance()`` returns None. Off by default.

4.11.1 (2026-10-28)
-------------------

Bug fixes
~~~~~~~~~

* ``train(method=f)`` called ``f`` with fvGP's internal trainer instead of the ``GP``, as the
  docstring says; it now gets the ``GP``.

4.11.0 (2026-10-28)
-------------------

Deprecations
~~~~~~~~~~~~

* **``fvGP`` is deprecated** (``FutureWarning``) and will be removed in 5.0.0: ``GP`` does
  multi-task GPs itself. ``fvGP(x, y, ...)`` is ``GP(x, y, ..., multi_task_mode="cartesian")``,
  and fvGP passes any other ``multi_task_mode`` on unchanged.

* ``posterior_mean_grad``'s ``component`` (``FutureWarning``, removed in 5.0.0): the gradient
  now covers every requested output. For independent outputs ``component=c`` means
  ``x_out=[c]``; elsewhere it is ignored.

Changes
~~~~~~~

* **One class for single- and multi-task GPs.** The shape of ``y_data`` decides: (V) or
  (V, 1) is a single-task GP in every mode, (V, No) with No > 1 a multi-task GP modeled as
  the new ``GP`` argument ``multi_task_mode`` says. Its default, ``'independent'``, is what
  ``GP`` already did with 2-d ``y_data``, so existing ``GP`` code is unaffected;
  ``'cartesian'`` and ``'kronecker'`` work as they did in fvGP. New read-only properties:
  ``GP.output_num`` and ``GP.multi_task_mode`` (None for a single-task GP).

* **One data representation per mode.** ``x_data``, ``y_data`` and ``noise_variances`` are
  stored as the GP computes on them: (V * No, D + 1), (V * No, 1), (V * No) for
  ``'cartesian'``, missing outputs dropped; as given otherwise, with ``y_data`` always 2-d.
  fvGP's second copy of the data before the transform, ``fvgp_x_data``, ``fvgp_y_data`` and
  ``fvgp_noise_variances``, is gone; nothing in fvGP read it. ``update_gp_data`` takes new
  data in the constructor's format and transforms it where the mode requires.

* **Data shapes are checked per mode,** at construction and on update, with a
  ``ValueError`` naming the expected shape: ``noise_variances`` is (V, No) for
  ``'cartesian'`` and (V) otherwise, and new ``y_data`` must have as many columns as
  ``y_data``.

* **What changes for code using fvGP directly:** a ``y_data`` with one column is now a
  single-task GP (it was a one-task Cartesian GP, with a task column in ``x_data``), a 1-d
  ``y_data`` no longer raises, and the ``fvgp_*`` properties no longer exist.

* Internally ``ram_economy`` is now ``gradient_per_direction`` throughout, the name of the
  constructor argument since 4.9; objects pickled with 4.10 still load. The Cartesian
  transform moved from fvGP into ``GPdata``, and the class attribute ``GP._multi_task``
  through which fvGP passed its mode is gone.

* **One posterior result contract.** Every posterior and information method returns the
  same keys with the same shapes in every ``multi_task_mode``, documented once in the
  ``GP`` class docstring (Notes). The shape follows ``y_data``: a single-task result has no
  output axis; a multi-task result has (V, n) means and variances, a (V, V, n, n)
  covariance and task-major flat arrays (pair (i, t) at i + V * t), for n requested
  outputs. ``'independent'`` outputs now give exactly the results of a ``'cartesian'`` GP
  whose kernel is zero between outputs. Changed:

  * ``'independent'`` (``GP`` with 2-d ``y_data``): ``m(x)_flat`` and ``v_flat`` are flat
    (V * n), were (V, n); ``S`` is (V, V, n, n) and ``S_flat`` (V * n, V * n),
    block-diagonal in the outputs, were the shared (V, V); ``posterior_mean_grad`` returns
    every requested output, was output 0 only; entropy, mutual information and total
    correlation cover every requested output, were one.
  * ``variance_only=True`` returns ``S = S_flat = None`` in every mode and never forms S
    (it formed it anyway outside the explicit-inverse and Kronecker modes).
  * Every result carries ``x_out``, the outputs used (None for a single-task GP, where
    passing ``x_out`` now raises ``ValueError``); ``x`` is always ``x_pred`` as given. The
    ``x_pred`` key is gone (for ``'cartesian'`` it held the internal product points), and
    ``joint_gp_prior(_grad)`` no longer return those under ``x``.
  * ``gp_entropy`` and ``gp_entropy_grad`` return dicts (``entropy``, ``dH/dx``), were
    floats. Gradient results carry ``direction`` as passed (None, was ``"ALL"``), and
    ``posterior_covariance_grad`` always has ``dS/dx`` (None without a direction).
  * In Kronecker mode ``gp_relative_information_entropy(_set)`` now work.

Bug fixes
~~~~~~~~~

* ``posterior_covariance_grad``'s ``dS/dx`` was wrong off the diagonal in every mode: the
  derivative of k^T (K+V)^-1 k was taken as 2 M instead of M + M^T. ``dv/dx`` was right.
* Multi-task gradients were scrambled by direct ``order='F'`` reshapes: ``dS/dx``
  (diag(dS/dx) did not match ``dv/dx``), and ``dm/dx``/``dv/dx`` for all directions.
* A single prediction point gave ``m(x)`` of shape () (``np.squeeze``); it is (1).
* ``'independent'``: the gradients and information methods crashed with an ``x_out``;
  ``gp_relative_information_entropy(_set)``, ``gp_kl_div`` and ``posterior_probability``
  crashed always.

Unreleased
----------

Breaking changes
~~~~~~~~~~~~~~~~

* The ``GP``/``fvGP`` constructor argument ``ram_economy`` is now
  ``gradient_per_direction``; passing the old name raises ``TypeError``. The old name
  described a side effect: what the option actually sets is the contract for a user's
  ``kernel_function_grad`` and ``noise_function_grad`` -- with it on they take a
  ``direction`` argument and return one hyperparameter's slice, with it off they return
  the full ``(H x N1 x N2)`` stack.

Dependencies
~~~~~~~~~~~~

* Requires ``hgdl ~= 2.4.2`` (at least 2.4.2, below 2.5). ``train(method='hgdl', info=True)``
  passes ``info`` to HGDL, which 2.4.2 introduced, and now prints a line per accepted
  walker; before, ``hgdl`` was the one method for which ``info`` printed nothing. hgdl 2.4
  declares its scientific stack as ranges, so it no longer decides which scipy/numpy a
  given Python gets, and Python 3.10 stays supported.

New features
~~~~~~~~~~~~

* **``linalg_mode="low_rank_<r>"``** for kernels of known rank r (finite-feature kernels:
  linear, polynomial, truncated bases). K is computed as before -- dense, or sparse under
  gp2Scale -- and factored by a rank-r pivoted Cholesky, K = L Lᵀ, from its diagonal and r
  columns at O(N r²). Solves use the Woodbury identity, the log-determinant the matrix
  determinant lemma: both exact and deterministic, so under gp2Scale the stochastic
  log-determinant is replaced, and its noise with it. The likelihood gradient's solves cost
  O(N² r) instead of O(N³) per hyperparameter; K + V is never formed. Requires vector,
  strictly positive noise. A K of lower rank is factored exactly at that rank; a K of
  higher rank triggers a warning with the trace left out, and the mode then approximates K
  by its rank-r factor. New ``args``: ``low_rank_rank``, ``low_rank_residual_tol``,
  ``low_rank_tol``.

* **One choice of multi-task mode: ``fvGP(..., multi_task_mode=...)``.** ``'cartesian'`` (the
  default) is fvGP's full multi-task learning over the input-output product space, as
  before; ``'independent'`` is several GPs sharing one set of hyperparameters (what ``GP``
  does with 2-d ``y_data``, which keeps working), now reachable from fvGP with ``x_out``
  selecting outputs; ``'kronecker'`` is the new mode below. All three take ``y_data`` as
  (V, No).

* **``fvGP(..., multi_task_mode='kronecker')``** for multi-task data on a full grid with a separable
  kernel, K = K_x ⊗ F_1 ⊗ … ⊗ F_m: e.g. 1000 inputs with a 100×100 image each, N = 10⁷,
  where K is full rank and could not even be stored sparse. K is never formed. Each factor
  is eigendecomposed on its own (K_x after whitening by the noise), so the log-likelihood, its
  gradient and the posterior mean, variance and covariance are exact, at O(Σ n_f³) plus
  O(N Σ n_f) per solve. The ``kernel_function`` receives the inputs only and returns
  ``[K_x(x1, x2), F_1, …, F_m]``; the output factors may split the outputs into their
  natural axes (image rows ⊗ columns), which keeps every eigendecomposition small. The
  default kernel is the intrinsic coregionalization model,
  ``fvgp.kernels.CoregionalizationKernel``: a Matérn kernel on the inputs times a learned
  output covariance B = W Wᵀ + diag(κ), with D + No·(rank + 1) hyperparameters, defaults
  and bounds taken from the data, and an exact gradient. ``args`` set its rank
  (``kronecker_coregionalization_rank``, default 1) and the number of outputs up to which it
  is used (``kronecker_coregionalization_max_outputs``, default 500); above that the default
  is a Matérn kernel on the flat output index, with a warning. The likelihood gradient
  computes dL/dF for every factor once and contracts it with each hyperparameter's factor
  derivatives, so each hyperparameter costs O(Σ n_f²) rather than O(N Σ n_f). The noise is one
  variance per input point, the same for every output, as for a GP with several right-hand
  sides (``noise_variances`` of shape (V), a ``noise_function`` returning a vector); missing
  outputs (NaN), gp2Scale, and the gradient and information-theoretic posterior methods
  other than ``gp_kl_div`` are not supported. A ``kernel_function_grad`` returns the
  factors' derivatives, ``[dK_x, dF_1, …]`` per hyperparameter; without one they are
  finite differences.

* **Asynchronous local training**, ``train(method='local', asynchronous=True)``, like the
  asynchronous ``mcmc``, ``adam`` and ``bo``: the multi-start local optimization runs in a
  background thread on one Dask worker, and ``get_latest()`` / ``update_hyperparameters``
  return the best point evaluated so far over all starts. ``stop()`` ends the current start
  at its next iteration. It shares ``GPtraining.local_optimize`` with the synchronous run, so
  starts and restarts are identical. ``hgdl`` remains the variant that spreads local runs
  over the cluster. It is also the new default for ``train(asynchronous=True)``, which
  used to run ``mcmc``; pass ``method='mcmc'`` to keep that.

* **A prior mean per right-hand side.** For a ``GP`` with 2-d ``y_data`` (N independent GPs
  sharing kernel and noise), ``prior_mean_function`` may return shape (N1, N), one mean per
  GP; a 1-d mean is still shared by all. The same holds in Kronecker mode, per output. A mean
  of any other shape now raises a ``ValueError`` saying what the mode expects, where it used
  to fail inside the linear algebra or be rejected only on append. The **default** mean is
  now each task's own average of ``y_data``, where it was one average over everything: per
  column for several GPs and in Kronecker mode, and for the usual (Cartesian) fvGP per task
  -- every (point, task) pair gets its task's average, so outputs on different scales no
  longer share one offset. A single-task GP is unchanged.

Deprecations
~~~~~~~~~~~~

* **Matrix-valued noise.** A ``noise_function`` returning an N×N matrix (dense or sparse),
  or a ``noise_function_grad`` returning the matrix forms, now issues a ``FutureWarning``:
  fvGP models noise as diagonal, and correlated noise belongs in the kernel. It still works
  everywhere except ``linalg_mode="low_rank_<r>"``, which raises.

* The CG and MINRES debug lines say whether the solve started from a guess:
  ``"CG solve in progress (warm start) ..."`` or ``"(cold start)"``, also for the MINRES
  fallbacks. With ``sparse_krylov_warm_start=True`` the log thus shows which training
  solves actually used the previous solution; one dropped because K+V drifted too far is
  preceded by ``"Warm start dropped: ..."``.

* **Preconditioners are built lazily during training.** Rebuilt for every likelihood
  evaluation, even a good preconditioner leaves CG slower than plain MINRES -- the build
  only pays off once it is reused. In ``sparseCGpre``/``sparseMINRESpre`` mode, training
  now solves with unpreconditioned MINRES while the hyperparameters still move (an MCMC
  burn-in, or any method other than ``mcmc``, which cannot reuse a preconditioner), and
  builds one only after ``args["sparse_preconditioner_settle_steps"]`` (default 3)
  evaluations in a row stayed within ``sparse_preconditioner_max_matrix_drift`` of each
  other; it is then reused for as long as the drift test allows. A preconditioner that
  fails to build also falls back to MINRES. ``args["sparse_preconditioner_lazy"]=False``
  restores building on every evaluation the cache cannot serve. Outside training --
  ``set_hyperparameters`` and the posterior's solves -- nothing changes.
* ``args["random_logdet_error_atol"]`` sets an absolute accuracy target for the stochastic
  log-determinant, next to the relative ``random_logdet_error_rtol`` (default 0.01); with
  both given, the looser one applies.

* **The default trainer is now local optimization with restarts.** ``train()`` without a
  ``method`` runs ``local`` (L-BFGS-B) from ``n_restarts=5`` starting points -- the current
  hyperparameters and four random draws within the bounds -- and keeps the best. Under
  gp2Scale the default remains ``mcmc``. On GPs with 2, 9 and
  11 hyperparameters, with analytic and with finite-difference gradients, this predicted
  held-out data exactly as well as MCMC (test RMSE 0.0555-0.0563 for every method), 2-4x
  faster. The restarts are what make it reliable: a single local run stopped on a flat
  plateau in 17 of 20 trials on the 11-hyperparameter problem, with test errors 6-10x too
  large. Random starts are drawn log-uniformly for hyperparameters whose bounds are positive
  and span a decade, which brought those failures down to 7 of 20 per run, about 0.5% for
  all five. ``method='local'`` gains ``n_restarts`` as well; ``n_restarts=1`` restores the
  single run. **Default fits change:** they return the maximum-likelihood point instead of
  the MCMC posterior median, and ``mcmc_info`` is no longer filled. Pass ``method='mcmc'``
  for hyperparameter uncertainty.

* ``method='bo'`` now warns when it returns the hyperparameters it started from.
  Nothing beating the warm start is a legitimate answer, but it is indistinguishable
  from a run that silently did nothing, and a user who sees unchanged hyperparameters
  after an expensive training run has no way to tell which happened.

  The warning reports how many points were evaluated and why the run stopped, and says
  what to do about it. The usual cause is the ridge every marginal likelihood has, along
  which the signal variance and the length scales trade off together: a space-filling
  design cannot land on a curve of that shape, and an axis-aligned ARD surrogate reads
  every one-at-a-time probe along it as "this coordinate does not matter", so it cannot
  follow it either. Both failure modes worsen quickly with the hyperparameter count.
  ``method='local'`` and ``method='mcmc'`` follow such a ridge directly and are the
  better choice whenever the likelihood is cheap enough to evaluate many times.

* Synchronous ``train()`` no longer accepts hyperparameters that made the model worse.
  The new ``accept_only_if_improved`` (default ``True``) compares the log marginal
  likelihood before and after and, on a regression, restores the previous
  hyperparameters, returns them, and warns with both values. This closes a real gap for
  ``method='local'``, which took :py:func:`scipy.optimize.minimize`'s point regardless
  of its ``success`` flag, and covers ``hgdl``, ``adam`` and user callables alongside it.

  Deliberately narrow. ``global`` needs no guard, being elitist and started from the
  incumbent. ``mcmc`` returns a posterior median -- a summary, not an optimum -- and
  guarding fvGP's default method would quietly turn repeated ``train()`` calls into
  no-ops. ``bo`` returns a noise-aware recommendation that can be worse in observed
  value on purpose. A user-supplied ``objective_function`` is exempt because the
  marginal likelihood is then the wrong criterion, and asynchronous training is
  untouched. Where the log-determinant is a stochastic-Lanczos estimate the comparison
  is given a tolerance from ``log_likelihood_variance()``, so a noisy likelihood does
  not reject good proposals near the optimum. The check itself is free -- reading the
  likelihood with no argument uses the cached factorization -- and only a rejection
  costs anything.

* ``train(method='bo')`` trains the hyperparameters by Bayesian optimization, joining
  ``global``, ``local``, ``hgdl``, ``mcmc`` and ``adam``. It is the method for an
  outer marginal likelihood that is expensive, noisy, and effectively gradient-free --
  a distributed mBCG solve, where the log-determinant comes from stochastic Lanczos
  quadrature and the solve from truncated CG, so repeated evaluations at the same
  hyperparameters disagree.

  The surrogate is itself a small :py:class:`fvgp.GP`, deliberately fvGP rather than
  gpCAM: gpCAM depends on fvGP, so reaching for it here would make the dependency
  circular. The recursion bottoms out immediately -- the inner GP sees only the few
  dozen points the search evaluates, uses an ARD Matern-5/2 kernel, and is trained
  with ``method='local'``.

  Search happens in log space for the dimensions whose bounds are strictly positive
  and linearly elsewhere, since a hyperparameter such as a prior-mean coefficient may
  legitimately be negative. A least-squares quadratic mean absorbs the global bowl of
  the likelihood surface, the initial design is Sobol and includes the incoming
  hyperparameters as a warm start, and the acquisition is noisy expected improvement
  (the incumbent is itself noisy, so plain EI is ill-defined) maximized by multi-start
  L-BFGS-B. Note that ``max_iter`` here counts *objective evaluations*, since that is
  the expensive quantity.

  Configure through the new ``bo_args``. The most valuable key is ``noise_function``
  or ``noise_variance``: if the objective is a stochastic estimator whose own spread
  you can compute, supplying it beats spending scarce evaluations fitting a noise
  term. Results land in the new :py:attr:`fvgp.GP.bo_info`, which includes a
  curvature-based sensitivity ranking of the hyperparameters and a Laplace
  approximation of the theta-posterior -- both obtained with no further likelihood
  evaluations.

* The stochastic-Lanczos log-determinant now reports its own precision.
  :py:func:`fvgp.gp_lin_alg.calculate_random_logdet` takes an optional ``info_out``
  dict, filled with the variance of the estimate, the probe count, and the error
  bounds; the return type is unchanged for existing callers. The new
  ``log_likelihood_variance()`` on the marginal likelihood turns that into the variance
  of the (negative) log marginal likelihood, and ``train(method='bo')`` feeds it to the
  optimizer automatically. Users of the sparse modes therefore get a properly
  noise-aware search without having to characterize the estimator themselves. The probe
  count -- the fidelity dial, since its noise falls as 1/sqrt(t) while its cost grows as
  t -- is now settable through ``random_logdet_min_num_samples`` and
  ``random_logdet_max_num_samples``.

* Cached linear-algebra state is now invalidated by measuring the matrix rather than by
  counting steps. A preconditioner used to be reusable for a fixed
  ``sparse_preconditioner_refresh_interval`` number of calls, a control that knows
  nothing about whether K+V actually moved -- k tiny MCMC steps and one jump across the
  domain counted the same. Reuse, and the Krylov warm start alongside it, are now
  conditioned on the relative drift of a cheap O(nnz) fingerprint of K+V (trace and
  Frobenius norm), with the threshold ``sparse_preconditioner_max_matrix_drift``
  defaulting to 0.1. The refresh interval survives only as an optional hard cap and no
  longer has a default.

  The threshold is calibrated against how much benefit a preconditioner actually retains
  as the matrix moves: on a truncated CG solve it holds ~100% of the speed-up out to a
  drift of a few percent and fades past ~0.15. In hyperparameter terms that admits steps
  of several percent -- covering MCMC proposals and local optimizer steps -- while a
  doubling of the hyperparameters drifts 0.58 and a tenfold change 0.92, both refused.

* Krylov warm starts and preconditioner reuse are additionally restricted to
  ``method='mcmc'``; every other method runs with them off and the user's settings
  restored afterwards, with a warning if an explicit choice had to be overridden. Both
  carry state between likelihood evaluations, which is sound only when successive
  evaluations are close. Measured on a truncated CG solve, a warm start from nearby
  hyperparameters cuts the error 25x while one from distant hyperparameters is *worse
  than a cold start*, and a reused preconditioner is then worth no more than none at all.
  The cost is not the lost speed but the leftover residual, which makes the objective
  depend on the order the points were evaluated in -- a bias, and so exactly what a
  Bayesian optimizer's zero-mean noise model cannot absorb. Both settings already
  defaulted to the safe value, so this matters for users who tuned them for MCMC and then
  switched method.

* ``method='bo'`` is roughly 4x faster. The dominant cost was not the inner GP's
  training, which is only a few percent of a run, but the acquisition: it asks for
  ``variance_only=True`` at hundreds of candidates per iteration, and fvGP can only take
  that shortcut when the inverse is stored. In the default ``Chol`` mode it instead built
  the full (V x V) posterior covariance and kept only the diagonal -- a 512x512 matmul
  per call. The surrogate now uses ``linalg_mode='CholInv'``, which for a covariance over
  a few dozen points costs nothing and was worth 3.7x on its own. The acquisition's
  multi-start count also drops from 5 to 3, measured across two problems and eight seeds
  to match 5 and 8 exactly on solution quality while removing another 15-24%.

* The BO surrogate now uses analytic derivatives throughout. The acquisition is
  maximized with an exact gradient rather than scipy's finite differences, and the
  surrogate's own hyperparameter training gets an analytic ``kernel_function_grad`` and
  ``noise_function_grad`` instead of fvGP's finite-difference fallback (``_dkernel_dh``,
  a fixed 1e-8 step that rebuilds the covariance twice per hyperparameter). The
  hyperparameter gradient is 20-60x more accurate and 1.5-2x cheaper; on a real marginal
  likelihood the whole run is ~2.6x faster at indistinguishable quality.

  The expected-improvement gradient collapses to ``Phi(z) dmu/dx + phi(z) dsigma/dx`` --
  the chain-rule terms through ``z`` cancel identically -- and the Monte-Carlo incumbent
  enters only as two scalars, so nothing has to be differentiated through the sampling.

  One caveat worth stating: exact gradients maximize the acquisition *better*, which is
  not always better BO. On a deliberately rugged surface where the surrogate collapses
  (its learned noise absorbing the entire residual variance), the sharper search exploits
  that bad surrogate harder and does worse than the sloppier finite-difference one, whose
  failure to converge acted as accidental exploration. Marginal-likelihood surfaces, which
  is what this method exists for, are far smoother and show no such effect.

* ``method='bo'`` stops on its own once the answer stops moving, so ``max_iter`` is a
  cap rather than a target. Neither the best value found nor its location changing
  materially for ``patience`` consecutive iterations (default 10) ends the run; both
  conditions are required, since a flat stretch of values while the recommendation is
  still traveling means the search is exploring rather than converged. Improvement is
  judged against the observed spread, not the value, so the test stays meaningful for a
  marginal likelihood that may be large, negative or near zero. Tunable through
  ``patience``, ``f_rtol`` and ``x_tol``, and ``patience=0`` restores the old behavior of
  spending the whole budget. ``bo_info['stopping reason']`` reports which criterion
  ended the run.

  This matters because ``max_iter`` inherits ``GP.train``'s default of 10000, which for
  this method counts evaluations of an expensive objective. A smooth two-hyperparameter
  problem left at that default now converges in about 21 evaluations rather than running
  to the cap.

* ``train(info=True)`` now reports progress for every method, not just ``mcmc``. It was
  effectively a no-op elsewhere: ``mcmc`` printed, while the other methods reported
  through ``logger.debug`` and fvGP disables the loguru logger at import, so nothing
  reached the user. ``bo`` prints one line per objective evaluation -- the value reached,
  the best so far, and the expected improvement that selected the point -- plus the size
  of the initial design and the reason the run ended; ``local`` prints the objective each
  iteration; ``adam`` prints the objective and gradient norm every ten. ``global`` already
  worked, since ``disp=info`` reaches ``scipy``; ``hgdl`` still reports through its own
  logger.

  The cadence differs on purpose: a ``bo`` iteration is one full evaluation of an
  expensive objective, whereas ``adam``'s ``max_iter`` counts cheap optimizer steps and
  runs to thousands. The ``local`` report costs nothing extra -- naming the callback
  parameter ``intermediate_result`` makes ``scipy`` hand over an ``OptimizeResult`` whose
  objective value has already been computed.

* ``bo_args['log_scale']`` controls which hyperparameters are searched logarithmically.
  The default still guesses from the bounds -- log wherever both are strictly positive --
  because length scales, variances and noise are scale-like and a log makes the
  likelihood far more stationary in them. Positivity is only a proxy for that, though: a
  hyperparameter that is positive but enters the likelihood *additively*, such as a
  position in a non-stationary or Gibbs kernel, is hurt by it. On an objective quadratic
  in two such parameters over bounds [0.1, 100], the log turned a clean quadratic into a
  flat-then-explosive surface -- the worst case for a stationary surrogate -- and cost a
  median error of 0.42 against 0.00 searching linearly. Pass ``False``, ``True``, or a
  per-dimension sequence of booleans.

  There is deliberately no automatic warning for this. Whether a positive hyperparameter
  is scale-like cannot be read off its bounds, and the obvious proxy -- positive bounds
  spanning several decades -- fires on ``[1e-2, 1e1]`` length scales, the commonest
  correct usage.

* ``train(method='bo')`` now warns when it is being misapplied, since it degrades
  quietly rather than raising. Bayesian optimization is built for a handful of
  hyperparameters, which is what the default kernel gives; a user-supplied kernel, prior
  mean or noise function can produce a far longer vector -- a deep kernel runs to
  hundreds -- and the method falls apart there. On a smooth quadratic with a 60-evaluation
  budget, the friendliest surface there is, the distance to the known optimum goes 0.00 at
  2 hyperparameters, 0.67 at 5, 3.22 at 10, 5.20 at 20 and 15.03 at 40.

  Two checks, both before the expensive run starts: above roughly 20 hyperparameters
  (with a softer note past 10), and when the space-filling initial design would consume
  the whole budget, which leaves the run doing no Bayesian optimization at all and is
  otherwise silent. The design-size rule is shared with the optimizer through the new
  ``fvgp.gp_bo.default_initial_design_size`` so the warning cannot drift out of step with
  it.

* When no noise is known -- an exact linalg mode, or a user objective that cannot report
  its precision -- ``method='bo'`` learns a single homoscedastic noise level as an extra
  surrogate hyperparameter, with its lower bound acting as a nugget. A deterministic
  objective drives it to that bound and the surrogate interpolates. This is what makes
  ``bo`` usable with any objective rather than only with stochastic ones.

* ``method='bo'`` also runs asynchronously via ``train(asynchronous=True)``, like
  ``hgdl``, ``mcmc`` and ``adam``. Polling with ``get_latest()`` returns the best
  hyperparameters found so far, so the GP stays usable while the remaining expensive
  evaluations continue on a worker. Note that on completion the reported point
  switches from the best *observed* to the noise-aware recommendation, so the reported
  objective can tick up on the final poll.

* gp2Scale may now train with ``method='bo'`` instead of being forced to ``mcmc``,
  which is the point: its stochastic log-determinant is the regime BO is built for.
  gp2Scale training remains synchronous whatever the method, since it already owns the
  Dask client for the covariance.

* gp2Scale assembles every distributed covariance through one primitive, and lets you
  choose how the work is cut across the cluster. ``distributed_covariance`` in the new
  ``fvgp/gp2Scale_covariance.py`` serves the prior covariance, the blocks an append adds,
  and the posterior's cross-covariance; they differ only in whether the two point sets
  are the same. Previously the first two were near-duplicate functions and the posterior
  had no distributed path at all -- it evaluated ``k(x_data, x_pred)`` on the client as a
  single dense (N x n_pred) array, which is the one thing gp2Scale exists to avoid. That
  cross-covariance is now distributed and stays sparse, so ``posterior_mean`` never
  materializes it. ``posterior_covariance`` cannot escape a dense solve, since KV^-1 is
  dense whatever KV is, and instead chunks over prediction points to cap the intermediate
  at (N x chunk).

  The new ``gp2Scale_distribution`` chooses between ``"blockwise"`` -- the default and the
  historical behavior, mapping (row block, column block) pairs and scheduling only the
  upper triangle when symmetric, so the cluster does half the kernel evaluations -- and
  ``"rowwise"``, where each worker returns a finished CSR row strip. Row-wise moves the
  COO-to-CSR sort onto the workers and reduces host assembly to a concatenation with no
  global COO and no mirroring, at the cost of doubling the kernel evaluations, since
  symmetry cannot then be exploited. It is the choice when host assembly rather than
  kernel evaluation is the bottleneck. Measured at N=6000 on two workers with a
  dense-evaluated kernel, block-wise is still ahead (0.84 s against 1.28 s): row-wise
  earns its keep on host memory and assembly at scale, not on a small problem.

  Assembly is faster either way. The per-block mask that keeps the upper triangle of a
  diagonal block was a Python list comprehension over every nonzero -- 97.6 ms against
  0.34 ms vectorized, on 1.1M nonzeros, once per diagonal block per likelihood
  evaluation. Empty blocks are skipped instead of shipped, indices are int32 wherever the
  matrix allows, and a block and its mirror are written into a single preallocation
  rather than two ``np.hstack`` passes over everything.

* gp2Scale no longer shreds a thin covariance into near-empty tasks. Both distributions
  chunked the *row* axis by ``gp2Scale_batch_size`` however narrow the other axis was, so a
  posterior at 2 prediction points with a batch size of 10 became 1000 dask tasks of 20
  entries: 1.8 s for a 10 000 x 2 result that takes 0.83 ms in a single kernel call, a
  factor of 2171. Every append had the same shape -- ``k(x_old, x_new)`` with 5 new points
  is N x 5. Two things let it through: the posterior gated on ``len(x_data) > batch_size``,
  a *row count* that is true for any real dataset whatever the column count, and the append
  path had no gate at all.

  ``gp2Scale_batch_size`` is now read as the per-task RAM budget it already implies --
  ``B x B`` entries block-wise, ``N x B`` row-wise -- and that budget decides both whether
  to distribute and how to cut. Anything that fits in one task is computed in a single
  kernel call instead of being scheduled; ``k(x_new, x_new)`` and ``k(x_pred, x_pred)`` fall
  out of this automatically.

  Note that the two budgets are **not comparable numbers**: at ``B = 10000`` and N = 1e6
  they are 0.8 GB and 80 GB. The same setting can therefore leave a computation local under
  one distribution and distribute it under the other, which is deliberate -- each mode gets
  the memory its own user declared, and no single budget can serve both without
  over-committing one of them.

* Cross-covariances are always computed in strips, whatever ``gp2Scale_distribution`` says.
  The posterior's ``k(x_data, x_pred)`` and the ``k(x_old, x_new)`` block of an append are
  tall and thin, and blocking a tall thin matrix multiplies the task count without reducing
  per-task memory -- the long axis has to be traversed either way. The short axis is split
  into strips as wide as the budget allows, each task spanning the long axis: at N = 1e8
  with 8 prediction points and a strip width of 4, two tasks of 1e8 x 4.
  ``gp2Scale_distribution`` now governs only the symmetric case, the prior and
  ``k(x_new, x_new)``.

* ``gp2Scale_batch_size`` is a maximum with a remainder, not a target to divide around.
  It used to cut ``n`` into ``n // batch_size`` *equal* chunks, which made the setting a
  lower bound: 19 999 points at a batch size of 15 000 came out as one 19 999-wide chunk,
  a 3.2 GB dense block from a number that reads like a promise of 15 000. Every chunk is
  now exactly ``batch_size`` except the last along each axis -- 100 000 points at 15 000
  give six chunks of 15 000 and one of 10 000 -- so peak memory per worker follows the
  number the user set.

* ``gp2Scale_distribution="rowwise"`` is now genuinely row-wise: one kernel call per
  strip against *every* column, where it previously walked the strip in column chunks and
  so was block-wise work under a different task shape. ``gp2Scale_batch_size`` is the
  **strip width** in this mode, and that is documented now -- it was not before.

  Handing the kernel a whole row is the point of the mode. A support-aware kernel prunes
  an entire row in one neighbor search, and a kernel that vectorizes or offloads gets one
  large call instead of many small ones. Measured at N=6000 on two workers, this flips the
  comparison for the kernels the mode exists for: with the support-aware sparse Wendland,
  row-wise now beats block-wise (0.171 s against 0.193 s) despite doing twice the nominal
  work, where with a dense kernel block-wise still leads (0.85 s against 1.39 s).

  The cost is that a dense kernel materializes ``strip_width x N`` on the worker, so the
  strip width is what bounds worker memory -- 8 GB at N=100 000 and a 10 000-wide strip.
  Row-wise also produces ``N / strip_width`` tasks against block-wise's
  ``(N / batch_size)^2 / 2``, so it usually wants a smaller batch size on a large cluster.
  Both are now in the ``gp2Scale_batch_size`` docstring.

* A requested GPU engine is honored wherever that engine is used, and a request that
  cannot be met now says why instead of quietly computing on the CPU.
  ``args["GPU_engine"]`` accepts ``"torch"`` (or ``"pytorch"``) and ``"cupy"``, and
  ``gp_lin_alg.get_gpu_engine`` -- which every GPU path resolves through -- distinguishes
  the two failure modes a user has to fix differently: "cupy is not installed" against
  "pytorch is installed but exposes no usable CUDA or MPS device". ``kernels.py`` kept a
  second, private backend detector that took no ``args`` and so ignored the request
  entirely; it resolves through the same helper now, and the GPU Wendland kernels take an
  optional ``args`` so the choice reaches the dask workers.

* Preconditioner construction is logged and timed like the solvers it feeds. Every type
  reports ``"<type> preconditioner construction in progress ..."`` and a compute time
  carrying the problem size (``n``, ``K+V nnz``), so the cost can be judged against the
  solve it buys -- which is the actual question when tuning
  ``sparse_preconditioner_max_matrix_drift``. A *reused* preconditioner says so too,
  phrased with the same leading type name: without that line its missing construction
  time reads as a preconditioner that never ran, and one grep now shows the whole story
  of builds and reuses. Application cost is not broken out separately; it happens inside
  the CG/MINRES iterations and is already inside their reported time.

* fvGP supports Python 3.10 through 3.14, and CI tests all five. The obstacle was never
  the code but the ``~=`` dependency pins: ``scipy ~= 1.16.0`` requires Python >= 3.11
  and had no cp314 wheel, so no single pin can span the range. The dependencies are
  ranges now and pip resolves per interpreter -- 3.10 lands on scipy 1.13 / dask 2024.1
  through hgdl 2.2.3, while 3.11 and up get the 2025-era stack. ``pyamg`` and ``ilupp``
  moved to a ``preconditioners`` extra: ilupp publishes no Linux wheels at all and pyamg
  none for 3.14, so both build from source, and the suite skips the tests that need them
  rather than failing.

Bug fixes
~~~~~~~~~

* **The gradient of several GPs at once was the gradient of the first alone.** With 2-d
  ``y_data`` the log marginal likelihood is the average over the columns, but
  ``neg_log_likelihood_gradient`` differentiated only column 0 (its ``component=0``
  default), so ``local``, ``hgdl`` and ``adam`` training followed the wrong gradient --
  on a two-column example, -7.45 where the likelihood's slope was -1.13. The default is now
  ``component=None``, the average over all columns; an integer still selects one.

* **A failed preconditioner build was retried for the same matrix.** Constructing a
  ``sparseCGpre_ichol0`` gp2Scale GP built IC(0) in ``set_KV``, spent three minutes finding
  it broken, and then built it again for the identical K+V in the solve that follows; in
  training, every evaluation after the chain settled would have retried it too. A failed
  build is now remembered like a successful one is cached: while K+V stays within
  ``sparse_preconditioner_max_matrix_drift`` of the matrix it failed for, with the same
  settings, no build is attempted and the solve uses MINRES. The reason for the failure is
  also kept in ``Last_preconditioner_error`` now, which the cleanup used to erase.

* **A broken preconditioner made CG run on NaN, apparently forever.** An incomplete
  factorization can break down without raising: ``ilupp``'s IC(0) on a smooth covariance
  matrix (here ~470 strongly correlated neighbors per row) in random point order returns a
  factor that is NaN almost everywhere, and fvGP logged the build as a success. CG then
  produced NaN on every iteration, with no iteration cap -- scipy's default is 10 N, a
  million iterations at N = 100 000 -- which on a gp2Scale run looked like a stalled solve.
  Now a preconditioner containing NaN or inf counts as a failed build; any CG solve that
  fails -- not converged, or a non-finite iterate, caught at the first one -- is redone
  with unpreconditioned MINRES, with a warning; a ``sparseCGpre`` solve without a
  preconditioner uses MINRES, as training already did; and CG is capped at 5000 iterations,
  500 with a preconditioner -- a working one converges in tens -- unless
  ``sparse_cg_maxiter`` / ``sparse_krylov_maxiter`` says otherwise. (For 1-D data,
  sorting the points makes IC(0) the exact Cholesky factor: one CG iteration.)

* **The stochastic log-determinant ignored its accuracy target when negative.** imate stops
  sampling once its error is below ``max(error_atol, error_rtol * mean)`` -- the signed
  mean (still so in imate 0.29.11) -- so for a negative log-determinant, the common case,
  the 1% relative target was never met and every evaluation ran all 5000 probes. fvGP now
  passes imate only absolute targets, converting the relative one from a 10-probe pilot
  run. Negative log-determinants now stop at 1%: at N=8000, 65-99 probes and ~1.6 s instead
  of 5000 probes and 12-14 s per evaluation. The precision of the estimate now follows
  ``random_logdet_error_rtol`` as documented, so gp2Scale likelihoods are noisier than
  before for negative log-determinants; tighten the tolerance if MCMC decisions suffer.
* **Measured noise was added to unrelated prediction points.** With ``noise_variances``,
  the measured variances were recognized as "the data" by length alone, so whenever the
  number of prediction points equaled the number of data points,
  ``posterior_covariance(add_noise=True)`` -- and with it ``picp``, ``nlpd``, ``crps`` --
  added them to the prediction points position by position. They are now used only at the
  data points themselves (compared by content, or by identity for non-Euclidean inputs);
  elsewhere the noise is ``mean(noise_variances)``, exact for constant noise and an
  estimate, now with a warning, when the measured noise is heteroscedastic. A noise
  function returning neither a 1-d nor a 2-d array now raises instead of being silently
  dropped.
* ``train(method='hgdl')`` without a ``dask_client`` left the local Dask cluster HGDL
  starts for itself running after the optimization. fvGP now closes it, also when the
  optimization raises; a client passed in stays open.

* **The MCMC sampler behind ``train(method='mcmc')``, the default, has been fixed. Trained
  hyperparameters from ``method='mcmc'`` will change.** Convergence diagnostics on a
  10-hyperparameter GP found R-hat of 1.07-1.6, effective sample sizes of 18-110 and an
  acceptance rate of 0.63 against the sampler's own 0.234 target. The causes:

  - The proposal ignored the adapted step scale, so the acceptance-rate adaptation did
    nothing. It now proposes from ``N(x, sigma_m * prop_Sigma)``. On a correlated 10-D
    Gaussian, acceptance went from 0.68 to 0.23 and the minimum ESS from 197 to ~950.
  - The default stopping rule fired at random. It compared two noisy 100-step means
    of the log-likelihood with a tolerance of 1e-3, and it stopped stuck chains. It is
    replaced by a single-chain convergence heuristic: from 400 steps on, checked every
    100, the chain ends after two passing checks in a row, where every hyperparameter
    must have an effective sample size of at least 50 and a Geweke z-score below 2, and
    some proposal must have been accepted since the last check.
  - The proposal's covariance adapted toward the last 10 states only. Their spread
    measures the current step size, not the posterior, so a proposal that started with
    the wrong shape kept it. With hyperparameters whose posterior widths differed 65x
    (signal variance and length scale in the ``SingleTaskTest`` notebook), the chain
    needed 8500 steps. It now adapts toward the covariance of the whole chain so far, as
    in Haario et al.'s adaptive Metropolis.
  - Hyperparameters whose bounds are positive and span at least a decade -- variances,
    length scales -- are now sampled in log space (``mcmc_log_scale="auto"``), with the
    Jacobian included, so the posterior is the same. Their posteriors are skewed and
    curved, and a random walk in log space follows them about 4x more efficiently. With
    the two changes above, that notebook's chain stops after 1000-2100 steps instead of
    8500. ``mcmc_log_scale`` takes True, False or a per-hyperparameter mask; custom
    ``mcmc_prop_distrs`` turn the automatic choice off.
  - The trained hyperparameters were the median of the last 1% of the chain. They are now
    the median after a burn-in of half the chain (``mcmc_burn_in``).
  - ``mcmc_info["max x"]`` was the state one step before the best one: the ``x`` and
    ``f(x)`` traces were misaligned by one. Both now start at ``x0``.
  - The run time was quadratic in the chain length. 80 000 steps of the Gaussian above
    take 3 s.
  - The adaptation window used 9 of its 10 samples.

  New ``train()`` arguments: ``mcmc_burn_in`` (0.5), ``mcmc_break_condition``
  (``"default"``; ``None`` runs exactly ``max_iter`` steps, or pass a callable) and
  ``mcmc_seed``. ``mcmc_info`` gains ``"MAP x"`` (``"MAP"`` now includes the prior),
  ``"acceptance rate"`` and ``"burn in"``. New ``fvgp.gp_mcmc.ess`` and
  ``fvgp.gp_mcmc.split_rhat`` check convergence across several chains.

* Fixed the BO surrogate provoking fvGP's "Negative variances encountered" warning.
  The cause was the design, not the noise level as such: once the search converges it
  proposes points a whisker apart, and near-duplicate rows make K+V numerically
  singular, so the posterior variance -- a difference of nearly equal numbers -- tips
  below zero. Over 340 surrogate fits, 198 contained a pair of points closer than 1e-6
  in the unit cube, with a median closest separation of 5.6e-8. The nugget rises from
  1e-10 to 1e-7 of the residual scale, which clears the warning in every case tested;
  it is far below any noise a real objective would carry, and the recovered optimum is
  unchanged at every level tried.

  The worst offender was the path with a *declared* noise level, which applied no floor
  at all and so was less protected than the learned one. Reported noise is now floored
  by the same nugget: a stochastic estimator can legitimately report a variance far
  below what the conditioning of a duplicated design tolerates.

  This also interacts with the ``CholInv`` mode adopted for speed -- an explicit inverse
  is less accurate than a Cholesky solve on an ill-conditioned K+V, so part of the
  nugget is buying back the headroom that traded away.

* Multi-task ``posterior_covariance`` returned a scrambled ``"S"``. The flat
  product-space index is task-major (``k = point + Npts*task``), which is what
  ``cartesian_product`` builds and what the ``order='F'`` reshape of ``v`` assumes,
  but ``S`` was reshaped straight from ``(Npts*No, Npts*No)`` to
  ``(Npts, Npts, No, No)``. Those place values do not line up, so the point and task
  axes were interleaved. ``S[i, j, t, u]`` is now
  ``Cov(f(x_i, task_t), f(x_j, task_u))`` as intended, and the returned shape is
  unchanged, so only the previously-wrong values move.

  Nothing inside fvGP or gpCAM read the reshaped ``S`` -- ``gp_kl_div``,
  ``gp_relative_information_entropy`` and ``posterior_probability`` all use
  ``"S_flat"``, ``gp_mutual_information`` and ``gp_total_correlation`` build their own
  covariance, and gpCAM's acquisition functions use ``"S_flat"`` too. No information
  measure or acquisition function was affected; the scrambled array only ever reached
  a caller who asked for ``"S"`` directly. (The ``"S"`` returned by
  ``joint_gp_prior`` is a separate, flat, and correct array.)

* Every data update on a non-Euclidean GP raised ``AttributeError``. ``GPdata.update``
  asserted ``x_data_new.shape[1]`` on what is by definition a list, so evaluating the
  assertion's own condition threw before any update logic ran -- and only because
  assertions were enabled, which makes ``python -O`` the one way the feature worked. The
  same assertion also demanded a 2-d list of width ``index_set_dim``, contradicting
  ``__init__``, which accepts any list and sets ``index_set_dim`` to 1 regardless. Both
  documented forms were rejected: the flat single-task list the examples use, and the
  ``[point, task]`` pairs the fvGP index-set transform builds itself. A non-Euclidean
  point is an arbitrary object, so there is no dimensionality to check, and the assertion
  now checks only that it is a list.

  ``GPprior._update_prior`` separately rebuilt the full input set with ``np.vstack``,
  which cannot concatenate lists. It uses ``self.x_data``, already the appended set at
  that point, which is also one fewer array build on every Euclidean append.

* gp2Scale never worked on a non-Euclidean input space. ``client.scatter`` on a list
  scatters it *element-wise* and hands back a list of futures rather than one future for
  the point set, so the workers received something other than the data they meant to
  slice. Point sets are now scattered as a single object. Object-typed points are
  regression-tested across strings, lists, lists of differing length, tuples, dicts and
  custom classes -- a point that is itself a sequence is where numpy-based introspection
  of the input set goes wrong, silently for a uniform list and by raising for a ragged
  one.

* A four-argument, ``args``-taking kernel raised ``TypeError`` on the gp2Scale workers.
  The distributed workers called ``kernel(x1, x2, hps)`` unconditionally, while the
  signature is supported everywhere else in fvGP. The worker now dispatches on arity the
  same way ``GPprior.compute_covariances`` does.

* imate's GPU was gated on pytorch and cupy. imate ships its own CUDA backend and reaches
  a GPU through neither, so the check disabled a perfectly usable GPU on any machine
  where those two packages happen not to see one -- which is every machine with a
  CPU-only pytorch build. The stochastic log-determinant now asks imate itself, and says
  so when a GPU was requested and imate reports none.

* Importing imate silenced every subsequent warning, process-wide. imate calls
  ``logging.captureWarnings(True)`` on import, which redirects warnings to the
  ``py.warnings`` logger; that logger gets a ``NullHandler``, so they are discarded --
  not only fvGP's, but numpy's and scipy's too. fvGP imports imate on the first
  stochastic log-determinant, so every gp2Scale training run went quiet from that point
  on. The import now restores whatever ``showwarning`` was in place, and only if imate
  actually changed it, so a caller's own handler survives.

* ``fvGP.update_gp_data`` no longer accepts list-valued noise variances, a relic from
  before missing tasks were signalled with ``np.nan``. The index-set transform reads
  noise as ``noise_variances[j, i]``, which a list cannot do, so that branch could never
  have worked; it now fails at the argument check with a clear message instead.

Documentation
~~~~~~~~~~~~~

* ``posterior_covariance`` now documents its return keys -- the task-major flat
  indexing and the shapes of ``v(x)``/``S`` against ``v_flat``/``S_flat``. Previously
  the docstring said only ``Solution : dict``, which is much of why the layout above
  could be wrong without anyone noticing.

* The ``kernel_function`` docstrings in ``GP`` and ``fvGP`` now state what the default
  is under gp2Scale -- a compactly supported anisotropic Wendland kernel, chosen by
  ``compute_device`` -- and point at ``fvgp.kernels`` for those, their support-aware
  sparse variants, and the rest. They also no longer reference ``fvgp.GP.default_kernel``,
  which does not exist; the default is described for what it is, a stationary anisotropic
  Matern kernel of first-order differentiability with one length scale per input
  dimension.

Internal
~~~~~~~~

* ``sequential_linalg_state`` and its two setting constants moved from ``gp_bo`` to
  ``gp_kv``. They govern which linear-algebra state may persist between likelihood
  evaluations for *every* training method, so they never belonged with Bayesian
  optimization; ``gp_kv`` already owns the per-evaluation staleness checks they pair
  with. Import path only -- no behavior change.

* Test coverage of the package is 100% (224 tests), up from 80%. ``ggmp.py`` is omitted
  through a new ``[tool.coverage]`` section in ``pyproject.toml``, which is what
  ``CLAUDE.md`` already claimed was happening. Three groups of code had never been
  measured for structural reasons rather than neglect: the ``gp_actor`` classes and the
  gp2Scale worker functions only ever run on dask workers, where coverage is not
  collected, and are now driven in-process, which is a sharper test as well as a
  measurable one; ``gp_lin_alg``'s CPU-side error paths and message builders had no tests
  at all; and nothing had ever updated a non-Euclidean GP, which is how the bugs above
  survived. Seventeen ``# pragma: no cover`` markers cover what genuinely cannot run on a
  CPU-only runner -- GPU backends, branches unreachable behind an earlier assertion, and
  numerical breakdowns that cannot be forced deterministically -- each carrying its
  reason.
