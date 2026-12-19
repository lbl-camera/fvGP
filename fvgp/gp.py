import warnings
import weakref
import numpy as np
from loguru import logger
from distributed import Client
from scipy.stats import norm
from .gp_prior import GPprior
from .gp_data import GPdata
from .gp_marginal_likelihood import GPMarginalLikelihood
from .gp_likelihood import GPlikelihood
from .gp_training import GPtraining
from .gp_posterior import GPposterior
from .gp_kv import GPkv, sequential_linalg_state
from .kernels import CoregionalizationKernel, COREGIONALIZATION_MAX_OUTPUTS
import importlib
warnings.simplefilter("once", UserWarning)

# Tracks live GP instances per dask client (gp2Scale mode only).  Used to detect
# the case where a user creates a second GP on a client that still has a live GP,
# which triggers race conditions between the new init scatter and the pending
# `_dec_ref` callbacks from the previous GP's scatter activity.
_GP_INSTANCES_PER_CLIENT = weakref.WeakValueDictionary()

# TODO: also search below "TODO" 

class GP:
    """
    This class provides all the tools for single- and multi-task Gaussian Processes (GPs).
    This class allows full HPC distributed training via the ``hgdl`` package, large-scale sparse distributed GPs
    via ``gp2Scale`` and offers GPU support.
    

    V ... number of input points

    D ... input space dimensionality

    No ... number of outputs

    N ... arbitrary integers (N1, N2,...)


    The shape of ``y_data`` decides what is modeled: (V) or (V, 1) is a single-task GP;
    (V, No) with No > 1 is a multi-task GP, in one of three modes chosen with
    ``multi_task_mode`` (see there): ``'independent'`` (the default) for No tasks that share
    one GP's hyperparameters but are otherwise unrelated, ``'cartesian'`` for full multi-task
    learning with any kernel and missing outputs, and ``'kronecker'`` for data on a full grid
    with a separable kernel, scaling to millions of input-output pairs.

    The main logic of the ``'cartesian'`` mode is that any multi-task GP is just a single-task GP
    over a Cartesian product space of input and output space, as long as the kernel
    is flexible enough. This is the best
    way to give the user optimal control and power. At various instances, for example,
    prior-mean function, noise function, and kernel function definitions, you will
    see that the input ``x`` is defined over this combined space.
    For example, if your input space is a Euclidean 2d space and your output
    is labelled [0,1], the input to the mean, kernel, and noise functions might be

    x =

    [[0.2, 0.3,0],[0.9,0.6,0],

    [0.2, 0.3,1],[0.9,0.6,1]]

    This has to be understood and taken into account when customizing a multi-task GP.
    The data are also stored in this form: :py:attr:`x_data`, :py:attr:`y_data` and
    :py:attr:`noise_variances` are (V * No, D + 1), (V * No, 1) and (V * No), less the
    missing outputs. In the other modes they are stored as given. The examples will provide
    deeper insights.


    Parameters
    ----------
    x_data : np.ndarray or list
        The input point positions. Shape (V x D), where D is the :py:attr:`fvgp.GP.input_set_dim`.
        The index set dimension, :py:attr:`fvgp.GP.index_set_dim`, is D for a single-task GP
        and with ``multi_task_mode='independent'``, and D + 1 with ``'cartesian'`` and
        ``'kronecker'``: the output index is one more dimension.
        If dealing with non-Euclidean inputs
        x_data should be a list, not a numpy array.
        In this case, both the index set and the input space dim are set to 1.
    y_data : np.ndarray
        The values of the data points. Shape (V) or (V, 1) for a single-task GP, (V, No) for a
        multi-task GP (see ``multi_task_mode``). With ``multi_task_mode='cartesian'`` not every
        entry in ``x_data`` needs all its outputs: ``y_data`` may have np.nan as the
        corresponding entries.
    init_hyperparameters : np.ndarray, optional
        Vector of hyperparameters used to initiate the GP.
        The default is an array of ones with the right length for the anisotropic Matern
        kernel with automatic relevance determination (ARD); with ``multi_task_mode='cartesian'``
        the output direction is simply considered a separate dimension. If ``gp2Scale`` is
        enabled, the default kernel changes to the anisotropic Wendland kernel. With
        ``multi_task_mode='kronecker'`` and the default coregionalization kernel, the default is
        :py:meth:`fvgp.kernels.CoregionalizationKernel.default_hyperparameters`, drawn from the data.
        The full hyperparameter vector is passed to the kernel, mean, and noise callables,
        but the index ranges used by each callable are **disjoint and user-defined**.
        Each callable must only read the indices reserved for it. The gradient
        computation relies on this: when a hyperparameter index belongs to the mean
        function its kernel derivative is assumed zero, and vice versa.
    noise_variances : np.ndarray, optional
        A numpy array defining the uncertainties/noise in the
        ``y_data`` in form of a point-wise variance. Shape (V).
        Note: if no noise_variances are provided here, the noise_function
        callable will be used; if the callable is not provided, the noise variances
        will be set to ``abs(np.mean(y_data)) / 100.0``. If
        noise covariances are required (correlated noise), make use of the ``noise_function``.
        Only provide a noise function OR ``noise_variances``, not both.
        With ``multi_task_mode='cartesian'`` the shape is (V, No), one variance per observation,
        with np.nan where ``y_data`` has np.nan. With ``'independent'`` and ``'kronecker'`` it
        stays (V): one variance per input point, the same for every output.
    compute_device : str, optional
        One of ``cpu`` or ``gpu``, determines how linear algebra computations are executed. The default is ``cpu``.
        For ``gpu``, pytorch or cupy has to be installed manually. For advanced options see ``args``.
        If ``gp2Scale`` is enabled but no kernel is provided, the choice of the ``compute_device``
        will be particularly important. In that case, the default Wendland kernel will be computed on
        the cpu or the gpu which will significantly change the compute time depending on the compute
        architecture.
    kernel_function : Callable, optional
        A symmetric positive definite covariance function (a kernel)
        that calculates the covariance between
        data points. It is a function of the form k(x1,x2,hyperparameters, [args]).
        ``args`` is optional and is used to make :py:attr:`fvgp.GP.args` available.
        The input ``x1`` is a N1 x D array of positions, ``x2`` is a N2 x D
        array of positions (N1 x D+1 and N2 x D+1 with ``multi_task_mode='cartesian'``, the
        output index last), the hyperparameters argument
        is a 1d array of length D+1 for the default kernel and of a different
        length for user-defined kernels.
        The default is a stationary anisotropic Matern kernel of first-order
        differentiability, which performs automatic relevance determination (ARD)
        through one length scale per input dimension. With ``multi_task_mode='cartesian'`` the
        output direction is simply considered an additional dimension; this kernel should then
        only be used for tests and in the simplest of cases.
        If ``gp2Scale`` is enabled, the default changes to a compactly supported anisotropic
        Wendland kernel instead -- compact support is what makes the covariance matrix sparse.
        Which one is used depends on ``compute_device``:
        :py:func:`fvgp.kernels.wendland_anisotropic_gp2Scale_cpu` or
        :py:func:`fvgp.kernels.wendland_anisotropic_gp2Scale_gpu`.
        See :py:mod:`fvgp.kernels` for those, their support-aware sparse variants, and the
        other built-in kernels.
        The output is a matrix, an N1 x N2 numpy array.
        This callable receives the full hyperparameter vector but must only use
        the indices reserved for the kernel (disjoint from mean and noise indices).
        With ``multi_task_mode='kronecker'`` the kernel receives the inputs only and returns a list of
        factors instead, and so does its gradient; see ``multi_task_mode``.
    kernel_function_grad : Callable, optional
        A function that calculates the derivative of the ``kernel_function`` with respect to the hyperparameters.
        If provided, it will be used for local training (optimization) and can speed up the calculations.
        It accepts as input ``x1`` (a N1 x D array of positions),
        ``x2`` (a N2 x D array of positions; D+1 with ``multi_task_mode='cartesian'``) and
        ``hyperparameters`` (a 1d array of length D+1 for the default kernel).
        The default is an analytical gradient for the default kernel or a finite difference calculation otherwise.
        If ``gradient_per_direction`` is True, the function's input is x1, x2, hyperparameters (numpy array), and a direction (int).
        The output is a numpy array of shape (len(hps) x N).
        If ``gradient_per_direction`` is ``False``, the function's input is x1, x2, and hyperparameters.
        The output is a numpy array of shape (len(hyperparameters) x N1 x N2). See ``gradient_per_direction``.
    prior_mean_function : Callable, optional
        A function f(x, hyperparameters, [args]) that evaluates the prior mean at a set of input position.
        It accepts as input
        an array of positions (of shape N1 x D) and hyperparameters (a 1d array of length D+1 for the default kernel).
        Optionally, the third argument ``args`` can be defined.
        The return value is a 1d array of length N1. With ``multi_task_mode`` ``'independent'`` or
        ``'kronecker'`` it may instead be of shape (N1, No), one mean per output; a 1d mean is
        shared by all of them. Any other shape raises. With ``'cartesian'`` the positions are
        the (N1 x D+1) [x, output] points and the return value is 1d.
        If prior_mean_function is not provided, :py:meth:`fvgp.GP._default_mean_function` is used,
        which is each output's average of ``y_data``: shape (N1, No) with ``'independent'`` and
        ``'kronecker'``; with ``'cartesian'`` every (point, output) pair gets the average of its
        output (the overall average for an output without observations).
        This callable receives the full hyperparameter vector but must only use
        the indices reserved for the mean function (disjoint from kernel and noise indices).
    prior_mean_function_grad : Callable, optional
        A function that evaluates the gradient of the ``prior_mean_function`` at
        a set of input positions with respect to the hyperparameters.
        It accepts as input an array of positions (of size N1 x D) and hyperparameters
        (a 1d array of length D+1 for the default kernel).
        The return value is a 2d array of
        shape (len(hyperparameters) x N1), or (len(hyperparameters) x N1 x No) for a mean of shape
        (N1, No). If None is provided, either
        zeros are returned since the default mean function does not depend on hyperparameters,
        or a finite-difference approximation
        is used if ``prior_mean_function`` is provided.
    noise_function : Callable, optional
        The noise function is a callable f(x,hyperparameters, [args]) that returns the noise
        variances as a vector (1d np.ndarray) of len(x): fvGP models noise as diagonal.
        Correlated noise belongs in ``kernel_function``. Returning a matrix of shape
        (len(x), len(x)), dense or sparse, still works but is deprecated (FutureWarning), and
        ``linalg_mode="low_rank_<r>"`` rejects it.
        The third argument ``args`` is optional.
        The input ``x`` is a numpy array of shape (N x D), (N x D+1) [x, output] points with
        ``multi_task_mode='cartesian'``. With ``'independent'`` and ``'kronecker'`` it returns one
        variance per input point, the same for every output; Kronecker mode rejects matrix noise.
        The hyperparameter array is the same that is communicated to mean and kernel functions.
        Only provide a noise function OR a noise variance vector, not both.
        This callable receives the full hyperparameter vector but must only use
        the indices reserved for the noise function (disjoint from kernel and mean indices).
    noise_function_grad : Callable, optional
        A function that evaluates the gradient of the ``noise_function``
        at an input position with respect to the hyperparameters.
        It accepts as input an array of positions (of size N x D) and
        hyperparameters (a 1d array of length D+1 for the default kernel).
        The return value is a 2d np.ndarray of shape (len(hyperparameters) x N), the derivatives
        of the noise variances; with ``gradient_per_direction=True`` a 1d array of length N per
        direction. The matrix forms (len(hyperparameters) x N x N), or N x N per direction, are
        deprecated along with matrix-valued noise.
        If None is provided, either
        zeros are returned since the default noise function does not depend on
        hyperparameters, or, if ``noise_function`` is provided but no noise function gradient,
        a finite-difference approximation will be used.
        The same rules regarding ``gradient_per_direction`` as for the kernel definition apply here.
        That means the function will have an additional ``direction`` parameter.
    gp2Scale: bool, optional
        Turns on gp2Scale. This will distribute the covariance computations across multiple workers.
        This is an advanced feature for HPC GPs up to 10
        million data points. If gp2Scale is used, the default kernel is an anisotropic
        Wendland kernel which is compactly supported. There are a few
        things to consider (read on); this is an advanced option.
        If no kernel is provided, the ``compute_device`` option should be revisited.
        The default kernel will use the specified device to compute covariances.
        The default is False.
    gp2Scale_batch_size : int, optional
        How finely the covariance is cut up for distributed computing in gp2Scale.
        The default is 10000. It is a **maximum, not a target**: every chunk is exactly
        this size except the last along each axis, which carries the remainder -- 100000
        points at 15000 give six chunks of 15000 and one of 10000.

        What it sizes depends on ``gp2Scale_distribution``. For ``"blockwise"`` it is the
        side of a square block, so a worker evaluates
        ``gp2Scale_batch_size x gp2Scale_batch_size``. For ``"rowwise"`` it is the
        **strip width**: a worker evaluates ``gp2Scale_batch_size x N``, the whole row at
        once. With a dense kernel that allocation is what bounds worker memory, so pick
        it against the memory a worker has -- at N=100000 a strip width of 10000 is 8 GB
        in float64. Compactly supported kernels that return a sparse block
        (:py:func:`fvgp.kernels.wendland_anisotropic_gp2Scale_cpu_sparse`) never
        materialize it.

        Row-wise also produces far fewer tasks -- ``N / gp2Scale_batch_size`` against
        roughly ``(N / gp2Scale_batch_size)^2 / 2`` for block-wise -- so on a large
        cluster it usually wants a smaller value than block-wise would.

        These two meanings are **not comparable numbers**. At ``gp2Scale_batch_size=10000``
        and N=1e6, block-wise sanctions 0.8 GB per task and row-wise 80 GB, so the same
        setting can leave a computation local under one distribution and distribute it
        under the other. That is deliberate -- each mode gets the memory its own user
        actually declared.

        The budget also decides **whether to distribute at all**: anything that fits in one
        task is computed in a single kernel call instead, because scheduling costs more
        than the work. A 10 000 x 2 cross-covariance takes 0.83 ms directly against 1.8 s
        spread over 1000 dask tasks. That local call happens on the client, so it can hold
        up to one task's budget in client memory -- worth remembering under ``"rowwise"``,
        where the budget grows with N.

        Cross-covariances -- the posterior's ``k(x_data, x_pred)`` and the ``k(x_old,
        x_new)`` block of an append -- are **always cut into strips**, whatever
        ``gp2Scale_distribution`` says, with the strip width taken from the budget above.
        Blocking a tall thin matrix multiplies the task count without reducing per-task
        memory, since the long axis has to be traversed either way.
    gp2Scale_distribution : str, optional
        How the covariance computation is cut across the workers in gp2Scale.
        ``"blockwise"`` (default) sends (row block, column block) pairs and, for the
        symmetric prior covariance, schedules only the upper triangle, so the cluster
        performs half the kernel evaluations and the host mirrors the result.
        ``"rowwise"`` sends whole row strips -- one kernel call per strip against every
        column, ``gp2Scale_batch_size`` rows wide -- and has each worker return a
        finished sparse strip, so the assembly is a concatenation rather than a global
        re-sort on the host. Row-wise cannot exploit symmetry and so doubles the kernel evaluations, but
        it removes the host as a bottleneck and lowers its peak memory considerably; it is
        the better choice when assembly, not kernel evaluation, dominates the run time.
    dask_client : dask.distributed.Client, optional
        A dask client for gp2Scale, asynchronous training, and certain linear algebra operations.
        On HPC architecture, this client is provided by the job script. Please have a look at the examples.
        A local client is used as the default.
    linalg_mode : str, optional
        Controls the linear-algebra backend used to solve (K+V)x=b and compute log|K+V|.
        The default is ``None``, which selects ``"Chol"`` for standard GPs and automatically
        picks the best sparse mode for gp2Scale GPs.

        **Recommended for standard (non-gp2Scale) GPs:**

        * ``"Chol"`` *(default)* — Cholesky factorization; numerically stable and memory-efficient.
        * ``"CholInv"`` — Cholesky factorization, then explicitly stores the inverse; speeds up posterior
          covariance evaluation 3–10×. Avoid for datasets larger than ~5 000 points due to memory
          and numerical cost. Training always uses the Cholesky factor for stability.
        * ``"Inv"`` — computes and stores the explicit inverse directly (no Cholesky) even during training. Only suitable for
          very small datasets where posterior covariance is computed many times.

        **Specialized for gp2Scale (sparse covariance matrices):**

        * ``"sparseLU"`` — sparse LU factorization; good default for sparse systems up to ~50 000 points.
        * ``"sparseCG"`` — sparse conjugate-gradient iterative solver.
        * ``"sparseMINRES"`` — sparse MINRES iterative solver.
        * ``"sparseSolve"`` — direct sparse solve via scipy.
        * ``"low_rank_<r>"`` — for a kernel of known rank r (finite-feature kernels: linear,
          polynomial, truncated bases). K is computed as usual (dense, or sparse under gp2Scale)
          and factored by a rank-r pivoted Cholesky, K = L L^T, at O(N r^2). Solves then use
          the Woodbury identity and the log-determinant the matrix determinant lemma: both
          exact and deterministic, so under gp2Scale this replaces the stochastic
          log-determinant. The likelihood gradient's solves cost O(N^2 r) instead of O(N^3).
          Requires vector (diagonal), strictly positive noise. If K has a lower rank, the factor
          stops there and stays exact; if a higher one, a warning reports the trace left out,
          and the mode approximates K by its rank-r factor. Equivalent to ``"low_rank"`` with
          ``args["low_rank_rank"] = r``.
        * ``"sparseCGpre"`` — preconditioned conjugate-gradient. The preconditioner type
          is selected by ``args["sparse_preconditioner_type"]`` (default ``"ilu"``;
          also compiled incomplete Cholesky ``"ichol"``/``"ic"``/``"incomplete_cholesky"``,
          zero-fill ``"ichol0"``, legacy Python IC(0) ``"native_ic"``/``"native_ichol"``,
          ``"block_jacobi"``, ``"schwarz"``/``"additive_schwarz"``, or ``"amg"``
          (requires pyamg). The compiled IC options require the optional ``ilupp`` package.
        * ``"sparseMINRESpre"`` — preconditioned MINRES; same preconditioner choices.
          In both preconditioned modes, training builds a preconditioner only once it is
          likely to be reused (see ``args["sparse_preconditioner_lazy"]``): until the
          hyperparameters settle, and whenever building fails, a training evaluation is
          solved with unpreconditioned MINRES instead. A preconditioner containing NaN or
          inf -- an incomplete factorization can break down without raising -- counts as
          failed, and any CG solve that fails is redone with unpreconditioned MINRES. A
          failed build is not retried while K+V stays within
          ``sparse_preconditioner_max_matrix_drift`` of the matrix it failed for.
        * ``"sparseCGpre_<type>"`` / ``"sparseMINRESpre_<type>"`` — shortcut that sets
          ``args["sparse_preconditioner_type"]`` to ``<type>`` (e.g. ``"sparseCGpre_amg"``).

        **Preconditioner aliases (incomplete Cholesky):**

        The IC family has a compiled fast path and a pure-Python legacy path. The
        names in this list are the canonical backends that ``sparse_preconditioner_type``
        resolves to internally; the items after "aliases:" all map to the same backend.

        * ``"ichol"`` — thresholded incomplete Cholesky via the optional
          ``ilupp`` package (fast). **Aliases:** ``"ic"``, ``"incomplete_cholesky"``.
          Tunable through ``sparse_preconditioner_ichol_fill_in`` and
          ``sparse_preconditioner_ichol_threshold``.
        * ``"ichol0"`` — zero-fill incomplete Cholesky via ``ilupp`` (cheap to build,
          weaker as a preconditioner). No aliases.
        * ``"native_incomplete_cholesky"`` — pure-Python IC(0); slower, intended as
          a legacy/debugging fallback that always works without optional deps.
          **Aliases:** ``"native_ic"``, ``"native_ichol"``,
          ``"legacy_ic"``, ``"legacy_ichol"``,
          ``"legacy_incomplete_cholesky"``. (``"native_"`` and ``"legacy_"`` are
          interchangeable — "native" means built-in to fvGP, "legacy" reminds you
          this is the original pre-``ilupp`` path.)

        The two ``ilupp`` backends (``"ichol"``/``"ichol0"``) raise a clear
        ``ImportError`` with install instructions if ``ilupp`` is missing
        (``pip install ilupp``). All three IC backends honor the shared
        ``sparse_preconditioner_shift`` / ``_shift_growth`` / ``_shift_attempts``
        diagonal-shift-retry knobs (see the ``args`` section below).

        **Custom solver (any GP):**

        Pass an iterable of three callables ``[f_factor, f_solve, f_logdet]``:

        * ``f_factor(K)`` — receives the covariance matrix and returns a factorization object
          (or the matrix itself if no factorization is needed).
        * ``f_solve(obj, b)`` — solves the linear system and returns the solution vector.
        * ``f_logdet(obj)`` — returns the log-determinant as a scalar.
    gradient_per_direction : bool, optional
        Only of interest if the gradient and/or Hessian of the log marginal likelihood is/are used for the training.
        If True, components of the derivative of the log marginal likelihood are
        calculated sequentially, leading to a slow-down
        but much less RAM usage. If the derivative of the kernel (and noise function) with
        respect to the hyperparameters (kernel_function_grad) is
        going to be provided, it has to be tailored: for ``gradient_per_direction=True`` it should be
        of the form f(x, hyperparameters, direction)
        and return a 2d numpy array of shape len(x1) x len(x2).
        If ``gradient_per_direction=False``, the function should be of the form f(x, hyperparameters)
        and return a numpy array of shape
        H x len(x1) x len(x2), where H is the number of hyperparameters.
        CAUTION: This array will be stored and is very large.
    args: dict, optional
        Advanced options. Recognized keys are:

        Stochastic-Lanczos logdet (sparse modes):

        - "random_logdet_lanczos_degree" : int; default = 20
        - "random_logdet_error_rtol" : float; default = 0.01 — target error relative to
          |log|K+V||. Sampling stops once it is reached or at
          "random_logdet_max_num_samples", whichever comes first. The log marginal
          likelihood contains -1/2 log|K+V|, so 1% means a likelihood error of about
          0.005 * |log|K+V||.
        - "random_logdet_error_atol" : float; default = None — target absolute error of
          log|K+V|. If given alone it replaces the relative default; with both given, the
          looser of the two applies.
        - "random_logdet_verbose" : True/False; default = False
        - "random_logdet_print_info" : True/False; default = False
        - "random_logdet_lanczos_compute_device" : str; default = "cpu"/"gpu"
        - "random_logdet_min_num_samples" : int; default = 10 — fewest Hutchinson
          probes to draw
        - "random_logdet_max_num_samples" : int; default = 5000 — most to draw.
          The probe count is the fidelity dial of this estimator: its variance falls
          as 1/t while its cost grows as t, so it trades accuracy against compute.
          The variance actually achieved is reported by
          :py:meth:`fvgp.gp_marginal_likelihood.GPmarginalLikelihood.log_likelihood_variance`.
        - "random_logdet_fixed_probes" : int; default = None — use this many probes, the same
          ones at every evaluation, instead of drawing new ones until the error target is met
          (the error targets and the min/max above are then ignored). Most of the estimator's
          error is then common to all evaluations and cancels in likelihood differences, which
          is what MCMC decides on: recommended for ``train(method='mcmc')`` in the sparse
          modes, where fresh probes can make the acceptance test mostly noise. The error of a
          single likelihood value is no smaller, and the bias of too few Lanczos steps does not
          cancel: raise "random_logdet_lanczos_degree" if K+V is ill-conditioned. On GPUs, one
          device is used.
        - "random_logdet_seed" : int; default = 0 — selects the fixed probes. Repeating a run
          with another seed shows how much they matter.

        Sparse iterative solver tolerances and iteration limits:

        - "sparse_cg_tol" : float; default = 1e-5
        - "sparse_minres_tol" : float; default = 1e-5
        - "low_rank_rank" : int — the rank r for ``linalg_mode="low_rank"`` (set by
          ``"low_rank_<r>"``)
        - "low_rank_residual_tol" : float; default = 1e-8 — warn when the rank-r factor
          leaves out more than this fraction of trace(K)
        - "low_rank_tol" : float; default = 1e-12 — the factorization stops early, exact,
          once the remaining diagonal is below this fraction of max(diag(K))
        - "sparse_cg_maxiter" : int; default = 5000 for plain CG, 500 with a
          preconditioner (a working one converges in tens of iterations); None for
          scipy's default (10 N). A CG solve that does not converge within it, or produces
          a non-finite iterate (a broken preconditioner), is redone with unpreconditioned
          MINRES, with a warning.
        - "sparse_minres_maxiter" : int; default = None (use scipy default)
        - "sparse_krylov_maxiter" : int; default = None (applies to both if the
          solver-specific key is not set)
        - "sparse_block_krylov" : True/False; default = False — use a block CG
          variant when there are multiple RHS columns
        - "sparse_krylov_mode" : "single"/"block"; equivalent toggle
        - "sparse_krylov_block_size" : int — RHS block size for block CG

        Iterative-solver acceleration (``sparseCG``/``sparseMINRES`` and the
        ``*pre`` variants):

        - "sparse_krylov_warm_start" : True/False; default = False — feed the
          previous training iteration's ``KVinvY`` as ``x0`` to the next solve.
          Honored only for ``train(method='mcmc')``, whose steps are small enough for
          the previous solution to be a good guess, and only while K+V has not drifted
          (see ``sparse_preconditioner_max_matrix_drift``): a warm start from distant
          hyperparameters is worse than a cold one, and on a truncated solve it leaves
          an error that depends on which hyperparameters ran before it.
        - "sparse_preconditioner_type" : str; default = "ilu". One of "ilu",
          "ichol"/"ic"/"incomplete_cholesky", "ichol0", "native_ic"/"native_ichol",
          "block_jacobi", "schwarz"/"additive_schwarz", "amg" (requires pyamg)
        - "sparse_preconditioner_max_matrix_drift" : float; default = 0.1 — relative
          change in K+V, measured by trace and Frobenius norm, beyond which the cached
          preconditioner and any warm start are stale and rebuilt. This, rather than a
          count of reuses, is what decides reuse: a fixed count cannot tell many tiny
          MCMC steps from one jump across the domain.
        - "sparse_preconditioner_refresh_interval" : int; default = None (no cap) —
          optional hard cap on consecutive reuses, applied on top of the drift test
          above. ``set_KV`` always force-refreshes.
        - "sparse_preconditioner_lazy" : True/False; default = True — during training,
          build a new preconditioner only when it is likely to be reused (see
          "sparse_preconditioner_settle_steps"), and otherwise solve that evaluation with
          plain MINRES. Rebuilt for every evaluation, even a good preconditioner is slower
          than MINRES without one. False builds whenever the cached one is stale.
        - "sparse_preconditioner_settle_steps" : int; default = 3 — consecutive training
          evaluations, each within "sparse_preconditioner_max_matrix_drift" of the previous
          one, required before a new preconditioner is built. Separate from the drift test
          above, which compares K+V with the matrix the cached preconditioner was built for.
        - "sparse_preconditioner_block_size" : int — block size for block_jacobi
          and additive_schwarz partitions
        - "sparse_preconditioner_schwarz_overlap" : int — overlap layers for
          additive Schwarz
        - "sparse_preconditioner_drop_tol" / "sparse_preconditioner_fill_factor"
          — forwarded to scipy ``spilu`` for "ilu"
        - "sparse_preconditioner_ichol_fill_in" / "sparse_preconditioner_ichol_threshold"
          — forwarded to ``ilupp`` thresholded IC for "ichol"
        - "sparse_preconditioner_amg_*" — forwarded to pyamg
          (``max_levels``, ``max_coarse``, ``strength``, ``cycle``, etc.)
        - "sparse_preconditioner_shift" / "sparse_preconditioner_shift_growth" /
          "sparse_preconditioner_shift_attempts" — diagonal shift retry knobs
          (defaults: 0.0 / 10.0 / 5). Applies to "ichol" and "ichol0" (compiled),
          "native_ic"/"native_ichol" (legacy), "block_jacobi", and
          "additive_schwarz" when a local factorization encounters a non-PD pivot

        Practical sparse-solver guidance:

        - Keep compact-support covariance matrices genuinely sparse before using global
          factor-based preconditioners. If the kernel support is too broad, ILU/IC
          failures are usually memory/fill failures, not proof that Krylov solvers are bad.
        - Prefer ``sparseCGpre_*`` as the primary path for covariance systems, which are
          symmetric positive definite in the usual case. ``MINRES`` can be useful as a
          comparison, but it may need a stricter ``sparse_minres_tol`` to satisfy a raw
          relative residual check.
        - Sweep preconditioner parameters at the target scale. For ILU, ``drop_tol`` and
          ``fill_factor`` control a memory/solve-time tradeoff; a slightly more expressive
          factor can cost only marginally more to build but reduce solve time substantially.
        - Preconditioner reuse across nearby K+V updates is automatic and needs no tuning:
          the cached factor is kept until K+V has actually drifted past
          ``sparse_preconditioner_max_matrix_drift``. Reach for
          ``sparse_preconditioner_refresh_interval`` only to impose an extra hard cap.
        - During training a preconditioner is built lazily: while the hyperparameters
          still jump (an MCMC burn-in, or any method other than ``mcmc``, which cannot
          reuse one), evaluations are solved with unpreconditioned MINRES and nothing is
          built. Once ``sparse_preconditioner_settle_steps`` evaluations in a row stay
          close, one is built and reused for as long as the drift test allows.
          ``sparse_krylov_warm_start`` is a separate opt-in and is honored only for
          ``train(method='mcmc')``, whose steps are small enough for the previous solution
          to be a good starting guess; the other methods sample non-locally, where a warm
          start is worse than a cold one.

        Cholesky compute-device routing:

        - "Chol_factor_compute_device" : str; default = "cpu"/"gpu"
        - "update_Chol_factor_compute_device": str; default = "cpu"/"gpu"
        - "Chol_solve_compute_device" : str; default = "cpu"/"gpu"
        - "Chol_logdet_compute_device" : str; default = "cpu"/"gpu"

        GPU backend:

        - "GPU_engine" : "torch"/"cupy"; default = first available
        - "GPU_device" : str; e.g. "cuda:1" or "mps"
        - "GPU_device_index" : int — explicit CUDA device index

        Kronecker mode (``multi_task_mode='kronecker'``):

        - "kronecker_coregionalization_rank" : int; default = 1 — the rank of the default
          coregionalization kernel
        - "kronecker_coregionalization_max_outputs" : int; default = 500 — up to this many
          outputs the default kernel is the coregionalization kernel, above it the flat Matern

        All other keys will be stored and are available as part of the object instance and
        in kernel, mean, and noise functions.
    multi_task_mode : str, optional
        How the outputs of a multi-task GP, a ``y_data`` of shape (V, No) with No > 1, are
        modeled; a single-task GP ignores it. One of:

        ``'independent'`` (default) -- No GPs that share kernel, noise and hyperparameters but are
        otherwise unrelated: the outputs are No right-hand sides of one GP over the inputs,
        so only one V x V covariance is factored. ``y_data`` (V, No) is used as given, with no
        NaN, and the kernel, mean and noise functions receive the inputs only. The noise is one
        variance per input point, the same for every output (``noise_variances`` of shape
        (V)). The default mean is each output's average; a ``prior_mean_function`` may return
        (len(x),), shared, or (len(x), No), one mean per output. The likelihood is the average
        of the outputs' likelihoods, and so is its gradient. ``x_out`` in the posterior
        selects outputs by index; the outputs share one posterior covariance over the inputs
        and are uncorrelated, so ``"S"`` is block-diagonal in them (see Notes).

        ``'cartesian'`` -- full multi-task learning. Every (input, output) pair
        becomes one point of a single-task GP over the Cartesian product of input and output
        space, and the kernel, mean and noise functions see those points, with the output
        index as the last coordinate (see the class description). Any kernel, and missing
        outputs (NaN in ``y_data``), are allowed; the cost is that of a GP over V * No points.

        ``'kronecker'`` -- for data on a full grid -- every output observed at every input --
        with a separable kernel, K = K_x kron F_1 kron ... kron F_m. K is then never formed: each
        factor is eigendecomposed on its own, and the likelihood, its gradient and the posterior
        are exact at O(sum n_f^3) plus O(N sum n_f) per solve, N = V * No. This makes, e.g.,
        1000 inputs with a 100 x 100 image each (N = 1e7) tractable on one node, where K itself
        would be full rank and dense.

        * ``x_data`` and ``y_data`` (V, No) are given as always, but no Cartesian product of
          inputs and outputs is built, and ``y_data`` must not contain NaN.
        * The noise is one variance per input point, the same for every output, as for a GP
          with several right-hand sides: ``noise_variances`` has shape (V), and a
          ``noise_function`` returns a vector of len(x) (its gradient, as usual, one
          derivative per point). The default is a constant.
        * ``kernel_function(x1, x2, hyperparameters)`` receives the inputs only (N1 x D) and
          returns a list ``[K_x(x1, x2), F_1, ..., F_m]``: the input factor (N1 x N2), then the
          output factors, each square over its whole output axis, with sizes multiplying to No.
          Output o is the row-major index over the output axes, as in ``np.kron(F_1, F_2)``. The
          kernel creates the output geometry itself; for a 100 x 100 image (No = 10000),
          ``[K_x, K_rows, K_cols]`` with two 100 x 100 factors keeps every eigendecomposition
          small.
        * Without a kernel, the default is the coregionalization kernel
          :py:class:`fvgp.kernels.CoregionalizationKernel`, K_x kron B with B = W W^T + diag(kappa):
          a Matern kernel on the inputs (unit variance), and a learned covariance between the
          outputs, through ``rank`` latent processes shared by all outputs (W, No x rank) and
          one independent process per output (kappa). Its D + No * (rank + 1) hyperparameters
          are ``[length scales, W (row-major), kappa]``; their defaults and bounds come from the
          data, and its likelihood gradient is exact. ``args["kronecker_coregionalization_rank"]``
          sets the rank (default 1). Measured with 500 inputs, a likelihood evaluation plus
          its gradient takes 0.1 s at No = 100 and 1.2 s at No = 1000.
        * Above ``args["kronecker_coregionalization_max_outputs"]`` outputs (default 500),
          where B and the No * (rank + 1) hyperparameters cost more than they are worth, the
          default is instead a Matern kernel on the inputs times a Matern kernel on the flat
          output index 0 ... No-1, D + 2 hyperparameters, with a warning: it respects no
          output geometry but a 1-d sequence.
        * ``prior_mean_function`` receives the inputs only and returns an array of shape
          (len(x), No), or (len(x)) for a mean shared by all outputs.
        * ``x_out`` in the posterior selects outputs by index (0 ... No-1).
        * ``kernel_function_grad`` returns the factors' derivatives, per hyperparameter a list
          ``[dK_x, dF_1, ..., dF_m]``, with None (or zeros) for a factor that does not depend
          on it: a list of such lists over all hyperparameters, or with
          ``gradient_per_direction=True`` ``f(x1, x2, hyperparameters, direction)`` returning
          one. The likelihood gradient applies the product rule. Without it the factors are
          differentiated by finite differences, two kernel calls per hyperparameter.
        * ``linalg_mode`` is ignored, and ``gp2Scale`` cannot be combined with it.
        * Not supported: ``posterior_mean_grad``, ``posterior_covariance_grad``, the joint
          priors, and the entropy, mutual information and total correlation methods.


    Attributes
    ----------
    x_data : np.ndarray or list
        Datapoint positions, stored per ``multi_task_mode`` (see the class description).
    y_data : np.ndarray
        Datapoint values, 2-d: (V, 1), (V, No), or (V * No, 1) for ``'cartesian'``.
    noise_variances : np.ndarray
        Datapoint observation variances.
    output_num : int
        The number of outputs, No; 1 for a single-task GP.
    multi_task_mode : str or None
        The multi-task mode in use; None for a single-task GP.
    hyperparameters : np.ndarray
        Current hyperparameters in use.
    K : np.ndarray
        Current prior covariance matrix of the GP.
    m : np.ndarray
        Current prior mean vector.
    V : np.ndarray
        the noise covariance matrix or a vector.

    Notes
    -----
    **Posterior results.** The posterior and information methods return dicts whose keys
    and shapes are the same in every ``multi_task_mode``. V is the number of prediction
    points, n the number of requested outputs (``x_out``, all by default) and D the input
    dimension. The shape follows ``y_data``: a single-task result has no output axis, a
    multi-task result has one.

    * ``x``: ``x_pred`` as given. ``x_out``: the requested outputs -- output indices for
      ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'`` -- or
      None for a single-task GP, for which passing ``x_out`` raises.
    * ``m(x)``, ``v(x)``: (V), or (V, n), the value for x_i and output t at ``[i, t]``.
    * ``m(x)_flat``, ``v_flat``: (V), or (V * n), **task-major**: pair (i, t) at i + V * t.
    * ``S``: (V, V), or (V, V, n, n) with ``S[i, j, t, u]`` = Cov(f(x_i, t), f(x_j, u)).
      ``S_flat``: (V, V), or (V * n, V * n), task-major. Both are None with
      ``variance_only=True``, which never forms S.
    * ``dm/dx``, ``dv/dx``: (V, D), or (V, D, n); with a ``direction``, (V), or (V, n).
      ``dS/dx``: shaped like ``S`` with a ``direction``, else None. ``direction``: as passed.
    * The information methods return their quantity with ``x`` and ``x_out``, over the
      requested (point, output) pairs. Their ``comp_mean`` and ``comp_cov`` take the flat
      layout of ``m(x)_flat`` and ``S_flat``.

    ``'independent'`` outputs give exactly the results of a ``'cartesian'`` GP whose kernel
    is zero between different outputs: ``S`` is block-diagonal in the outputs, and the
    entropy, mutual information and total correlation add up over them.
    """

    def __init__(
        self,
        x_data,
        y_data,
        init_hyperparameters=None,
        noise_variances=None,
        compute_device="cpu",
        kernel_function=None,
        kernel_function_grad=None,
        noise_function=None,
        noise_function_grad=None,
        prior_mean_function=None,
        prior_mean_function_grad=None,
        gp2Scale=False,
        dask_client=None,
        gp2Scale_batch_size=10000,
        gp2Scale_distribution="blockwise",
        linalg_mode=None,
        gradient_per_direction=False,
        args=None,
        multi_task_mode="independent"
    ):

        assert isinstance(noise_variances, np.ndarray) or noise_variances is None, "wrong format in noise_variances"
        assert init_hyperparameters is None or isinstance(init_hyperparameters,
                                                          np.ndarray), "wrong init_hyperparameters"
        assert isinstance(compute_device, str), "wrong format in compute_device"
        assert callable(kernel_function) or kernel_function is None, "wrong format in kernel_function"
        assert callable(kernel_function_grad) or kernel_function_grad is None, "wrong format in kernel_function_grad"
        assert callable(noise_function) or noise_function is None, "wrong format in noise_function"
        assert callable(noise_function_grad) or noise_function_grad is None, "wrong format in noise_function"
        assert callable(prior_mean_function) or prior_mean_function is None, "wrong format in prior_mean_function"
        assert callable(prior_mean_function_grad) or prior_mean_function_grad is None, \
            "wrong format in prior_mean_function"
        assert len(x_data) == len(y_data), "x_data and y_data do not have the same lengths."

        if args is None: args = {}
        # one output is a single-task GP, whatever the mode (GPdata resolves it the same way)
        if multi_task_mode == "kronecker" and np.ndim(y_data) == 2 and y_data.shape[1] > 1:
            if gp2Scale:
                raise ValueError("multi_task_mode='kronecker' and gp2Scale=True cannot be combined: Kronecker "
                                 "mode never forms K, so there is nothing to distribute.")
            if linalg_mode is not None:
                warnings.warn(f"multi_task_mode='kronecker' brings its own linear algebra; "
                              f"linalg_mode={linalg_mode!r} is ignored.")
                linalg_mode = None
        # Check gp2Scale
        dask_client = self.initialize_gp2Scale_dask_client(gp2Scale, dask_client)

        # Race-condition guard: in gp2Scale mode, only one GP can be alive per dask
        # client.  Sharing a client between live GPs causes the new GP's init scatter
        # to race against the previous GP's pending `_dec_ref` callbacks, surfacing as
        # `FutureCancelledError` or `KeyError` from the scheduler.
        if gp2Scale and dask_client is not None:
            existing = _GP_INSTANCES_PER_CLIENT.get(dask_client.id)
            if existing is not None and existing is not self:
                raise Exception(
                    f"Another GP instance is already active on this dask client "
                    f"(client.id={dask_client.id!r}). Sharing a dask client between "
                    f"multiple live GPs in gp2Scale mode triggers race conditions "
                    f"in the scheduler's scatter reference counting.\n"
                    f"To reuse the same client for a sequence of GPs, destroy the "
                    f"previous one first:\n"
                    f"    import gc\n"
                    f"    del previous_gp\n"
                    f"    gc.collect()\n"
                    f"    client.run(lambda: None)  # flush pending releases\n"
                    f"Or use a fresh dask client per GP."
                )

        ########################################
        ###init data instance [tier 1]##########
        ########################################
        self.data = GPdata(x_data, y_data,
                           args=args,
                           noise_variances=noise_variances,
                           gradient_per_direction=gradient_per_direction,
                           gp2Scale=gp2Scale,
                           compute_device=compute_device,
                           dask_client=dask_client,
                           multi_task_mode=multi_task_mode)
        if self._kronecker and kernel_function is None and self._Euclidean:
            kernel_function = self._default_coregionalization_kernel(args)
            if kernel_function is not None and init_hyperparameters is None and \
                    prior_mean_function is None and noise_function is None:
                init_hyperparameters = kernel_function.default_hyperparameters(x_data, y_data)
            if kernel_function is not None and init_hyperparameters is not None and \
                    len(init_hyperparameters) < kernel_function.n_hyperparameters(self.input_set_dim):
                raise ValueError(
                    f"The default Kronecker kernel, the coregionalization kernel of rank "
                    f"{kernel_function.rank}, needs {kernel_function.n_hyperparameters(self.input_set_dim)} "
                    f"hyperparameters: [length scales (D), W (n_out * rank, row-major), kappa (n_out)], "
                    f"then any of the mean and noise functions. Got {len(init_hyperparameters)}.")
        hyperparameters = init_hyperparameters
        ########################################
        # prepare initial hyperparameters and bounds
        if self._Euclidean:
            if callable(kernel_function) or callable(prior_mean_function) or callable(noise_function):
                if init_hyperparameters is None: raise Exception(
                    "You have provided callables for kernel, mean, or noise functions but no "
                    "initial hyperparameters.")
            else:
                if init_hyperparameters is None:
                    hyperparameters = np.ones((self.index_set_dim + 1))
                    warnings.warn("Hyperparameters initialized to a vector of ones.")
        else:
            hyperparameters = init_hyperparameters

        # warn if they could not be prepared
        if hyperparameters is None:
            raise Exception("'init_hyperparameters' not provided and could not be calculated. Please provide them ")

        if compute_device == 'gpu':
            # A blanket check only: whether a *specific* engine request can be honored is
            # decided where that engine is actually used (gp_lin_alg.get_gpu_engine and
            # the GPU kernels), because not every GPU path goes through pytorch or cupy --
            # imate's stochastic log-determinant has its own CUDA backend.
            if not importlib.util.find_spec("torch") and not importlib.util.find_spec("cupy"):
                warnings.warn("You have specified the 'gpu' as your compute device. You need to install pytorch or cupy"
                              " manually for this to work.")

        ##########################################
        #######prepare training [tier 2]##########
        ##########################################
        self.trainer = GPtraining(self.data, hyperparameters)
        ########################################
        ###init prior instance [tier 3]#########
        ########################################
        self.prior = GPprior(self.data,
                             self.trainer,
                             kernel=kernel_function,
                             prior_mean_function=prior_mean_function,
                             kernel_grad=kernel_function_grad,
                             prior_mean_function_grad=prior_mean_function_grad,
                             gp2Scale_batch_size=gp2Scale_batch_size,
                             gp2Scale_distribution=gp2Scale_distribution,
                             )
        ########################################
        ###init likelihood instance [tier 3]####
        ########################################
        self.likelihood = GPlikelihood(self.data,
                                       self.trainer,
                                       noise_function=noise_function,
                                       noise_function_grad=noise_function_grad,
                                       )

        ##########################################
        #######prepare KV object [tier 4]#########
        ##########################################
        self.kv = GPkv(
            self.data,
            self.prior,
            self.likelihood,
            linalg_mode=linalg_mode,
        )
        ##########################################
        #######prepare marg. likelihood [tier 4]##
        ##########################################
        self.marginal_likelihood = GPMarginalLikelihood(
            self.data,
            self.prior,
            self.likelihood,
            self.trainer,
            self.kv)

        ##########################################
        #######prepare posterior [tier 4]#########
        ##########################################
        self.posterior = GPposterior(self.data,
                                     self.prior,
                                     self.trainer,
                                     self.kv,
                                     self.likelihood)

        # Register this instance for the cross-instance race-condition guard above.
        # Entry is removed automatically when self is garbage-collected.
        if gp2Scale and dask_client is not None:
            _GP_INSTANCES_PER_CLIENT[dask_client.id] = self

    #########PROPERTIES#########################################
    @property
    def x_data(self):
        return self.data.x_data

    @property
    def y_data(self):
        return self.data.y_data

    @property
    def noise_variances(self):
        return self.data.noise_variances

    @property
    def index_set_dim(self):
        return self.data.index_set_dim

    @property
    def output_num(self):
        return self.data.output_num

    @property
    def multi_task_mode(self):
        return self.data.multi_task

    @property
    def input_set_dim(self):
        return self.data.input_set_dim

    @property
    def mcmc_info(self):
        return self.trainer.mcmc_info

    @property
    def bo_info(self):
        """Diagnostics from the last synchronous ``method='bo'`` training run, or None.

        Keys: ``x``, ``f(x)``, ``trace x``, ``trace f(x)``, ``trace u``,
        ``n_evaluations``, ``ei history``, ``surrogate hyperparameters``,
        ``ard length scales``, ``sensitivity``, ``posterior covariance``,
        ``curvature``, ``log-transformed dimensions``, ``stopped early``, and the
        fitted ``surrogate`` GP itself.

        ``sensitivity`` and ``posterior covariance`` are the payoff of the run: a
        curvature-based ranking of which hyperparameters matter, and an approximate
        theta-posterior (Laplace at the mode, in the searched coordinates), both
        obtained without any further likelihood evaluations.
        """
        return self.trainer.bo_info

    @property
    def args(self):
        return self.data.args

    @args.setter
    def args(self, args):
        self.data.args = args

    @property
    def K(self):
        return self.prior.K

    @property
    def m(self):
        return self.prior.m

    @property
    def V(self):
        return self.likelihood.V

    @property
    def hyperparameters(self):
        return self.trainer.hyperparameters

    @property
    def gp2Scale(self):
        return self.data.gp2Scale
    
    @property
    def dask_client(self):
        return self.data.dask_client

    @property
    def _Euclidean(self):
        return self.data.Euclidean

    @property
    def _kronecker(self):
        return self.data.kronecker

    @property
    def _kernel(self):
        return self.prior.kernel

    @property
    def _batch_size(self):
        return self.prior.batch_size

    def _log_likelihood_variance(self):
        return self.marginal_likelihood.log_likelihood_variance()

    ###############################################################
    def set_args(self, new_args):
        """
        Use this function to change the arguments for the GP.

        Note
        ----
        New ``args`` do not invalidate cached state (``K``, ``m``, ``V``, factorizations,
        ``KVinvY``). If your ``kernel``, ``prior_mean_function``, or ``noise_function``
        consumes ``args``, the new values will only be picked up the next time those
        callables are invoked: a call to :py:meth:`set_hyperparameters`,
        :py:meth:`update_gp_data` with ``append=False``, a fresh :py:meth:`train`,
        or a posterior call with an explicit ``hyperparameters`` argument.
        For an explicit flush, call ``set_hyperparameters(self.hyperparameters)``.

        Parameters
        ----------
        new_args : dict
            The new advanced settings.
        """
        self.args = new_args

    ##################################################################################
    def set_hyperparameters(self, hps):
        """
        Function to set hyperparameters.


        Parameters
        ----------
        hps : np.ndarray
            A 1-d numpy array of hyperparameters.
        """
        assert isinstance(hps, np.ndarray), "wrong format in hyperparameters"
        assert np.ndim(hps) == 1, "wrong format in hyperparameters"
        self.trainer.hyperparameters = hps
        self.prior.update_state_hyperparameters()
        self.likelihood.update_state()
        self.kv.update_state_hyperparameters()

    def update_gp_data(
        self,
        x_new,
        y_new,
        noise_variances_new=None,
        append=True,
        rank_n_update=None
    ):
        """
        This function updates the data in the gp object instance.
        The data will only be overwritten if ``append=False``, otherwise
        the data will be appended. This is a change from earlier versions.
        Now, the default is not to overwrite the existing data.


        Parameters
        ----------
        x_new : np.ndarray or list
            The point positions. Shape (V x D), where D is the :py:attr:`fvgp.GP.input_set_dim`,
            in every mode: ``multi_task_mode='cartesian'`` transforms them, as at initialization.
            If dealing with non-Euclidean inputs
            ``x_new`` should be a list, not a numpy array.
        y_new : np.ndarray
            The values of the data points. Shape (V) or (V, 1) for a single-task GP, (V, No)
            with the No outputs of ``y_data`` for a multi-task GP; np.nan entries only with
            ``multi_task_mode='cartesian'``.
        noise_variances_new : np.ndarray, optional
            A numpy array defining the uncertainties in the data ``y_data`` in form of a point-wise variance.
            Shape (V); (V, No) with ``multi_task_mode='cartesian'``, np.nan where ``y_new`` is.
            Note: if no variances are provided here, the noise_covariance
            callable will be used; if the callable is not provided the noise variances
            will be set to ``abs(np.mean(y_data)) / 100.0``. If you provided a noise function at initialization,
            the ``noise_variances_new`` will be ignored.
        append : bool, optional
            Indication whether to append to or overwrite the existing dataset. Default=True.
            In the default case, data will be appended.
        rank_n_update : bool, optional
            Indicates whether the GP marginal likelihood should be rank-n updated or recomputed. The default
            is ``rank_n_update=append``, meaning if data is only appended, the rank_n_update will
            be performed.
        """
        assert isinstance(x_new, list) or isinstance(x_new, np.ndarray), "wrong format in x_new"
        assert isinstance(y_new, np.ndarray) and (np.ndim(y_new) == 1 or np.ndim(y_new) == 2), "wrong format in y_new"
        assert isinstance(noise_variances_new, np.ndarray) or noise_variances_new is None, \
            "wrong format in noise_variances_new"
        assert len(x_new) == len(y_new), "updated x and y do not have the same lengths."
        if rank_n_update is None: rank_n_update = append
        if not append and rank_n_update:
            warnings.warn("`rank_n_update=True` is invalid when `append=False` "
                          "(the previous factorization belongs to data that no longer "
                          "exists). Forcing `rank_n_update=False`.")
            rank_n_update = False
        # update data
        self.data.update(x_new, y_new, noise_variances_new, append=append)

        # update prior
        if append: self.prior.augment_state_data()
        else:self.prior.update_state_data()

        # update likelihood
        self.likelihood.update_state()

        # update kv state
        self.kv.update_state_data(rank_n_update)
        ##########################################

    def _default_coregionalization_kernel(self, args):
        """The Kronecker default kernel up to the output threshold; None above it (the flat Matern)."""
        if self.output_num > args.get("kronecker_coregionalization_max_outputs", COREGIONALIZATION_MAX_OUTPUTS):
            return None
        return CoregionalizationKernel(self.output_num, rank=args.get("kronecker_coregionalization_rank", 1))

    def _get_default_hyperparameter_bounds(self):
        """
        This function will create hyperparameter bounds for the default kernel based
        on the data only.


        Returns
        -------
        hyperparameter bounds for the default kernel : np.ndarray
        """
        if not self._Euclidean: raise Exception("Please provide custom hyperparameter bounds to "
                                               "the training in the non-Euclidean setting")
        # the coregionalization kernel knows its own layout
        kernel = self._kernel
        if isinstance(kernel, CoregionalizationKernel) and \
                len(self.hyperparameters) == kernel.n_hyperparameters(self.input_set_dim):
            return kernel.default_bounds(self.x_data, self.y_data)
        if len(self.hyperparameters) != self.index_set_dim + 1:
            raise Exception("Please provide custom hyperparameter_bounds when kernel, mean or noise"
                            " functions are customized")
        hyperparameter_bounds = np.zeros((self.index_set_dim + 1, 2))
        hyperparameter_bounds[0] = np.array([np.var(self.y_data) / 100., np.var(self.y_data) * 10.])
        for i in range(self.index_set_dim):
            # Kronecker mode: the last index dimension is the flat output index, not a column of x_data
            if self._kronecker and i == self.input_set_dim: range_xi = self.y_data.shape[1] - 1
            else: range_xi = np.max(self.x_data[:, i]) - np.min(self.x_data[:, i])
            hyperparameter_bounds[i + 1] = np.array([range_xi / 100., range_xi * 10.])
        assert isinstance(hyperparameter_bounds, np.ndarray) and np.ndim(hyperparameter_bounds) == 2, \
            "hyperparameter_bounds must be a 2-d np.ndarray"
        return hyperparameter_bounds

    ###################################################################################
    ###################################################################################
    ###################################################################################
    #################TRAINING##########################################################
    ###################################################################################
    def train(self,
              hyperparameter_bounds=None,
              objective_function=None,
              objective_function_gradient=None,
              objective_function_hessian=None,
              init_hyperparameters=None,
              method=None,
              pop_size=20,
              tolerance=0.0001,
              max_iter=10000,
              mcmc_prior=None,
              mcmc_prop_distrs="normal",
              mcmc_args={},
              mcmc_burn_in=0.5,
              mcmc_break_condition="default",
              mcmc_seed=None,
              mcmc_log_scale="auto",
              n_restarts=5,
              bo_args=None,
              local_optimizer="L-BFGS-B",
              global_optimizer="genetic",
              constraints=(),
              dask_client=None,
              info=False,
              asynchronous=False,
              accept_only_if_improved=True):

        """
        This function finds the maximum of the log marginal likelihood and therefore trains the GP (synchronously).
        This can be done on a remote cluster/computer by specifying the method to be ``hgdl`` and
        providing a dask client. Methods ``hgdl``, ``mcmc``, ``adam``, and ``bo`` can also be run
        asynchronously.
        The GP prior will automatically be updated with the new hyperparameters after the training or when
        the :py:meth:`update_hyperparameters` method is called.


        Parameters
        ----------
        hyperparameter_bounds : np.ndarray, optional
            A 2d numpy array of shape (N x 2), where N is the number of hyperparameters.
            The default means inferring the bounds from the communicated dataset.
            This only works for the default kernel.
        objective_function : callable, optional
            The function that will be MINIMIZED for training the GP. The form of the function is f(hyperparameters=hps)
            and returns a scalar. This function can be used to train via non-standard user-defined objectives.
            The default is the negative log marginal likelihood.
        objective_function_gradient : callable, optional
            The gradient of the function that will be MINIMIZED for training the GP.
            The form of the function is f(hyperparameters=hps)
            and returns a vector of len(hps). This function can be used to train
            via non-standard user-defined objectives.
            The default is the gradient of the negative log marginal likelihood.
        objective_function_hessian : callable, optional
            The Hessian of the function that will be MINIMIZED for training the GP.
            The form of the function is f(hyperparameters=hps)
            and returns a matrix of shape(len(hps),len(hps)). This function can be used to train
            via non-standard user-defined objectives.
            The default is the Hessian of the negative log marginal likelihood.
        init_hyperparameters : np.ndarray, optional
            Initial hyperparameters used as starting location for all optimizers.
            The default is a random draw from a uniform distribution within the ``hyperparameter_bounds``.
        method : str or Callable, optional
            The method used to train the hyperparameters.
            The options are ``global``, ``local``, ``hgdl``, ``mcmc``, ``adam``, ``bo``, and a callable.
            The callable gets a :py:class:`fvgp.GP` instance and has to return a 1d np.ndarray of hyperparameters.
            The default, None, is ``local`` -- a gradient-based optimization from ``n_restarts``
            starting points, keeping the best, also with ``asynchronous=True`` -- or ``mcmc``
            under gp2Scale. Use ``mcmc`` when the uncertainty of the hyperparameters is
            of interest, not just a point estimate.
            If method = ``mcmc``,
            the attribute :py:attr:`fvgp.GP.mcmc_info` is updated and contains convergence and distribution information
            (see :py:func:`fvgp.gp_mcmc.summarize`). The trained hyperparameters are the median of the chain
            after burn-in (``mcmc_burn_in``); the proposal adapts toward a 23% acceptance rate.
            For ``hgdl``, please provide a :py:class:`distributed.Client`.
            ``bo`` runs Bayesian optimization over the hyperparameters, using a small
            :py:class:`fvgp.GP` as its own surrogate. It is the method to reach for when the
            marginal likelihood is expensive, noisy, and effectively gradient-free -- for
            instance when the log-determinant comes from stochastic Lanczos quadrature and
            the solve from truncated CG, so that repeated evaluations of the same
            hyperparameters do not agree. Unlike the other methods it treats ``max_iter`` as a
            budget in *likelihood evaluations*, and it sets :py:attr:`fvgp.GP.bo_info`.
            Configure it through ``bo_args``.
        pop_size : int, optional
            A number of individuals used for any optimizer with a global component. Default = 20.
        n_restarts : int, optional
            For ``method='local'``: the number of starting points. The first is
            ``init_hyperparameters`` (or the current hyperparameters); the others are drawn at
            random within the bounds -- log-uniformly where the bounds are positive and span at
            least a decade, uniformly elsewhere -- and the best result is kept. Default 5. A
            single local run regularly stops on a poor plateau: on an 11-hyperparameter GP, 17
            of 20 runs from uniform random starts did, with test errors 6-10 times too large.
            ``n_restarts=1`` runs once from the starting point.
        tolerance : float, optional
            Used as termination criterion for local optimizers. Default = 0.0001.
        max_iter : int, optional
            Maximum number of iterations for global and local optimizers. Default = 10000.
            For ``method='mcmc'`` it is the maximum length of the chain, reached exactly with
            ``mcmc_break_condition=None``.
            For ``method='bo'`` this is instead a *cap* on the number of objective-function
            evaluations, including the initial design, because each one is an expensive
            likelihood. It is a ceiling rather than a target: the search stops on its own
            once the best value found and its location have both stopped moving, which
            typically takes a few dozen evaluations. See ``patience`` in ``bo_args``.
        mcmc_prior : callable, optional
            A function that defines the prior probability distribution for the MCMC sampler.
            The form of the function is f(x, bounds, args) and returns a scalar.
            The default is a uniform distribution within the ``hyperparameter_bounds``. The ``args`` are the same as the ``args`` of the GP instance.
        mcmc_prop_distrs : list of callables, optional
            A list of functions that define the proposal distributions for the MCMC sampler. 
            Each function should have the form f(x, para, obj) and return a vector of the same shape as x.
            See :py:class:`~fvgp.gp_mcmc.ProposalDistribution` in the documentation for more information.
        mcmc_args : dict, optional
            A dictionary of additional arguments for the MCMC sampler. The default is an empty dictionary.
        mcmc_burn_in : float, optional
            Fraction of the chain, from its start, left out of the summaries -- among them
            ``median(x)``, which becomes the trained hyperparameters. Default 0.5.
        mcmc_break_condition : str or callable or None, optional
            When the chain ends before ``max_iter``. The default, ``"default"``, is a
            single-chain convergence heuristic: from 400 states on, checked every 100, it ends
            the chain after two passing checks in a row -- every hyperparameter with an
            effective sample size of at least 50 and a Geweke z-score below 2 on the
            post-burn-in chain, and some proposal accepted since the last check. ``None``
            runs exactly ``max_iter`` steps; a callable gets the
            :py:class:`fvgp.gp_mcmc.gpMCMC` instance after every step and returns True to stop.
            To check convergence properly, run several chains and compare them with
            :py:func:`fvgp.gp_mcmc.split_rhat` and :py:func:`fvgp.gp_mcmc.ess`.
        mcmc_seed : int or np.random.Generator, optional
            Makes the MCMC reproducible. The default, None, uses the global ``np.random``.
        mcmc_log_scale : str or bool or np.ndarray, optional
            Which hyperparameters the MCMC samples in log space. The posterior is the same
            either way (the Jacobian is included), only the mixing speed differs. The default,
            ``"auto"``, logs a hyperparameter whose bounds are both positive and span at least
            a decade (upper/lower >= 10), and none when ``mcmc_prop_distrs`` are custom.
            Scale-like hyperparameters such as variances and length scales mix several times
            faster in log space; one that enters additively, such as a location, can mix
            slower, which is what the decade threshold guards against. True, False or a
            boolean mask override it.
        bo_args : dict, optional
            Settings for ``method='bo'``; ignored otherwise. Recognized keys:

            - ``noise_function`` : callable ``f(hps) -> float or None`` giving the *known*
              variance of the objective at that point, and ``noise_variance`` : a single
              float for the same thing when it is constant. **Neither is usually needed.**
              With the default objective the observation noise is supplied automatically:
              in the sparse modes the log-determinant is a stochastic-Lanczos estimate that
              reports its own precision, which is read straight off
              :py:meth:`fvgp.gp_marginal_likelihood.GPmarginalLikelihood.log_likelihood_variance`.
              Set these only to override that, or when passing a custom
              ``objective_function`` whose noise you can characterize. Returning ``None``
              means "unknown" and falls back to learning the level.
            - If no noise is known -- an exact linalg mode, or a user objective that cannot
              report its precision -- the surrogate **learns a single homoscedastic noise
              level** as an extra hyperparameter, whose lower bound doubles as a nugget. A
              deterministic objective simply drives it to that bound and the surrogate
              interpolates, so ``method='bo'`` is usable with any objective.
            - ``log_scale`` : which hyperparameters are searched in log space. The
              default guesses from the bounds -- log wherever both are strictly positive,
              linear otherwise -- because length scales, variances and noise are
              scale-like and a log makes the likelihood far more stationary in them.
              Positivity is only a proxy for that, though. A hyperparameter that is
              positive but enters the likelihood *additively* -- a position or center in
              a non-stationary or Gibbs kernel, a mixing weight, a correlation -- is hurt
              by the log, the more so the more decades its bounds span. Pass ``False`` to
              search everything linearly, ``True`` for everything logarithmically, or a
              per-dimension sequence of booleans. This is the setting to reach for when a
              custom kernel's hyperparameters are not all scale-like.
            - ``n_init`` : size of the space-filling (Sobol) initial design.
              Default ``2*(d+1)`` clipped into ``[5, 10*d]``, where ``d = len(hyperparameters)``.
            - ``patience`` : stop once the best value found, and where it was found, have
              both stopped changing for this many consecutive iterations. Default 10; set
              0 to disable and spend the whole budget. This is what makes ``max_iter`` a
              cap rather than a target -- a typical run converges in a few dozen
              evaluations regardless of the number given.
            - ``f_rtol`` : improvement below this fraction of the observed spread counts
              as no improvement. Default 1e-3. Judged against the spread rather than the
              value so it stays meaningful for a likelihood that may be large, negative
              or near zero.
            - ``x_tol`` : movement of the best point below this distance, in the unit cube
              the search works in, counts as no movement. Default 1e-3.
            - ``ei_tolerance`` : also stop once the expected improvement falls below this
              absolute value. Calibrate it to what changes the GP's predictions, not to
              likelihood digits that make no downstream difference. Default 0.0 (off, in
              favor of the ``patience`` test above).
            - ``refit_every`` : refit the surrogate every k evaluations. Default 1.
            - ``n_restarts``, ``n_raw`` : multi-start count and random pre-screen size for
              the acquisition optimizer. Defaults 3 and 512.
            - ``n_incumbent_samples`` : Monte-Carlo samples of the noisy incumbent used by
              the noisy-EI acquisition. Default 64.
            - ``surrogate_train_max_iter`` : L-BFGS-B iterations for the surrogate's own
              hyperparameters. Default 100.
            - ``seed`` : seed for the design and the acquisition sampling. Default 0.
        local_optimizer : str, optional
            Defining the local optimizer. Default = ``L-BFGS-B``, most :py:func:`scipy.optimize.minimize`
            functions are permissible.
        global_optimizer : str, optional
            Defining the global optimizer. Only applicable to ``hgdl``. Default = ``genetic``
        constraints : tuple of object instances, optional
            Equality and inequality constraints for the optimization.
            If the optimizer is ``hgdl``, see the hgdl documentation.
            If the optimizer is a ``scipy`` optimizer, see the scipy documentation.
        dask_client : distributed.client.Client, optional
            A Dask Distributed Client instance for asynchronous training. This can also be provided at initialization, but
            this will be used if not provided.
        info : bool, optional
            Print progress during training. The default is False. What gets printed
            depends on the method, because their iterations mean different things:

            - ``bo`` : one line per objective evaluation, giving the value reached, the
              best so far and the expected improvement that selected the point, plus the
              size of the initial design and the reason the run ended. Every evaluation
              is reported because each one is a full, expensive objective call.
            - ``mcmc`` : the likelihood every 10 updates.
            - ``adam`` : the objective and gradient norm every 10 iterations.
            - ``local`` : the objective at every iteration.
            - ``global`` : ``scipy``'s own ``differential_evolution`` progress line per
              step.
            - ``hgdl`` : one line per walker whose result is accepted as a new point,
              with the walkers finished out of the total, the number of points found and
              the current best point, plus a final line when the run ends.

            This prints. It is separate from the ``logger``, which fvGP disables at
            import (``logger.disable('fvgp')``) and which you can re-enable for the much
            more detailed debug stream, as described in the online documentation
            (separately for HGDL and fvgp if needed).
        asynchronous : bool, optional
            When True, submit the training job and return immediately with an optimizer
            proxy object. Supported for ``method='local'``, ``'hgdl'``, ``'mcmc'``, ``'adam'``,
            and ``'bo'``.
            Call ``get_latest()`` on the returned object to poll intermediate results,
            or call :py:meth:`update_hyperparameters` directly to apply them.
            ``local`` runs its ``n_restarts`` starts one after another in a background thread
            on a single worker (``hgdl`` is the variant that spreads local runs over the
            cluster); the polled state is the best point evaluated so far, over all starts.
            For ``bo`` the polled state is the best hyperparameters found so far, so the GP
            stays usable while the remaining expensive likelihood evaluations continue on a
            worker.
        accept_only_if_improved : bool, optional
            Keep the current hyperparameters when training returns worse ones. Default True.
            Applies to synchronous training with ``method`` in ``'local'``, ``'hgdl'``,
            ``'adam'``, or a user callable -- optimizers that can, and for ``'local'``
            routinely do, return a point worse than the one they started from, since a
            failed :py:func:`scipy.optimize.minimize` run is accepted regardless of its
            ``success`` flag. On rejection the GP is restored to its previous
            hyperparameters, those are returned, and a warning says by how much the
            proposal fell short.

            Deliberately inactive elsewhere. ``'global'`` needs no guard --
            ``differential_evolution`` is elitist and is given the incumbent as ``x0``.
            ``'mcmc'`` returns a posterior median, a summary rather than an optimum, and
            guarding fvGP's default method would quietly turn repeated ``train()`` calls
            into no-ops. ``'bo'`` returns a noise-aware recommendation that can be worse in
            observed value on purpose. A user-supplied ``objective_function`` is exempt too,
            because the marginal likelihood is then the wrong thing to judge by. Asynchronous
            training is unaffected; see :py:meth:`update_hyperparameters`.

        Returns
        -------
        optimized hyperparameters (only fyi, gp is already updated) : np.ndarray
        """
        # The default: local optimization with restarts -- measured, as accurate as MCMC on
        # held-out data and 2-4x faster -- synchronous or asynchronous, except under gp2Scale,
        # whose stochastic log-determinant needs a method that tolerates noise.
        if method is None:
            method = "mcmc" if self.gp2Scale else "local"

        #gp2Scale checks
        # This must stay ahead of the method checks below: gp2Scale already owns the Dask
        # client to distribute the covariance, so handing the same client an optimizer
        # actor would contend for the workers doing the linear algebra. It applies to
        # `bo` as much as to the rest -- gp2Scale trains synchronously, whatever the method.
        if self.gp2Scale and asynchronous:
            asynchronous = False
            warnings.warn(f"gp2Scale does not allow asynchronous training (method=`{method}`)! "
                          "`asynchronous` set to False.")
        # `bo` is allowed here alongside `mcmc`: gp2Scale's stochastic log-determinant and
        # truncated solve are precisely the expensive, noisy, gradient-free regime that
        # Bayesian optimization of the hyperparameters is meant for, so forcing it to MCMC
        # would rule the method out exactly where it is most useful.
        if self.gp2Scale and method not in ('mcmc', 'bo'):  # pragma: no cover
            warnings.warn("gp2Scale enabled. Method switched to MCMC!")
            method = 'mcmc'

        #async checks
        _async_methods = {"local", "hgdl", "mcmc", "adam", "bo"}
        if asynchronous and method not in _async_methods:  # pragma: no cover
            warnings.warn(f"Asynchronous execution is not supported for method=`{method}`. "
                          f"Supported async methods: {sorted(_async_methods)}. `asynchronous` set to False.")
            asynchronous = False

        if method in _async_methods and asynchronous and dask_client is None:
            dask_client = self.dask_client
            if dask_client is None: raise Exception("Please provide a dask_client for asynchronous training")   # pragma: no cover
        
        #hyperparameter bounds and init checks
        if hyperparameter_bounds is None:
            hyperparameter_bounds = self._get_default_hyperparameter_bounds()
            warnings.warn("Default hyperparameter_bounds initialized because none were provided. "
                          "This will fail for custom kernel,"
                          " mean, or noise functions")
        if init_hyperparameters is None:
            if out_of_bounds(self.hyperparameters, hyperparameter_bounds):
                init_hyperparameters = np.random.uniform(low=hyperparameter_bounds[:, 0],
                                                         high=hyperparameter_bounds[:, 1],
                                                         size=len(hyperparameter_bounds))
            else:
                init_hyperparameters = self.hyperparameters
        else:
            if out_of_bounds(init_hyperparameters, hyperparameter_bounds):
                warnings.warn("Your init_hyperparameters are out of bounds. They will be over-written")
                init_hyperparameters = np.random.uniform(low=hyperparameter_bounds[:, 0],
                                                         high=hyperparameter_bounds[:, 1],
                                                         size=len(hyperparameter_bounds))

        #objective function checks
        user_provided_obj = objective_function is not None
        if method == 'mcmc':
            if user_provided_obj:
                warnings.warn("MCMC always optimizes the log marginal likelihood; "
                              "the user-defined objective_function is ignored.")
            objective_function = self.marginal_likelihood.log_likelihood
            assert 0. <= mcmc_burn_in < 1., "mcmc_burn_in must be a fraction in [0, 1)"
            assert mcmc_break_condition is None or mcmc_break_condition == "default" or \
                callable(mcmc_break_condition), "mcmc_break_condition must be None, 'default' or a callable"
        elif objective_function is None:
            objective_function = self.marginal_likelihood.neg_log_likelihood
        if user_provided_obj and objective_function_gradient is None and method in ('local', 'hgdl'):
            raise Exception("A gradient (and Hessian) of the objective function must be provided "
                            "for method='local' or method='hgdl'.")
        if objective_function_gradient is None:
            objective_function_gradient = self.marginal_likelihood.neg_log_likelihood_gradient
        if objective_function_hessian is None:
            objective_function_hessian = self.marginal_likelihood.neg_log_likelihood_hessian

        # For `bo`, hand the optimizer the likelihood's own precision when it has one.
        # In the sparse modes the log-determinant is a stochastic-Lanczos estimate, so
        # the marginal likelihood really is a noisy observation and imate already reports
        # how noisy. Feeding that in beats spending scarce evaluations fitting a noise
        # term, and it means the user does not have to characterize the estimator by hand.
        # This is safe to read after the fact: the BO loop queries the noise immediately
        # after evaluating the objective at that point, so it describes that evaluation.
        # Exact modes return None, which the optimizer reads as "unknown" and responds to
        # by learning a single noise level instead.
        if method == "bo" and not user_provided_obj:
            bo_args = dict(bo_args or {})
            if "noise_function" not in bo_args and "noise_variance" not in bo_args:
                _ml = self.marginal_likelihood

                def _estimator_noise(hps, _ml=_ml):
                    return _ml.log_likelihood_variance()

                bo_args["noise_function"] = _estimator_noise

        if method == "bo":
            self._warn_about_bo_suitability(hyperparameter_bounds, max_iter, bo_args)

        logger.debug("objective function: {}", objective_function)
        logger.debug("method: {}", method)

        # Warm starts and preconditioner reuse are only sound when successive
        # evaluations are close, which is true for mcmc and nothing else here.
        # Guard only the methods that can actually hand back a worse point than they were
        # given. See the `accept_only_if_improved` docstring entry for why the others are
        # left alone. Reading the likelihood here is free -- with no argument it reports the
        # cached KVinvY/logdet_KV of the hyperparameters already in force.
        guarded = (accept_only_if_improved and not asynchronous and not user_provided_obj and
                   (callable(method) or method in ("local", "hgdl", "adam")))
        incumbent = self.hyperparameters.copy() if guarded else None
        ll_incumbent = self.log_likelihood() if guarded else None

        if not asynchronous:
          with sequential_linalg_state(self.args, method):
            hyperparameters = self.trainer.train(
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                objective_function_hessian=objective_function_hessian,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                # a training callable gets the GP, as documented, not the trainer
                method=(lambda trainer: method(self)) if callable(method) else method,
                pop_size=pop_size,
                tolerance=tolerance,
                max_iter=max_iter,
                mcmc_prior=mcmc_prior,
                mcmc_prop_distrs=mcmc_prop_distrs,
                mcmc_args=mcmc_args,
                mcmc_burn_in=mcmc_burn_in,
                mcmc_break_condition=mcmc_break_condition,
                mcmc_seed=mcmc_seed,
                mcmc_log_scale=mcmc_log_scale,
                n_restarts=n_restarts,
                bo_args=bo_args,
                local_optimizer=local_optimizer,
                global_optimizer=global_optimizer,
                constraints=constraints,
                dask_client=dask_client,
                info=info)
            self.set_hyperparameters(hyperparameters)
            if guarded:
                hyperparameters = self._reject_if_not_improved(
                    method, hyperparameters, incumbent, ll_incumbent)
            return hyperparameters
        else:
          # in force while the objective is serialized, since that freezes the
          # settings the worker will use
          with sequential_linalg_state(self.args, method):
            opt_obj = self.trainer.train_async(
                dask_client,
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                objective_function_hessian=objective_function_hessian,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                method=method,
                pop_size=pop_size,
                tolerance=tolerance,
                max_iter=max_iter,
                mcmc_prior=mcmc_prior,
                mcmc_prop_distrs=mcmc_prop_distrs,
                mcmc_args=mcmc_args,
                mcmc_burn_in=mcmc_burn_in,
                mcmc_break_condition=mcmc_break_condition,
                mcmc_seed=mcmc_seed,
                mcmc_log_scale=mcmc_log_scale,
                n_restarts=n_restarts,
                bo_args=bo_args,
                local_optimizer=local_optimizer,
                global_optimizer=global_optimizer,
                constraints=constraints,
                info=info,
            )
            return opt_obj

    ##################################################################################
    def _reject_if_not_improved(self, method, hyperparameters, incumbent, ll_incumbent):
        """Roll back to `incumbent` when training moved the likelihood the wrong way.

        Called with the trained hyperparameters already in force, so `log_likelihood()`
        reads their cached factorization rather than recomputing one. Only the rollback
        costs anything: one further `set_hyperparameters`.
        """
        ll_new = self.log_likelihood()
        # In the sparse modes the log-determinant is a stochastic-Lanczos estimate, so the
        # likelihood is a noisy observation and a strict `<` near the optimum would reject
        # good proposals about as often as bad ones. Both evaluations carry that noise;
        # the variance of the difference is taken as twice the one we can measure, which
        # is the reading for the point currently in force. Exact modes report None and the
        # comparison stays strict.
        variance = self._log_likelihood_variance()
        tolerance = 0.0 if variance is None else 3.0 * np.sqrt(2.0 * variance)
        if ll_new >= ll_incumbent - tolerance:
            return hyperparameters
        warnings.warn(
            f"Training with method=`{method}` returned hyperparameters with a lower log "
            f"marginal likelihood ({ll_new} vs. {ll_incumbent}); they were rejected and the "
            "previous hyperparameters kept. Pass `accept_only_if_improved=False` to "
            "accept them anyway.")
        self.set_hyperparameters(incumbent)
        return incumbent

    ##################################################################################
    @staticmethod
    def _warn_about_bo_suitability(hyperparameter_bounds, max_iter, bo_args):
        """Flag the ways ``method='bo'`` quietly stops working, before the run starts.

        Bayesian optimization is built for a handful of hyperparameters, which is what
        the default kernel gives (a signal variance plus one length scale per input
        dimension). A user-supplied kernel, prior mean or noise function can produce a
        far longer hyperparameter vector -- a deep kernel runs to hundreds -- and the
        method degrades badly there without complaining. Measured on a smooth quadratic,
        the friendliest possible surface, with a budget of 60 evaluations:

            dim   2  ->  distance to optimum 0.00
            dim   5  ->  0.67
            dim  10  ->  3.22
            dim  20  ->  5.20     (the polynomial mean can no longer be fitted)
            dim  40  ->  15.03    (no Bayesian optimization happens at all)

        None of this raises, so it is worth saying out loud.
        """
        from .gp_bo import default_initial_design_size

        n_hps = len(hyperparameter_bounds)
        n_init = int((bo_args or {}).get("n_init", default_initial_design_size(n_hps, max_iter)))
        n_init = max(2, min(n_init, max_iter))

        # No warning about a large max_iter: for this method it is a cap on an expensive
        # objective, not a target, and the search stops on its own once the answer stops
        # moving (see `patience` in bo_args). Inheriting GP.train's 10000 is therefore
        # harmless -- typical runs converge in a few dozen evaluations.

        # the design swallowing the budget is the quiet one: the run completes, returns
        # hyperparameters, and never fits a surrogate at all
        if n_init >= max_iter:
            warnings.warn(
                f"method='bo' has a budget of {max_iter} evaluations but its space-filling "
                f"initial design alone needs {n_init} for {n_hps} hyperparameters, so the "
                f"entire budget goes to that design and no Bayesian optimization is "
                f"performed -- this is random search. Raise max_iter well above {n_init}, "
                f"or lower bo_args['n_init'].")

        # Deliberately no warning about the log transform. It is applied wherever the
        # bounds are strictly positive, which is right for scale-like hyperparameters and
        # wrong for positive ones that enter additively -- but the bounds alone cannot
        # tell those apart. A check on "positive and spanning several decades" fires on
        # [1e-2, 1e1] length-scale bounds, the single most common correct usage, and a
        # warning that cries wolf on correct usage is worse than none. The override lives
        # in bo_args['log_scale'] and is documented there and on the module.

        if n_hps > 20:
            warnings.warn(
                f"method='bo' is being asked to tune {n_hps} hyperparameters. Bayesian "
                f"optimization is intended for a handful up to roughly 20; beyond that the "
                f"surrogate cannot model the likelihood from the few dozen evaluations a "
                f"budget allows, and the result degrades without any error being raised. A "
                f"long hyperparameter vector usually means a custom kernel, prior mean or "
                f"noise function -- a deep kernel especially. Consider 'mcmc' or 'global', "
                f"or reduce the number of trained hyperparameters.")
        elif n_hps > 10:
            warnings.warn(
                f"method='bo' is being asked to tune {n_hps} hyperparameters, which is at "
                f"the edge of what it does well. Expect a noticeably less precise optimum "
                f"than at 2-5, and give it a correspondingly larger max_iter.")

    ##################################################################################
    def stop_training(self, opt_obj):
        """
        Function to stop an asynchronous ``hgdl`` training.
        This leaves the :py:class:`distributed.client.Client` alive.

        Parameters
        ----------
        opt_obj : object instance
            Object returned by ``train(asynchronous=True)``.
        """
        self.trainer.stop_training(opt_obj)

    ###################################################################################
    def kill_client(self, opt_obj):
        """
        Function to kill an asynchronous training client. This shuts down the
        associated :py:class:`distributed.client.Client`.

        Parameters
        ----------
        opt_obj : object instance
            Object returned by ``train(asynchronous=True)``.
        """
        self.trainer.kill_client(opt_obj)

    ##################################################################################
    def update_hyperparameters(self, opt_obj):
        """
        Function to update the Gaussian Process hyperparameters if an asynchronous training is running.

        Parameters
        ----------
        opt_obj : object instance
            Object created by :py:meth:`train(asynchronous=True)`.

        Returns
        -------
        hyperparameters : np.ndarray
            The latest hyperparameter vector pulled from the running optimizer.
        """

        hps = self.trainer.update_hyperparameters(opt_obj)
        self.set_hyperparameters(hps)
        return hps

    ##################################################################################
    def get_hyperparameters(self):
        """
        Get the current hyperparameters.

        .. deprecated::
            Use the :py:attr:`hyperparameters` property instead.

        Returns
        -------
        hyperparameters : np.ndarray
        """
        warnings.warn('`get_hyperparameters()` is deprecated. Please use `hyperparameters`',
                      DeprecationWarning, stacklevel=2)
        return self.hyperparameters

    ##################################################################################
    def get_prior_pdf(self):
        """
        Return the current GP prior covariance matrix and mean vector.

        Returns
        -------
        prior : dict
            Keys: ``"prior covariance (K)"`` (ndarray) and ``"prior mean"`` (ndarray).
        """

        return {"prior covariance (K)": self.prior.K,
                "prior mean": self.prior.m}

    def log_likelihood(self, hyperparameters=None):
        """
        Function that computes the marginal log-likelihood


        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.


        Returns
        -------
        log_likelihood : float
            Log marginal likelihood of the data.
        """
        if hyperparameters is not None:
            assert isinstance(hyperparameters, np.ndarray), "wrong format in hyperparameters"
            assert np.ndim(hyperparameters) == 1, "wrong format in hyperparameters"
        return self.marginal_likelihood.log_likelihood(hyperparameters=hyperparameters)

    def neg_log_likelihood_gradient(self, hyperparameters=None, component=None):
        """
        Function that computes the gradient of the marginal log-likelihood.

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.
        component : int, optional
            In case many GPs are computed in parallel (2-d ``y_data``), the one whose
            likelihood is differentiated. The default, None, differentiates the likelihood
            itself, the average over all of them.

        Returns
        -------
        gradient : np.ndarray
            Gradient of the negative log marginal likelihood, shape (N,).
        """
        return self.marginal_likelihood.neg_log_likelihood_gradient(hyperparameters=hyperparameters, component=component)

    def test_log_likelihood_gradient(self, hyperparameters, epsilon=1e-6):
        """
        Function to test your gradient of the log-likelihood and therefore of the kernel function.

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).

        Returns
        -------
        fd_gradient : np.ndarray
            Finite-difference gradient of the log-likelihood, shape (N,).
        analytical_gradient : np.ndarray
            Analytical gradient of the log-likelihood, shape (N,).
        """
        assert isinstance(hyperparameters, np.ndarray), "wrong format in hyperparameters"
        assert np.ndim(hyperparameters) == 1, "wrong format in hyperparameters"
        return self.marginal_likelihood.test_log_likelihood_gradient(hyperparameters, epsilon=epsilon)

    ##################################################################################
    ##################################################################################
    ##################################################################################
    ##################################################################################
    ##################################################################################
    def posterior_mean(self, x_pred, hyperparameters=None, x_out=None):
        """
        This function calculates the posterior mean for a set of input points.

        Parameters
        ----------
        x_pred : np.ndarray or list
            A numpy array of shape (V x D), interpreted as an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        hyperparameters : np.ndarray, optional
            A numpy array of the correct size depending on the kernel. This is optional in case the posterior mean
            has to be computed with given hyperparameters, which is, for instance, the case if the posterior mean is
            a constraint during training. The default is None which means the initialized or trained hyperparameters
            are used.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``m(x)``, ``m(x)_flat``; shapes in the class Notes.
        """
        return self.posterior.posterior_mean(x_pred, hyperparameters=hyperparameters, x_out=x_out)

    def posterior_mean_grad(self, x_pred, hyperparameters=None, x_out=None, direction=None, component=None):
        """
        This function calculates the gradient of the posterior mean for a set of input points.

        Parameters
        ----------
        x_pred : np.ndarray or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        hyperparameters : np.ndarray, optional
            A numpy array of the correct size depending on the kernel. This is optional in case the posterior mean
            has to be computed with given hyperparameters, which is, for instance, the case if the posterior mean is
            a constraint during training. The default is None which means the initialized or trained hyperparameters
            are used.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        direction : int, optional
            Direction of derivative, If None (default) the whole gradient will be computed.
        component : int, optional
            Deprecated, removed in 5.0.0: the gradient covers every requested output; for
            ``'independent'`` outputs ``component`` means ``x_out=[component]``.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``direction``, ``dm/dx``; shapes in the class Notes.
        """
        return self.posterior.posterior_mean_grad(x_pred, hyperparameters=hyperparameters,
                                                  x_out=x_out, direction=direction, component=component)

    ###########################################################################
    def posterior_covariance(self, x_pred, x_out=None, variance_only=False, add_noise=False):
        """
        Function to compute the posterior covariance.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        variance_only : bool, optional
            If True only the posterior variances are computed, never the covariance matrix, and
            ``S`` and ``S_flat`` are None. Default = False.
        add_noise : bool, optional
            If True the noise variances will be added to the posterior variances. Default = False.
            With a ``noise_function`` that is its value at ``x_pred``. With measured ``noise_variances``
            it is the measured variance at the data points themselves and ``mean(noise_variances)``
            anywhere else; the mean is exact for constant noise and an estimate (with a warning) otherwise.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``v(x)``, ``S``, ``S_flat``, ``v_flat``; shapes in the
            class Notes. For a multi-task GP ``v(x)[i, t]`` is the variance of f(x_i, t) and
            ``S[i, j, t, u]`` is Cov(f(x_i, t), f(x_j, u)); the flat arrays are task-major,
            pair (i, t) at i + V * t.
        """
        return self.posterior.posterior_covariance(x_pred, x_out=x_out, variance_only=variance_only,
                                                   add_noise=add_noise)

    def posterior_covariance_grad(self, x_pred, x_out=None, direction=None):
        """
        Function to compute the gradient of the posterior covariance.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        direction : int, optional
            Direction of derivative, If None (default) the whole gradient will be computed.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``direction``, ``dv/dx``, ``dS/dx`` (None without a
            ``direction``); shapes in the class Notes.
        """
        return self.posterior.posterior_covariance_grad(x_pred, x_out=x_out, direction=direction)

    ###########################################################################
    def joint_gp_prior(self, x_pred, x_out=None):
        """
        Function to compute the joint prior over f (at measured locations) and f_pred at x_pred.

        Parameters
        ----------
        x_pred : np.ndarray or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``K``, ``k``, ``kappa``, ``prior mean``, ``S``: the
            joint prior of the data and the requested (point, output) pairs, data first, both
            task-major.
        """
        return self.posterior.joint_gp_prior(x_pred, x_out=x_out)

    ###########################################################################
    def joint_gp_prior_grad(self, x_pred, direction, x_out=None):
        """
        Function to compute the gradient of the data-informed prior.

        Parameters
        ------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        direction : int
            Direction of derivative.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``K``, ``dk/dx``, ``d kappa/dx``, ``d prior mean/x``,
            ``dS/dx``, laid out as in :py:meth:`joint_gp_prior`.
        """
        return self.posterior.joint_gp_prior_grad(x_pred, direction, x_out=x_out)

    ###########################################################################
    def gp_entropy(self, x_pred, x_out=None):
        """
        Function to compute the entropy of the gp prior probability distribution.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``entropy`` (float).
        """
        return self.posterior.gp_entropy(x_pred, x_out=x_out)

    ###########################################################################
    def gp_entropy_grad(self, x_pred, direction, x_out=None):
        """
        Function to compute the gradient of entropy of the prior in a given direction.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        direction : int
            Direction of the derivative.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``direction``, ``dH/dx`` (float).
        """
        return self.posterior.gp_entropy_grad(x_pred, direction, x_out=x_out)

    ###########################################################################
    def gp_kl_div(self, x_pred, comp_mean, comp_cov, x_out=None):
        """
        Function to compute the kl divergence of a posterior at given points
        and a given normal distribution.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        comp_mean : np.ndarray
            Comparison mean vector for KL divergence, in the layout of ``m(x)_flat``: (V), or (V * n).
        comp_cov : np.ndarray
            Comparison covariance matrix for KL divergence, in the layout of ``S_flat``.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``gp posterior mean``, ``gp posterior covariance``,
            ``given mean``, ``given covariance``, ``kl-div``.
        """
        return self.posterior.gp_kl_div(x_pred, comp_mean, comp_cov, x_out=x_out)

    ###########################################################################
    def gp_mutual_information(self, x_pred, x_out=None, add_noise=False):
        """
        Function to calculate the mutual information between
        the random variables f(x_data) and f(x_pred).
        The mutual information is always positive, as it is a KL divergence, and is bounded
        from below by 0. The maxima are expected at the data points. Zero is expected far from the
        data support.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the prior over the prediction points. Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``mutual information``.
        """
        return self.posterior.gp_mutual_information(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def gp_total_correlation(self, x_pred, x_out=None, add_noise=False):
        """
        Function to calculate the interaction information between
        the random variables f(x_data) and f(x_pred). This is the mutual information
        of each f(x_pred) with f(x_data). It is also called the Multi-information.
        It is best used when several prediction points are supposed to be mutually aware.
        The total correlation is always positive, as it is a KL divergence, and is bounded
        from below by 0. The maxima are expected at the data points. Zero is expected far from the
        data support.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the prior over the prediction points. Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``total correlation``: the total correlation between
            prediction points, as a collective.
        """
        return self.posterior.gp_total_correlation(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def gp_relative_information_entropy(self, x_pred, x_out=None, add_noise=False):
        """
        Function to compute the KL divergence and therefore the relative information entropy
        of the prior distribution defined over predicted function values and the posterior distribution.
        The value is a reflection of how much information is predicted to be gained
        through observing a set of data points at x_pred.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the posterior covariance. Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``RIE``: the relative information entropy of the
            prediction points, as a collective.
        """
        return self.posterior.gp_relative_information_entropy(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def gp_relative_information_entropy_set(self, x_pred, x_out=None, add_noise=False):
        """
        Function to compute the KL divergence and therefore the relative information entropy
        of the prior distribution over predicted function values and the posterior distribution.
        The value is a reflection of how much information is predicted to be gained
        through observing each data point in x_pred separately, not all
        at once as in :py:meth:`gp_relative_information_entropy`.


        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the posterior covariance. Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``RIE`` (V): the relative information entropy of each
            prediction point, not as a collective.
        """
        return self.posterior.gp_relative_information_entropy_set(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def posterior_probability(self, x_pred, comp_mean, comp_cov, x_out=None):
        """
        Function to compute probability of a probabilistic quantity of interest,
        given the GP posterior at given points.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        comp_mean: np.ndarray
            A vector of mean values, in the layout of ``m(x)_flat``: (V), or (V * n).
        comp_cov: np.ndarray
            Covariance matrix, in the layout of ``S_flat``.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP, all by default: output indices for
            ``'independent'`` and ``'kronecker'``, output coordinates for ``'cartesian'``.
            Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``mu``, ``covariance``, ``probability``: the probability
            of a probabilistic quantity of interest, given the GP posterior at the given points.
        """
        return self.posterior.posterior_probability(x_pred, comp_mean, comp_cov, x_out=x_out)

    ####################################################################################
    ####################################################################################
    #######################VALIDATION###################################################
    ####################################################################################
    @staticmethod
    def _crps_s(x, mu, sigma):
        res = abs(sigma * ((1. / np.sqrt(np.pi))
                           - 2. * norm.pdf((x - mu) / sigma)
                           - (((x - mu) / sigma) * (2. * norm.cdf((x - mu) / sigma) - 1.))))
        return np.mean(res), np.sqrt(np.var(res))

    def crps(self, x_test, y_test):
        """
        This function calculates the continuous rank probability score.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as  an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        CRPS, standard dev. of CRPS : (float, float)
        """

        mean = self.posterior_mean(x_test)["m(x)"]
        sigma = np.sqrt(self.posterior_covariance(x_test)["v(x)"])
        assert mean.shape == sigma.shape == y_test.shape, \
            f"crps: shape mismatch mean={mean.shape} sigma={sigma.shape} y_test={y_test.shape}"
        r = self._crps_s(y_test, mean, sigma)
        return r

    def rmse(self, x_test, y_test):  # correct, tested
        """
        This function calculates the root mean squared error.
        Note that in the multi-task setting the user should perform their
        input point transformation beforehand.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as  an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        RMSE : float
        """

        v1 = y_test
        v2 = self.posterior_mean(x_test)["m(x)"]
        assert v1.shape == v2.shape, f"rmse: y_test shape {v1.shape} != posterior mean shape {v2.shape}"
        return np.sqrt(np.sum((v1 - v2) ** 2) / v1.size)

    def nrmse(self, x_test, y_test):
        """
        This function calculates the normalized root mean squared error.
        Note that in the multi-task setting the user should perform their
        input point transformation beforehand.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as  an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        NRMSE : float
        """

        return self.rmse(x_test, y_test) / (np.max(y_test) - np.min(y_test))

    def nlpd(self, x_test, y_test):  # correct, tested
        """
        This function calculates the Negative log predictive density.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as  an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        NLPD : float
        """

        mean = self.posterior_mean(x_test)["m(x)"]
        v = self.posterior_covariance(x_test)["v(x)"]

        assert mean.shape == v.shape == y_test.shape, \
            f"nlpd: shape mismatch mean={mean.shape} v={v.shape} y_test={y_test.shape}"

        term1 = 0.5 * np.log(2 * np.pi * v)
        term2 = 0.5 * ((y_test - mean) ** 2) / v
        nlpd = np.mean(term1 + term2)
        return nlpd

    def r2(self, x_test, y_test):
        """
        This function calculates the R2 prediction score.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as  an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        R2 : float
        """
        y_pred_mean = self.posterior_mean(x_test)["m(x)"]
        assert y_pred_mean.shape == y_test.shape, \
            f"r2: y_test shape {y_test.shape} != posterior mean shape {y_pred_mean.shape}"
        ss_res = np.sum((y_test - y_pred_mean) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        return 1. - ss_res / ss_tot

    def picp(self, x_test, y_true, interval=0.95):
        """
        Computes the Prediction Interval Coverage Probability (PICP)
        for a Gaussian Process posterior.

        Parameters
        ----------
        x_test : array-like, shape (N,dim)
        y_true : array-like, shape (N,)
            True values of the target variable.
        interval : float, optional
            Confidence interval (default 0.95 for 95% intervals).

        Returns
        -------
        picp : float
            Prediction Interval Coverage Probability
        lower_bounds : ndarray
            Lower bounds of prediction intervals
        upper_bounds : ndarray
            Upper bounds of prediction intervals
        """
        mu = self.posterior_mean(x_test)["m(x)"]
        sigma = np.sqrt(self.posterior_covariance(x_test, add_noise=True)["v(x)"])

        z = norm.ppf(1 - (1 - interval) / 2)
        lower_bounds = mu - z * sigma
        upper_bounds = mu + z * sigma

        inside = (y_true >= lower_bounds) & (y_true <= upper_bounds)
        picp = np.mean(inside)

        return picp

    def coverage_curve(self, x_test, y_test, intervals=None):
        """
        This function computes the coverage curve (calibration curve) of the GP posterior
        by evaluating :py:meth:`picp` across a range of target coverage levels.
        Plotting ``target_coverage`` against ``measured_coverage`` reveals whether the
        posterior is well-calibrated (diagonal), overconfident (below diagonal),
        or underconfident (above diagonal).

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.
        intervals : np.ndarray, optional
            A 1d array of target coverage levels in (0, 1). Default is np.linspace(0.05, 0.95, 19).

        Returns
        -------
        dict with keys ``target_coverage`` and ``measured_coverage``, each a list of floats.
        """
        if intervals is None:
            intervals = np.linspace(0.05, 0.95, 19)
        target_coverage = list(intervals)
        measured_coverage = [self.picp(x_test, y_test, interval=q) for q in intervals]
        return {"target_coverage": target_coverage, "measured_coverage": measured_coverage}

    def mpiw(self, x_test, interval=0.95):
        """
        This function calculates the Mean Prediction Interval Width (MPIW).
        It measures the average width of the posterior credible intervals and
        is best interpreted alongside :py:meth:`picp`: a narrow interval with
        high coverage indicates a well-calibrated, sharp model.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        interval : float, optional
            Credible interval level. Default = 0.95.

        Returns
        -------
        MPIW : float
        """
        v = self.posterior_covariance(x_test, add_noise=True)["v(x)"]
        sigma = np.sqrt(np.clip(v, 0.0, None))
        z = norm.ppf(1 - (1 - interval) / 2)
        return np.mean(2 * z * sigma)

    def interval_score(self, x_test, y_test, interval=0.95):
        """
        This function calculates the Interval Score (also known as the Winkler Score).
        It penalizes both missed coverage and unnecessarily wide prediction intervals,
        combining the concerns of :py:meth:`picp` and :py:meth:`mpiw` into a single
        scalar. Lower is better.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.
        interval : float, optional
            Credible interval level. Default = 0.95.

        Returns
        -------
        Interval Score : float
        """
        mean = self.posterior_mean(x_test)["m(x)"]
        sigma = np.sqrt(self.posterior_covariance(x_test, add_noise=True)["v(x)"])
        assert mean.shape == sigma.shape == y_test.shape, \
            f"interval_score: shape mismatch mean={mean.shape} sigma={sigma.shape} y_test={y_test.shape}"

        alpha = 1 - interval
        z = norm.ppf(1 - alpha / 2)
        lower = mean - z * sigma
        upper = mean + z * sigma
        width = upper - lower
        penalty_low = (2 / alpha) * np.maximum(lower - y_test, 0)
        penalty_high = (2 / alpha) * np.maximum(y_test - upper, 0)
        return np.mean(width + penalty_low + penalty_high)

    def mae(self, x_test, y_test):
        """
        This function calculates the Mean Absolute Error (MAE).
        Note that in the multi-task setting the user should perform their
        input point transformation beforehand.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        MAE : float
        """
        v1 = y_test
        v2 = self.posterior_mean(x_test)["m(x)"]
        assert v1.shape == v2.shape, f"mae: y_test shape {v1.shape} != posterior mean shape {v2.shape}"
        return np.mean(np.abs(v1 - v2))

    def mape(self, x_test, y_test):
        """
        This function calculates the Mean Absolute Percentage Error (MAPE).
        Note that in the multi-task setting the user should perform their
        input point transformation beforehand.
        Avoid using this metric when ``y_test`` contains values close to zero,
        as the percentage error becomes unstable.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        MAPE : float
        """
        v1 = y_test
        v2 = self.posterior_mean(x_test)["m(x)"]
        assert v1.shape == v2.shape, f"mape: y_test shape {v1.shape} != posterior mean shape {v2.shape}"
        return np.mean(np.abs((v1 - v2) / v1))

    def msll(self, x_test, y_test):
        """
        This function calculates the Mean Standardized Log Loss (MSLL).
        It is the :py:meth:`nlpd` of the GP posterior minus the NLPD of a
        trivial baseline model (a Gaussian with the empirical mean and variance
        of the training targets). Negative values indicate that the GP predicts
        better than the baseline; zero means it matches it.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            A numpy array of shape V or (V x No) in the multi-output case. These are the y data to compare against.

        Returns
        -------
        MSLL : float
        """
        mean = self.posterior_mean(x_test)["m(x)"]
        v = self.posterior_covariance(x_test)["v(x)"]
        assert mean.shape == v.shape == y_test.shape, \
            f"msll: shape mismatch mean={mean.shape} v={v.shape} y_test={y_test.shape}"

        nlpd_gp = np.mean(0.5 * np.log(2 * np.pi * v) + 0.5 * ((y_test - mean) ** 2) / v)

        baseline_mean = np.mean(self.y_data)
        baseline_var = np.var(self.y_data)
        nlpd_baseline = np.mean(0.5 * np.log(2 * np.pi * baseline_var)
                                + 0.5 * ((y_test - baseline_mean) ** 2) / baseline_var)

        return nlpd_gp - nlpd_baseline

    def plot_observed_vs_predicted(self, x_test, y_test, title=None, ax=None):
        """
        Scatter plot of observed vs. predicted values with a reference diagonal
        and 1-sigma predictive error bars (noise-inflated posterior variance).
        Useful for a quick visual check of model fit on a held-out test set.

        Parameters
        ----------
        x_test : np.ndarray
            Test input positions, shape (V, D).
        y_test : np.ndarray
            Observed test values, shape (V,) or (V, No) for multi-output.
        title : str, optional
            Plot title.
        ax : matplotlib.axes.Axes, optional
            Existing axes to draw on; if ``None``, a fresh figure + axes is created.

        Returns
        -------
        None
            If matplotlib is not installed a ``UserWarning`` is emitted; otherwise
            the plot is drawn on the supplied or freshly-created axes.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn(
                "matplotlib is not installed; cannot create observed-vs-predicted plot. "
                "Install with `pip install matplotlib` (or `pip install -e .[plotting]`) "
                "to enable plotting."
            )
            return

        y_pred = self.posterior_mean(x_test)["m(x)"]
        y_var  = self.posterior_covariance(x_test, add_noise=True)["v(x)"]
        y_obs_flat  = np.asarray(y_test).reshape(-1)
        y_pred_flat = np.asarray(y_pred).reshape(-1)
        y_sigma_flat = np.sqrt(np.clip(np.asarray(y_var).reshape(-1), 0.0, None))

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        ax.errorbar(y_obs_flat, y_pred_flat, yerr=y_sigma_flat,
                    fmt="o", alpha=0.6, markersize=4, capsize=2,
                    elinewidth=0.8, label="prediction ± 1σ")

        lo = float(min(y_obs_flat.min(), (y_pred_flat - y_sigma_flat).min()))
        hi = float(max(y_obs_flat.max(), (y_pred_flat + y_sigma_flat).max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="y = x")

        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        if title is not None:
            ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best")

    @staticmethod
    def gaussian_1d(x, mu, sigma):
        """
        Evaluates a 1D Gaussian (Normal) distribution at a point x.

        Parameters
        ----------
        x : np.ndarray
            The points where you want to evaluate the Gaussian.
        mu : np.ndarray
            The mean of the Gaussian (default 0.0).
        sigma : np.ndarray
            The standard deviation of the Gaussians.

        Returns
        -------
        Evaluations of the Gaussian : np.ndarray
        """
        # Gaussian function formula
        coefficient = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
        return coefficient * np.exp(exponent)

    @staticmethod
    def make_2d_x_pred(bx, by, resx=100, resy=100):
        """
        This is a purely convenience-driven function calculating prediction points
        on a grid.
        Parameters
        ----------
        bx : iterable
            A numpy array or list of shape (2) defining lower and upper bounds in x direction.
        by : iterable
            A numpy array of shape (2) defining lower and upper bounds in y direction.
        resx : int, optional
            Resolution in x direction. Default = 100.
        resy : int, optional
            Resolution in y direction. Default = 100.
        Returns
        -------
        prediction points : np.ndarray
        """

        x = np.linspace(bx[0], bx[1], resx)
        y = np.linspace(by[0], by[1], resy)
        from itertools import product
        x_pred = np.array(list(product(x, y)))
        return x_pred

    @staticmethod
    def make_1d_x_pred(b, res=100):
        """
        This is a purely convenience-driven function calculating prediction points
        on a 1d grid.

        Parameters
        ----------
        b : iterable
            A numpy array or list of shape (2) defining lower and upper bounds
        res : int, optional
            Resolution. Default = 100

        Returns
        -------
        prediction points : np.ndarray
        """

        x_pred = np.linspace(b[0], b[1], res).reshape(res, -1)
        return x_pred

    def get_gp2Scale_exec_time(self, time_per_worker_execution, number_of_workers):
        """
        This function calculates the estimated time gp2Scale takes to calculate the covariance matrix
        as a function of the number of workers and their speed calculating a block.

        Parameters
        ----------
        time_per_worker_execution : float
            The time one worker takes to compute a block of the covariance matrix.
        number_of_workers : int
            The number of dask workers the covariance matrix calculation is distributed over.

        Returns
        -------
        estimated execution time : float
        """
        b = self._batch_size
        D = len(self.x_data)
        tb = time_per_worker_execution
        n = number_of_workers
        return (D ** 2 * tb) / (2. * n * b ** 2)

    def initialize_gp2Scale_dask_client(self, gp2Scale, dask_client):
        """
        Ensure a Dask client exists when ``gp2Scale=True``, creating a local one if needed.

        Parameters
        ----------
        gp2Scale : bool
            Whether the sparse gp2Scale mode is active.
        dask_client : distributed.Client or None
            An existing Dask client, or None to auto-create a local one.

        Returns
        -------
        client : distributed.Client or None
            A valid Dask client, or None when ``gp2Scale=False``.
        """
        if gp2Scale:
            try:
                from .gp_lin_alg import _import_imate_logdet
                _import_imate_logdet()
            except:
                raise Exception(
                    "You have activated `gp2Scale`. You need to install imate"
                    " manually for this to work.")
            if dask_client is None:
                logger.debug("Creating my own local client.")
                try:
                    dask_client = Client()
                except:
                    logger.debug("no client available")
        return dask_client

    def __getstate__(self):
        state = dict(
            data=self.data,
            prior=self.prior,
            likelihood=self.likelihood,
            kv=self.kv,
            marginal_likelihood=self.marginal_likelihood,
            trainer=self.trainer,
            posterior=self.posterior,
        )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


####################################################################################
####################################################################################
####################################################################################
####################################################################################
####################################################################################
def out_of_bounds(x, bounds):
    assert isinstance(x, np.ndarray), "x must be np.ndarray for bounds check"
    assert isinstance(bounds, np.ndarray), "bounds must be np.ndarray"
    assert np.ndim(bounds) == 2, "bounds must be 2-d (n_params × 2)"
    for i in range(len(x)):
        if x[i] < bounds[i, 0] or x[i] > bounds[i, 1]:
            return True
    return False
