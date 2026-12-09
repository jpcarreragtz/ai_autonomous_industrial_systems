import numpy as np


def my_algorithm(f, x_dim, bounds, iter_tot, seed=0):
    """
    Trust-region Bayesian optimisation with a Gaussian-process surrogate.

    Evaluations are expensive and the budget is small, so the method spends as
    few as possible on a space-filling start and the rest on a surrogate-guided
    search:

      1. evaluate the centre of the box plus a scrambled Sobol design of d+2
         points, all in the unit cube so that variables with very different
         ranges (here feed concentration in [0, 15] against light intensity in
         [0, 800]) get equal treatment;
      2. fit an anisotropic Matern-5/2 GP to everything seen so far, with the
         constant mean and signal variance profiled out analytically and a
         log-normal prior keeping the lengthscales sane while data is scarce;
      3. pick the next point by maximising Expected Improvement inside a trust
         region centred on the incumbent, stretched along whichever directions
         the GP reports as smooth;
      4. grow that region after 3 straight improvements, halve it after 3
         straight failures, and restart from a fresh Sobol batch if it ever
         collapses — so the search widens when it is making progress and
         tightens to refine when it is not.

    Every step is wrapped so that a numerical failure downgrades to a simpler
    search rather than losing the remaining budget.

    Args:
        f (callable):        objective, maps a (x_dim,) vector to a scalar; lower is better.
        x_dim (int):         dimensionality of the search space.
        bounds (np.ndarray): (x_dim, 2) array; bounds[i] = [lower_i, upper_i].
        iter_tot (int):      total budget of evaluations of f.
        seed (int):          seeds the samplers, so repetitions are reproducible.

    Returns:
        tuple: (best_x, best_f)
    """
    import math

    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize as _local_min
    from scipy.special import ndtr

    d = int(x_dim)
    budget = int(iter_tot)
    bnds = np.asarray(bounds, dtype=float).reshape(d, 2)
    lower, upper = bnds[:, 0].astype(float), bnds[:, 1].astype(float)
    span = upper - lower
    span_safe = np.where(span > 0.0, span, 1.0)     # collapsed dimensions stay put
    rng = np.random.default_rng(seed)

    if budget <= 0:
        return lower + 0.5 * span, np.inf

    # Prior on the GP lengthscales (unit cube), centred on a moderately smooth
    # function. Without it, a handful of points can be explained by a tiny
    # lengthscale, which turns the surrogate into noise and the search random.
    LS_PRIOR_MEAN, LS_PRIOR_SD = math.log(0.3), 0.5

    # ---------------------------------------------------------------- book-keeping
    U, Y = [], []                                   # unit-cube points and their values
    state = {"n": 0, "best_f": np.inf, "best_u": None}
    PENALTY = 1e12                                  # stand-in for a non-finite objective

    class _BudgetSpent(Exception):
        pass

    def to_x(u):
        return np.clip(lower + np.asarray(u, dtype=float) * span_safe, lower, upper)

    def evaluate(u):
        """One objective call: clips into the box, guards the budget, logs the value."""
        if state["n"] >= budget:
            raise _BudgetSpent
        u = np.clip(np.asarray(u, dtype=float).ravel(), 0.0, 1.0)
        try:
            raw = f(to_x(u))
        except Exception:
            raw = None                              # a failed run is just a bad point
        state["n"] += 1
        try:                                        # accepts a scalar, 0-d or 1-element array
            val = float(np.ravel(np.asarray(raw, dtype=float))[0])
        except Exception:
            val = PENALTY
        if not np.isfinite(val):
            val = PENALTY                           # keep the surrogate's targets finite
        U.append(u)
        Y.append(val)
        if val < state["best_f"]:
            state["best_f"], state["best_u"] = val, u.copy()
        return val

    def sobol_points(n, offset):
        """Scrambled Sobol if SciPy offers it, otherwise a Latin hypercube."""
        try:
            from scipy.stats import qmc
            eng = qmc.Sobol(d, scramble=True, seed=int(seed) + offset)
            # Draw a power of two and keep the first n: same points, minus
            # SciPy's warning about unbalanced sample counts.
            n_draw = 1 << int(math.ceil(math.log2(max(n, 1))))
            return np.asarray(eng.random(n_draw), dtype=float)[:n]
        except Exception:
            pts = (np.arange(n)[:, None] + rng.random((n, d))) / float(n)
            for j in range(d):
                pts[:, j] = pts[rng.permutation(n), j]
            return pts

    # -------------------------------------------------------------- GP surrogate
    def matern52(A, B, ls):
        """Anisotropic Matern-5/2 correlation with unit signal variance."""
        Aq, Bq = A / ls, B / ls
        d2 = (np.sum(Aq * Aq, axis=1)[:, None]
              + np.sum(Bq * Bq, axis=1)[None, :] - 2.0 * (Aq @ Bq.T))
        r = np.sqrt(np.maximum(d2, 0.0)) * math.sqrt(5.0)
        return (1.0 + r + r * r / 3.0) * np.exp(-r)

    def robust_targets():
        """Winsorised, standardised objective values.

        A failed simulation comes back as a huge sentinel value; capping the
        upper tail a few median-absolute-deviations above the median stops one
        such point from flattening the GP across the region of interest.
        """
        y = np.asarray(Y, dtype=float)
        med = float(np.median(y))
        mad = float(np.median(np.abs(y - med))) * 1.4826
        if mad <= 0.0:
            mad = float(np.std(y))
        if mad > 0.0:
            y = np.minimum(y, med + 4.0 * mad)
        mu, sd = float(np.mean(y)), float(np.std(y))
        return (y - mu) / (sd if sd > 1e-12 else 1.0)

    def neg_log_lik(theta, Un, Yn):
        """Concentrated NLL — mean and signal variance profiled out — plus the prior."""
        n = Un.shape[0]
        K = matern52(Un, Un, np.exp(theta[:d])) + (math.exp(theta[d]) + 1e-8) * np.eye(n)
        try:
            chol = cho_factor(K, lower=True)
        except Exception:
            return 1e10
        ones = np.ones(n)
        denom = float(ones @ cho_solve(chol, ones))
        if not np.isfinite(denom) or abs(denom) < 1e-300:
            return 1e10
        mean = float(ones @ cho_solve(chol, Yn)) / denom
        resid = Yn - mean
        s2 = float(resid @ cho_solve(chol, resid)) / n
        if not np.isfinite(s2) or s2 <= 1e-300:
            return 1e10
        logdet = 2.0 * float(np.sum(np.log(np.abs(np.diag(chol[0])))))
        penalty = 0.5 * float(np.sum(((theta[:d] - LS_PRIOR_MEAN) / LS_PRIOR_SD) ** 2))
        return 0.5 * n * math.log(s2) + 0.5 * logdet + penalty

    def fit_gp(theta_warm):
        """Fit hyper-parameters and return (predict, lengthscales, theta, best target)."""
        Un, Yn = np.asarray(U, dtype=float), robust_targets()
        n = Un.shape[0]
        th_bounds = [(math.log(0.02), math.log(20.0))] * d + [(math.log(1e-8), math.log(1e-1))]

        starts = [] if theta_warm is None else [theta_warm]
        starts.append(np.concatenate([np.full(d, LS_PRIOR_MEAN), [math.log(1e-5)]]))
        starts.append(np.concatenate([rng.uniform(math.log(0.05), math.log(2.0), d),
                                      [math.log(1e-4)]]))

        best_theta, best_nll = None, np.inf
        for th0 in starts:
            try:
                res = _local_min(neg_log_lik, np.asarray(th0, dtype=float), args=(Un, Yn),
                                 method="L-BFGS-B", bounds=th_bounds, options={"maxiter": 60})
                if np.isfinite(res.fun) and res.fun < best_nll:
                    best_nll, best_theta = float(res.fun), np.asarray(res.x, dtype=float)
            except Exception:
                continue
        if best_theta is None:
            best_theta = np.concatenate([np.full(d, LS_PRIOR_MEAN), [math.log(1e-5)]])

        ls = np.exp(best_theta[:d])
        K = matern52(Un, Un, ls) + (math.exp(best_theta[d]) + 1e-8) * np.eye(n)
        jitter = 0.0
        while True:                                 # nudge the diagonal until it factorises
            try:
                chol = cho_factor(K + jitter * np.eye(n), lower=True)
                break
            except Exception:
                jitter = 1e-8 if jitter == 0.0 else jitter * 10.0
                if jitter > 1e-2:
                    raise
        ones = np.ones(n)
        mean = float(ones @ cho_solve(chol, Yn)) / float(ones @ cho_solve(chol, ones))
        resid = Yn - mean
        alpha = cho_solve(chol, resid)
        s2 = max(float(resid @ alpha) / n, 1e-12)

        def predict(Q):
            Q = np.atleast_2d(np.asarray(Q, dtype=float))
            Ks = matern52(Q, Un, ls)
            mu = mean + Ks @ alpha
            v = s2 * (1.0 - np.einsum("ij,ij->i", Ks, cho_solve(chol, Ks.T).T))
            return mu, np.sqrt(np.maximum(v, 1e-12))

        return predict, ls, best_theta, float(np.min(Yn))

    def expected_improvement(predict, y_best, Q):
        mu, sd = predict(Q)
        z = (y_best - mu) / sd
        return (y_best - mu) * ndtr(z) + sd * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    # --------------------------------------------------------- candidate proposal
    def propose(predict, ls, y_best, centre, length):
        """Maximise Expected Improvement inside the trust region around `centre`."""
        # Stretch the box along the directions the GP reports as smooth.
        w = ls / float(np.exp(np.mean(np.log(np.maximum(ls, 1e-12)))))
        half = 0.5 * length * np.clip(w, 0.2, 5.0)
        lo = np.clip(centre - half, 0.0, 1.0)
        hi = np.maximum(np.clip(centre + half, 0.0, 1.0), lo + 1e-9)

        n_cand = int(min(3000, 200 * d))
        cand = lo + (hi - lo) * rng.random((n_cand, d))
        # In high dimension, perturb only a subset of coordinates per candidate.
        p_pert = min(1.0, 20.0 / max(d, 1))
        if p_pert < 1.0:
            mask = rng.random((n_cand, d)) <= p_pert
            empty = ~mask.any(axis=1)
            if empty.any():
                mask[empty, rng.integers(0, d, int(empty.sum()))] = True
            cand = np.where(mask, cand, centre[None, :])

        score = expected_improvement(predict, y_best, cand)
        usable = bool(np.any(np.isfinite(score))) and float(np.nanmax(score)) > 0.0
        if not usable:
            # Improvement has underflowed everywhere: fall back to an
            # exploitative ranking so the choice stays meaningful.
            mu, sd = predict(cand)
            score = -(mu - sd)

        order = np.argsort(-score)[:3]
        best_u = cand[order[0]].copy()

        if usable:                                  # polish the best few candidates
            best_ei = float(score[order[0]])
            box = list(zip(lo, hi))
            for idx in order:
                try:
                    res = _local_min(
                        lambda q: -float(expected_improvement(predict, y_best, q[None, :])[0]),
                        cand[idx], method="L-BFGS-B", bounds=box, options={"maxiter": 40})
                    if np.isfinite(res.fun) and -float(res.fun) > best_ei:
                        best_ei = -float(res.fun)
                        best_u = np.clip(np.asarray(res.x, dtype=float), lo, hi)
                except Exception:
                    continue

        # Never re-evaluate a point already in the data — the GP learns nothing from it.
        Un = np.asarray(U, dtype=float)
        if float(np.min(np.max(np.abs(Un - best_u[None, :]), axis=1))) < 1e-6:
            best_u = lo + (hi - lo) * rng.random(d)
        return best_u

    def random_fill():
        """Last-resort search, so a surrogate failure still spends the budget."""
        radius = 0.2
        while True:
            if state["best_u"] is None or rng.random() < 0.25:
                u = rng.random(d)
            else:
                u = np.clip(state["best_u"] + rng.normal(0.0, radius, d), 0.0, 1.0)
            before = state["best_f"]
            evaluate(u)
            radius = (min(0.5, radius * 1.3) if state["best_f"] < before
                      else max(0.01, radius * 0.9))

    # ------------------------------------------------------------------ main loop
    L_INIT, L_MIN, L_MAX = 0.8, 0.5 ** 7, 1.6
    SUCC_TOL, FAIL_TOL = 3, 3

    try:
        n_init = int(min(max(d + 2, 6), max(4, budget // 3)))
        evaluate(np.full(d, 0.5))                   # centre of the box
        for u in sobol_points(max(n_init - 1, 1), 0):
            evaluate(u)

        length, n_succ, n_fail = L_INIT, 0, 0
        theta, restarts, it = None, 0, 0

        while True:                                 # only exits via _BudgetSpent
            it += 1
            if it % 25 == 0:                        # insurance against multi-modality
                evaluate(rng.random(d))
                continue

            centre, f_centre = state["best_u"], state["best_f"]
            try:
                predict, ls, theta, y_best = fit_gp(theta)
                u_next = propose(predict, ls, y_best, centre, length)
            except Exception:
                u_next = np.clip(centre + rng.normal(0.0, 0.25 * length, d), 0.0, 1.0)

            val = evaluate(u_next)

            if val < f_centre - 1e-3 * max(abs(f_centre), 1e-12):
                n_succ, n_fail = n_succ + 1, 0
            else:
                n_succ, n_fail = 0, n_fail + 1
            if n_succ >= SUCC_TOL:
                length, n_succ = min(2.0 * length, L_MAX), 0
            elif n_fail >= FAIL_TOL:
                length, n_fail = 0.5 * length, 0

            if length < L_MIN:                      # converged — restart elsewhere
                restarts += 1
                length, n_succ, n_fail, theta = L_INIT, 0, 0, None
                for u in sobol_points(max(d, 4), 7 * restarts):
                    evaluate(u)

    except _BudgetSpent:
        pass
    except Exception:
        try:
            random_fill()                           # still spend what is left
        except Exception:
            pass

    if state["best_u"] is None:
        return lower + 0.5 * span, float(state["best_f"])
    return to_x(state["best_u"]), float(state["best_f"])
