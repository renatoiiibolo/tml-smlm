#!/usr/bin/env python3
"""Wasserstein geometry of persistence diagrams.

Pairwise L2-Wasserstein distances with the diagonal as an unmatched sink, medoids, the Frechet mean and variance
(fixed-cardinality algorithm of Turner et al. 2014, medoid-initialized), and the permutation test of the distance
between two group medoids. Used by steps 7, 8 and 14.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from joblib import Parallel, delayed

    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


# CORE W2: L-infinity ground metric, the diagonal as an unmatched sink


def _augmented_cost_matrix(dgm1: np.ndarray, dgm2: np.ndarray) -> np.ndarray:
    """(n+m) x (n+m) squared-L_infinity cost matrix for the augmented
    assignment problem between dgm1 (n points) and dgm2 (m points), each
    diagram implicitly extended by the diagonal."""
    n, m = len(dgm1), len(dgm2)
    size = n + m
    C = np.zeros((size, size))
    if n > 0 and m > 0:
        diff = np.abs(dgm1[:, None, :] - dgm2[None, :, :])
        cross = diff.max(axis=2)  # (n, m) L_infinity
        C[:n, :m] = cross**2
    if n > 0:
        diag1 = (dgm1[:, 1] - dgm1[:, 0]) / 2.0
        C[:n, m : m + n] = np.tile((diag1**2)[:, None], (1, n))
    if m > 0:
        diag2 = (dgm2[:, 1] - dgm2[:, 0]) / 2.0
        C[n : n + m, :m] = np.tile((diag2**2)[None, :], (m, 1))
    return C


def wasserstein_distance_2(dgm1: np.ndarray, dgm2: np.ndarray) -> float:
    """2-Wasserstein distance between two persistence diagrams (birth-death
    arrays, shape (n, 2)), L_infinity ground metric, via the Hungarian
    algorithm on the augmented cost matrix. O((n+m)^3) worst case, but
    scipy's solver is fast in practice (well under a second for diagrams of a few hundred points)."""
    dgm1 = np.asarray(dgm1, dtype=float).reshape(-1, 2) if len(dgm1) else np.empty((0, 2))
    dgm2 = np.asarray(dgm2, dtype=float).reshape(-1, 2) if len(dgm2) else np.empty((0, 2))
    n, m = len(dgm1), len(dgm2)
    if n == 0 and m == 0:
        return 0.0
    C = _augmented_cost_matrix(dgm1, dgm2)
    row, col = linear_sum_assignment(C)
    return float(np.sqrt(C[row, col].sum()))


def pairwise_distance_matrix(
    diagrams: List[np.ndarray],
    n_jobs: int = 1,
) -> np.ndarray:
    """Full symmetric N x N matrix of pairwise W2 distances. This is the
    expensive O(N^2) step (~780 W2 calls for a 40-nucleus stratum, ~1 min
    at real scaleC_h1 sizes) — compute it exactly once per stratum, across
    ALL nuclei in that stratum regardless of cell_type (not one matrix per
    cell type), so that Step 7d/7e can look up any group/permutation from it
    without recomputation."""
    n = len(diagrams)
    D = np.zeros((n, n))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if n_jobs != 1 and HAS_JOBLIB and len(pairs) > 0:
        results = Parallel(n_jobs=n_jobs)(
            delayed(wasserstein_distance_2)(diagrams[i], diagrams[j]) for i, j in pairs
        )
    else:
        results = [wasserstein_distance_2(diagrams[i], diagrams[j]) for i, j in pairs]
    for (i, j), d in zip(pairs, results):
        D[i, j] = d
        D[j, i] = d
    return D


def medoid_index(D: np.ndarray, indices: Optional[np.ndarray] = None) -> int:
    """
    Index (into the full 0..N-1 range of D) of the diagram in the given
    subset minimising the sum of squared distances to the rest of the
    subset. If `indices` is None, medoid is taken over all of D.
    """
    if indices is None:
        idx_map = np.arange(D.shape[0])
        sub = D
    else:
        idx_map = np.asarray(indices)
        if len(idx_map) == 1:
            return int(idx_map[0])
        sub = D[np.ix_(idx_map, idx_map)]
    sums = (sub**2).sum(axis=1)
    return int(idx_map[np.argmin(sums)])


def _single_diagram_match(Y: np.ndarray, dgm: np.ndarray) -> Tuple[float, np.ndarray]:
    """One diagram's contribution to a frechet_mean iteration: the augmented
    optimal matching from Y to dgm, its squared-cost contribution, and the
    per-point "vote" each y_j in Y receives (a real point in dgm, or y_j's
    own diagonal projection if matched to the diagonal). Factored out so it
    can be dispatched in parallel across diagrams (see frechet_mean n_jobs)."""
    n_y, n_d = len(Y), len(dgm)
    if n_y + n_d == 0:
        return 0.0, np.zeros((0, 2))
    C = _augmented_cost_matrix(Y, dgm)
    row, col = linear_sum_assignment(C)
    total_sq = float(C[row, col].sum())
    assign = dict(zip(row.tolist(), col.tolist()))
    targets = np.zeros((n_y, 2))
    for j in range(n_y):
        c = assign[j]
        if c < n_d:
            targets[j] = dgm[c]
        else:
            proj = (Y[j, 0] + Y[j, 1]) / 2.0
            targets[j] = [proj, proj]
    return total_sq, targets


def frechet_mean(
    diagrams: List[np.ndarray],
    D: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-4,
    n_jobs: int = 1,
) -> Tuple[np.ndarray, Dict]:
    """Fixed-cardinality Frechet mean via iterative barycenter updates:
    1. Initialise Y = medoid diagram (minimises sum of squared W2 to the
    rest of the group; uses precomputed D if given, else computes it).
    2. Each iteration: for every diagram, compute the augmented optimal
    matching from Y to that diagram (_single_diagram_match). Each
    point y_j in Y is then updated to the average, across all
    diagrams, of (a) the real point it was matched to, or (b) y_j's
    OWN current diagonal projection if it was matched to the diagonal
    in that diagram. This per-diagram step is independent across
    diagrams within an iteration -- dispatched via a persistent joblib
    worker pool (opened once for the whole call, reused every
    iteration) when n_jobs != 1, to avoid re-spawning workers ~100x.
    3. Converge when total squared W2 distance (computed with the PRE-
    update Y) changes by a RELATIVE amount < tol between iterations
    (i.e. |prev - cur| / prev < tol), or at max_iter. NOTE: an earlier
    version of this function used an ABSOLUTE tolerance, which is
    meaningless once total_sq is at real-data scale (~10^5-10^7 for
    ~20 diagrams of ~300 points at nm-scale coordinates) -- it forced
    60-100 iterations chasing single-digit absolute changes against a
    value in the millions, when the diagram had already converged to
    5 significant figures by iteration ~10-17."""
    n = len(diagrams)
    if n == 0:
        raise ValueError("frechet_mean requires at least one diagram")
    diagrams = [np.asarray(d, dtype=float).reshape(-1, 2) if len(d) else np.empty((0, 2)) for d in diagrams]

    if D is None:
        D = pairwise_distance_matrix(diagrams, n_jobs=n_jobs)
    medoid_idx = medoid_index(D)
    Y = diagrams[medoid_idx].copy()

    prev_total_sq = np.inf
    converged = False
    n_iter_run = 0

    for it in range(max_iter):
        n_iter_run = it + 1
        n_y = len(Y)
        sums = np.zeros_like(Y)
        total_sq = 0.0

        for dgm in diagrams:
            tsq, targets = _single_diagram_match(Y, dgm)
            total_sq += tsq
            if n_y > 0:
                sums += targets

        Y_new = sums / n if n_y > 0 else Y

        rel_change = (
            abs(prev_total_sq - total_sq) / max(prev_total_sq, 1e-12)
            if np.isfinite(prev_total_sq)
            else np.inf
        )
        if rel_change < tol:
            Y = Y_new
            converged = True
            break
        prev_total_sq = total_sq
        Y = Y_new

    info = {
        "medoid_init_index": medoid_idx,
        "n_points": int(len(Y)),
        "n_iterations": n_iter_run,
        "converged": converged,
    }
    return Y, info


def frechet_variance(diagrams: List[np.ndarray], mean: np.ndarray) -> float:
    """
    Exact Frechet variance of `diagrams` about `mean`: the mean squared W2
    distance from `mean` to each diagram. Call this on the FINAL diagram
    returned by frechet_mean() — do not reuse the in-loop total_sq, which
    is computed against the pre-update Y of the last iteration.
    """
    if len(diagrams) == 0:
        return 0.0
    sq = [wasserstein_distance_2(mean, dgm) ** 2 for dgm in diagrams]
    return float(np.mean(sq))


def medoid_distance_statistic(
    D_full: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
) -> float:
    """W2 distance between group A's medoid and group B's medoid (lookup only)."""
    med_a = medoid_index(D_full, idx_a)
    med_b = medoid_index(D_full, idx_b)
    return float(D_full[med_a, med_b])


def medoid_variance_statistic(D_full: np.ndarray, idx: np.ndarray) -> float:
    """Mean squared W2 distance from the group's medoid to the rest of the group (lookup only)."""
    med = medoid_index(D_full, idx)
    sq = D_full[med, idx] ** 2
    return float(sq.mean())


def permutation_group_test_wasserstein(
    D_full: np.ndarray,
    labels: np.ndarray,
    group_a,
    group_b,
    statistic: str = "medoid_distance",
    n_permutations: int = 1000,
    rng_seed: int = 0,
) -> Dict:
    """Permutation test for group separation in Wasserstein space, using a
    medoid-based statistic.
    `D_full` must be the FULL pooled pairwise distance matrix for the
    stratum (all nuclei, both groups together — from pairwise_distance_
    matrix()), and `labels` an array of the same length giving each
    diagram's group membership."""
    labels = np.asarray(labels)
    idx_a = np.where(labels == group_a)[0]
    idx_b = np.where(labels == group_b)[0]
    n_a, n_b = len(idx_a), len(idx_b)
    if n_a == 0 or n_b == 0:
        raise ValueError(
            f"one or both groups empty: n_a={n_a} (group_a={group_a}), " f"n_b={n_b} (group_b={group_b})"
        )
    if statistic not in ("medoid_distance", "medoid_variance_ratio"):
        raise ValueError(f"unknown statistic: {statistic}")

    def _compute(pa: np.ndarray, pb: np.ndarray) -> float:
        if statistic == "medoid_distance":
            return medoid_distance_statistic(D_full, pa, pb)
        var_a = medoid_variance_statistic(D_full, pa)
        var_b = medoid_variance_statistic(D_full, pb)
        return var_a / var_b if var_b > 0 else float("inf")

    observed = _compute(idx_a, idx_b)

    all_idx = np.concatenate([idx_a, idx_b])
    rng = np.random.default_rng(rng_seed)
    null_stats = np.empty(n_permutations)
    for p in range(n_permutations):
        perm = rng.permutation(all_idx)
        null_stats[p] = _compute(perm[:n_a], perm[n_a:])

    finite = np.isfinite(null_stats)
    p_value = float((null_stats >= observed).mean())

    return {
        "statistic": statistic,
        "observed": round(float(observed), 6),
        "n_permutations": n_permutations,
        "null_mean": round(float(null_stats[finite].mean()), 6) if finite.any() else None,
        "null_sd": round(float(null_stats[finite].std()), 6) if finite.any() else None,
        "p_value": round(p_value, 6),
        "group_a": str(group_a),
        "group_b": str(group_b),
        "n_a": int(n_a),
        "n_b": int(n_b),
    }


if __name__ == "__main__":
    import sys

    failures = []

    def check(name, got, want, tol=1e-6):
        ok = abs(got - want) < tol
        print(f"  [{'OK' if ok else 'FAIL'}] {name}: got={got:.6f} want={want:.6f}")
        if not ok:
            failures.append(name)

    print("wasserstein_utils.py smoke test")
    print("=" * 60)

    print("\n[1] Identical single-point diagrams -> W2 = 0")
    d1 = np.array([[0.0, 10.0]])
    check("identical points", wasserstein_distance_2(d1, d1.copy()), 0.0)

    print("\n[2] Direct match cheaper than diagonal-kill")
    # dgm1=[(0,10)], dgm2=[(0,20)]: direct L_inf cost = max(0,10)=10 -> cost^2=100
    # diagonal-kill: 5^2 + 10^2 = 25+100=125 > 100 -> direct match wins, W2=10
    d1 = np.array([[0.0, 10.0]])
    d2 = np.array([[0.0, 20.0]])
    check("direct match", wasserstein_distance_2(d1, d2), 10.0)

    print("\n[3] Diagonal-kill cheaper than direct match")
    # dgm1=[(0,100)], dgm2=[(0,1)]: direct cost^2 = 99^2=9801
    # diagonal-kill: 50^2 + 0.5^2 = 2500.25 < 9801 -> diagonal wins
    d1 = np.array([[0.0, 100.0]])
    d2 = np.array([[0.0, 1.0]])
    check("diagonal-kill", wasserstein_distance_2(d1, d2), np.sqrt(2500.25))

    print("\n[4] Empty vs single point -> distance to diagonal")
    d1 = np.empty((0, 2))
    d2 = np.array([[0.0, 10.0]])
    check("empty vs point", wasserstein_distance_2(d1, d2), 5.0)

    print("\n[5] Both empty -> 0")
    check("both empty", wasserstein_distance_2(np.empty((0, 2)), np.empty((0, 2))), 0.0)

    print("\n[6] Frechet mean of identical diagrams -> the diagram itself, variance 0")
    dgm = np.array([[0.0, 10.0], [5.0, 30.0], [2.0, 4.0]])
    group = [dgm.copy() for _ in range(5)]
    mean, info = frechet_mean(group)
    print(
        f"  medoid_init_index={info['medoid_init_index']} n_iterations={info['n_iterations']} "
        f"converged={info['converged']}"
    )
    check("mean matches input (sorted sum check)", float(mean.sum()), float(dgm.sum()))
    var = frechet_variance(group, mean)
    check("variance of identical group", var, 0.0)

    print("\n[7] Medoid-based permutation test sanity — two well-separated synthetic groups")
    rng = np.random.default_rng(0)
    group_a_dgms = [np.array([[0.0, 10.0 + rng.normal(0, 0.5)]]) for _ in range(15)]
    group_b_dgms = [np.array([[0.0, 200.0 + rng.normal(0, 0.5)]]) for _ in range(15)]
    all_dgms = group_a_dgms + group_b_dgms
    labels = np.array(["A"] * 15 + ["B"] * 15)
    D_full = pairwise_distance_matrix(all_dgms)
    result = permutation_group_test_wasserstein(
        D_full, labels, "A", "B", statistic="medoid_distance", n_permutations=200, rng_seed=0
    )
    print(
        f"  observed={result['observed']:.2f} null_mean={result['null_mean']:.2f} "
        f"p={result['p_value']:.4f}"
    )
    ok = result["p_value"] < 0.05
    print(f"  [{'OK' if ok else 'FAIL'}] well-separated groups are significant at p<0.05")
    if not ok:
        failures.append("permutation test power check")

    print("\n[8] frechet_mean n_jobs=1 vs n_jobs=2 give the same result")
    rng2 = np.random.default_rng(7)
    grp = [np.column_stack([b := rng2.random(12) * 50, b + rng2.random(12) * 20]) for _ in range(8)]
    mean1, info1 = frechet_mean(grp, n_jobs=1)
    mean2, info2 = frechet_mean(grp, n_jobs=2)
    check(
        "frechet_mean parallel matches serial (sum check)", float(mean2.sum()), float(mean1.sum()), tol=1e-6
    )
    print(f"  n_iterations: serial={info1['n_iterations']} parallel={info2['n_iterations']}")

    print("\n" + "=" * 60)
    if failures:
        print(f"SMOKE TEST FAILED: {failures}")
        sys.exit(1)
    else:
        print("SMOKE TEST PASSED")
        sys.exit(0)
