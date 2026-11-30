"""Numerical checks for 'The greatest inradius of a simplex in an ellipsoid'.

(1) The construction of Section 4 (Theorem 1.1): for random semi-axes a_1..a_n (n = 2..8) build the orthogonal matrix Z by plane
    rotations (Schur-Horn), the vectors w_j, u_j and the simplex A S; report the largest deviation of the vertices
    from the boundary of E, the inradius against r_* and the distance of the incentre from the centre.
(2) Theorem 1.2: random configurations Q in S in B in dimensions 2..6, checking sum of semi-axes <= R.
(3) A direct maximisation of the inradius over simplices with vertices on E, for n = 3 and n = 4, from random starts;
    the inradius of each maximiser is also computed as n * volume / total facet area.
It is a check and is not used in the proofs. Needs numpy and scipy.
"""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(92)


def bary(P):
    """Rows g_j and numbers b_j with lambda_j(x) = g_j.x + b_j for the simplex with vertex rows P (n+1 x n)."""
    n = P.shape[1]
    T = np.vstack([P.T, np.ones(n + 1)])          # (n+1)x(n+1), columns (p_j, 1)
    Ti = np.linalg.inv(T)                           # lambda = Ti @ (x, 1)
    return Ti[:, :n], Ti[:, n]


def inradius_incentre(P):
    G, b = bary(P)
    norms = np.linalg.norm(G, axis=1)
    r = 1.0 / norms.sum()                          # distance to facet j is lambda_j / |g_j|
    c = (P * (r * norms)[:, None]).sum(0)          # barycentric coordinates of the incentre are r |g_j|
    return r, c


def inradius_by_volume(P):
    """n * volume / total facet area, computed from Gram determinants (independent of the formula above)."""
    from math import factorial
    n = P.shape[1]
    D = P[1:] - P[0]
    vol = abs(np.linalg.det(D)) / factorial(n)
    area = 0.0
    for j in range(n + 1):
        F = np.delete(P, j, axis=0); E = F[1:] - F[0]
        area += np.sqrt(max(np.linalg.det(np.einsum('ik,jk->ij', E, E)), 0.0)) / factorial(n - 1)
    return n * vol / area


def schur_horn(t):
    """Orthogonal Z with diag(Z diag(t) Z^T) = mean(t) * ones, by plane rotations."""
    m = len(t); A = np.diag(np.array(t, float)); Z = np.eye(m); target = np.mean(t)
    for _ in range(2 * m):
        d = np.diag(A)
        hi = [i for i in range(m) if d[i] > target + 1e-14]; lo = [i for i in range(m) if d[i] < target - 1e-14]
        if not hi or not lo:
            break
        i, j = hi[0], lo[0]
        a, bb, g = A[i, i], A[j, j], A[i, j]
        # new (j,j) entry after rotating rows/cols i,j by theta: c^2 bb + 2 c s g + s^2 a; solve = target on [0, pi/2]
        f = lambda th: np.cos(th) ** 2 * bb + 2 * np.cos(th) * np.sin(th) * g + np.sin(th) ** 2 * a - target
        lo_t, hi_t = 0.0, np.pi / 2
        for _ in range(200):
            mid = 0.5 * (lo_t + hi_t)
            if f(mid) < 0: lo_t = mid
            else: hi_t = mid
        th = 0.5 * (lo_t + hi_t); c, s = np.cos(th), np.sin(th)
        Rm = np.eye(m); Rm[j, j] = c; Rm[j, i] = s; Rm[i, j] = -s; Rm[i, i] = c
        A = Rm @ A @ Rm.T; Z = Rm @ Z
    return Z                                        # A = Z diag(t) Z^T has constant diagonal


def construct(a):
    n = len(a); rstar = 1.0 / np.sum(1.0 / a); s = rstar / a
    t = np.concatenate([1 + s, [0.0]])
    Z = schur_horn(t)                               # rows indexed by j = 0..n
    assert np.allclose(np.einsum('ik,jk->ij', Z, Z), np.eye(n + 1), atol=1e-10)
    assert np.allclose(np.einsum('jk,k,jk->j', Z, t, Z), 1.0, atol=1e-10)
    q = Z[:, n].copy(); Z[q < 0] *= -1; q = np.abs(q)
    W = (Z[:, :n].T / q).T                          # w_j = sqrt(e_j) (Z_j1..Z_jn), sqrt(e_j) = 1/q_j
    U = W * np.sqrt(s)                              # u_j = M^{1/2} w_j
    S = -U                                          # vertices of S, in the unit-ball picture
    return rstar, S * a                             # vertices of A S


print('(1) construction')
worst = 0.0
for n in range(2, 9):
    for _ in range(20):
        a = rng.uniform(0.2, 5.0, n)
        rstar, V = construct(a)
        on = np.max(np.abs(((V / a) ** 2).sum(1) - 1))
        r, c = inradius_incentre(V)
        worst = max(worst, on, abs(r - rstar) / rstar, np.linalg.norm(c))
    print(f'  n={n}: 20 random semi-axes, worst deviation so far {worst:.2e}')

print('(2) Theorem 1.2 on random configurations')
bad = 0; tight = 0.0
for n in range(2, 7):
    for _ in range(3000):
        R = 1.0; z = np.zeros(n)
        X = rng.standard_normal((n + 1, n)); X /= np.linalg.norm(X, axis=1)[:, None]
        X *= rng.uniform(0.3, 1.0, (n + 1, 1)) ** (1 / n)
        if abs(np.linalg.det(np.vstack([X.T, np.ones(n + 1)]))) < 1e-6: continue
        G, b = bary(X)
        # random ellipsoid Q = c + M B inside S: pick centre c inside, shape M random SPD, scale to fit (eq. contain)
        lam = rng.dirichlet(np.ones(n + 1)); c = lam @ X
        Ao = rng.standard_normal((n, n)); M = Ao @ Ao.T + 0.05 * np.eye(n)
        scale = np.min((G @ c + b) / np.linalg.norm(G @ M, axis=1))
        M *= scale
        ssum = np.trace(M)
        tight = max(tight, ssum / R)
        if ssum > R + 1e-12: bad += 1
print(f'  violations {bad}; largest sum of semi-axes / R = {tight:.4f}')

print('(3) direct maximisation of the inradius, vertices on E')
for a in [(1, 2, 3), (0.5, 2, 2.5), (1, 2, 3, 5), (1, 1, 2, 4), (0.7, 1.3, 2.2, 3.1)]:
    a = np.array(a, float); n = len(a); rstar = 1.0 / np.sum(1.0 / a)

    def verts(x):
        Y = x.reshape(n + 1, n); Y = Y / np.linalg.norm(Y, axis=1)[:, None]
        return Y * a

    def neg(x):
        try:
            return -inradius_incentre(verts(x))[0]
        except np.linalg.LinAlgError:
            return 0.0
    best, bx = 0.0, None
    for _ in range(40):
        res = minimize(neg, rng.standard_normal((n + 1) * n), method='Nelder-Mead',
                       options={'maxiter': 40000, 'maxfev': 40000, 'xatol': 1e-11, 'fatol': 1e-13})
        if -res.fun > best: best, bx = -res.fun, res.x
    V = verts(bx)
    r, c = inradius_incentre(V)
    r2 = inradius_by_volume(V)
    print(f'  axes {tuple(a.tolist())}: numerical max {best:.7f}, r_* {rstar:.7f}, ratio {best / rstar:.7f}, n*vol/area {r2:.7f}, |incentre| {np.linalg.norm(c):.1e}')
