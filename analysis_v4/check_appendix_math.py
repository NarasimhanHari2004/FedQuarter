"""Numerical sanity checks for the appendix of the extended FedQuarter paper.

1. Proposition 1: the Jacobian of the gap-weighted round at y = 0 equals I - A + (tau/r) A C (finite differences),
   the fixed point attracts below tau* = r / lambda_max(C) and repels above it, and sample weights contract to c-bar.
2. Lemma 1(a): binary16 round-to-nearest error |h(z) - z|^2 <= u^2 z^2 + 2^-50 per coordinate (numpy float16).
3. Lemma 1(b): the 8-bit block code of runner v9 is unbiased with variance <= (128/127^2) ||x||^2 (stochastic),
   and its deterministic rounding obeys the same bound.
4. Lemma 2 (client drift) and Theorem 1: on quadratic clients with Gaussian gradient noise, the measured drift and
   the measured average squared gradient norm stay below the stated bounds, for FedQuarter (FP16 both ways) and
   FedQuarter-8 (FP16 down, stochastic 8-bit up).

These are checks of the algebra and of the code's wire formats, not proofs. Usage: python check_appendix_math.py
"""
import math
import sys
from pathlib import Path  # noqa: F401  (used by the path-relative packaged copy)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'))
rng = np.random.default_rng(2026)
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(('PASS ' if cond else 'FAIL ') + name + (' | ' + detail if detail else ''))


# ---------------------------------------------------------------- 1. Proposition 1
n, pairs, E, mu = 6, 4, 4, 0.01
Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
H = Q @ np.diag(rng.uniform(0.5, 3.0, n)) @ Q.T
eta = 1.0 / (np.linalg.eigvalsh(H).max() + 2 * mu)
M = np.eye(n) - eta * (H + 2 * mu * np.eye(n))
A = np.linalg.solve(H + 2 * mu * np.eye(n), (np.eye(n) - np.linalg.matrix_power(M, E)) @ H)
evA = np.linalg.eigvalsh((A + A.T) / 2)
check('A symmetric with 0 < eig(A) <= 1', np.allclose(A, A.T) and evA.min() > 0 and evA.max() <= 1 + 1e-12, f'eig in [{evA.min():.3f}, {evA.max():.3f}]')
# local GD (with the proximal term) really returns v_i = w + A (c_i - w)
w0, c0 = rng.normal(size=n), rng.normal(size=n)
v = w0.copy()
for _ in range(E):
    v = v - eta * (H @ (v - c0) + 2 * mu * (v - w0))
check('E local steps give w + A(c - w)', np.allclose(v, w0 + A @ (c0 - w0)))
r = 1.7
p_half = rng.dirichlet(np.ones(pairs))
p = np.repeat(p_half / 2, 2)                       # paired clients with z and -z: sum p_i z_i = 0, ||z_i|| = r
Z = []
for _ in range(pairs):
    zz = rng.normal(size=n); zz *= r / np.linalg.norm(zz)
    Z += [zz, -zz]
Z = np.array(Z)
C = (p[:, None, None] * np.einsum('ij,ik->ijk', Z, Z)).sum(0)


def phi(y, tau):
    ri = np.linalg.norm(y - Z, axis=1)
    a = p * np.exp(-tau * ri); a /= a.sum()
    return y + A @ (a @ Z - y)


tau_star = r / np.linalg.eigvalsh(C).max()
for tau in (0.5 * tau_star, 1.5 * tau_star):
    J_num = np.column_stack([(phi(1e-6 * e, tau) - phi(-1e-6 * e, tau)) / 2e-6 for e in np.eye(n)])
    J = np.eye(n) - A + (tau / r) * A @ C
    check(f'Jacobian formula at tau={tau:.3f}', np.allclose(J_num, J, atol=1e-7), f'max diff {np.abs(J_num - J).max():.1e}')
    S = np.eye(n) - np.linalg.cholesky(A).T @ (np.eye(n) - (tau / r) * C) @ np.linalg.cholesky(A)   # similar to J
    rho = max(abs(np.linalg.eigvals(J)))
    check(f'spectrum of J equals that of I - A^1/2 M A^1/2 at tau={tau:.3f}',
          np.allclose(np.sort(np.linalg.eigvals(J).real), np.sort(np.linalg.eigvalsh((S + S.T) / 2)), atol=1e-9), f'rho(J)={rho:.4f}')
    y = 1e-4 * rng.normal(size=n)
    for _ in range(3000):
        y = phi(y, tau)
    if tau < tau_star:
        check('attracting below tau*', np.linalg.norm(y) < 1e-12 and rho < 1, f'|y|={np.linalg.norm(y):.1e}')
    else:
        check('repelling above tau*', np.linalg.norm(y) > 1e-2 and rho > 1, f'|y| grew from 1e-4 to {np.linalg.norm(y):.3f}')
cbar = np.linalg.solve(A, p @ Z)
w = rng.normal(size=n) * 5
for _ in range(200):
    w = w + A @ (p @ np.linalg.solve(A, Z.T).T - w)
check('sample weights contract to c-bar', np.linalg.norm(w - cbar) < 1e-8)
check('lambda_max(C) <= r^2', np.linalg.eigvalsh(C).max() <= r * r + 1e-12)

# ---------------------------------------------------------------- 2. Lemma 1(a): binary16 rounding
u, eps0 = 2.0 ** -11, 2.0 ** -25
z = (rng.choice([-1, 1], 2_000_000) * 10 ** rng.uniform(-10, math.log10(65504), 2_000_000)).astype(np.float32)
z = np.concatenate([z, np.float32([2 ** -14, -2 ** -14, 2 ** -24, 3 * 2 ** -25, 65504, 65519.0, 1e-30, 0.0])])
hz = z.astype(np.float16).astype(np.float64)
err2 = (hz - z.astype(np.float64)) ** 2
bound = u * u * z.astype(np.float64) ** 2 + eps0 ** 2
check('binary16 error^2 <= u^2 z^2 + 2^-50 per coordinate', np.all(err2 <= bound * (1 + 1e-12)), f'worst ratio {np.max(err2 / bound):.4f}')

# ---------------------------------------------------------------- 3. Lemma 1(b): the v9 8-bit code
import torch  # noqa: E402
import fl_review_v9 as v9  # noqa: E402

omega = 128 / 127 ** 2
x = torch.from_numpy((rng.standard_t(3, 5000) * 10 ** rng.uniform(-4, 0, 5000)).astype(np.float32))
x[:7] = torch.tensor([0.0, 1e-8, -3.0, 3.0, 2.5, -0.1, 1e-3])
# exact variance of the stochastic code from its own scales
blocks = (x.numel() + 511) // 512
pad = torch.zeros(blocks * 512); pad[:x.numel()] = x
s = pad.view(blocks, 512).abs().amax(1) / 127
yv = pad.view(blocks, 512) / torch.where(s > 0, s, torch.ones_like(s))[:, None]
frac = (yv - torch.floor(yv)).double()
var = ((frac * (1 - frac)) * (s.double()[:, None] ** 2)).sum().item()
check('stochastic 8-bit variance <= omega ||x||^2', var <= omega * float(x.double().norm() ** 2), f'{var:.3e} <= {omega * float(x.double().norm() ** 2):.3e}')
draws = torch.stack([v9.decode_int8(v9.encode_int8(x, 512, torch.Generator().manual_seed(k)), 'cpu')[0] for k in range(4000)])
mean_err = (draws.double().mean(0) - x.double()).abs()
# exact standard error of the mean per coordinate (Bernoulli rounding), from the code's own scales and fractions
se = (torch.sqrt(frac * (1 - frac)) * s.double()[:, None]).view(-1)[:x.numel()] / math.sqrt(4000)
tol = 5 * se + 2e-6 * x.double().abs() + 1e-9          # float32 rounding of the scale and ratio is outside the lemma
check('stochastic 8-bit code is unbiased (|mean error| < 5 standard errors + float32 rounding)', bool((mean_err <= tol).all()),
      f'max |mean error| / tolerance {float((mean_err / tol).max()):.2f}')
emp = float(((draws.double() - x.double()) ** 2).sum(1).mean())
check('empirical variance matches the exact one', abs(emp - var) < 0.1 * var, f'{emp:.3e} vs {var:.3e}')
det = v9.decode_int8(v9.encode_int8(x, 512), 'cpu')[0]
check('deterministic 8-bit error <= omega ||x||^2', float(((det - x).double() ** 2).sum()) <= omega * float(x.double().norm() ** 2))
check('u8^2 / u16^2 is about 3.3e4', 3.2e4 < omega / u ** 2 < 3.4e4, f'{omega / u ** 2:.4g}')


# ---------------------------------------------------------------- 4. Lemma 2 and Theorem 1 on quadratic clients
def q8(vec, g):
    t = torch.from_numpy(vec.astype(np.float32))
    return v9.decode_int8(v9.encode_int8(t, 512, g), 'cpu')[0].double().numpy()


def h16(vec):
    return vec.astype(np.float32).astype(np.float16).astype(np.float64)


d, N, K = 600, 10, 8
Qd = np.linalg.qr(rng.normal(size=(d, d)))[0]
Hd = Qd @ np.diag(np.linspace(0.05, 1.0, d)) @ Qd.T
L = 1.0
pc = rng.dirichlet(np.ones(N) * 3)
cents = rng.normal(size=(N, d)) * 0.6
cbar = pc @ cents
sigma = 0.3
zeta2 = float(pc @ (np.linalg.norm((cents - cbar) @ Hd, axis=1) ** 2))
P = float(pc @ pc)
gradF = lambda x: Hd @ (x - cbar)
Fv = lambda x: 0.5 * (x - cbar) @ Hd @ (x - cbar) + 0.5 * float(pc @ np.einsum('ij,jk,ik->i', cents - cbar, Hd, cents - cbar))
Fstar = Fv(cbar)
eta = 1 / (8 * L * K)

# Lemma 2: one round from a fixed broadcast, Monte Carlo over the noise
x0 = rng.normal(size=d) * 2
B = eta ** 2 * sigma ** 2 + 9 * K * eta ** 2 * (zeta2 + np.linalg.norm(gradF(x0)) ** 2)
drift = np.zeros(K + 1)
for rep in range(200):
    for i in range(N):
        vv = x0.copy()
        for k in range(K + 1):
            drift[k] += pc[i] * np.linalg.norm(vv - x0) ** 2 / 200
            if k < K:
                vv = vv - eta * (Hd @ (vv - cents[i]) + sigma / math.sqrt(d) * rng.normal(size=d))
check('Lemma 2 drift <= e k B for every k <= K', all(drift[k] <= math.e * k * B + 1e-15 for k in range(K + 1)),
      f'worst ratio {max(drift[k] / (math.e * k * B) for k in range(1, K + 1)):.3f}')

for variant in ('FedQuarter', 'FedQuarter-8'):
    T = 300
    w = rng.normal(size=d) * 3
    what = h16(w)
    Phi0 = Fv(what) - Fstar
    gsum, R2 = 0.0, 0.0
    for t in range(T):
        gsum += np.linalg.norm(gradF(what)) ** 2
        ups = []
        for i in range(N):
            vv = what.copy()
            for _ in range(K):
                vv = vv - eta * (Hd @ (vv - cents[i]) + sigma / math.sqrt(d) * rng.normal(size=d))
            delta = vv - what
            ups.append(h16(delta) if variant == 'FedQuarter' else q8(delta, torch.Generator().manual_seed(10_000 * t + i)))
        w = what + pc @ np.array(ups)
        R2 = max(R2, float(w @ w))
        what = h16(w)
    lhs = gsum / T
    common = 5 * Phi0 / (eta * K * T) + 10 * eta * L * sigma ** 2 * P + 4 * eta ** 2 * L ** 2 * K * sigma ** 2 + 31 * eta ** 2 * L ** 2 * K ** 2 * zeta2
    if variant == 'FedQuarter':
        rhs = common + u * u * (82 * sigma ** 2 / K + 734 * zeta2) + 30 * (u * u * R2 + 2 * d * eps0 ** 2) / (eta * K) ** 2
    else:
        rhs = common + omega * eta * L * (14 * sigma ** 2 + 123 * K * zeta2) + 15 * (u * u * R2 + d * eps0 ** 2) / (eta * K) ** 2
    check(f'Theorem 1 bound holds for {variant} on quadratic clients', lhs <= rhs, f'measured {lhs:.4g} <= bound {rhs:.4g}')

# quarter rounds alone (exact exchanges, K = 4E with E = K/2 above, half the rounds of the FedQuarter run): Omega = 0
Kq, Tq = 2 * K, 150
eta_q = 1 / (8 * L * Kq)
w = rng.normal(size=d) * 3
Phi0, gsum = Fv(w) - Fstar, 0.0
for t in range(Tq):
    gsum += np.linalg.norm(gradF(w)) ** 2
    ups = []
    for i in range(N):
        vv = w.copy()
        for _ in range(Kq):
            vv = vv - eta_q * (Hd @ (vv - cents[i]) + sigma / math.sqrt(d) * rng.normal(size=d))
        ups.append(vv - w)
    w = w + pc @ np.array(ups)
rhs = (5 * Phi0 / (eta_q * Kq * Tq) + 10 * eta_q * L * sigma ** 2 * P + 4 * eta_q ** 2 * L ** 2 * Kq * sigma ** 2
       + 31 * eta_q ** 2 * L ** 2 * Kq ** 2 * zeta2)
check('Theorem 1 bound holds for exact FedAvg with K = 4E (quarter rounds alone)', gsum / Tq <= rhs, f'measured {gsum / Tq:.4g} <= bound {rhs:.4g}')
# Remark (i): K = 4E gives drift 16 eta^2 L^2 E sigma^2 + 496 eta^2 L^2 E^2 zeta^2, and 496 > 124 + 734 (u / (eta L E))^2 iff eta L E > 1.4 u
thr = math.sqrt(734 / (496 - 124))
check('Remark (i) constants', 4 * 4 == 16 and 31 * 16 == 496 and 31 * 4 == 124 and f'{thr:.1f}' == '1.4' and f'{thr * u:.1e}' == '6.9e-04',
      f'threshold {thr:.4f} u = {thr * u:.3e}')
for ele in (0.5 * thr * u, 2 * thr * u):     # the comparison flips at the threshold
    check(f'Remark (i) comparison at eta L E = {ele:.1e}', (496 * ele ** 2 > 124 * ele ** 2 + 734 * u * u) == (ele > thr * u))

print('ALL APPENDIX CHECKS PASS' if all(OK) else f'{OK.count(False)} CHECKS FAILED')
