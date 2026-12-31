"""Second part of the experiments: convergence to the leading subspace (Proposition 3, Theorem 6)
and comparison with Riemannian Adam and SVRG. Usage: python ijcm_convergence.py DATA_FOLDER OUTPUT_FOLDER"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ijcm_experiments import *

def polar(Y):
    w, Q = np.linalg.eigh(T(Y)@Y); return Y@((Q/np.sqrt(w)[..., None, :])@T(Q))

# ---------- P3 identity and gradient bound
def p3():
    r = np.random.default_rng(11); rows = []
    for name, C, p in [("Synthetic", C10, 10)]+[(k, v[1], v[2]) for k, v in D.items()]:
        w, V, L, gap, fs = spec(C, p); n = len(C); U = V[:, :p]; ide = 0; mn = 9; bad = 0
        for t in range(2000):
            E = r.standard_normal((n, p)) if t % 2 or t % 4 == 0 else np.outer(V[:, p], np.eye(p)[p-1])
            X = np.linalg.qr(E if t % 4 == 0 else U+10.**r.uniform(-3, .3)*E)[0]
            c = np.linalg.svd(U.T@X)[1]; h = fval(C, X)-fs; G = grad(C, X); Z = U@np.linalg.inv(X.T@U)-X
            if c[-1] > 1e-3: ide = max(ide, abs(-(G*Z).sum()-2*h)/(2*h+1e-12*L*np.linalg.norm(Z)))
            q = (G**2).sum()/(2*gap*c[-1]**2*h); mn = min(mn, q); bad += q < 1-1e-6
        rows.append([name, 2000, ide, mn, bad])
    save("check_gradient_bound.csv", ["problem", "tests", "identity_max_relative_error", "smallest_ratio", "violations"], rows)
    for x in rows: print("P3", x)

# ---------- E7 rates of Theorem 6 on the synthetic problem
def e7(S=200, K=20000):
    w, V, L, gap, fs = spec(C10, 10); U = V[:, :10]; s2 = 1.; s0 = 1e-3; rows = []; r = np.random.default_rng(3)
    N = r.standard_normal((S, 100, 10)); N -= U@(U.T@N); N /= np.sqrt(fro2(N))[:, None, None]
    lo, hi = np.zeros(S), np.ones(S)
    for _ in range(50):                                   # starts with f - f* = delta/40
        m = (lo+hi)/2; h = fval(C10, orth(U+m[:, None, None]*N))-fs; lo = np.where(h < gap/40, m, lo); hi = np.where(h < gap/40, hi, m)
    X0 = orth(U+lo[:, None, None]*N); h0 = gap/40; safe = 1/(L*(1+s2)); k0 = 4*L*(1+s2)/gap
    for lab in ("constant", "decreasing"):
        X = X0.copy(); ok = np.ones(S, bool); rg = np.random.default_rng(4); se2 = 0
        for k in range(K+1):
            eta = safe/10 if lab == "constant" else 4/(gap*(k+k0))
            h = fval(C10, X)-fs; ok &= h <= gap/4
            if k in (0, 100, 1000, 5000, 20000):
                b = (1-eta*gap/2)**k*h0+L*eta*s0/gap if lab == "constant" else max(k0*h0, 8*L*s0/gap**2)/(k+k0)
                rows.append([lab, k, (dist(X, U)**2*ok).mean(), 2*b/gap, int((~ok).sum()), min(1, 4/gap*(h0+L*s0*se2/2))])
            se2 += eta**2; G = grad(C10, X); M = rg.standard_normal(X.shape); M -= X@(T(X)@M); M *= np.sqrt(s0/900)
            X = orth(X-eta*(G*(1+np.sqrt(s2)*rg.choice([-1., 1.], (S, 1, 1)))+M))
    save("table_convergence.csv", ["step", "K", "mean_dist_sq", "bound", "runs_that_left", "bound_on_leaving"], rows)
    for x in rows: print("E7", x[0], ["%.4g" % v for v in x[1:]])

# ---------- E8 methods at an equal number of processed samples
def run(A, C, p, V, L, gap, fs, method, lr, q, X0, budget=64000, b=32, marks=40):
    S, n, _ = X0.shape; r = np.random.default_rng(7); X = X0.copy(); N = len(A); s1 = 1/q-1; used = 0; k = 0; tr = []; left = np.zeros(S, bool); nxt = 0
    def mb(X, B): Y = B@X; E = T(B)@Y/b; return -(E-X@(T(X)@E))
    m = np.zeros_like(X); v = np.zeros((S, 1, 1)); k0 = 4*L*(1+s1)/gap; per = int(np.ceil(N/b)); snap = -1
    while used < budget:
        if used >= nxt: h = fval(C, X)-fs; tr.append(h); left |= h > gap/2; nxt += budget/marks
        if method == "svrg" and (snap < 0 or k-snap >= per): Xs = X.copy(); Gs = grad(C, Xs); snap = k; used += N
        B = A[r.integers(N, size=(S, b))]; g = mb(X, B); used += b
        if method == "svrg":
            used += b; W = mb(Xs, B)-Gs; O = T(Xs)@X; u, _, vt = np.linalg.svd(O); W = W@(u@vt); W -= X@(T(X)@W); g = g-W
        g = g*(r.random((S, 1, p)) < q)/q; k += 1
        if method == "adam":
            m = .9*m+.1*g; v = .999*v+.001*fro2(g)[:, None, None]
            Z = -lr*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8); X = polar(X+Z); m = m-X@(T(X)@m)
        else: X = orth(X-(4/(gap*(k-1+k0)) if method == "rule3" else lr)*g)
    return dist(X, V[:, :p]), fval(C, X)-fs, np.array(tr), left
def e8(S=20, K=2000, b=32):
    rows = []; curves = []
    for name, (A, C, p) in D.items():
        w, V, L, gap, fs = spec(C, p); n = len(C); m4 = ((A**2).sum(1)**2).mean(); r = np.random.default_rng(5); XR = np.linalg.qr(r.standard_normal((S, n, p)))[0]; XW = []
        for s in range(S):
            B = A[r.choice(len(A), len(A)//4, replace=False)]; XW.append(np.linalg.eigh(B.T@B/len(B))[1][:, ::-1][:, :p])
        XW = np.array(XW); h0 = (fval(C, XW)-fs)/gap; print(name, "warm start (f-f*)/delta: mean %.4f max %.4f" % (h0.mean(), h0.max()), flush=True)
        for start, X0, q in (("random", XR, 1.), ("random", XR, .2), ("warm", XW, .2)):
            s1 = 1/q-1; s0 = m4/(4*b*q); safe = 1/(L*(1+s1)); D0 = p*L/2 if start == "random" else gap/4
            J = [("Rule 1", "sgd", safe), ("Rule 2", "sgd", min(safe, np.sqrt(2*D0/(L*s0*K)))), ("Rule 3", "rule3", 0), ("Adam default 0.001", "adam", .001)]
            J += [("SGD 2^-%d/L" % j, "sgd", 2.**-j/L) for j in range(9)]+[("Adam 2^-%d" % j, "adam", 2.**-j) for j in range(1, 10)]+[("SVRG 2^-%d/L" % j, "svrg", 2.**-j/L) for j in range(9)]
            for lab, me, lr in J:
                ds, h, tr, left = run(A, C, p, V, L, gap, fs, me, lr, q, X0)
                rows.append([name, start, q, lab, lr, ds.mean(), ds.std(ddof=1), np.median(ds), h.mean(), h.std(ddof=1), int(left.sum()), int((h > gap/2).sum())])
                curves += [[name, start, q, lab, i, x] for i, x in enumerate(tr.mean(1))]
            for f in ("Rule 1", "Rule 2", "Rule 3", "Adam d", "SGD", "Adam 2", "SVRG"):
                z = min((x for x in rows if x[:3] == [name, start, q] and x[3].startswith(f)), key=lambda x: x[5]); print("E8", name, start, q, z[3], ["%.3g" % v for v in z[5:]], flush=True)
        save("methods_all_runs.csv", ["dataset", "start", "q", "method", "parameter", "mean_dist", "sd_dist", "median_dist", "mean_excess", "sd_excess", "runs_above_half_gap", "final_above_half_gap"], rows)
        save("methods_curves.csv", ["dataset", "start", "q", "method", "mark", "mean_excess"], curves)

if __name__ == "__main__":
    p3(); e7(); e8()
