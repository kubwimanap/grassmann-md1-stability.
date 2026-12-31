"""Experiments for: Stochastic Stability Analysis of Grassmann Manifold Optimization
Under State-Dependent Gradient Noise (revised). Needs numpy only.
f(X) = -1/2 tr(X'CX) on Gr(n,p); L = lambda_1 - lambda_n."""
import numpy as np, csv, sys, os
DATA, OUT = sys.argv[1:3]     # folder with the five CSV files, output folder

def save(name, head, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
T = lambda A: np.swapaxes(A, -1, -2)
def orth(Y):                       # same subspace as polar and QR
    for _ in range(2): Y = T(np.linalg.solve(np.linalg.cholesky(T(Y)@Y), T(Y)))
    return Y
fro2 = lambda A: (A**2).sum((-1, -2))
def fval(C, X): return -0.5*(X*(C@X)).sum((-1, -2))
def grad(C, X): Y = C@X; return -(Y - X@(T(X)@Y))
def dist(X, U): return np.sqrt(np.maximum(0, X.shape[-1] - fro2(T(U)@X)))

def load():
    C0 = np.loadtxt(DATA+"/synthetic_covariance_100x100.csv", delimiter=",", skiprows=1); D = {}
    # file, columns before the data, p, divide every column by its standard deviation?
    for n, f, skip, p, std in [("Digits", "digits_1797x64.csv", 1, 3, False), ("COIL-100", "coil100_gray_7200x1024.csv", 2, 6, True),
                               ("Indian Pines", "indian_pines_5329x200.csv", 3, 4, True), ("Pavia Centre", "pavia_centre_21960x102.csv", 2, 3, True)]:
        A = np.loadtxt(DATA+"/"+f, delimiter=",", skiprows=1, encoding="utf-8-sig")[:, skip:]; A = A-A.mean(0)
        if std: A = A/A.std(0)
        w = np.linalg.eigvalsh(A.T@A/len(A)); print(n, A.shape, "p", p, "relative eigengap %.4f" % ((w[-p]-w[-p-1])/(w[-1]-w[0])), flush=True)
        A = A/np.sqrt(w[-1]-w[0]); D[n] = (A, A.T@A/len(A), p)          # scaled so that L = 1
    return C0, D
def spec(C, p):
    w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    return w, V, w[0]-w[-1], w[p-1]-w[p], -0.5*w[:p].sum()

C0, D = load(); w = np.linalg.eigvalsh(C0); C10 = C0*10/(w[-1]-w[0])

# ---------- E1 idempotency defect and distance to the manifold
def e1():
    r = np.random.default_rng(1); n, p = 100, 10; rows = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        a = {k: [] for k in "rogd"}
        for _ in range(100):
            Q = np.linalg.qr(r.standard_normal((n, n)))[0]; P = Q[:, :p]@Q[:, :p].T
            for k in "ro":
                B = r.standard_normal((p, n-p)) if k == "r" else np.outer(r.standard_normal(p), r.standard_normal(n-p))
                E = Q[:, :p]@B@Q[:, p:].T; E = E+E.T; E *= eps/np.linalg.norm(E); M = P+E
                a[k].append(np.linalg.norm(M@M-M)/eps**2)
                if k == "o":
                    ww, V = np.linalg.eigh(M); a["d"].append(np.linalg.norm(M-V[:, -p:]@V[:, -p:].T)/eps**2)
            S = r.standard_normal((n, n)); S = S+S.T; S *= eps/np.linalg.norm(S); M = P+S
            a["g"].append(np.linalg.norm(M@M-M)/eps)
        rows.append([eps]+[f(a[k]) for k in "rodg" for f in (np.mean, np.std)])
    save("table_idempotency.csv", ["eps", "random_mean", "random_sd", "rankone_mean", "rankone_sd", "dist_rankone_mean", "dist_rankone_sd", "generic_over_eps_mean", "generic_over_eps_sd"], rows)
    for x in rows: print("E1", ["%.4g" % v for v in x])

# ---------- E2 retraction smoothness with L = lambda_1 - lambda_n
def retr(X, Z, kind):
    if kind == "polar/QR": return np.linalg.qr(X+Z)[0]
    W, s, Qt = np.linalg.svd(Z, full_matrices=False)
    ph = s if kind == "exponential" else 0.5*np.arctan(2*s)
    return (X@Qt.T)*np.cos(ph)+W*np.sin(ph)
def e2():
    r = np.random.default_rng(2); rows = []
    for name, C, p in [("Synthetic", C10, 10)]+[(k, v[1], v[2]) for k, v in D.items()]:
        w, V, L, gap, fs = spec(C, p); n = len(C)
        for kind in ("polar/QR", "projection", "exponential"):
            bad = 0; m = 0; N = 0; worst = 0
            for t in range(3000):
                X = np.linalg.qr(r.standard_normal((n, p)) if t % 3 == 0 else V[:, :p]+10.**r.uniform(-3, 0)*r.standard_normal((n, p)))[0]
                if t % 3 == 2: Z = np.outer(V[:, -1], np.eye(p)[r.integers(p)]); Z -= X@(X.T@Z)
                else: Z = r.standard_normal((n, p)); Z -= X@(X.T@Z)
                Z *= 10.**r.uniform(-2, 1.5)/np.linalg.norm(Z)
                G = grad(C, X); q = 0.5*L*(Z**2).sum(); rem = fval(C, retr(X, Z, kind))-fval(C, X)-(G*Z).sum()
                N += 1; bad += rem > q+1e-11*max(1, L)*(1+q); m = max(m, rem/q) if q > 1e-3*L else m
            X = V[:, :p].copy(); Z = np.zeros((n, p)); Z[:, 0] = 0.01*V[:, -1]      # sharpness example
            sh = (fval(C, retr(X, Z, kind))-fval(C, X))/(0.5*L*1e-4)
            rows.append([name, n, p, kind, N, int(bad), m, sh])
    save("check_smoothness.csv", ["problem", "n", "p", "retraction", "tests", "violations", "largest_ratio", "sharpness_example_ratio"], rows)
    for x in rows: print("E2", x)

# ---------- E3 exact critical step for expected decrease near the solution
def e3():
    w, V, L, gap, fs = spec(C10, 10); rows = []
    X = V[:, :10].copy(); th = 1e-3; X[:, 0] = np.cos(th)*V[:, 0]+np.sin(th)*V[:, -1]; G = grad(C10, X); f0 = fval(C10, X)
    for s2 in (0, 1, 4, 9):
        h = lambda e: np.mean([fval(C10, orth(X-e*(1+x)*G)) for x in (-np.sqrt(s2), np.sqrt(s2))])-f0
        lo, hi = 1e-4, 1.
        for _ in range(60): mid = (lo+hi)/2; lo, hi = (mid, hi) if h(mid) < 0 else (lo, mid)
        rows.append([s2, 1/(L*(1+s2)), 2/(L*(1+s2)), lo])
    save("table_threshold.csv", ["sigma1_sq", "safe_step", "critical_step_theory", "critical_step_computed"], rows)
    for x in rows: print("E3", ["%.5g" % v for v in x])

# ---------- E4 stationary gradient at a common step
def noisy_run(C, X, eta, s0, s1, K, r, burn):
    n, p = X.shape[-2:]; S = len(X); acc = np.zeros(S)
    for k in range(K):
        G = grad(C, X)
        if k >= burn: acc += fro2(G)
        N = r.standard_normal(X.shape); N -= X@(T(X)@N); N *= s0/np.sqrt(p*(n-p))
        X = orth(X-eta*(G*(1+s1*r.choice([-1., 1.], (S, 1, 1)))+N))
    return acc/(K-burn)
def e4():
    rows = []; eta, s0 = 0.01, 0.1; C2 = np.diag([10., 0.])
    for s2 in (0, 1, 4, 9):
        r = np.random.default_rng(40+s2); L = 10.
        b = L*eta*s0**2/(2-L*eta*(1+s2))
        a2 = noisy_run(C2, np.tile(np.eye(2)[:, :1], (300, 1, 1)), eta, s0, np.sqrt(s2), 6000, r, 500)
        V = spec(C10, 10)[1]; a = noisy_run(C10, np.tile(V[:, :10], (30, 1, 1)), eta, s0, np.sqrt(s2), 6000, r, 1500)
        rows.append([s2, b, a2.mean(), a2.std(ddof=1)/np.sqrt(len(a2)), a.mean(), a.std(ddof=1)/np.sqrt(len(a))])
    save("table_bias.csv", ["sigma1_sq", "bound", "Gr(2,1)_mean", "Gr(2,1)_se", "Gr(100,10)_mean", "Gr(100,10)_se"], rows)
    for x in rows: print("E4", ["%.5g" % v for v in x])

# ---------- E5 real data: minibatch plus column sampling
def nu2(A, X): Y = A@X; a = (Y**2).sum(1); return ((A**2).sum(1)-a)@a/len(A)
def e5(S=30, K=2000, b=32):
    rows = []; curves = []; md = []
    for name, (A, C, p) in D.items():
        w, V, L, gap, fs = spec(C, p); n = len(C); m4 = ((A**2).sum(1)**2).mean(); r = np.random.default_rng(5)
        X0 = np.linalg.qr(r.standard_normal((S, n, p)))[0]
        for q in (1.0, 0.5, 0.2):
            s1 = 1/q-1; s0 = m4/(4*b*q); safe = 1/(L*(1+s1)); D0 = p*L/2
            X = X0[0]; G = grad(C, X); g2 = (G**2).sum(); ex = s1*g2+(nu2(A, X)-g2)/(b*q)
            rr = np.random.default_rng(6); M = 20000; acc = 0.
            for _ in range(20):
                B = A[rr.integers(len(A), size=(M//20, b))]; Y = B@X; E = T(B)@Y/b; Gb = -(E-X@(X.T@E))
                acc += fro2(Gb*(rr.random((M//20, 1, p)) < q)/q-G).sum()
            md.append([name, q, s1, s0, g2, ex, acc/M, s0+s1*g2])
            steps = {"1/L (noise ignored)": 1/L, "rule 1": safe, "rule 2": min(safe, np.sqrt(2*D0/(L*s0*K)))}
            for g in (-8, -7, -6, -5, -4, -3, -2, -1, 0): steps["grid 2^%d/L" % g] = 2.**g/L
            for lab, eta in steps.items():
                rg = np.random.default_rng(7); X = X0.copy(); tot = np.zeros(S); tr = []
                for k in range(K):
                    if k % 5 == 0:                       # exact gradient, for the record only
                        g2k = fro2(grad(C, X)); tot += g2k
                        if k % 20 == 0: tr.append(g2k.mean())
                    B = A[rg.integers(len(A), size=(S, b))]; Y = B@X; E = T(B)@Y/b; Gb = -(E-X@(T(X)@E))
                    X = orth(X-eta*Gb*(rg.random((S, 1, p)) < q)/q)
                av = tot/(K/5); ds = dist(X, V[:, :p]); fe = (fval(C, X)-fs)
                x = L*eta*(1+s1); d0 = (fval(C, X0)-fs).mean()
                bd = (2*d0/(eta*K)+L*eta*s0)/(2-x) if x < 2 else np.nan
                rows.append([name, n, p, gap/L, q, s1, s0, lab, eta*L, av.mean(), av.std(ddof=1), bd, fe.mean(), fe.std(ddof=1), ds.mean(), ds.std(ddof=1)])
                if not lab.startswith("grid"): curves += [[name, q, lab, 20*i, v] for i, v in enumerate(tr)]
        print("E5 done", name, flush=True)
    save("realdata_all_runs.csv", ["dataset", "n", "p", "relative_gap", "q", "sigma1_sq", "sigma0_sq", "step_rule", "step_times_L", "avg_grad_sq", "sd", "theorem_bound", "final_excess_f", "sd_f", "final_dist", "sd_dist"], rows)
    save("realdata_curves.csv", ["dataset", "q", "step_rule", "iteration", "mean_grad_sq"], curves)
    save("check_noise_model.csv", ["dataset", "q", "sigma1_sq", "sigma0_sq", "grad_sq", "exact_noise", "monte_carlo_noise", "MD1_bound"], md)
    for x in md: print("MD1", x[0], ["%.4g" % v for v in x[1:]])
    for x in rows:
        if not x[7].startswith("grid"): print("E5", x[0], x[4], x[7], ["%.3g" % v for v in x[8:]])
    for nme in D:
        for q in (1., .5, .2):
            z = min((x for x in rows if x[0] == nme and x[4] == q and x[7].startswith("grid")), key=lambda x: x[9]); print("BEST", nme, q, z[7], ["%.3g" % v for v in z[8:]])

# ---------- E6 decreasing steps
def e6(S=20, K=20000):
    w, V, L, gap, fs = spec(C10, 10); r = np.random.default_rng(8); s2, s0 = 1., 1.; rows = []
    X0 = np.linalg.qr(r.standard_normal((S, 100, 10)))[0]; d0 = (fval(C10, X0)-fs).mean(); e0 = 1/(L*(1+s2))
    for a in (0.5, 0.75, 1.0):
        X = X0.copy(); num = 0; se = se2 = 0; rg = np.random.default_rng(9)
        for k in range(K):
            eta = e0*(k+1)**-a; G = grad(C10, X); g = fro2(G); num = num+eta*g; se += eta; se2 += eta**2
            if k+1 in (100, 1000, 10000, K): rows.append([a, k+1, (num/se).mean(), (2*d0+L*s0*se2)/se, g.mean()])
            N = rg.standard_normal(X.shape); N -= X@(T(X)@N); N *= np.sqrt(s0/900)
            X = orth(X-eta*(G*(1+np.sqrt(s2)*rg.choice([-1., 1.], (S, 1, 1)))+N))
    save("table_decreasing_steps.csv", ["exponent", "K", "weighted_average_grad_sq", "bound", "grad_sq_at_K"], rows)
    for x in rows: print("E6", ["%.4g" % v for v in x])

if __name__ == "__main__":
    for t in (e1, e2, e3, e4, e6, e5): t(); sys.stdout.flush()
