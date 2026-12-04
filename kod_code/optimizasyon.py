"""GA (Melih Demir) ve PSO (İrem Sert): karışık tamsayılı filtre parametreleri için.
Tamsayı değişkenler (pencere uzunluğu, filtre derecesi) değerlendirmede yuvarlanır."""
import numpy as np

def ga(f, lb, ub, pop=16, iters=25, seed=0, pc=0.9, pm=0.2, alpha=0.5):
    r = np.random.default_rng(seed); lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D, R = len(lb), ub - lb
    X = lb + r.random((pop, D)) * R; F = np.array([f(x) for x in X]); egri = [F.min()]
    for _ in range(iters - 1):
        s = np.argsort(F); yeni = [X[s[0]].copy(), X[s[1]].copy()]
        def sec():
            k = r.integers(0, pop, 3); return X[k[np.argmin(F[k])]]
        while len(yeni) < pop:
            p1, p2 = sec(), sec()
            if r.random() < pc:
                lo, hi = np.minimum(p1, p2), np.maximum(p1, p2); I = hi - lo
                c = r.uniform(lo - alpha * I, hi + alpha * I)
            else: c = p1.copy()
            m = r.random(D) < pm; c[m] += r.normal(0, 0.1 * R[m])
            yeni.append(np.clip(c, lb, ub))
        X = np.array(yeni); F = np.r_[F[s[:2]], [f(x) for x in X[2:]]]
        egri.append(F.min())
    i = np.argmin(F); return X[i], F[i], np.minimum.accumulate(egri)

def pso(f, lb, ub, pop=16, iters=25, seed=0, c1=2.0, c2=2.0, wmax=0.9, wmin=0.4, vmax=0.2):
    r = np.random.default_rng(seed); lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    D, R = len(lb), ub - lb; Vm = vmax * R
    X = lb + r.random((pop, D)) * R; V = r.uniform(-Vm, Vm, (pop, D))
    F = np.array([f(x) for x in X]); P, PF = X.copy(), F.copy(); g = np.argmin(PF); egri = [PF[g]]
    for it in range(1, iters):
        w = wmax - (wmax - wmin) * it / (iters - 1)
        V = np.clip(w * V + c1 * r.random((pop, D)) * (P - X) + c2 * r.random((pop, D)) * (P[g] - X), -Vm, Vm)
        X = np.clip(X + V, lb, ub); F = np.array([f(x) for x in X])
        b = F < PF; P[b], PF[b] = X[b], F[b]; g = np.argmin(PF); egri.append(PF[g])
    return P[g], PF[g], np.array(egri)

ALGORITMALAR = {"GA": ga, "PSO": pso}
