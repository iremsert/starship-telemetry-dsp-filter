"""Ana deney: ızgara (küresel optimum), GA ve PSO (10 koşu), 200 senaryoluk test.
Kullanım: python deney.py   (yaklaşık 10-15 dk)"""
import os, json, time
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
import model as M
from optimizasyon import ALGORITMALAR

OUT = os.path.join(M.__dict__["__file__"].rsplit(os.sep, 2)[0], "sonuclar_results"); os.makedirs(OUT, exist_ok=True)
N_EGITIM, N_TEST, N_KOSU, POP, ITER = 20, 200, 10, 16, 25
XE = M.veri_seti(N_EGITIM, 1); M.ham_referans(XE)

def norm(tip, p):
    p = list(p); p[0] = int(round(p[0]))
    if tip == "FIR": p[0] += (p[0] % 2 == 0)
    if len(p) > 1: p[1] = round(float(p[1]), 4)
    return tuple(p)

CACHE = {}
def J(sinyal, tip, p, sf=False):
    k = (sinyal, tip, norm(tip, p), sf)
    if k not in CACHE:
        b, a = M.katsayi(tip, k[2]); CACHE[k] = M.amac(sinyal, M.metrikler(sinyal, XE[sinyal], b, a, sf))
    return CACHE[k]

# 1) Izgara: küresel optimum (doğrulama için)
izgara, opt = [], {}
FC = np.round(np.linspace(0.005, 0.45, 90), 4)
for s in ("v", "h"):
    for tip, d in M.FILTRELER.items():
        if tip == "MA": pts = [(n,) for n in range(1, 42)]
        elif tip == "FIR": pts = [(n, fc) for n in range(3, 82, 2) for fc in FC]
        else: pts = [(n, fc) for n in range(1, 9) for fc in FC]
        for p in pts: izgara.append(dict(sinyal=s, filtre=tip, p0=p[0], p1=p[1] if len(p) > 1 else np.nan, J=J(s, tip, p)))
        g = [r for r in izgara if r["sinyal"] == s and r["filtre"] == tip]; b = min(g, key=lambda r: r["J"])
        opt[(s, tip)] = b; print("ızgara", s, tip, b, flush=True)
# çevrimdışı (sıfır fazlı) Butterworth için ayrı ızgara: gecikme yok, yalnız gürültü-bozulma dengesi
for s in ("v", "h"):
    g = [dict(sinyal=s, filtre="Butterworth-sifirfaz", p0=n, p1=fc, J=J(s, "Butterworth", (n, fc), True)) for n in range(1, 9) for fc in FC]
    izgara += g; opt[(s, "BWsf")] = min(g, key=lambda r: r["J"]); print("ızgara sıfır faz", s, opt[(s, "BWsf")], flush=True)
pd.DataFrame(izgara).to_csv(os.path.join(OUT, "izgara.csv"), index=False)

# 2) GA ve PSO
kos, egriler = [], {}
for s in ("v", "h"):
    for tip, d in M.FILTRELER.items():
        lb = [x[0] for x in d["sinir"]]; ub = [x[1] for x in d["sinir"]]
        for alg, fn in ALGORITMALAR.items():
            egriler[f"{s}|{tip}|{alg}"] = []
            for k in range(1, N_KOSU + 1):
                t0 = time.time()
                x, fx, eg = fn(lambda p: J(s, tip, p), lb, ub, POP, ITER, seed=k)
                p = norm(tip, x)
                kos.append(dict(sinyal=s, filtre=tip, algoritma=alg, kosu=k, J=fx, p0=p[0], p1=p[1] if len(p) > 1 else np.nan,
                                bulundu=bool(fx <= opt[(s, tip)]["J"] * 1.01), sure=time.time() - t0))
                egriler[f"{s}|{tip}|{alg}"].append(eg.tolist())
            print(s, tip, alg, "ort J", np.mean([r["J"] for r in kos[-N_KOSU:]]), "başarı", sum(r["bulundu"] for r in kos[-N_KOSU:]), flush=True)
K = pd.DataFrame(kos); K.to_csv(os.path.join(OUT, "tum_kosular.csv"), index=False)
json.dump(egriler, open(os.path.join(OUT, "yakinsama.json"), "w"))

oz = []
for (s, tip), g in K.groupby(["sinyal", "filtre"], sort=False):
    a, b = g[g.algoritma == "GA"].J, g[g.algoritma == "PSO"].J
    p = mannwhitneyu(a, b).pvalue if (a.std() > 0 or b.std() > 0) else 1.0
    for alg, gg in g.groupby("algoritma"):
        e = np.array(egriler[f"{s}|{tip}|{alg}"]); Jo = opt[(s, tip)]["J"]
        # GA: elit iki birey yeniden değerlendirilmez -> ilk nesil POP, sonrakiler POP-2 değerlendirme
        adim = POP - 2 if alg == "GA" else POP
        ev = [POP + int(np.argmax(np.array(c) <= Jo * 1.01)) * adim for c in e if min(c) <= Jo * 1.01]
        oz.append(dict(sinyal=s, filtre=tip, algoritma=alg, J_izgara=Jo, J_ort=gg.J.mean(), J_std=gg.J.std(), J_en_iyi=gg.J.min(),
                       basari=f"{gg.bulundu.sum()}/{N_KOSU}", deger_ort=np.mean(ev) if ev else np.nan, p_GA_PSO=p))
pd.DataFrame(oz).to_csv(os.path.join(OUT, "ozet_egitim.csv"), index=False)

# 3) Test: 200 yeni gerçekleme
XT = M.veri_seti(N_TEST, 12345)
def test_satiri(s, ad, b, a, sf=False, par=""):
    m = M.metrikler(s, XT[s], b, a, sf)
    return dict(sinyal=s, yontem=ad, parametre=par, J=M.amac(s, m), rmse=m["rmse"], rmse_turev=m["rmse_turev"],
                gecikme=m["gecikme"], olay=m["olay"], olay_maks=m["olay_maks"], **{f"olay_{i+1}": v for i, v in enumerate(m["olay_ayri"])})
T = []
for s in ("v", "h"):
    T.append(test_satiri(s, "Ham (filtresiz)", np.array([1.0]), np.array([1.0])))
    for tip in M.FILTRELER:
        g = K[(K.sinyal == s) & (K.filtre == tip)].sort_values("J").iloc[0]
        p = (int(g.p0),) if tip == "MA" else (int(g.p0), float(g.p1))
        b, a = M.katsayi(tip, p)
        par = f"N={p[0]}" if tip == "MA" else (f"N={p[0]}, fc={p[1]:.3f} Hz" if tip == "FIR" else f"n={p[0]}, fc={p[1]:.3f} Hz")
        T.append(test_satiri(s, f"{tip} ({g.algoritma})", b, a, par=par))
    o = opt[(s, "BWsf")]; b, a = M.katsayi("Butterworth", (o["p0"], o["p1"]))
    T.append(test_satiri(s, "Butterworth sıfır faz (çevrimdışı)", b, a, True, f"n={int(o['p0'])}, fc={o['p1']:.3f} Hz"))
pd.DataFrame(T).to_csv(os.path.join(OUT, "test_sonuclari.csv"), index=False)
json.dump({s: M.HAM[s] for s in M.HAM}, open(os.path.join(OUT, "ham_egitim.json"), "w"))
print(pd.DataFrame(T).round(3).to_string())
