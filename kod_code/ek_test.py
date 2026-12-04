"""Ek test: iniş irtifası için iki Butterworth havzasını (n=2 güçlü yumuşatma / n=1 düşük gecikme) ayrı ayrı test et
ve Pareto eğrisi verisini üret."""
import os, json
import numpy as np, pandas as pd
import model as M
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar_results")
XE = M.veri_seti(20, 1); M.ham_referans(XE); XT = M.veri_seti(200, 12345)
k = pd.read_csv(os.path.join(OUT, "tum_kosular.csv"))
T = pd.read_csv(os.path.join(OUT, "test_sonuclari.csv"))
g = k[(k.sinyal == "h") & (k.filtre == "Butterworth")]
ekle = []
for n, alt in [(2, "güçlü yumuşatma"), (1, "düşük gecikme")]:
    r = g[g.p0 == n].sort_values("J").iloc[0]
    b, a = M.katsayi("Butterworth", (n, r.p1)); m = M.metrikler("h", XT["h"], b, a)
    ekle.append(dict(sinyal="h", yontem=f"Butterworth {alt} ({r.algoritma})", parametre=f"n={n}, fc={r.p1:.3f} Hz",
                     J=M.amac("h", m), rmse=m["rmse"], rmse_turev=m["rmse_turev"], gecikme=m["gecikme"], olay=m["olay"],
                     olay_maks=m["olay_maks"], olay_1=m["olay_ayri"][0], olay_2=m["olay_ayri"][1], J_egitim=r.J))
T = T[~T.yontem.str.startswith("Butterworth (") | (T.sinyal == "v")]
T = pd.concat([T, pd.DataFrame(ekle)], ignore_index=True)
sira = {"Ham (filtresiz)": 0}
T["s"] = T.apply(lambda r: (0 if r.sinyal == "v" else 10) + (0 if r.yontem.startswith("Ham") else 1 if r.yontem.startswith("MA") else 2 if r.yontem.startswith("FIR") else 4 if "sıfır" in r.yontem else 3), axis=1)
T = T.sort_values(["s", "J"]).drop(columns="s"); T.to_csv(os.path.join(OUT, "test_sonuclari.csv"), index=False)
print(T.round(3).to_string())
# Pareto verisi (eğitim kümesi): türev hatası - gecikme
P = []
for tip, pts in [("MA", [(N,) for N in range(1, 16)]), ("Butterworth", [(n, fc) for n in (1, 2, 3, 4) for fc in np.round(np.linspace(0.02, 0.45, 44), 3)])]:
    for p in pts:
        b, a = M.katsayi(tip, p); m = M.metrikler("h", XE["h"], b, a)
        P.append(dict(filtre=tip, p0=p[0], p1=p[1] if len(p) > 1 else None, rmse=m["rmse"], rmse_turev=m["rmse_turev"], gecikme=m["gecikme"], olay=m["olay"], J=M.amac("h", m)))
pd.DataFrame(P).to_csv(os.path.join(OUT, "pareto_irtifa.csv"), index=False)
json.dump(M.HAM, open(os.path.join(OUT, "ham_egitim.json"), "w"))
