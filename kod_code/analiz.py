"""Gerçek veride gürültü ve spektrum analizi (FFT / Welch). Çıktı: sonuclar/gurultu_analizi.csv, spektrum.json"""
import os, json
import numpy as np, pandas as pd
from scipy import signal
from veri import hepsi, FS
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar_results"); os.makedirs(OUT, exist_ok=True)
D = hepsi()
Q = {"v": 1 / 3.6, "h": 1.0}
rows, spec = [], {}
for u, d in D.items():
    spec[u] = {}
    for s in ("v", "h"):
        x, ref = d[s], d[s + "_ref"]; r = x - ref
        f, Px = signal.welch(signal.detrend(x), fs=FS, nperseg=128)
        _, Pr = signal.welch(r, fs=FS, nperseg=128)
        F = np.fft.rfftfreq(len(x), 1 / FS); X = np.abs(np.fft.rfft(signal.detrend(x) * np.hanning(len(x))))
        teori = Q[s] ** 2 / 12 / (FS / 2)                       # tek taraflı kuantalama gürültüsü PSD'si
        # sinyal bandı: toplam gücün %99'unu içeren frekans
        c = np.cumsum(Px) / Px.sum(); f99 = f[np.searchsorted(c, 0.99)]
        taban = np.median(Pr[f > 0.1])
        rows.append(dict(ucus=u, sinyal=s, eksik_ornek=d["eksik"], artik_std=r.std(), artik_mad=1.4826 * np.median(np.abs(r - np.median(r))),
                         kuantalama_teori_std=Q[s] / np.sqrt(12), bant_f99_Hz=f99, gurultu_tabani=taban, teori_taban=teori,
                         snr_dB=10 * np.log10(np.var(ref - np.polyval(np.polyfit(d["t"], ref, 1), d["t"])) / np.var(r))))
        spec[u][s] = dict(f=f.tolist(), Px=Px.tolist(), Pr=Pr.tolist(), F=F.tolist(), X=X.tolist(), teori=teori)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "gurultu_analizi.csv"), index=False)
json.dump(spec, open(os.path.join(OUT, "spektrum.json"), "w"))
print(pd.DataFrame(rows).round(4).to_string())
