"""Gürültü modeli, filtreler, olay tespiti ve amaç fonksiyonu.
Noise model, filters, event detection and objective function."""
import numpy as np
from scipy import signal
from veri import hepsi

D = hepsi()
UC = list(D)
Q_V = 1 / 3.6          # hız ekranı 1 km/h çözünürlüklü -> 0,278 m/s kuantalama
Q_H = 1.0              # irtifa ekranı 1 km çözünürlüklü
SIG_V, SIG_H = 0.10, 0.05   # kuantalamadan önce küçük OCR/zaman titremesi
P_KAYIP = 0.01         # kayıp kare oranı (IFT-7'de %2,7, IFT-6/8'de <%1 gözlendi) -> doğrusal enterpolasyon

# ---------------- gürültü üretimi ----------------
def gurultulu(sinyal, ucus, rng):
    d = D[ucus]; t = d["t"]
    if sinyal == "v":
        x = np.round((d["v_ref"] + rng.normal(0, SIG_V, len(t))) / Q_V) * Q_V
    else:
        x = np.round((d["h_ref"] + rng.normal(0, SIG_H, len(t))) / Q_H) * Q_H
    k = rng.random(len(t)) < P_KAYIP; k[0] = k[-1] = False
    if k.any(): x[k] = np.interp(t[k], t[~k], x[~k])
    return x

def veri_seti(n, tohum):
    rng = np.random.default_rng(tohum)
    return {s: [[gurultulu(s, u, rng) for u in UC] for _ in range(n)] for s in ("v", "h")}

# ---------------- filtreler (nedensel, gerçek zamanlı) ----------------
FILTRELER = {
    "MA":          dict(sinir=[(1, 41)], tam=[True]),
    "FIR":         dict(sinir=[(3, 81), (0.005, 0.45)], tam=[True, False]),
    "Butterworth": dict(sinir=[(1, 8), (0.005, 0.45)], tam=[True, False]),
}

def katsayi(tip, p):
    if tip == "MA":
        N = int(round(p[0])); return np.ones(N) / N, np.array([1.0])
    if tip == "FIR":
        N = int(round(p[0])); N += (N % 2 == 0); fc = float(p[1])
        return signal.firwin(N, fc, window="hamming", fs=1.0), np.array([1.0])
    n = int(round(p[0])); fc = float(p[1])
    return signal.butter(n, fc, fs=1.0)

def uygula(b, a, x, sifir_faz=False):
    if sifir_faz:
        return signal.filtfilt(b, a, x, padlen=min(len(x) - 1, 3 * max(len(a), len(b))))
    zi = signal.lfilter_zi(b, a) * x[0]          # kararlı-durum başlangıcı: açılış geçici rejimi yok
    return signal.lfilter(b, a, x, zi=zi)[0]

def gecikme(b, a, f=0.005):
    """Alçak frekansta grup gecikmesi [s] (fs = 1 Hz)."""
    if len(a) == 1 and np.allclose(b, b[::-1]):
        return (len(b) - 1) / 2.0                 # doğrusal fazlı FIR: tam (N-1)/2 örnek
    w, gd = signal.group_delay((b, a), w=[f], fs=1.0)
    return float(gd[0])

# ---------------- olay tespiti ----------------
def olaylar(sinyal, t, x):
    if sinyal == "v":
        a = np.gradient(x)
        e1 = t[120 + np.argmax(x[120:200])]                              # MECO: hız tepesi
        i = np.where((t > e1) & (a <= -15))[0]; e2 = t[i[0]] if len(i) else np.nan   # geri dönüş yanması başlangıcı
        e3 = t[320 + np.argmax(x[320:381])]                              # alçalışta en yüksek hız
        i = np.where((t >= 385) & (a <= -30))[0]; e4 = t[i[0]] if len(i) else t[-1]   # iniş yanması başlangıcı
        return np.array([e1, e2, e3, e4])
    ia = np.argmax(x); e5 = t[ia]                                         # apoje
    i = np.where((t > e5) & (x <= 40))[0]; e6 = t[i[0]] if len(i) else np.nan       # 40 km'den iniş
    return np.array([e5, e6])

OLAY_ADLARI = {"v": ["MECO", "Geri dönüş yanması", "En yüksek alçalış hızı", "İniş yanması"], "h": ["Apoje", "40 km iniş"]}
OLAY_EN = {"v": ["MECO", "Boostback burn", "Peak descent speed", "Landing burn"], "h": ["Apogee", "40 km descent"]}
GERCEK = {s: {u: olaylar(s, D[u]["t"], D[u][s + "_ref"]) for u in UC} for s in ("v", "h")}
TUREV_GERCEK = {s: {u: D[u][s + "_spl"].derivative()(D[u]["t"]) for u in UC} for s in ("v", "h")}

# ---------------- metrikler ve amaç ----------------
def metrikler(sinyal, X, b, a, sifir_faz=False):
    """RMSE'ler grup gecikmesi kadar kaydırılmış referansa göre (şekil bozulması + kalan gürültü);
    gecikme ayrıca ölçülür; olay zamanları gerçek zamanlı (kaydırmasız) değerlendirilir."""
    tau = 0.0 if sifir_faz else gecikme(b, a)
    ex, ed, et = [], [], []
    for real in X:
        for u, x in zip(UC, real):
            y = uygula(b, a, x, sifir_faz)
            t = D[u]["t"]; spl = D[u][sinyal + "_spl"]
            ref = spl(t - tau); dref = spl.derivative()(t - tau)      # tam kesirli gecikmeli referans
            m = t >= 30                         # ilk 30 s'de kaydırma sınır etkisini dışarıda bırak
            ex.append(np.sqrt(np.mean((y - ref)[m] ** 2)))
            ed.append(np.sqrt(np.mean((np.gradient(y) - dref)[m] ** 2)))
            et.append(np.abs(olaylar(sinyal, t, y) - GERCEK[sinyal][u]))
    et = np.nan_to_num(np.array(et), nan=60.0)
    return dict(rmse=float(np.mean(ex)), rmse_turev=float(np.mean(ed)), olay=float(et.mean()),
                olay_ayri=et.mean(0).tolist(), olay_maks=float(et.max()), gecikme=tau)

HAM = {}
def ham_referans(X):
    for s in ("v", "h"):
        HAM[s] = metrikler(s, X[s], np.array([1.0]), np.array([1.0]))

def amac(sinyal, m):
    """J = RMSE/RMSE_ham + RMSE_türev/RMSE_türev,ham + gecikme/5 s + ortalama olay hatası/5 s (küçük = iyi)."""
    r = HAM[sinyal]
    return m["rmse"] / r["rmse"] + m["rmse_turev"] / r["rmse_turev"] + m["gecikme"] / 5.0 + m["olay"] / 5.0
