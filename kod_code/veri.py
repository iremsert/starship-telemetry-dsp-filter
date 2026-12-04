"""Veri yükleme ve referans oluşturma / Data loading and reference construction.
Kaggle Starship IFT-6/7/8 OCR telemetrisi; Super Heavy booster hız (km/h) ve irtifa (km), 1 Hz."""
import os
import numpy as np, pandas as pd
from scipy.interpolate import make_smoothing_spline

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "veri_data")
UCUSLAR = ["IFT-6", "IFT-7", "IFT-8"]
T_SON = 400            # analiz penceresi 0-400 s (yakalama sonrası OCR anlamsız)
FS = 1.0               # örnekleme frekansı [Hz]


def yukle(ucus):
    d = pd.read_csv(os.path.join(VERI, ucus.lower().replace("-", "") + "_results.csv"))
    d["t"] = pd.to_timedelta(d["time"]).dt.total_seconds()
    d = d[d.booster_speed.notna()].drop_duplicates("t").sort_values("t")
    t = np.arange(0, T_SON + 1, 1.0)
    v = np.interp(t, d.t, d.booster_speed) / 3.6          # m/s
    h = np.interp(t, d.t, d.booster_altitude)              # km
    eksik = len(t) - np.isin(t, d.t.values).sum()
    return t, v, h, eksik


def referans(t, x, lam=None):
    """Sıfır fazlı, GCV ile ayarlanan yumuşatma spline'ı: 'gerçek' sinyalin en iyi çevrimdışı kestirimi.
    Sürekli spline nesnesi döner; böylece kesirli gecikmeli referans tam hesaplanabilir."""
    return make_smoothing_spline(t, x, lam=lam)


def hampel_maske(x, k=5, n=4.0):
    """Hampel aykırı değer maskesi (yalnızca gürültü istatistiği için)."""
    m = np.zeros(len(x), bool)
    for i in range(len(x)):
        a, b = max(0, i - k), min(len(x), i + k + 1)
        med = np.median(x[a:b]); mad = 1.4826 * np.median(np.abs(x[a:b] - med))
        m[i] = abs(x[i] - med) > n * max(mad, 1e-9)
    return m


def hepsi():
    out = {}
    for u in UCUSLAR:
        t, v, h, eks = yukle(u)
        sv, sh = referans(t, v), referans(t, h)
        out[u] = dict(t=t, v=v, h=h, v_ref=sv(t), h_ref=sh(t), v_spl=sv, h_spl=sh, eksik=eks)
    return out
