"""Makale/sunum şekilleri (TR/EN). Kullanım: python sekiller.py tr|en"""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal
import model as M
DIL = sys.argv[1]; T = (lambda tr, en: tr) if DIL == "tr" else (lambda tr, en: en)
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(KOK, "sonuclar_results")
OUT = os.path.join(KOK, "sekiller_figures", DIL); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 10,
                     "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "stix"})
C = {"IFT-6": "#7b3fa0", "IFT-7": "#e07b00", "IFT-8": "#1f4e8c"}
FC = {"Ham": "#9aa3ad", "MA": "#2a6fdb", "FIR": "#1a9e5c", "BW2": "#c0392b", "BW1": "#e07b00", "SF": "#111111"}
def kaydet(f, ad): f.savefig(os.path.join(OUT, ad)); plt.close(f); print(ad)
S = T("Süre [s]", "Time [s]")
D = M.D; rng = np.random.default_rng(7)
M.HAM.update(json.load(open(os.path.join(RES, "ham_egitim.json"))))

# 1) Veri ve kuantalama
f, ax = plt.subplots(2, 2, figsize=(11, 6.4))
for u, d in D.items():
    ax[0, 0].plot(d["t"], d["v"], color=C[u], lw=1, label=u)
    ax[0, 1].plot(d["t"], d["h"], color=C[u], lw=1, label=u)
    for e in M.GERCEK["v"][u]: ax[0, 0].axvline(e, color=C[u], ls=":", lw=.6)
d = D["IFT-8"]; m = (d["t"] >= 95) & (d["t"] <= 135)
ax[1, 0].step(d["t"][m], d["h"][m], where="mid", color=FC["Ham"], label=T("OCR (1 km çözünürlük)", "OCR (1 km resolution)"))
ax[1, 0].plot(d["t"][m], d["h_ref"][m], color="k", lw=1.4, label=T("Referans (spline)", "Reference (spline)"))
ax[1, 1].plot(d["t"], np.gradient(d["h"]) * 1000, color=FC["Ham"], lw=.6, label=T("Ham türev", "Raw derivative"))
ax[1, 1].plot(d["t"], d["h_spl"].derivative()(d["t"]) * 1000, color="k", lw=1.4, label=T("Referans", "Reference"))
ax[0, 0].set(xlabel=S, ylabel=T("Hız [m/s]", "Speed [m/s]"), title=T("(a) Booster hızı (noktalı: olaylar)", "(a) Booster speed (dotted: events)"))
ax[0, 1].set(xlabel=S, ylabel=T("İrtifa [km]", "Altitude [km]"), title=T("(b) Booster irtifası", "(b) Booster altitude"))
ax[1, 0].set(xlabel=S, ylabel=T("İrtifa [km]", "Altitude [km]"), title=T("(c) IFT-8, 95–135 s: kuantalama merdiveni", "(c) IFT-8, 95–135 s: quantization staircase"))
ax[1, 1].set(xlabel=S, ylabel=T("Dikey hız [m/s]", "Vertical speed [m/s]"), title=T("(d) İrtifanın türevi: 1 km'lik sıçramalar", "(d) Altitude derivative: 1 km jumps"), ylim=(-2500, 2500))
for a in ax.flat: a.legend(frameon=False, fontsize=8)
f.tight_layout(); kaydet(f, "veri.png")

# 2) Spektrum
sp = json.load(open(os.path.join(RES, "spektrum.json"))); g = pd.read_csv(os.path.join(RES, "gurultu_analizi.csv"))
f, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for i, (s, ad, bir) in enumerate([("v", T("Hız", "Speed"), "(m/s)²/Hz"), ("h", T("İrtifa", "Altitude"), "km²/Hz")]):
    for u in D:
        q = sp[u][s]; ax[i].semilogy(q["f"], q["Px"], color=C[u], lw=1.1, label=f"{u} " + T("sinyal", "signal"))
        ax[i].semilogy(q["f"], q["Pr"], color=C[u], lw=.8, ls="--")
    ax[i].axhline(sp["IFT-8"][s]["teori"], color="k", lw=1.2, ls=":", label=T("Kuantalama teorisi q²/(6·fs)", "Quantization theory q²/(6·fs)"))
    f99 = g[g.sinyal == s].bant_f99_Hz.max(); ax[i].axvspan(0, f99, color="#ffd84a", alpha=.35, label=T(f"Sinyal bandı (%99 güç) < {f99:.3f} Hz", f"Signal band (99% power) < {f99:.3f} Hz"))
    ax[i].set(xlabel=T("Frekans [Hz]", "Frequency [Hz]"), ylabel=f"PSD [{bir}]", title=f"({'ab'[i]}) {ad}: " + T("Welch PSD (kesikli: artık)", "Welch PSD (dashed: residual)"), xlim=(0, .5))
    ax[i].legend(frameon=False, fontsize=7, ncol=1)
f.tight_layout(); kaydet(f, "spektrum.png")

# 3) Amaç manzarası
iz = pd.read_csv(os.path.join(RES, "izgara.csv")); K = pd.read_csv(os.path.join(RES, "tum_kosular.csv"))
f, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
for s, c, lab in [("v", "#1f4e8c", T("hız", "speed")), ("h", "#c0392b", T("irtifa", "altitude"))]:
    x = iz[(iz.sinyal == s) & (iz.filtre == "MA")]; ax[0].plot(x.p0, x.J, "o-", ms=3, color=c, label=f"MA, {lab}")
    ax[0].axhline(M.amac(s, json.load(open(os.path.join(RES, "ham_egitim.json")))[s]), color=c, ls=":", lw=1)
ax[0].set(xlabel=T("Pencere uzunluğu N", "Window length N"), ylabel="J", title=T("(a) Hareketli ortalama (noktalı: ham)", "(a) Moving average (dotted: raw)"), ylim=(1, 6)); ax[0].legend(frameon=False, fontsize=8)
for j, (tip, yl) in enumerate([("Butterworth", T("Derece n", "Order n")), ("FIR", T("Uzunluk N", "Length N"))], 1):
    x = iz[(iz.sinyal == "h") & (iz.filtre == tip)].pivot(index="p0", columns="p1", values="J")
    im = ax[j].pcolormesh(x.columns, x.index, np.log10(x.values), cmap="viridis_r", shading="nearest", vmin=np.log10(1.55), vmax=np.log10(8))
    for alg, mk in [("GA", "o"), ("PSO", "^")]:
        k = K[(K.sinyal == "h") & (K.filtre == tip) & (K.algoritma == alg)]
        ax[j].scatter(k.p1, k.p0 + (0.15 if alg == "PSO" else -0.15), marker=mk, s=40, facecolor="none" if alg == "GA" else "w", edgecolor="w" if alg == "GA" else "k", lw=1.3, label=alg)
    ax[j].set(xlabel=T("Kesim frekansı fc [Hz]", "Cutoff fc [Hz]"), ylabel=yl, title=f"({'bc'[j-1]}) {tip}, " + T("irtifa: log₁₀ J", "altitude: log₁₀ J"))
    if tip == "FIR": ax[j].set_ylim(2, 41)
    ax[j].legend(frameon=True, fontsize=8, loc="upper right"); f.colorbar(im, ax=ax[j], fraction=.046)
f.tight_layout(); kaydet(f, "manzara.png")

# 4) Yakınsama
yk = json.load(open(os.path.join(RES, "yakinsama.json")))
f, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for i, key in enumerate(["h|Butterworth", "h|FIR", "v|Butterworth"]):
    s, tip = key.split("|"); Jo = iz[(iz.sinyal == s) & (iz.filtre == tip)].J.min()
    for alg, c in [("GA", "#2a6fdb"), ("PSO", "#e07b00")]:
        E = np.array(yk[f"{key}|{alg}"]); ev = 16 + np.arange(E.shape[1]) * (14 if alg == "GA" else 16)   # GA: elitler yeniden değerlendirilmez
        ax[i].plot(ev, E.mean(0), color=c, lw=2, label=alg); ax[i].fill_between(ev, E.min(0), E.max(0), color=c, alpha=.15)
    ax[i].axhline(Jo, color="k", ls=":", lw=1, label=T("Izgara optimumu", "Grid optimum"))
    ax[i].set(xlabel=T("Değerlendirme sayısı", "Evaluations"), ylabel="J", title=f"({'abc'[i]}) {tip}, " + (T("irtifa", "altitude") if s == "h" else T("hız", "speed")), ylim=(Jo * .98, Jo * 1.25))
    ax[i].legend(frameon=False, fontsize=8)
f.tight_layout(); kaydet(f, "yakinsama.png")

# 5) Pareto
P = pd.read_csv(os.path.join(RES, "pareto_irtifa.csv"))
f, ax = plt.subplots(figsize=(6.4, 4))
for (tip, n), g2 in P.groupby(["filtre", "p0"] if True else []):
    if tip == "MA": continue
    ax.plot(g2.gecikme, g2.rmse_turev * 1000, "-", lw=1, color=["#e07b00", "#c0392b", "#7b3fa0", "#1a9e5c"][int(n) - 1], label=f"Butterworth n={int(n)}")
x = P[P.filtre == "MA"]; ax.plot(x.gecikme, x.rmse_turev * 1000, "s", ms=4, color="#2a6fdb", label="MA (N=1…15)")
TS = pd.read_csv(os.path.join(RES, "test_sonuclari.csv")); TS = TS[TS.sinyal == "h"]
for _, r in TS.iterrows():
    if "Butterworth" in r.yontem and "sıfır" not in r.yontem:
        ax.scatter(r.gecikme, r.rmse_turev * 1000, s=120, facecolor="none", edgecolor="k", lw=1.5, zorder=5)
        ax.annotate(T("düşük gecikme", "low delay") if "düşük" in r.yontem else T("güçlü yumuşatma", "strong smoothing"), (r.gecikme, r.rmse_turev * 1000), xytext=(8, 8), textcoords="offset points", fontsize=9)
ax.set(xscale="linear", yscale="log", xlabel=T("Grup gecikmesi [s]", "Group delay [s]"), ylabel=T("Dikey hız hatası [m/s]", "Vertical-speed error [m/s]"), title=T("Gecikme–gürültü ödünleşimi (irtifa)", "Delay–noise trade-off (altitude)"), xlim=(0, 8))
ax.legend(frameon=False, fontsize=8); kaydet(f, "pareto.png")

# 6) Frekans yanıtı
sec = {"MA (N=7)": (M.katsayi("MA", (7,)), FC["MA"]), "Butterworth n=2, 0,085 Hz": (M.katsayi("Butterworth", (2, .0846)), FC["BW2"]),
       "Butterworth n=1, 0,232 Hz": (M.katsayi("Butterworth", (1, .2315)), FC["BW1"]), "FIR N=7": (M.katsayi("FIR", (7, .005)), FC["FIR"])}
f, ax = plt.subplots(1, 2, figsize=(11, 3.4))
q = sp["IFT-8"]["h"]; ax[0].semilogy(q["f"], np.array(q["Px"]) / max(q["Px"]), color="#9aa3ad", lw=1, label=T("İrtifa PSD (normalize)", "Altitude PSD (normalized)"))
for ad, ((b, a), c) in sec.items():
    w, Hh = signal.freqz(b, a, worN=512, fs=1.0); ax[0].semilogy(w, np.abs(Hh) ** 2 + 1e-12, color=c, lw=1.6, label=ad if DIL == "tr" else ad.replace(",", "."))
    w2, gd = signal.group_delay((b, a), w=512, fs=1.0) if len(a) > 1 else (w, np.full_like(w, (len(b) - 1) / 2))
    ax[1].plot(w2, gd, color=c, lw=1.6, label=ad if DIL == "tr" else ad.replace(",", "."))
ax[0].set(xlabel=T("Frekans [Hz]", "Frequency [Hz]"), ylabel="|H(f)|²", ylim=(1e-6, 2), title=T("(a) Genlik yanıtı ve sinyal spektrumu", "(a) Magnitude response and signal spectrum"))
ax[1].set(xlabel=T("Frekans [Hz]", "Frequency [Hz]"), ylabel=T("Grup gecikmesi [örnek = s]", "Group delay [samples = s]"), ylim=(0, 6), title=T("(b) Grup gecikmesi", "(b) Group delay"))
for a in ax: a.legend(frameon=False, fontsize=7.5)
f.tight_layout(); kaydet(f, "frekans_yaniti.png")

# 7) Gerçek veride zaman alanı (IFT-8)
d = D["IFT-8"]; t = d["t"]; x = d["h"]
yy = {T("Ham OCR", "Raw OCR"): (x, FC["Ham"]),
      "MA N=7": (M.uygula(*M.katsayi("MA", (7,)), x), FC["MA"]),
      "BW n=2": (M.uygula(*M.katsayi("Butterworth", (2, .0846)), x), FC["BW2"]),
      "BW n=1": (M.uygula(*M.katsayi("Butterworth", (1, .2315)), x), FC["BW1"]),
      T("Sıfır faz (çevrimdışı)", "Zero-phase (offline)"): (M.uygula(*M.katsayi("Butterworth", (2, .045)), x, True), FC["SF"])}
f, ax = plt.subplots(1, 3, figsize=(13, 3.6))
m = (t >= 215) & (t <= 270)
for ad, (y, c) in yy.items():
    lw = 1 if "Ham" in ad or "Raw" in ad else 1.6
    ax[0].plot(t[m], y[m], color=c, lw=lw, label=ad, drawstyle="steps-mid" if ("Ham" in ad or "Raw" in ad) else "default")
    ax[1].plot(t, np.gradient(y) * 1000, color=c, lw=lw * .8, label=ad)
ax[0].plot(t[m], d["h_ref"][m], "k:", lw=1.2, label=T("Referans", "Reference")); ax[0].axvline(M.GERCEK["h"]["IFT-8"][0], color="k", lw=.8)
ax[1].plot(t, d["h_spl"].derivative()(t) * 1000, "k:", lw=1.2)
ax[0].set(xlabel=S, ylabel=T("İrtifa [km]", "Altitude [km]"), title=T("(a) Apoje çevresi (dikey çizgi: gerçek apoje)", "(a) Around apogee (line: true apogee)"))
ax[1].set(xlabel=S, ylabel=T("Dikey hız [m/s]", "Vertical speed [m/s]"), title=T("(b) Türetilen dikey hız", "(b) Derived vertical speed"), ylim=(-1600, 1600), xlim=(0, 400))
ts = pd.read_csv(os.path.join(RES, "test_sonuclari.csv")); ts = ts[ts.sinyal == "h"]
lab = {"Ham": T("Ham", "Raw"), "MA": "MA N=7", "FIR": "FIR N=7", "düşük": "BW n=1", "güçlü": "BW n=2", "sıfır": T("Sıfır faz", "Zero-phase")}
names = [next(v for k2, v in lab.items() if k2 in r.yontem) for _, r in ts.iterrows()]
xx = np.arange(len(ts)); ax[2].bar(xx - .2, ts.olay_1, .4, color="#1f4e8c", label=T("Apoje", "Apogee")); ax[2].bar(xx + .2, ts.olay_2, .4, color="#e07b00", label=T("40 km iniş", "40 km descent"))
ax[2].set_xticks(xx, names, rotation=25, fontsize=8); ax[2].set(ylabel=T("Ort. olay zamanı hatası [s]", "Mean event-time error [s]"), title=T("(c) Olay tespiti (200 test × 3 uçuş)", "(c) Event detection (200 tests × 3 flights)"))
ax[0].legend(frameon=False, fontsize=7); ax[2].legend(frameon=False, fontsize=8)
f.tight_layout(); kaydet(f, "zaman_alani.png")
