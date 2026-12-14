> 🇹🇷 Türkçe · 🇬🇧 [English version below](#english)

# Starship Uçuş Telemetrisinde Gürültü Analizi ve Optimize Edilmiş Sayısal Filtre Tasarımı

Dijital Sinyal İşleme dersi ortak projesi (Kırıkkale Üniversitesi, Elektrik-Elektronik Mühendisliği yüksek lisans) · **İrem Sert** (PSO) · **Melih Demir** (GA)

🔗 **Proje sitesi:** [Starship DSP Filtre Laboratuvarı](https://melarchitect.github.io/starship-dsp-filtre-lab/) — animasyonlu özet, TR/EN.

SpaceX canlı yayınlarından OCR ile okunan Starship telemetrisi hızı 1 km/h, irtifayı 1 km çözünürlükle verir. Bu basamaklı veriden ivme, dikey hız ve uçuş olaylarının (apoje, iniş yanması) zamanı türetilmek istendiğinde gürültü belirleyici hâle gelir. Bu projede IFT-6, IFT-7 ve IFT-8 uçuşlarının Super Heavy hız ve irtifa kayıtları (0–400 s, 1 Hz):

1. **FFT/Welch spektrumuyla** incelenip gürültünün kaynağı kuantalama kuramıyla karşılaştırılır,
2. **Hareketli ortalama (MA), pencereli FIR ve Butterworth** alçak geçiren filtrelerle süzülür,
3. Filtre parametreleri (pencere uzunluğu, derece, kesim frekansı) **Parçacık Sürü Optimizasyonu (PSO)** ve **Genetik Algoritma (GA)** ile optimize edilir, sonuçlar tam ızgara taramasıyla doğrulanır ve 200 bağımsız gürültü gerçekleşmesinde test edilir.

Tüm algoritmalar hazır optimizasyon kütüphanesi kullanılmadan, NumPy ile yazılmıştır.

![Veri](sekiller_figures/tr/veri.png)

## Veri
Kaggle [Starship Launches Dataset (IFT-1 – IFT-8)](https://www.kaggle.com/datasets/arya2209/starship-launches-dataset-ift1-ift8): SpaceX yayınlarındaki telemetrinin OCR ile okunmuş hali. Super Heavy hız ve irtifa sütunları kullanıldı. Veri dosyaları depoda yoktur; indirip `veri_data/` klasörüne koyun.

## Yöntem kısaca
1. **Veri ve referans** (`kod_code/veri.py`): 1 Hz düzgün zaman ızgarası, eksik örneklerin doldurulması, GCV ile ayarlanan yumuşatıcı spline referansı.
2. **Gürültü analizi** (`kod_code/analiz.py`): FFT/Welch güç spektrumu, kuantalama kuramıyla (q/√12) karşılaştırma, sinyal bandı ve SNR.
3. **Model** (`kod_code/model.py`): kuantalama + OCR titremesi + kayıp kare içeren gürültü modeli; MA, FIR (Hamming) ve Butterworth filtreleri; grup gecikmesi; apoje ve iniş olayı tespiti; amaç fonksiyonu.
4. **Optimizasyon** (`kod_code/optimizasyon.py`): PSO (İrem Sert) ve GA (Melih Demir); 16 birey × 25 iterasyon; PSO 400, GA 352 değerlendirme (GA'da iki elit birey yeniden değerlendirilmez), 10 bağımsız koşu.
5. **Deney** (`kod_code/deney.py`): tam ızgara taraması (küresel optimum), GA/PSO koşuları, 200 gerçekleşmeli test, Mann–Whitney testi.
6. **Ek test** (`kod_code/ek_test.py`): irtifa Butterworth problemindeki iki çözüm havzası ve Pareto verisi.

**Amaç fonksiyonu** (küçük = iyi): gürültü bastırma, türev doğruluğu, gecikme ve olay tespiti arasındaki dengeyi ölçer:

```
J = RMSE / RMSE_ham + RMSE_türev / RMSE_türev,ham + τ / 5 s + E / 5 s
```

## Sonuçlar

**Gürültü analizi:** İrtifa gürültüsü beyaz ve neredeyse tamamen kuantalama kaynaklıdır (ölçülen artık σ = 0,26–0,29 km, kuram q/√12 = 0,289 km); sinyal gücünün %99'u 0,023 Hz'in altındadır. Hızda SNR 49–56 dB'dir.

![Spektrum](sekiller_figures/tr/spektrum.png)

**Optimizasyon (eğitim, 10 koşu):** GA ve PSO, 60 koşunun tamamında ızgara optimumunun %1 yakınına ulaştı.

| Sinyal | Filtre | Izgara J* | GA ort. J · değerlendirme | PSO ort. J · değerlendirme |
|---|---|---|---|---|
| Hız | MA | 2,0367 | 2,0367 · 31 | 2,0367 · 29 |
| Hız | FIR | 2,5005 | 2,5005 · 66 | 2,5005 · 59 |
| Hız | Butterworth | 2,0580 | 2,0580 · 58 | 2,0580 · 51 |
| İrtifa | MA | 1,7743 | 1,7743 · 36 | 1,7743 · 37 |
| İrtifa | FIR | 1,8878 | 1,8878 · 93 | 1,8878 · 122 |
| İrtifa | Butterworth | 1,5886 | 1,5790 · 73 | 1,5776 · 72 |

![Yakınsama](sekiller_figures/tr/yakinsama.png)

**Test (200 gerçekleşme × 3 uçuş, irtifa):**

| Yöntem | Parametre | τ [s] | Olay hatası E [s] | J |
|---|---|---|---|---|
| Ham (filtresiz) | – | 0,00 | 5,38 | 3,076 |
| MA | N = 7 | 3,00 | 3,54 | 1,771 |
| FIR | N = 7, f_c = 0,005 Hz | 3,00 | 3,54 | 1,884 |
| **Butterworth, düşük gecikme (PSO)** | n = 1, f_c = 0,232 Hz | 0,56 | 1,07 | **1,563** |
| Butterworth, güçlü yumuşatma (GA) | n = 2, f_c = 0,085 Hz | 2,61 | 2,91 | 1,574 |
| Butterworth sıfır faz (çevrimdışı) | n = 2, f_c = 0,045 Hz | 0,00 | 0,98 | 0,574 |

![Zaman alanı](sekiller_figures/tr/zaman_alani.png)

- **İrtifa:** optimize Butterworth amaç değerini 3,08'den 1,56'ya, olay zamanı hatasını 5,4 s'den 1,1 s'ye indirdi. Izgara iki ayrı çözüm havzası gösterdi: n = 1 (düşük gecikme) ve n = 2 (güçlü yumuşatma).
- **Hız:** SNR yüksek olduğu için gerçek zamanlı uygulamada en iyi seçenek filtre uygulamamaktır.
- **GA ve PSO:** aynı optimuma ulaştı; PSO dört problemde ortalama olarak daha az değerlendirme kullandı (GA irtifa MA ve FIR'da daha hızlı), irtifa Butterworth'teki fark anlamlı değildir (Mann–Whitney p = 0,199).
- **Çevrimdışı:** sıfır fazlı Butterworth (filtfilt) en iyi sonucu verdi (J = 0,57).

## Çalıştırma
```bash
pip install -r requirements.txt
cd kod
python analiz.py       # gürültü/spektrum analizi → ../sonuclar_results/
python deney.py        # ızgara + GA/PSO + 200 test (~10-15 dk) → ../sonuclar_results/
python ek_test.py      # iki havza ve Pareto verisi → ../sonuclar_results/
python sekiller.py tr  # Türkçe şekiller → ../sekiller_figures/tr/
python sekiller.py en  # İngilizce şekiller → ../sekiller_figures/en/
```

## Klasörler
| Yol | İçerik |
|---|---|
| `kod_code/` | Python kodları |
| `veri_data/` | Kaggle telemetrisi buraya konur (depoda yok) |
| `sonuclar_results/` | Sayısal sonuçlar (CSV/JSON) |
| `sekiller_figures/` | Şekiller, `tr/` ve `en/` (300 dpi) |

---

<a id="english"></a>

# Noise Analysis of Starship Flight Telemetry and Optimized Digital Filter Design

Digital Signal Processing course joint project (Kırıkkale University, M.Sc. Electrical-Electronics Engineering) · **İrem Sert** (PSO) · **Melih Demir** (GA)

🔗 **Project site:** [Starship DSP Filter Lab](https://melarchitect.github.io/starship-dsp-filtre-lab/) — animated summary, TR/EN.

Starship telemetry read by OCR from SpaceX live streams gives speed with 1 km/h and altitude with 1 km resolution. When acceleration, vertical speed and the timing of flight events (apogee, landing burn) are derived from this stepped data, noise becomes decisive. In this project, the Super Heavy speed and altitude records of flights IFT-6, IFT-7 and IFT-8 (0–400 s, 1 Hz) are:

1. analysed with **FFT/Welch spectra**, comparing the noise with quantization theory,
2. filtered with **moving-average (MA), windowed FIR and Butterworth** low-pass filters,
3. tuned (window length, order, cut-off frequency) with **Particle Swarm Optimization (PSO)** and a **Genetic Algorithm (GA)**; the results are verified by a full grid search and tested on 200 independent noise realizations.

All algorithms are written with NumPy, without ready-made optimization libraries.

![Data](sekiller_figures/en/veri.png)

## Data
Kaggle [Starship Launches Dataset (IFT-1 – IFT-8)](https://www.kaggle.com/datasets/arya2209/starship-launches-dataset-ift1-ift8): OCR-extracted telemetry from SpaceX live streams. The Super Heavy speed and altitude columns are used. The data files are not included; download them and place them in `veri_data/`.

## Method
1. **Data and reference** (`kod_code/veri.py`): 1 Hz uniform time grid, gap filling, smoothing-spline reference tuned by GCV.
2. **Noise analysis** (`kod_code/analiz.py`): FFT/Welch power spectrum, comparison with quantization theory (q/√12), signal band and SNR.
3. **Model** (`kod_code/model.py`): noise model with quantization, OCR jitter and dropped frames; MA, FIR (Hamming) and Butterworth filters; group delay; apogee and landing event detection; objective function.
4. **Optimization** (`kod_code/optimizasyon.py`): PSO (İrem Sert) and GA (Melih Demir); 16 individuals × 25 iterations; 400 evaluations for PSO and 352 for GA (the two elite individuals are not re-evaluated), 10 independent runs.
5. **Experiment** (`kod_code/deney.py`): full grid search (global optimum), GA/PSO runs, 200-realization test, Mann–Whitney test.
6. **Extra test** (`kod_code/ek_test.py`): the two solution basins of the altitude Butterworth problem and Pareto data.

**Objective function** (lower = better): balances noise suppression, derivative accuracy, delay and event detection:

```
J = RMSE / RMSE_raw + RMSE_deriv / RMSE_deriv,raw + τ / 5 s + E / 5 s
```

## Results

**Noise analysis:** Altitude noise is white and almost entirely due to quantization (measured residual σ = 0.26–0.29 km, theory q/√12 = 0.289 km); 99% of the signal power lies below 0.023 Hz. Speed SNR is 49–56 dB.

![Spectrum](sekiller_figures/en/spektrum.png)

**Optimization (training, 10 runs):** GA and PSO reached within 1% of the grid optimum in all 60 runs.

| Signal | Filter | Grid J* | GA mean J · evaluations | PSO mean J · evaluations |
|---|---|---|---|---|
| Speed | MA | 2.0367 | 2.0367 · 31 | 2.0367 · 29 |
| Speed | FIR | 2.5005 | 2.5005 · 66 | 2.5005 · 59 |
| Speed | Butterworth | 2.0580 | 2.0580 · 58 | 2.0580 · 51 |
| Altitude | MA | 1.7743 | 1.7743 · 36 | 1.7743 · 37 |
| Altitude | FIR | 1.8878 | 1.8878 · 93 | 1.8878 · 122 |
| Altitude | Butterworth | 1.5886 | 1.5790 · 73 | 1.5776 · 72 |

![Convergence](sekiller_figures/en/yakinsama.png)

**Test (200 realizations × 3 flights, altitude):**

| Method | Parameters | τ [s] | Event error E [s] | J |
|---|---|---|---|---|
| Raw (unfiltered) | – | 0.00 | 5.38 | 3.076 |
| MA | N = 7 | 3.00 | 3.54 | 1.771 |
| FIR | N = 7, f_c = 0.005 Hz | 3.00 | 3.54 | 1.884 |
| **Butterworth, low delay (PSO)** | n = 1, f_c = 0.232 Hz | 0.56 | 1.07 | **1.563** |
| Butterworth, strong smoothing (GA) | n = 2, f_c = 0.085 Hz | 2.61 | 2.91 | 1.574 |
| Zero-phase Butterworth (offline) | n = 2, f_c = 0.045 Hz | 0.00 | 0.98 | 0.574 |

![Time domain](sekiller_figures/en/zaman_alani.png)

- **Altitude:** the optimized Butterworth filter reduced the objective from 3.08 to 1.56 and the event timing error from 5.4 s to 1.1 s. The grid revealed two separate solution basins: n = 1 (low delay) and n = 2 (strong smoothing).
- **Speed:** because the SNR is high, applying no filter is the best choice in real time.
- **GA and PSO:** both reached the same optimum; PSO used fewer evaluations on average in four problems (GA was faster on altitude MA and FIR), and the difference on the altitude Butterworth problem is not significant (Mann–Whitney p = 0.199).
- **Offline:** the zero-phase Butterworth filter (filtfilt) gave the best result (J = 0.57).

## How to run
```bash
pip install -r requirements.txt
cd kod
python analiz.py       # noise/spectrum analysis → ../sonuclar_results/
python deney.py        # grid + GA/PSO + 200 tests (~10-15 min) → ../sonuclar_results/
python ek_test.py      # two basins and Pareto data → ../sonuclar_results/
python sekiller.py tr  # Turkish figures → ../sekiller_figures/tr/
python sekiller.py en  # English figures → ../sekiller_figures/en/
```

## Folders
| Path | Content |
|---|---|
| `kod_code/` | Python source code |
| `veri_data/` | Place the Kaggle telemetry here (not included) |
| `sonuclar_results/` | Numerical results (CSV/JSON) |
| `sekiller_figures/` | Figures, `tr/` and `en/` (300 dpi) |
