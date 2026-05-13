"""
SICAKLIK VE HAVA HIZI MEKANSAL ANALİZİ
------------------------------------------------

Bu kod:

1. CSV verisini okur
2. Genel istatistikleri hesaplar
3. Alan bazlı ortalamaları hesaplar
4. Mekansal interpolasyon yapar
5. Heatmap + kontur grafikleri oluşturur
6. ANOVA analizi yapar
7. Tukey HSD post-hoc testi uygular
8. Alanlar arası istatistiksel farkları raporlar

CSV formatı:
x;y;havahizi;sicaklik
"""

# =====================================================
# IMPORT
# =====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import Rbf
from scipy.stats import f_oneway
from scipy.stats import shapiro
from scipy.stats import levene

from statsmodels.stats.multicomp import pairwise_tukeyhsd

# =====================================================
# MEKAN PARAMETRELERİ
# =====================================================

MEKAN_X = 27
MEKAN_Y = 7

BOLGE_X = 3
BOLGE_Y = 3

GRID_COZUNURLUK = 200
INTERP_SMOOTH = 0.1

CSV_DOSYA = "veri.csv"

# =====================================================
# VERİ OKUMA
# =====================================================

data = pd.read_csv(
    CSV_DOSYA,
    sep=";",
    decimal=","
)

# =====================================================
# VERİ KONTROLÜ
# =====================================================

if data["x"].max() > MEKAN_X:
    raise ValueError("HATA: x koordinatları mekan sınırını aşıyor.")

if data["y"].max() > MEKAN_Y:
    raise ValueError("HATA: y koordinatları mekan sınırını aşıyor.")

# =====================================================
# GENEL İSTATİSTİKLER
# =====================================================

print("\n" + "=" * 60)
print("GENEL İSTATİSTİKLER")
print("=" * 60)

print("\n--- HAVA HIZI ---")
print(data["havahizi"].describe())

print("\n--- SICAKLIK ---")
print(data["sicaklik"].describe())

# =====================================================
# ALAN TANIMI
# =====================================================

def alan_bul(x, y):

    x_step = MEKAN_X / BOLGE_X
    y_step = MEKAN_Y / BOLGE_Y

    x_level = min(int(x / x_step) + 1, BOLGE_X)
    y_level = min(int(y / y_step) + 1, BOLGE_Y)

    alan_no = (y_level - 1) * BOLGE_X + x_level

    return f"A{alan_no}"

data["alan"] = data.apply(
    lambda r: alan_bul(r["x"], r["y"]),
    axis=1
)

# =====================================================
# ALAN ORTALAMALARI
# =====================================================

alan_istatistik = data.groupby("alan").agg({
    "sicaklik": ["mean", "std", "min", "max"],
    "havahizi": ["mean", "std", "min", "max"]
})

print("\n" + "=" * 60)
print("ALAN ORTALAMALARI")
print("=" * 60)

print(alan_istatistik)

# =====================================================
# İSTATİSTİKSEL ANALİZ
# =====================================================

def istatistiksel_fark_analizi(data, degisken):

    print("\n")
    print("=" * 70)
    print(f"{degisken.upper()} İÇİN İSTATİSTİKSEL ANALİZ")
    print("=" * 70)

    # =================================================
    # GRUPLARI HAZIRLA
    # =================================================

    gruplar = []

    alanlar = sorted(data["alan"].unique())

    for alan in alanlar:

        values = data[data["alan"] == alan][degisken]

        gruplar.append(values)

    # =================================================
    # NORMALLİK TESTİ
    # =================================================

    print("\n--- SHAPIRO-WILK NORMALLİK TESTİ ---")

    for alan in alanlar:

        values = data[data["alan"] == alan][degisken]

        stat, p = shapiro(values)

        print(f"{alan} -> p = {p:.4f}")

    # =================================================
    # VARYANS HOMOJENLİĞİ
    # =================================================

    stat_lev, p_lev = levene(*gruplar)

    print("\n--- LEVENE VARYANS HOMOJENLİĞİ ---")
    print(f"p değeri = {p_lev:.6f}")

    if p_lev > 0.05:
        print("Varyanslar homojen kabul edilir.")
    else:
        print("Varyanslar homojen değildir.")

    # =================================================
    # ANOVA
    # =================================================

    F, p = f_oneway(*gruplar)

    print("\n--- ANOVA SONUCU ---")
    print(f"F değeri = {F:.4f}")
    print(f"p değeri = {p:.8f}")

    if p < 0.05:
        print("SONUÇ: Alanlar arasında istatistiksel olarak anlamlı fark VAR.")
    else:
        print("SONUÇ: Alanlar arasında anlamlı fark YOK.")

    # =================================================
    # ETA SQUARED
    # =================================================

    grand_mean = data[degisken].mean()

    ss_between = 0

    for alan in alanlar:

        group = data[data["alan"] == alan][degisken]

        ss_between += len(group) * (group.mean() - grand_mean) ** 2

    ss_total = ((data[degisken] - grand_mean) ** 2).sum()

    eta_squared = ss_between / ss_total

    print("\n--- ETKİ BÜYÜKLÜĞÜ (ETA²) ---")
    print(f"Eta² = {eta_squared:.4f}")

    if eta_squared < 0.01:
        yorum = "Çok küçük etki"
    elif eta_squared < 0.06:
        yorum = "Küçük etki"
    elif eta_squared < 0.14:
        yorum = "Orta etki"
    else:
        yorum = "Büyük etki"

    print(f"Yorum : {yorum}")

    # =================================================
    # TUKEY HSD
    # =================================================

    print("\n--- TUKEY HSD POST-HOC TESTİ ---")

    tukey = pairwise_tukeyhsd(
        endog=data[degisken],
        groups=data["alan"],
        alpha=0.05
    )

    print(tukey)

# =====================================================
# İSTATİSTİKSEL ANALİZLERİ ÇALIŞTIR
# =====================================================

istatistiksel_fark_analizi(data, "sicaklik")
istatistiksel_fark_analizi(data, "havahizi")

# =====================================================
# INTERPOLATION
# =====================================================

rbf_hava = Rbf(
    data["x"],
    data["y"],
    data["havahizi"],
    smooth=INTERP_SMOOTH
)

rbf_sicaklik = Rbf(
    data["x"],
    data["y"],
    data["sicaklik"],
    smooth=INTERP_SMOOTH
)

grid_x, grid_y = np.mgrid[
    0:MEKAN_X:complex(GRID_COZUNURLUK),
    0:MEKAN_Y:complex(GRID_COZUNURLUK)
]

grid_hava = rbf_hava(grid_x, grid_y)
grid_sicaklik = rbf_sicaklik(grid_x, grid_y)

# =====================================================
# ORTAK ÇİZİM FONKSİYONLARI
# =====================================================

def bolge_ciz():

    for i in range(1, BOLGE_X):

        plt.axvline(
            x=i * (MEKAN_X / BOLGE_X),
            linestyle='--',
            color='white',
            linewidth=1
        )

    for i in range(1, BOLGE_Y):

        plt.axhline(
            y=i * (MEKAN_Y / BOLGE_Y),
            linestyle='--',
            color='white',
            linewidth=1
        )

def alan_etiket_yaz():

    x_step = MEKAN_X / BOLGE_X
    y_step = MEKAN_Y / BOLGE_Y

    ortalama = data.groupby("alan").agg({
        "sicaklik": "mean",
        "havahizi": "mean"
    })

    for row in range(BOLGE_Y):

        for col in range(BOLGE_X):

            alan_no = row * BOLGE_X + col + 1
            alan = f"A{alan_no}"

            if alan in ortalama.index:

                x = (col + 0.5) * x_step
                y = (row + 0.5) * y_step

                t = ortalama.loc[alan, "sicaklik"]
                v = ortalama.loc[alan, "havahizi"]

                plt.text(
                    x,
                    y,
                    f"{alan}\nT:{t:.1f}°C\nV:{v:.2f}",
                    ha='center',
                    va='center',
                    color='white',
                    fontsize=9,
                    bbox=dict(
                        facecolor='black',
                        alpha=0.6
                    )
                )

# =====================================================
# FIGURE ORANI
# =====================================================

oran = MEKAN_X / MEKAN_Y

FIG_W = 12
FIG_H = FIG_W / oran

# =====================================================
# SICAKLIK HARİTASI
# =====================================================

plt.figure(figsize=(FIG_W, FIG_H))

plt.imshow(
    grid_sicaklik.T,
    extent=(0, MEKAN_X, 0, MEKAN_Y),
    origin='lower',
    cmap='inferno',
    aspect='auto'
)

plt.colorbar(label="Sıcaklık (°C)")

plt.scatter(
    data["x"],
    data["y"],
    color='white',
    edgecolor='black'
)

plt.contour(
    grid_x,
    grid_y,
    grid_sicaklik,
    colors='white',
    linewidths=0.5
)

bolge_ciz()
alan_etiket_yaz()

plt.title(f"Sıcaklık Dağılımı ({MEKAN_X}m x {MEKAN_Y}m)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")

plt.tight_layout()
plt.show()

# =====================================================
# HAVA HIZI HARİTASI
# =====================================================

plt.figure(figsize=(FIG_W, FIG_H))

plt.imshow(
    grid_hava.T,
    extent=(0, MEKAN_X, 0, MEKAN_Y),
    origin='lower',
    cmap='viridis',
    aspect='auto'
)

plt.colorbar(label="Hava Hızı (m/s)")

plt.scatter(
    data["x"],
    data["y"],
    color='white',
    edgecolor='black'
)

plt.contour(
    grid_x,
    grid_y,
    grid_hava,
    colors='white',
    linewidths=0.5
)

bolge_ciz()
alan_etiket_yaz()

plt.title(f"Hava Hızı Dağılımı ({MEKAN_X}m x {MEKAN_Y}m)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")

plt.tight_layout()
plt.show()