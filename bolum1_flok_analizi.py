
"""
=============================================================
BÖLÜM 1 (TOPLU): Tüm Deney Klasörlerini İşle
=============================================================
Bu kod sırayla şunları yapar:
  1. deney1, deney2, deney3 klasörlerindeki TÜM resimleri işler
  2. Her resim için maske üretir ve kaydeder
  3. Her resim için flok özelliklerini (alan, çevre vb.) hesaplar
  4. Her deney seti için ayrı CSV raporu kaydeder
  5. Her deney seti için özet istatistik verir
=============================================================
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
import csv
import os

# =============================================================
# AYARLAR — sadece burayı değiştir
# =============================================================

# Her deney seti: (klasör adı, maske klasörü, deney adı)
DENEY_SETLERI = [
    ("deney1", "deney1_maskeler", "Deney 1"),
    ("deney2", "deney2_maskeler", "Deney 2"),
    ("deney3", "deney3_maskeler", "Deney 3"),
]

# Kahverengi flok renk aralığı (HSV)
# Eğer maskeler bozuk çıkarsa bu değerleri değiştir
ALT_SINIR = np.array([5,  40,  40])
UST_SINIR = np.array([25, 255, 220])

MIN_ALAN = 200   # piksel — bundan küçük bölgeler gürültü sayılır

# Desteklenen görüntü uzantıları
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


# =============================================================
# FONKSİYON 1: Tek bir görüntüyü işle
# =============================================================

def goruntu_isle(goruntu_yolu, maske_klasor):
    """
    Bir görüntüyü alır:
      - HSV renk tespiti ile flok maskesi üretir
      - Morfolojik işlemler ile maskeyi temizler
      - Her flok için alan, çevre, çap, eksantriklik hesaplar
      - Maskeyi dosyaya kaydeder
    Döndürür: (sonuc_listesi, cizimli_goruntu, temiz_maske)
    """

    # Görüntüyü oku
    bgr = cv2.imread(goruntu_yolu)
    if bgr is None:
        print(f"  [UYARI] Okunamadı, atlanıyor: {goruntu_yolu}")
        return [], None, None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # --- Renk maskesi ---
    # Kahverengi/turuncu pikselleri seç
    renk_maskesi = cv2.inRange(hsv, ALT_SINIR, UST_SINIR)

    # --- Morfolojik temizleme ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    acma   = cv2.morphologyEx(renk_maskesi, cv2.MORPH_OPEN,  kernel, iterations=2)
    kapatma= cv2.morphologyEx(acma,         cv2.MORPH_CLOSE, kernel, iterations=3)
    temiz  = cv2.dilate(kapatma, kernel, iterations=1)

    # --- Kontür ve öznitelik çıkarımı ---
    contours, _ = cv2.findContours(
        temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    sonuclar = []
    cizimli  = rgb.copy()

    for cnt in contours:
        alan = cv2.contourArea(cnt)
        if alan < MIN_ALAN:
            continue

        cevre    = cv2.arcLength(cnt, True)
        esit_cap = 2 * np.sqrt(alan / np.pi)

        # Eksantriklik için skimage kullan
        maske_tek = np.zeros(temiz.shape, dtype=np.uint8)
        cv2.drawContours(maske_tek, [cnt], -1, 255, cv2.FILLED)
        props = measure.regionprops(maske_tek)
        eksantriklik = props[0].eccentricity if props else 0.0

        sonuclar.append({
            "goruntu"      : os.path.basename(goruntu_yolu),
            "flok_no"      : len(sonuclar) + 1,
            "alan_piksel"  : round(alan, 1),
            "cevre_piksel" : round(cevre, 1),
            "esit_cap"     : round(esit_cap, 1),
            "eksantriklik" : round(eksantriklik, 3),
        })

        # Yeşil kontur + kırmızı numara çiz
        cv2.drawContours(cizimli, [cnt], -1, (0, 255, 0), 2)
        x, y, _, _ = cv2.boundingRect(cnt)
        cv2.putText(cizimli, str(len(sonuclar)),
                    (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # --- Maskeyi kaydet (Bölüm 2 için) ---
    os.makedirs(maske_klasor, exist_ok=True)
    isim_base  = os.path.splitext(os.path.basename(goruntu_yolu))[0]
    maske_yolu = os.path.join(maske_klasor, isim_base + "_maske.png")
    cv2.imwrite(maske_yolu, temiz)

    return sonuclar, cizimli, temiz, rgb


# =============================================================
# FONKSİYON 2: Tek bir deney klasörünü işle
# =============================================================

def deney_isle(goruntu_klasor, maske_klasor, deney_adi):
    """
    Bir klasördeki tüm görüntüleri işler.
    Her görüntü için görsel kaydeder, sonunda CSV yazar.
    """

    if not os.path.exists(goruntu_klasor):
        print(f"\n[UYARI] Klasör bulunamadı: '{goruntu_klasor}' — atlanıyor.")
        return []

    dosyalar = sorted([
        f for f in os.listdir(goruntu_klasor)
        if f.lower().endswith(UZANTILAR)
    ])

    if not dosyalar:
        print(f"\n[UYARI] '{goruntu_klasor}' içinde görüntü yok — atlanıyor.")
        return []

    print(f"\n{'='*60}")
    print(f"  {deney_adi} — {len(dosyalar)} görüntü işleniyor...")
    print(f"{'='*60}")

    tum_sonuclar = []   # bu deney setindeki tüm flokların listesi

    # Görsel karşılaştırma için grid hazırla
    # Her satırda 3 görüntü: Orijinal | Maske | Tespitler
    fig, eksenler = plt.subplots(
        len(dosyalar), 3,
        figsize=(15, 5 * len(dosyalar))
    )
    # Tek resim olursa eksenler 2D olmaz, düzelt
    if len(dosyalar) == 1:
        eksenler = [eksenler]

    for i, dosya in enumerate(dosyalar):
        goruntu_yolu = os.path.join(goruntu_klasor, dosya)
        print(f"  [{i+1}/{len(dosyalar)}] {dosya} işleniyor...", end=" ")

        sonuclar, cizimli, maske, rgb = goruntu_isle(
            goruntu_yolu, maske_klasor
        )

        if rgb is None:
            continue

        print(f"{len(sonuclar)} flok tespit edildi.")
        tum_sonuclar.extend(sonuclar)

        # Görselleri satıra yerleştir
        eksenler[i][0].imshow(rgb)
        eksenler[i][0].set_title(f"{dosya} — Orijinal", fontsize=9)
        eksenler[i][0].axis("off")

        eksenler[i][1].imshow(maske, cmap="gray")
        eksenler[i][1].set_title("Maske", fontsize=9)
        eksenler[i][1].axis("off")

        eksenler[i][2].imshow(cizimli)
        eksenler[i][2].set_title(
            f"Tespitler ({len(sonuclar)} flok)", fontsize=9
        )
        eksenler[i][2].axis("off")

    plt.suptitle(f"{deney_adi} — Tüm Görüntüler", fontsize=13, y=1.01)
    plt.tight_layout()

    # Karşılaştırma görselini kaydet
    gorsel_yolu = f"{deney_adi.replace(' ', '_')}_b1_sonuclar.png"
    plt.savefig(gorsel_yolu, dpi=100, bbox_inches="tight")
    print(f"\n  Karşılaştırma görseli kaydedildi: {gorsel_yolu}")
    plt.show()

    # --- Özet istatistik ---
    if tum_sonuclar:
        alanlar  = [s["alan_piksel"]   for s in tum_sonuclar]
        capler   = [s["esit_cap"]      for s in tum_sonuclar]
        eksantr  = [s["eksantriklik"]  for s in tum_sonuclar]

        print(f"\n  --- {deney_adi} Özet ---")
        print(f"  Toplam resim     : {len(dosyalar)}")
        print(f"  Toplam flok      : {len(tum_sonuclar)}")
        print(f"  Ort. flok/resim  : {len(tum_sonuclar)/len(dosyalar):.1f}")
        print(f"  Ort. alan        : {np.mean(alanlar):.1f} px²")
        print(f"  Ort. çap         : {np.mean(capler):.1f} px")
        print(f"  Ort. eksantrik.  : {np.mean(eksantr):.3f}")
        print(f"  En büyük flok    : {max(alanlar):.1f} px²")
        print(f"  En küçük flok    : {min(alanlar):.1f} px²")

    # --- CSV kaydet ---
    if tum_sonuclar:
        csv_yolu = f"{deney_adi.replace(' ', '_')}_b1_sonuclar.csv"
        with open(csv_yolu, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=tum_sonuclar[0].keys())
            w.writeheader()
            w.writerows(tum_sonuclar)
        print(f"  CSV kaydedildi   : {csv_yolu}")

    return tum_sonuclar


# =============================================================
# ANA AKIŞ — 3 deney setini sırayla işle
# =============================================================

if __name__ == "__main__":

    print("\nBÖLÜM 1 — Toplu Flok Analizi Başlıyor")
    print("Klasörler:", [d[0] for d in DENEY_SETLERI])

    tum_deney_sonuclari = {}

    for goruntu_klasor, maske_klasor, deney_adi in DENEY_SETLERI:
        sonuclar = deney_isle(goruntu_klasor, maske_klasor, deney_adi)
        tum_deney_sonuclari[deney_adi] = sonuclar

    # =============================================================
    # KARŞILAŞTIRMA GRAFİĞİ: 3 Deney Seti Yan Yana
    # =============================================================

    print("\n\nTüm deney setleri karşılaştırılıyor...")

    aktif_deneyler = {
        k: v for k, v in tum_deney_sonuclari.items() if v
    }

    if len(aktif_deneyler) >= 2:
        fig, eksenler = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("3 Deney Seti Karşılaştırması", fontsize=14)

        renkler = ["steelblue", "coral", "mediumseagreen"]
        isimler = list(aktif_deneyler.keys())

        # 1. Flok sayısı karşılaştırması
        sayilar = [len(v) for v in aktif_deneyler.values()]
        eksenler[0].bar(isimler, sayilar, color=renkler[:len(isimler)])
        eksenler[0].set_title("Toplam Flok Sayısı")
        eksenler[0].set_ylabel("Flok sayısı")
        for j, s in enumerate(sayilar):
            eksenler[0].text(j, s + 0.3, str(s), ha="center", fontsize=11)

        # 2. Ortalama alan kutu grafiği
        alan_verileri = [
            [s["alan_piksel"] for s in v]
            for v in aktif_deneyler.values()
        ]
        bp = eksenler[1].boxplot(
            alan_verileri, labels=isimler, patch_artist=True
        )
        for patch, renk in zip(bp["boxes"], renkler):
            patch.set_facecolor(renk)
            patch.set_alpha(0.6)
        eksenler[1].set_title("Flok Alan Dağılımı")
        eksenler[1].set_ylabel("Alan (px²)")

        # 3. Ortalama eksantriklik karşılaştırması
        ort_eksan = [
            np.mean([s["eksantriklik"] for s in v])
            for v in aktif_deneyler.values()
        ]
        eksenler[2].bar(
            isimler, ort_eksan, color=renkler[:len(isimler)]
        )
        eksenler[2].set_title("Ortalama Eksantriklik")
        eksenler[2].set_ylabel("Eksantriklik (0=daire, 1=çizgi)")
        eksenler[2].set_ylim(0, 1)
        for j, e in enumerate(ort_eksan):
            eksenler[2].text(j, e + 0.01, f"{e:.3f}", ha="center", fontsize=10)

        plt.tight_layout()
        plt.savefig("karsilastirma_b1.png", dpi=120, bbox_inches="tight")
        print("Karşılaştırma grafiği kaydedildi: karsilastirma_b1.png")
        plt.show()

    print("\nBÖLÜM 1 TAMAMLANDI.")
    print("Üretilen dosyalar:")
    print("  - deney*_maskeler/ klasörleri  (Bölüm 2 için)")
    print("  - Deney_*_b1_sonuclar.csv      (sayısal sonuçlar)")
    print("  - Deney_*_b1_sonuclar.png      (görsel karşılaştırma)")
    print("  - karsilastirma_b1.png         (3 deney karşılaştırması)")
