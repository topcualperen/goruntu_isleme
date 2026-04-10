"""
=============================================================
BÖLÜM 2: Derin Öğrenme ile Flok Segmentasyonu
=============================================================
Ne yapıyor?
  - deney1, deney2, deney3 klasörlerindeki resimleri kullanır
  - Her deney seti için ayrı bir U-Net modeli eğitir
  - IoU ve Dice skorlarını hesaplar
  - Sonuçları görsel olarak kaydeder

Etiket (maske) kaynağı:
  - Bölüm 1'in ürettiği maskeler kullanılıyor
  - deney1_maskeler/, deney2_maskeler/, deney3_maskeler/

Data Augmentation (Eğitim sırasında):
  - Rastgele döndürme (±15°)
  - Rastgele yatay/dikey çevirme
  - Ölçekleme (%90-%110)
  - Parlaklık/kontrast değişimi
  - Gaussian gürültü ekleme

Not: Düşük performanslı bilgisayar için optimize edilmiştir.
     Görüntü boyutu 128x128, epoch sayısı 20'dir.
=============================================================
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2

# =============================================================
# AYARLAR
# =============================================================

DENEY_SETLERI = [
    {
        "adi"          : "Deney 1",
        "goruntu_klasor": "deney1",
        "maske_klasor" : "deney1_maskeler",
    },
    {
        "adi"          : "Deney 2",
        "goruntu_klasor": "deney2",
        "maske_klasor" : "deney2_maskeler",
    },
    {
        "adi"          : "Deney 3",
        "goruntu_klasor": "deney3",
        "maske_klasor" : "deney3_maskeler",
    },
]

GORUNTU_BOYUT = 128    # düşük performans için 128
EPOCH_SAYISI  = 20
BATCH_SIZE    = 1
OGRENME_HIZI  = 0.001
UZANTILAR     = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {CIHAZ}  |  Görüntü boyutu: {GORUNTU_BOYUT}x{GORUNTU_BOYUT}")


# =============================================================
# VERİ SETİ SINIFI
# =============================================================

class FlokDataset(Dataset):
    """
    Her çağrıda bir (görüntü, maske) çifti döndürür.

    Görüntü: orijinal resim → gri tonlama → normalize (0-1)
    Maske  : Bölüm 1 çıktısı → binary (0 veya 1)
    
    Data Augmentation (eğitim sırasında uygulanır):
      - Rastgele döndürme (-15 ile +15 derece)
      - Rastgele yatay/dikey flip
      - Rastgele affine dönüşüm
      - Brightness/contrast değişimi
    """

    def __init__(self, goruntu_klasor, maske_klasor, boyut, augment=False):
        self.goruntu_klasor = goruntu_klasor
        self.maske_klasor   = maske_klasor
        self.boyut          = boyut
        self.augment        = augment
        self.cifler         = []

        # Eğitim sırasında uygulanacak augmentation
        if augment:
            self.transform = A.Compose([
                A.Rotate(limit=15, p=0.7),                    # ±15° döndürme
                A.HorizontalFlip(p=0.5),                       # %50 yatay flip
                A.VerticalFlip(p=0.3),                         # %30 dikey flip
                A.Affine(scale=(0.9, 1.1), p=0.5),           # %90-%110 ölçekleme
                A.RandomBrightnessContrast(p=0.3),            # Parlaklık/kontrast değişimi
                A.GaussNoise(p=0.2),                          # Gaussian gürültü
            ], bbox_params=A.BboxParams(format='pascal_voc', min_visibility=0.3))
        else:
            self.transform = None

        dosyalar = sorted([
            f for f in os.listdir(goruntu_klasor)
            if f.lower().endswith(UZANTILAR)
        ])

        for dosya in dosyalar:
            isim_base  = os.path.splitext(dosya)[0]
            maske_yolu = os.path.join(
                maske_klasor, isim_base + "_maske.png"
            )
            if os.path.exists(maske_yolu):
                self.cifler.append((
                    os.path.join(goruntu_klasor, dosya),
                    maske_yolu
                ))
            else:
                print(f"  [UYARI] Maske bulunamadı, atlandı: {dosya}")

        print(f"  {len(self.cifler)} görüntü-maske çifti yüklendi. "
              f"(Augment: {'Evet' if augment else 'Hayır'})")

    def __len__(self):
        return len(self.cifler)

    def __getitem__(self, idx):
        goruntu_yolu, maske_yolu = self.cifler[idx]

        g = cv2.imread(goruntu_yolu, cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (self.boyut, self.boyut))
        
        m = cv2.imread(maske_yolu, cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (self.boyut, self.boyut))
        m = (m > 127).astype(np.uint8)

        # Augmentation uygulanacaksa
        if self.augment and self.transform is not None:
            augmented = self.transform(image=g, mask=m)
            g = augmented['image']
            m = augmented['mask']

        # Normalizasyon
        g = g.astype(np.float32) / 255.0
        m = m.astype(np.float32)

        g = torch.tensor(g).unsqueeze(0)
        m = torch.tensor(m).unsqueeze(0)

        return g, m


# =============================================================
# U-NET MODELİ
# =============================================================
# U-Net: az veriyle iyi sonuç veren segmentasyon mimarisi
#
# Encoder: görüntüyü küçülterek sıkıştırır
# Decoder: tekrar büyüterek maske üretir
# Skip connections: encoder-decoder arasında kısayollar
#                   (detayların korunması için)

class CapliBlok(nn.Module):
    """İki ardışık konvolüsyon + BatchNorm + ReLU."""
    def __init__(self, giris, cikis):
        super().__init__()
        self.blok = nn.Sequential(
            nn.Conv2d(giris, cikis, 3, padding=1),
            nn.BatchNorm2d(cikis),
            nn.ReLU(inplace=True),
            nn.Conv2d(cikis, cikis, 3, padding=1),
            nn.BatchNorm2d(cikis),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.blok(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = CapliBlok(1, 32)
        self.enc2 = CapliBlok(32, 64)
        self.enc3 = CapliBlok(64, 128)
        self.pool = nn.MaxPool2d(2)

        # En alt nokta
        self.orta = CapliBlok(128, 256)

        # Decoder
        self.up3  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = CapliBlok(256, 128)

        self.up2  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = CapliBlok(128, 64)

        self.up1  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = CapliBlok(64, 32)

        self.cikis = nn.Sequential(
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        o  = self.orta(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(o),  e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.cikis(d1)


# =============================================================
# METRİKLER
# =============================================================

def metrikleri_hesapla(tahmin, gercek, esik=0.5):
    """
    IoU  = Kesişim / Birleşim  (0=kötü, 1=mükemmel)
    Dice = 2*Kesişim / (Tahmin+Gerçek)
    """
    t = (tahmin > esik).float().view(-1)
    g = gercek.float().view(-1)
    kesisim = (t * g).sum().item()
    iou  = kesisim / ((t + g).clamp(0,1).sum().item() + 1e-8)
    dice = (2 * kesisim) / (t.sum().item() + g.sum().item() + 1e-8)
    return round(iou, 4), round(dice, 4)


# =============================================================
# EĞİTİM
# =============================================================

def egit(model, train_loader, val_loader):

    def dice_loss(pred, target, smooth=1.0):
        p = pred.view(-1)
        t = target.view(-1)
        kesisim = (p * t).sum()
        return 1 - (2*kesisim + smooth) / (p.sum() + t.sum() + smooth)

    optimizer = optim.Adam(model.parameters(), lr=OGRENME_HIZI)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    tarih = {"train_kayip": [], "val_kayip": [], "iou": [], "dice": []}
    model = model.to(CIHAZ)

    for epoch in range(EPOCH_SAYISI):

        # Eğitim
        model.train()
        train_toplam = 0.0
        for g, m in train_loader:
            g, m = g.to(CIHAZ), m.to(CIHAZ)
            optimizer.zero_grad()
            tahmin = model(g)
            kayip  = dice_loss(tahmin, m)
            kayip.backward()
            optimizer.step()
            train_toplam += kayip.item()

        # Doğrulama
        model.eval()
        val_toplam = iou_toplam = dice_toplam = 0.0
        with torch.no_grad():
            for g, m in val_loader:
                g, m = g.to(CIHAZ), m.to(CIHAZ)
                tahmin = model(g)
                val_toplam += dice_loss(tahmin, m).item()
                iou, dice   = metrikleri_hesapla(tahmin, m)
                iou_toplam  += iou
                dice_toplam += dice

        n = len(val_loader)
        tarih["train_kayip"].append(train_toplam / len(train_loader))
        tarih["val_kayip"].append(val_toplam / n)
        tarih["iou"].append(iou_toplam / n)
        tarih["dice"].append(dice_toplam / n)

        scheduler.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch+1:2d}/{EPOCH_SAYISI} | "
                f"Train: {tarih['train_kayip'][-1]:.4f} | "
                f"Val: {tarih['val_kayip'][-1]:.4f} | "
                f"IoU: {tarih['iou'][-1]:.4f} | "
                f"Dice: {tarih['dice'][-1]:.4f}"
            )

    return tarih


# =============================================================
# GÖRSEL KAYDET
# =============================================================

def gorsel_kaydet(model, dataset, tarih, deney_adi):

    model.eval()
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(f"{deney_adi} — U-Net Sonuçları", fontsize=14)

    # Kayıp eğrisi
    ax[0,0].plot(tarih["train_kayip"], label="Eğitim",     color="coral")
    ax[0,0].plot(tarih["val_kayip"],   label="Doğrulama",  color="steelblue")
    ax[0,0].set_title("Kayıp eğrisi")
    ax[0,0].set_xlabel("Epoch")
    ax[0,0].legend()
    ax[0,0].grid(True, alpha=0.3)

    # Metrik eğrisi
    ax[0,1].plot(tarih["iou"],  label="IoU",  color="green")
    ax[0,1].plot(tarih["dice"], label="Dice", color="purple")
    ax[0,1].set_title("IoU ve Dice eğrisi")
    ax[0,1].set_xlabel("Epoch")
    ax[0,1].set_ylim(0, 1)
    ax[0,1].legend()
    ax[0,1].grid(True, alpha=0.3)

    # 2 örnek tahmin
    for i in range(min(2, len(dataset))):
        goruntu, gercek = dataset[i]
        with torch.no_grad():
            tahmin = model(goruntu.unsqueeze(0).to(CIHAZ))
        tahmin_np = tahmin.squeeze().cpu().numpy()

        gercek = gercek.to(tahmin.device)
        iou, dice = metrikleri_hesapla(tahmin, gercek.unsqueeze(0))

        ax[0, i+2].imshow(goruntu.squeeze().numpy(), cmap="gray")
        ax[0, i+2].set_title(f"Örnek {i+1}: Orijinal")
        ax[0, i+2].axis("off")

        ax[1, i+2].imshow(tahmin_np, cmap="gray", vmin=0, vmax=1)
        ax[1, i+2].set_title(f"Tahmin | IoU:{iou:.3f} Dice:{dice:.3f}")
        ax[1, i+2].axis("off")

    # Fark haritası (doğru vs yanlış tespit)
    goruntu, gercek = dataset[0]
    with torch.no_grad():
        tahmin = model(goruntu.unsqueeze(0).to(CIHAZ))
    g_np = gercek.squeeze().numpy()
    t_np = (tahmin.squeeze().cpu().numpy() > 0.5).astype(np.float32)
    fark = np.zeros((*g_np.shape, 3))
    fark[..., 1] = g_np * t_np           # yeşil = doğru tespit
    fark[..., 0] = (1 - g_np) * t_np    # kırmızı = yanlış tespit
    ax[1, 3].imshow(fark)
    ax[1, 3].set_title("Yeşil=doğru  Kırmızı=yanlış")
    ax[1, 3].axis("off")

    # Final metrik kutusu
    ax[1, 0].axis("off")
    ax[1, 0].text(
        0.1, 0.5,
        f"Final Sonuçlar\n\n"
        f"IoU  : {tarih['iou'][-1]:.4f}\n"
        f"Dice : {tarih['dice'][-1]:.4f}\n\n"
        f"Epoch : {EPOCH_SAYISI}\n"
        f"Boyut : {GORUNTU_BOYUT}x{GORUNTU_BOYUT}",
        transform=ax[1,0].transAxes,
        fontsize=12, verticalalignment="center",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8)
    )
    ax[1, 1].axis("off")

    plt.tight_layout()
    yol = f"{deney_adi.replace(' ','_')}_b2_sonuclar.png"
    plt.savefig(yol, dpi=100, bbox_inches="tight")
    print(f"  Görsel kaydedildi: {yol}")
    plt.show()

    return tarih["iou"][-1], tarih["dice"][-1]


# =============================================================
# ANA AKIŞ
# =============================================================

if __name__ == "__main__":

    print("\nBÖLÜM 2 — U-Net Eğitimi Başlıyor")
    print(f"Ayarlar: {GORUNTU_BOYUT}px | {EPOCH_SAYISI} epoch | batch={BATCH_SIZE}\n")

    tum_sonuclar = {}

    for deney in DENEY_SETLERI:
        adi      = deney["adi"]
        g_klasor = deney["goruntu_klasor"]
        m_klasor = deney["maske_klasor"]

        print(f"\n{'='*55}")
        print(f"  {adi} başlıyor...")
        print(f"{'='*55}")

        if not os.path.exists(g_klasor):
            print(f"  [UYARI] '{g_klasor}' bulunamadı, atlanıyor.")
            continue
        if not os.path.exists(m_klasor):
            print(f"  [UYARI] '{m_klasor}' bulunamadı.")
            print("   Önce bolum1_toplu.py çalıştır!")
            continue

        dataset = FlokDataset(g_klasor, m_klasor, GORUNTU_BOYUT, augment=False)

        if len(dataset) == 0:
            print(f"  [UYARI] Hiç veri yok, atlanıyor.")
            continue

        # Eğitim / doğrulama bölmesi
        if len(dataset) < 4:
            print(f"  Az veri ({len(dataset)}): tümü kullanılıyor.")
            # Eğitim seti için augmentation aktif
            train_dataset = FlokDataset(g_klasor, m_klasor, GORUNTU_BOYUT, augment=True)
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader   = DataLoader(dataset, batch_size=BATCH_SIZE)
        else:
            val_boyut   = max(1, int(len(dataset) * 0.2))
            train_boyut = len(dataset) - val_boyut
            train_set, val_set = random_split(
                dataset, [train_boyut, val_boyut],
                generator=torch.Generator().manual_seed(42)
            )
            
            # Eğitim seti için augmentation ile yeni dataset oluştur
            train_dataset = FlokDataset(g_klasor, m_klasor, GORUNTU_BOYUT, augment=True)
            train_set_aug, _ = random_split(
                train_dataset, [train_boyut, len(train_dataset) - train_boyut],
                generator=torch.Generator().manual_seed(42)
            )
            
            train_loader = DataLoader(train_set_aug, batch_size=BATCH_SIZE, shuffle=True)
            val_loader   = DataLoader(val_set, batch_size=BATCH_SIZE)
            print(f"  Eğitim: {train_boyut} (Augmentation aktif) | Doğrulama: {val_boyut}")

        model = UNet()
        print(f"  Parametre: {sum(p.numel() for p in model.parameters()):,}\n")

        tarih = egit(model, train_loader, val_loader)

        model_yolu = f"{adi.replace(' ','_')}_unet.pth"
        torch.save(model.state_dict(), model_yolu)
        print(f"  Model kaydedildi: {model_yolu}")

        son_iou, son_dice = gorsel_kaydet(model, dataset, tarih, adi)
        tum_sonuclar[adi] = {"iou": son_iou, "dice": son_dice, "tarih": tarih}

    # Karşılaştırma grafiği
    if len(tum_sonuclar) >= 2:
        print("\n\nKarşılaştırma grafiği üretiliyor...")

        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("3 Deney Seti — U-Net Karşılaştırması", fontsize=14)

        isimler = list(tum_sonuclar.keys())
        renkler = ["steelblue", "coral", "mediumseagreen"]

        iou_d  = [tum_sonuclar[k]["iou"]  for k in isimler]
        dice_d = [tum_sonuclar[k]["dice"] for k in isimler]

        ax[0].bar(isimler, iou_d, color=renkler[:len(isimler)])
        ax[0].set_title("Final IoU")
        ax[0].set_ylim(0, 1)
        for j, v in enumerate(iou_d):
            ax[0].text(j, v+0.02, f"{v:.3f}", ha="center")

        ax[1].bar(isimler, dice_d, color=renkler[:len(isimler)])
        ax[1].set_title("Final Dice")
        ax[1].set_ylim(0, 1)
        for j, v in enumerate(dice_d):
            ax[1].text(j, v+0.02, f"{v:.3f}", ha="center")

        for isim, renk in zip(isimler, renkler):
            ax[2].plot(
                tum_sonuclar[isim]["tarih"]["val_kayip"],
                label=isim, color=renk
            )
        ax[2].set_title("Doğrulama Kayıp Eğrisi")
        ax[2].set_xlabel("Epoch")
        ax[2].legend()
        ax[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("karsilastirma_b2.png", dpi=120, bbox_inches="tight")
        print("Kaydedildi: karsilastirma_b2.png")
        plt.show()

        print(f"\n{'='*40}")
        print(f"  BÖLÜM 2 ÖZET")
        print(f"{'='*40}")
        print(f"{'Deney':<12} {'IoU':>8} {'Dice':>8}")
        print(f"{'-'*30}")
        for isim in isimler:
            s = tum_sonuclar[isim]
            print(f"{isim:<12} {s['iou']:>8.4f} {s['dice']:>8.4f}")

    print("\nBÖLÜM 2 TAMAMLANDI.")
    print("Üretilen dosyalar:")
    print("  - Deney_*_unet.pth         (eğitilmiş model)")
    print("  - Deney_*_b2_sonuclar.png  (görsel sonuçlar)")
    print("  - karsilastirma_b2.png     (3 deney karşılaştırması)")