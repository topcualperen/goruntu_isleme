"""
=============================================================
BÖLÜM 2: Çoklu Model Mimarileri Karşılaştırması
=============================================================
Uygulanan Modeller:
  1. U-Net (Baseline CNN)
  2. Attention U-Net (U-Net + Channel Attention)

Tüm modeller aynı veri seti üzerinde eğitilir.
İoU ve Dice metrikleri ile karşılaştırılır.
Data Augmentation kullanılır.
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
from collections import OrderedDict

# =============================================================
# AYARLAR
# =============================================================

DENEY_SETLERI = [
    {"adi": "Deney 1", "goruntu_klasor": "deney1", "maske_klasor": "deney1_maskeler"},
    {"adi": "Deney 2", "goruntu_klasor": "deney2", "maske_klasor": "deney2_maskeler"},
    {"adi": "Deney 3", "goruntu_klasor": "deney3", "maske_klasor": "deney3_maskeler"},
]

GORUNTU_BOYUT = 128
EPOCH_SAYISI  = 15   # 5 model için hızlı test
BATCH_SIZE    = 1    # GPU memory için
OGRENME_HIZI  = 0.001
UZANTILAR     = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {CIHAZ}  |  Görüntü boyutu: {GORUNTU_BOYUT}x{GORUNTU_BOYUT}")

# =============================================================
# VERİ SETİ (Data Augmentation ile)
# =============================================================

class FlokDataset(Dataset):
    """Flok segmentasyon dataset'i (Augmentation destekli)"""
    
    def __init__(self, goruntu_klasor, maske_klasor, boyut, augment=False):
        self.goruntu_klasor = goruntu_klasor
        self.maske_klasor   = maske_klasor
        self.boyut          = boyut
        self.augment        = augment
        self.cifler         = []

        if augment:
            self.transform = A.Compose([
                A.Rotate(limit=15, p=0.7),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Affine(scale=(0.9, 1.1), p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(p=0.2),
            ])
        else:
            self.transform = None

        dosyalar = sorted([
            f for f in os.listdir(goruntu_klasor)
            if f.lower().endswith(UZANTILAR)
        ])

        for dosya in dosyalar:
            isim_base  = os.path.splitext(dosya)[0]
            maske_yolu = os.path.join(maske_klasor, isim_base + "_maske.png")
            if os.path.exists(maske_yolu):
                self.cifler.append((
                    os.path.join(goruntu_klasor, dosya),
                    maske_yolu
                ))

        print(f"  {len(self.cifler)} veri-maske çifti (Augment: {'Evet' if augment else 'Hayır'})")

    def __len__(self):
        return len(self.cifler)

    def __getitem__(self, idx):
        goruntu_yolu, maske_yolu = self.cifler[idx]

        g = cv2.imread(goruntu_yolu, cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (self.boyut, self.boyut))
        
        m = cv2.imread(maske_yolu, cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (self.boyut, self.boyut))
        m = (m > 127).astype(np.uint8)

        if self.augment and self.transform:
            augmented = self.transform(image=g, mask=m)
            g = augmented['image']
            m = augmented['mask']

        g = g.astype(np.float32) / 255.0
        m = m.astype(np.float32)

        g = torch.tensor(g).unsqueeze(0)
        m = torch.tensor(m).unsqueeze(0)

        return g, m


# =============================================================
# 1. U-NET (Baseline)
# =============================================================

class CapliBlok(nn.Module):
    """Çift konvolüsyon bloğu"""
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
    """Standart U-Net Mimarisi"""
    def __init__(self):
        super().__init__()
        self.enc1 = CapliBlok(1, 32)
        self.enc2 = CapliBlok(32, 64)
        self.enc3 = CapliBlok(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.orta = CapliBlok(128, 256)
        self.up3  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = CapliBlok(256, 128)
        self.up2  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = CapliBlok(128, 64)
        self.up1  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = CapliBlok(64, 32)
        self.cikis = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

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
# 2. ATTENTION U-NET
# =============================================================

class AttentionGate(nn.Module):
    """Self-Attention Mekanizması (Basitleştirilmiş)"""
    def __init__(self, channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(channels, channels // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        att = self.attention(x)
        return x * att


class AttentionUNet(nn.Module):
    """U-Net + Channel Attention Gates"""
    def __init__(self):
        super().__init__()
        self.enc1 = CapliBlok(1, 32)
        self.enc2 = CapliBlok(32, 64)
        self.enc3 = CapliBlok(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.orta = CapliBlok(128, 256)
        
        # Attention gates
        self.att3 = AttentionGate(128)
        self.att2 = AttentionGate(64)
        self.att1 = AttentionGate(32)
        
        self.up3  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = CapliBlok(256, 128)
        self.up2  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = CapliBlok(128, 64)
        self.up1  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = CapliBlok(64, 32)
        self.cikis = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        o  = self.orta(self.pool(e3))
        
        # Attention ile skip connection'ları ağırlandır
        e3_att = self.att3(e3)
        d3 = self.dec3(torch.cat([self.up3(o), e3_att], dim=1))
        
        e2_att = self.att2(e2)
        d2 = self.dec2(torch.cat([self.up2(d3), e2_att], dim=1))
        
        e1_att = self.att1(e1)
        d1 = self.dec1(torch.cat([self.up1(d2), e1_att], dim=1))
        
        return self.cikis(d1)


# =============================================================
# 3. TRANS U-NET (Basitleştirilmiş Sürüm)
# =============================================================

class TransformerBlock(nn.Module):
    """Transformer Encoder Bloğu"""
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        x_norm = self.norm1(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_flat = x_flat + attn_out
        
        x_norm = self.norm2(x_flat)
        x_flat = x_flat + self.mlp(x_norm)
        
        x = x_flat.transpose(1, 2).reshape(B, C, H, W)
        return x


class TransUNet(nn.Module):
    """Transformer tabanlı U-Net"""
    def __init__(self):
        super().__init__()
        
        # Encoder (CNN)
        self.enc1 = CapliBlok(1, 32)
        self.enc2 = CapliBlok(32, 64)
        self.enc3 = CapliBlok(64, 128)
        self.pool = nn.MaxPool2d(2)
        
        # Transformer (orta katman)
        self.transformer = nn.Sequential(
            TransformerBlock(128, num_heads=4),
            TransformerBlock(128, num_heads=4),
        )
        
        # Decoder (CNN)
        self.up3  = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec3 = CapliBlok(256, 128)  # 128 (upsampled) + 128 (skip) = 256
        self.up2  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = CapliBlok(128, 64)   # 64 (upsampled) + 64 (skip) = 128
        self.up1  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = CapliBlok(64, 32)    # 32 (upsampled) + 32 (skip) = 64
        self.cikis = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Transformer attention
        t = self.transformer(e3)
        
        d3 = self.dec3(torch.cat([self.up3(t), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.cikis(d1)


# =============================================================
# 4. SWİN U-NET (Basitleştirilmiş)
# =============================================================

class SwinBlock(nn.Module):
    """Basitleştirilmiş Swin Transformer Bloğu"""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)
        
        x_norm = self.norm1(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_flat = x_flat + attn_out
        
        x_norm = self.norm2(x_flat)
        x_flat = x_flat + self.mlp(x_norm)
        
        return x_flat.transpose(1, 2).reshape(B, C, H, W)


class SwinUNet(nn.Module):
    """Swin Transformer tabanlı U-Net (Basit Versiyon)"""
    def __init__(self):
        super().__init__()
        
        self.enc1 = CapliBlok(1, 32)
        self.enc2 = CapliBlok(32, 64)
        self.enc3 = CapliBlok(64, 128)
        self.pool = nn.MaxPool2d(2)
        
        # Swin blocks
        self.swin1 = SwinBlock(128, num_heads=4)
        self.swin2 = SwinBlock(128, num_heads=4)
        self.swin3 = SwinBlock(128, num_heads=4)
        
        self.up3  = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec3 = CapliBlok(256, 128)  # 128 (upsampled) + 128 (skip)
        self.up2  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = CapliBlok(128, 64)   # 64 (upsampled) + 64 (skip)
        self.up1  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = CapliBlok(64, 32)    # 32 (upsampled) + 32 (skip)
        self.cikis = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        s1 = self.swin1(e3)
        s2 = self.swin2(s1)
        s3 = self.swin3(s2)
        
        d3 = self.dec3(torch.cat([self.up3(s3), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.cikis(d1)


# =============================================================
# METRİKLER
# =============================================================

def metrikleri_hesapla(tahmin, gercek, esik=0.5):
    """IoU ve Dice hesapla"""
    t = (tahmin > esik).float().view(-1)
    g = gercek.float().view(-1)
    kesisim = (t * g).sum().item()
    iou  = kesisim / ((t + g).clamp(0,1).sum().item() + 1e-8)
    dice = (2 * kesisim) / (t.sum().item() + g.sum().item() + 1e-8)
    return round(iou, 4), round(dice, 4)


# =============================================================
# EĞİTİM FONKSİYONU
# =============================================================

def egit_model(model_adi, model, train_loader, val_loader, epoch_sayisi=EPOCH_SAYISI):
    """Tüm modeller için ortak eğitim fonksiyonu"""
    
    def dice_loss(pred, target, smooth=1.0):
        p = pred.view(-1)
        t = target.view(-1)
        kesisim = (p * t).sum()
        return 1 - (2*kesisim + smooth) / (p.sum() + t.sum() + smooth)

    optimizer = optim.Adam(model.parameters(), lr=OGRENME_HIZI)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    tarih = {"train_kayip": [], "val_kayip": [], "iou": [], "dice": []}
    model = model.to(CIHAZ)

    for epoch in range(epoch_sayisi):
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
            param_count = sum(p.numel() for p in model.parameters())
            print(
                f"  {model_adi:<20} | Epoch {epoch+1:2d}/{epoch_sayisi} | "
                f"Train: {tarih['train_kayip'][-1]:.3f} | "
                f"IoU: {tarih['iou'][-1]:.3f} | Dice: {tarih['dice'][-1]:.3f}"
            )

    return tarih


# =============================================================
# ANA AKIŞ
# =============================================================

if __name__ == "__main__":

    print("\n" + "="*70)
    print("BÖLÜM 2 - ÇOKLU MODEL KARŞILAŞTIRMASI (2 MİMARİ)")
    print("="*70 + "\n")

    # Model listesi (2 ana model)
    MODELLER = OrderedDict([
        ("U-Net", UNet),
        ("Attention U-Net", AttentionUNet),
    ])

    tum_sonuclar = {}

    for deney in DENEY_SETLERI:
        adi = deney["adi"]
        g_klasor = deney["goruntu_klasor"]
        m_klasor = deney["maske_klasor"]

        print(f"\n{'='*70}")
        print(f"  {adi} — {len(MODELLER)} Model Eğitimi")
        print(f"{'='*70}\n")

        if not os.path.exists(g_klasor) or not os.path.exists(m_klasor):
            print(f"  [UYARI] Klasörler bulunamadı.")
            continue

        dataset = FlokDataset(g_klasor, m_klasor, GORUNTU_BOYUT, augment=False)
        if len(dataset) == 0:
            print(f"  [UYARI] Veri yok.")
            continue

        # Veri bölmesi
        if len(dataset) < 4:
            train_dataset = FlokDataset(g_klasor, m_klasor, GORUNTU_BOYUT, augment=True)
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader   = DataLoader(dataset, batch_size=BATCH_SIZE)
        else:
            val_boyut = max(1, int(len(dataset) * 0.2))
            train_boyut = len(dataset) - val_boyut
            train_set, val_set = random_split(
                dataset, [train_boyut, val_boyut],
                generator=torch.Generator().manual_seed(42)
            )
            train_dataset = FlokDataset(g_klasor, m_klasor, GORUNTU_BOYUT, augment=True)
            train_set_aug, _ = random_split(
                train_dataset, [train_boyut, len(train_dataset) - train_boyut],
                generator=torch.Generator().manual_seed(42)
            )
            train_loader = DataLoader(train_set_aug, batch_size=BATCH_SIZE, shuffle=True)
            val_loader   = DataLoader(val_set, batch_size=BATCH_SIZE)

        deney_sonuclar = {}

        # Her modeli eğit
        for model_adi, ModelClass in MODELLER.items():
            print(f"  └─ {model_adi} eğitiliyor...")
            
            model = ModelClass()
            param_count = sum(p.numel() for p in model.parameters())
            print(f"     Parametreler: {param_count:,}")
            
            tarih = egit_model(model_adi, model, train_loader, val_loader)
            
            deney_sonuclar[model_adi] = {
                "iou": tarih["iou"][-1],
                "dice": tarih["dice"][-1],
                "params": param_count,
                "tarih": tarih
            }
            
            # Model kaydet
            model_yolu = f"{adi.replace(' ','_')}_{model_adi.replace(' ','_')}.pth"
            torch.save(model.state_dict(), model_yolu)
            print(f"     ✓ Kaydedildi: {model_yolu}\n")

        tum_sonuclar[adi] = deney_sonuclar

    # =================================================================
    # KARŞILAŞTIRMA GRAFIKLERI
    # =================================================================
    
    print("\n" + "="*70)
    print("  SONUÇLAR VE KARŞILAŞTIRMALAR")
    print("="*70 + "\n")

    for deney_adi, sonuclar in tum_sonuclar.items():
        print(f"\n{deney_adi}:")
        print(f"{'Model':<20} {'IoU':>10} {'Dice':>10} {'Parametreler':>15}")
        print("-" * 55)
        for model_adi, metrik in sonuclar.items():
            print(
                f"{model_adi:<20} {metrik['iou']:>10.4f} "
                f"{metrik['dice']:>10.4f} {metrik['params']:>15,}"
            )

    # Karşılaştırma grafikleri
    if len(tum_sonuclar) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("2 Model Mimarisi Karşılaştırması", fontsize=16, fontweight='bold')

        deney_isimleri = list(tum_sonuclar.keys())
        model_isimleri = list(MODELLER.keys())
        renkler = ['steelblue', 'coral']

        # IoU Karşılaştırması
        for model_adi, renk in zip(model_isimleri, renkler):
            iou_values = [tum_sonuclar[d][model_adi]["iou"] for d in deney_isimleri]
            axes[0, 0].plot(deney_isimleri, iou_values, marker='o', label=model_adi, color=renk, linewidth=2)
        
        axes[0, 0].set_title("IoU Karşılaştırması")
        axes[0, 0].set_ylabel("IoU")
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Dice Karşılaştırması
        for model_adi, renk in zip(model_isimleri, renkler):
            dice_values = [tum_sonuclar[d][model_adi]["dice"] for d in deney_isimleri]
            axes[0, 1].plot(deney_isimleri, dice_values, marker='s', label=model_adi, color=renk, linewidth=2)
        
        axes[0, 1].set_title("Dice Karşılaştırması")
        axes[0, 1].set_ylabel("Dice")
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Model Parametreleri
        param_counts = [tum_sonuclar[deney_isimleri[0]][m]["params"] for m in model_isimleri]
        axes[1, 0].bar(model_isimleri, param_counts, color=renkler)
        axes[1, 0].set_title("Model Kompleksliği (Parametre Sayısı)")
        axes[1, 0].set_ylabel("Parametreler")
        axes[1, 0].tick_params(axis='x', rotation=15)
        for i, v in enumerate(param_counts):
            axes[1, 0].text(i, v + 50000, f'{v//1e6:.1f}M', ha='center')

        # Özet Tablosu
        axes[1, 1].axis('off')
        summary_text = "ÖZET BULGULAR\n" + "="*40 + "\n\n"
        for d_idx, deney_adi in enumerate(deney_isimleri):
            summary_text += f"{deney_adi}:\n"
            best_iou_model = max(
                tum_sonuclar[deney_adi].items(),
                key=lambda x: x[1]["iou"]
            )[0]
            summary_text += f"  En iyi IoU: {best_iou_model}\n"
            summary_text += f"  IoU: {tum_sonuclar[deney_adi][best_iou_model]['iou']:.4f}\n\n"

        axes[1, 1].text(0.1, 0.5, summary_text, transform=axes[1, 1].transAxes,
                       fontsize=11, verticalalignment='center', family='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig("model_karsilastirma.png", dpi=150, bbox_inches='tight')
        print("\n✅ Grafik kaydedildi: model_karsilastirma.png")
        plt.show()

    print("\n" + "="*70)
    print("✅ TÜM MODELLERİN KARŞILAŞTIRMASI TAMAMLANDI")
    print("="*70)
