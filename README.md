# Klasik Görüntü İşleme ile Hücre Segmentasyonu ve Sayımı

Görüntü İşleme - Yüksek Lisans Ara Sınav Projesi

## Veri Seti
Cell Tracking Challenge - Fluo-N2DH-GOWT1

https://celltrackingchallenge.net/2d-datasets/

## Deneysel Tasarım
- Random seed: 31426
- Development: Sequence 01, 10 kare
- Validation: Sequence 01, 5 kare
- Test: Sequence 02, 15 kare

## Amaç
Klasik görüntü işleme yöntemlerini karşılaştırarak
görüntüye göre otomatik yöntem ve parametre seçebilen,
tekrarlanabilir bir hücre segmentasyonu ve sayım
sistemi geliştirmek.

## Test Güvenliği
Test referansları, nihai pipeline ve test tahminleri
ayrı bir Git commit ile kilitlenmeden okunmaz.

## Gereksinimler

- Python 3.14.6
- Git
- Jupyter Notebook veya VS Code

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Veri Setinin Yerleştirilmesi

Veri seti: Fluo-N2DH-GOWT1

Resmi kaynak:
https://celltrackingchallenge.net/2d-datasets/

Arsiv acildiktan sonra klasor yapisi:

```text
data/
└── Fluo-N2DH-GOWT1/
    ├── 01/
    ├── 01_GT/
    ├── 02/
    └── 02_GT/
```

Orijinal goruntuler ve referans maskeleri
GitHub'a yuklenmez.

## Calistirma

```bash
jupyter notebook
```

Ana uygulama notebook'u ve deney komutlari
ilerleyen commit'lerde eklenecektir.

## Veri Seti Kesfi

- Toplam goruntu: 184
- Sequence 01: 92 kare
- Sequence 02: 92 kare
- Cozunurluk: 1024 x 1024
- Veri tipi: uint8
- Bit derinligi: 8-bit
- Dosya formati: TIFF
- Sikistirma: LZW (kayipsiz)

Veri setinin teknik envanteri SHA-256 dosya ozetleri
ile birlikte outputs/dataset_inventory.csv dosyasinda
saklanmaktadir.

### Veri Seti Analizi

    python -m src.dataset

### Veri Seti Envanteri

    python -m src.inventory

### Otomatik Testler

    python -m pytest tests/ -v

Veri seti testleri icin orijinal veri setinin
data/Fluo-N2DH-GOWT1/ altinda bulunmasi gerekmektedir.
