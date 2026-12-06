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

## Deterministik Veri Secimi

Random seed: 31426 (29400 + 2026)

Veri secimi Python random.Random kullanilarak
deterministik bicimde gerceklestirilmektedir.

### Secilen Goruntuler

Development (Sequence 01):
11, 12, 15, 43, 46, 53, 54, 55, 59, 61

Validation (Sequence 01):
21, 24, 31, 71, 90

Test (Sequence 02):
- Block 1: 008-012
- Block 2: 059-063
- Block 3: 071-075

### Zamansal Bosluk Kurallari

Development ve validation kumelerindeki her kare
cifti arasinda en az 5 kullanilmayan kare bulunur.

Test bloklari arasinda en az 5 kullanilmayan
kare bulunur.

Gerceklesen minimum development-validation
boslugu: 5 kare.

Test bloklari arasindaki bosluklar: 46 ve 7 kare.

### Veri Seciminin Calistirilmasi

    python -m src.selection

### Veri Seciminin Gorsellestirilmesi

    python -m src.selection_visualization

Grafik outputs/figures/frame_selection.png
konumunda olusturulur.

### Veri Butunlugu

Secilen 30 goruntu selected_frames.csv
dosyasinda saklanmaktadir.

SHA-256:

    8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a

Mevcut veri seciminin farkli bir secimle
degistirilmesine izin verilmez.

### Dogrulama

- 13 otomatik veri secimi kurali
- 20 veri secimi testi
- Toplam 37 otomatik test
- Test referanslari kullanilmamistir.


## Referans Hücre Sayılarının Belirlenmesi (Ground Truth)

Referans hücre sayıları, Cell Tracking Challenge
veri setindeki GT/TRA takip anotasyonlarından
elde edilmektedir.

Sıfır arka plan etiketi hariç, benzersiz pozitif
hücre kimlikleri sayılmaktadır.

### Referans Anotasyonlarının Özellikleri

- Veri tipi: uint16
- Çözünürlük: 1024 x 1024
- Development: 10 referans görüntüsü
- Validation: 5 referans görüntüsü
- Toplam: 15 referans görüntüsü

### Referans Hücre Sayısı İstatistikleri

| Metrik | Development | Validation |
|---|---:|---:|
| Görüntü sayısı | 10 | 5 |
| Minimum | 21 | 21 |
| Maksimum | 24 | 24 |
| Ortalama | 22.2 | 22.8 |
| Medyan | 22 | 24 |
| Standart sapma | 1.316561 | 1.643168 |
| Hücre gözlemi | 222 | 114 |

Toplam 336 hücre gözlemi bulunmaktadır.
Bu değer benzersiz biyolojik hücre sayısı değildir.

### Görsel İnceleme Bulguları

- Hücreler arasında parlaklık farklılıkları vardır.
- Düşük yoğunluklu hücrelerin tespiti zor olabilir.
- Hücre içindeki karanlık bölgeler segmentasyonu etkileyebilir.
- Yakın hücreler tek nesne olarak algılanabilir.
- Görüntü sınırındaki nesneler dikkatle değerlendirilmelidir.
- Referans anotasyonları tam segmentasyon maskesi
  olarak değerlendirilmemektedir.

Referans anotasyonlarının eksiksizliği yalnızca
görsel incelemeyle kesin olarak kanıtlanamaz.

Görselleştirmede kullanılan gamma=0.5 değeri
yalnızca görüntüleme amaçlıdır ve nihai algoritma
parametresi olarak belirlenmemiştir.

### Referans Hücre Sayımının Çalıştırılması

    python -m src.ground_truth

### Referans Anotasyonlarının Görselleştirilmesi

    python -m src.ground_truth_visualization

### Referans İstatistiklerinin Hesaplanması

    python -m src.reference_statistics

### Üretilen Sayısal Çıktılar

- outputs/development_validation_references.csv
- outputs/reference_statistics.csv
- outputs/reference_distribution.csv

### Test Verisi Güvenliği

Ground Truth modülü yalnızca Sequence 01
geliştirme ve doğrulama referanslarına erişebilir.

Sequence 02 referanslarına erken erişim,
uygulama seviyesinde PermissionError ile engellenir.

Test referansları yöntem seçimi veya parametre
optimizasyonu için kullanılmayacaktır.

### Otomatik Testler

- Ground Truth: 16 test
- Reference Statistics: 10 test
- Ground Truth Visualization: 2 test
- Toplam proje testleri: 65

    python -m pytest tests/ -v
