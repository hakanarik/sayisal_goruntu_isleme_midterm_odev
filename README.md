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

Ana uygulama main.ipynb dosyasidir. Guncel kurulum ve calistirma talimatlari Commit 16 bolumunde yer almaktadir.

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

## Baseline Hücre Segmentasyonu ve Sayımı

Deney kimliği: BASELINE-001

Baseline yöntemi, ileri görüntü işleme yöntemlerinin
performansını karşılaştırmak amacıyla oluşturulmuştur.

### Algoritma Konfigürasyonu

| Parametre | Değer |
|---|---|
| Girdi | Orijinal uint8 gri seviyeli görüntü |
| Yoğunluk dönüşümü | Yok |
| Gürültü filtreleme | Yok |
| Threshold yöntemi | Otsu |
| Threshold seçimi | Görüntü başına otomatik |
| Connectivity | 8 |
| Minimum alan filtresi | Yok |
| Morfolojik işlemler | Yok |
| Watershed | Yok |
| Nesne sayımı | Connected Components |

### Development Deney Sonuçları

| Metrik | Değer |
|---|---:|
| Görüntü sayısı | 10 |
| Toplam referans hücre gözlemi | 222 |
| Toplam tahmin edilen bileşen | 8294 |
| MAE | 807.20 |
| RMSE | 821.241864 |
| Bias | +807.20 |
| Exact-count Accuracy (%) | 0 |
| Fazla sayım yapılan görüntü | 10 |
| Eksik sayım yapılan görüntü | 0 |
| Ortalama Otsu threshold | 31.60 |
| Ortalama ön plan oranı (%) | 3.026905 |
| Tek piksellik bileşen | 4690 |
| 10 pikselden küçük bileşen | 7595 |
| Ortalama referans bölgesi kapsaması (%) | 42.320974 |
| Ortalama işlem süresi (ms) | 2.817929 |
| Medyan işlem süresi (ms) | 2.046333 |

### Referans Örtüşme Analizi

| Örtüşme türü | Referans gözlemi |
|---|---:|
| Hiç örtüşme bulunmayan | 29 |
| Tek bileşenle örtüşen | 4 |
| Birden fazla bileşenle örtüşen | 189 |
| Toplam | 222 |

GT/TRA anotasyonları tam segmentasyon maskeleri
olarak değerlendirilmemektedir.

Referans bölgesi kapsama oranı, piksel düzeyinde
segmentasyon doğruluğu, IoU veya Dice skoru değildir.

Örtüşme sayıları da doğrudan nesne düzeyinde
precision veya recall olarak yorumlanamaz.

### Akademik Bulgular

- Global Otsu eşikleme tek başına güvenilir hücre
  sayımı için yeterli değildir.
- Bileşenlerin yaklaşık %91.57'si 10 pikselden küçüktür.
- Düşük yoğunluklu hücrelerin bazıları kaçırılmaktadır.
- Hücre bölgelerinde çok sayıda parçalı bileşen oluşmaktadır.
- Bütün development görüntülerinde fazla sayım görülmüştür.
- Minimum alan filtresi tek başına kaçırılan hücreleri
  geri getiremez.
- Yoğunluk dönüşümleri, gürültü filtreleme, çift
  eşikleme ve morfolojik yöntemler araştırılacaktır.

Baseline algoritması sonraki deneylerde karşılaştırma
referansı olarak değiştirilmeden korunacaktır.

### İlk Baseline Deneyi

    python -m src.baseline

### Segmentasyon Hata Analizi

    python -m src.baseline_diagnostics

### Performans Metrikleri

    python -m src.metrics

### Toplu Development Deneyi

    python -m src.baseline_experiment

### Karşılaştırmalı Görselleştirme

    python -m src.baseline_visualization

### Sayısal Deney Çıktıları

- outputs/baseline_development_results.csv
- outputs/baseline_development_metrics.csv

### Görsel Deney Çıktıları

- outputs/figures/baseline/t011_baseline.png
- outputs/figures/baseline/baseline_performance.png
- outputs/figures/baseline/baseline_comparison_01.png
- outputs/figures/baseline/baseline_comparison_02.png

### İşlem Süresi Ölçümü

İşlem süresine eşikleme, bağlı bileşen analizi,
nesne sayımı ve algoritmanın girdi kontrolleri dahildir.

Diskten görüntü okuma, referans okuma, hata analizi
ve grafik oluşturma ölçüme dahil değildir.

İşlem süreleri tek çalıştırmadan elde edilen ön
ölçümlerdir. Donanım ve sistem yüküne bağlı değişebilir.

### Test Verisi Güvenliği

Baseline deneyi yalnızca seçilmiş 10 development
görüntüsü üzerinde gerçekleştirilmiştir.

Validation görüntülerinde segmentasyon yapılmamıştır.
Test görüntüleri ve test referansları kullanılmamıştır.

### Otomatik Testler

- Baseline: 10 test
- Baseline Diagnostics: 4 test
- Metrics: 9 test
- Baseline Experiment: 2 test
- Baseline Visualization: 2 test
- Yeni test sayısı: 27
- Toplam proje testleri: 92

    python -m pytest tests/ -v

## Görüntü Yoğunluk Dönüşümleri (Image Transformation)

Bu aşamanın amacı, klasik görüntü yoğunluk
dönüşümlerinin hücre segmentasyonu ve sayım
performansı üzerindeki etkisini kontrollü
deneylerle araştırmaktır.

### Dönüşüm Konfigürasyonları

| ID | Yöntem | Parametre |
|---|---|---|
| TR-000 | Identity | Yok |
| TR-001 | Negative | Ters polarite |
| TR-002 | Gamma | 0.25 |
| TR-003 | Gamma | 0.50 |
| TR-004 | Gamma | 0.75 |
| TR-005 | Gamma | 2.00 |
| TR-006 | Log | k=9 |
| TR-007 | Log | k=255 |
| TR-008 | Contrast Stretching | Min-Max |
| TR-009 | Contrast Stretching | P1-P99 |
| TR-010 | Histogram Equalization | Global |
| TR-011 | CLAHE | Clip=2, Grid=8x8 |
| TR-012 | CLAHE | Clip=4, Grid=8x8 |

### Kontrollü Deney Tasarımı

- 7 görüntü dönüşümü ailesi
- 13 dönüşüm konfigürasyonu
- 10 development görüntüsü
- 130 görüntü istatistiği kaydı
- 130 segmentasyon deneyi
- 102 korelasyon kaydı

Her dönüşüm doğrudan orijinal görüntüye uygulanır.

Görüntüler uint8 formatında korunur.
Matematiksel ara hesaplamalarda float64 kullanılır.

Segmentasyon yöntemi bütün deneylerde Otsu
Thresholding ve 8-connectivity Connected Components
olarak sabit tutulmuştur.

Negative Transformation için ters eşikleme uygulanır.

Gürültü filtreleme, alan filtreleme, morfolojik
işlemler ve Watershed kullanılmamıştır.

### Görüntü İstatistikleri

- Piksel sayısı
- Minimum ve maksimum yoğunluk
- Ortalama ve medyan yoğunluk
- Standart sapma
- RMS kontrast
- Shannon histogram entropisi
- Dinamik aralık
- Robust dinamik aralık
- Farklı gri seviye sayısı
- Sıfır yoğunluklu piksel oranı
- Maksimum yoğunluklu piksel oranı
- P01, P05, P25, P50, P75, P95, P99

Toplam 20 görüntü özelliği hesaplanmaktadır.

Bu özelliklerin hesaplanması Ground Truth
verisine ihtiyaç duymaz.

### Segmentasyon Deney Sonuçları

| ID | Yöntem | MAE |
|---|---|---:|
| TR-000 | Identity | 807.20 |
| TR-001 | Negative | 807.20 |
| TR-002 | Gamma 0.25 | 24767.40 |
| TR-003 | Gamma 0.50 | 8744.60 |
| TR-004 | Gamma 0.75 | 622.10 |
| TR-005 | Gamma 2.00 | 607.30 |
| TR-006 | Log k=9 | 802.30 |
| TR-007 | Log k=255 | 24767.40 |
| TR-008 | Min-Max | 806.10 |
| TR-009 | P1-P99 | 596.10 |
| TR-010 | Histogram Equalization | 24767.40 |
| TR-011 | CLAHE 2 | 619.90 |
| TR-012 | CLAHE 4 | 627.60 |

Bütün konfigürasyonlarda exact-count accuracy
yüzde sıfırdır.

Identity konfigürasyonu BASELINE-001 deneyinin
deterministik sonuçlarını yeniden üretmiştir.

Negative Transformation doğru ön plan polaritesi
kullanıldığında 10 görüntünün tamamında Identity
ile aynı binary maskeyi üretmiştir.

### Oracle Selection Analizi

| Metrik | Değer |
|---|---:|
| Baseline MAE | 807.20 |
| En iyi sabit dönüşüm | TR-009 |
| En iyi sabit dönüşüm MAE | 596.10 |
| Oracle MAE | 551.00 |
| Sabit dönüşüm iyileşmesi (%) | 26.152131 |
| Oracle iyileşmesi (%) | 31.739346 |
| Oracle'ın sabit yönteme avantajı (%) | 7.565845 |

Oracle Selection, her görüntü için referans sayım
hatasını minimize eden konfigürasyonu geriye
dönük olarak seçmektedir.

Bu yöntem Ground Truth gerektirdiği için gerçek
hayatta kullanılabilecek bir seçim algoritması
değildir.

Oracle sonucu, mevcut aday konfigürasyonlar
arasındaki teorik minimum sayım hatasını gösterir.

### Spearman Korelasyon Analizi

17 görüntü özelliği ile 6 segmentasyon metriği
arasında toplam 102 korelasyon hesaplanmıştır.

Korelasyonlar iki farklı yaklaşımla incelenmiştir:

1. 130 deney kaydı üzerinden pooled Spearman.
2. Her görüntünün dönüşümleri arasında hesaplanan
   within-frame Spearman korelasyonları.

| Görüntü özelliği | Mutlak hata | Referans kapsaması |
|---|---:|---:|
| RMS Contrast | 0.5537 | 0.9236 |
| Entropy | -0.2341 | -0.2725 |
| Robust Dynamic Range | 0.3743 | 0.8265 |
| Unique Intensities | -0.4431 | -0.5742 |

Tablodaki değerler 10 görüntüye ait within-frame
Spearman korelasyonlarının ortalamasıdır.

Korelasyon sonuçları keşif amaçlıdır.
Nedensellik veya istatistiksel anlamlılık
iddiasında bulunulmamaktadır.

### Akademik Bulgular

- Görüntü dönüşümleri tek başına güvenilir hücre
  sayımı için yeterli olmamıştır.
- Görüntü kalitesi ve segmentasyon kalitesi
  aynı kavram değildir.
- Yüksek global kontrast, daha düşük hücre sayım
  hatasını garanti etmemektedir.
- Yüksek referans kapsaması tek başına başarılı
  segmentasyon anlamına gelmemektedir.
- Gamma 2.0 dönüşümü düşük yoğunluklu piksellerde
  önemli miktarda kuantizasyon kaybına neden olmuştur.
- Gamma 0.25, Log k=255 ve Histogram Equalization
  mevcut deneylerde aynı segmentasyon sonuçlarını
  üretmiştir.
- Toplam 33 deneyde Otsu eşik değeri sıfır olmuştur.
- CLAHE yerel yoğunluk çeşitliliğini artırmıştır.
- Minimum sayım hatası üreten dönüşüm görüntüye
  göre değişmektedir.
- Adaptif yöntem seçimi araştırılmaya değerdir.
- Gürültü filtreleme, çift eşikleme ve morfolojik
  işlemler ayrıca araştırılmalıdır.

### Bilimsel Sınırlamalar

130 deney kaydı bağımsız 130 görüntü değildir.

Deneyler aynı sequence içerisindeki 10 development
görüntüsünün farklı dönüşümlerinden oluşmaktadır.

Standart sapma ve RMS kontrast matematiksel olarak
bağımlı özelliklerdir. Medyan ile P50 eşdeğerdir.

Aynı segmentasyon sonucunu üreten farklı
konfigürasyonlar korelasyonları etkileyebilir.

GT/TRA referans kapsaması IoU, Dice veya tam
piksel düzeyinde segmentasyon doğruluğu değildir.

Düşük sayım hatası doğru hücrelerin tespit
edildiğini tek başına kanıtlamaz.

Bu aşamada nihai bir görüntü dönüşümü seçilmemiştir.

### Çalıştırma Komutları

Matematiksel dönüşüm modülü:

    python -m src.transformations

Görüntü dönüşümlerinin görselleştirilmesi:

    python -m src.transformation_visualization

Histogram ve görüntü istatistikleri:

    python -m src.transformation_statistics

Kontrollü segmentasyon deneyleri:

    python -m src.transformation_experiment

Karşılaştırmalı performans analizi:

    python -m src.transformation_analysis

### Sayısal Çıktılar

- outputs/transformation_image_statistics.csv
- outputs/transformation_statistics_summary.csv
- outputs/transformation_segmentation_results.csv
- outputs/transformation_segmentation_summary.csv
- outputs/transformation_combined_analysis.csv
- outputs/transformation_correlations.csv
- outputs/transformation_oracle_results.csv
- outputs/transformation_oracle_summary.csv

### Görsel Çıktılar

- outputs/figures/transformations/t011_transformations.png
- outputs/figures/transformations/t011_histograms.png
- outputs/figures/transformations/transformation_performance.png
- outputs/figures/transformations/transformation_correlations.png
- outputs/figures/transformations/transformation_error_heatmap.png

### Veri Güvenliği

Bütün dönüşüm deneyleri yalnızca seçilmiş
10 development görüntüsü üzerinde yapılmıştır.

Tahmin fonksiyonları Ground Truth bağımsızdır.

Referans maskeleri, her görüntünün bütün aday
segmentasyonları oluşturulduktan sonra okunmaktadır.

Validation görüntüleri üzerinde dönüşüm ve
segmentasyon deneyleri yapılmamıştır.

Test görüntüleri ve test referansları
bu aşamada kullanılmamıştır.

Veri seçimi değiştirilmemiştir.

### Otomatik Testler

| Test kapsamı | Test sayısı |
|---|---:|
| Dönüşüm fonksiyonları | 30 |
| Görüntü istatistikleri | 4 |
| Görselleştirme | 1 |
| Segmentasyon ve tekrarlanabilirlik | 4 |
| Veri birleştirme ve güvenliği | 5 |
| Korelasyon | 6 |
| Oracle | 1 |
| Yeni testler | 51 |
| Toplam proje testleri | 143 |

    python -m pytest tests/test_transformations.py -v

    python -m pytest tests/ -q

## Görüntü Filtreleme ve Birleşik Pipeline Deneyleri

### Araştırma Amacı

Görüntü filtreleme yöntemlerinin mikroskop
görüntülerindeki yoğunluk dalgalanmaları,
hücre yapıları ve segmentasyon başarısı
üzerindeki etkilerini araştırmak.

Görüntü dönüşümü ile filtrelemenin uygulanma
sırasının hücre segmentasyonu ve sayımı
üzerindeki etkisini deneysel olarak belirlemek.

### Araştırma Soruları

- Filtreleme sayım hatasını azaltabilir mi?
- Filtreleme hücre parçalanmasını azaltabilir mi?
- Güçlü filtreleme düşük yoğunluklu hücrelerin
  kaybolmasına neden olabilir mi?
- Görüntü kalite metrikleri segmentasyon
  başarısını açıklayabilir mi?
- Dönüşüm ve filtreleme sırası önemli midir?
- En iyi pipeline görüntüye göre değişebilir mi?
- Sayım doğruluğu segmentasyon doğruluğunu
  tek başına temsil edebilir mi?

### Filtre Konfigürasyonları

| ID | Yöntem | Parametreler |
|---|---|---|
| FL-000 | Identity | Filtre yok |
| FL-001 | Mean | 3x3 |
| FL-002 | Mean | 5x5 |
| FL-003 | Mean | 9x9 |
| FL-004 | Gaussian | 3x3, sigma=0.8 |
| FL-005 | Gaussian | 5x5, sigma=1.2 |
| FL-006 | Gaussian | 9x9, sigma=2 |
| FL-007 | Median | 3x3 |
| FL-008 | Median | 5x5 |
| FL-009 | Median | 9x9 |
| FL-010 | Bilateral | d=5, sigmaColor=10, sigmaSpace=3 |
| FL-011 | Bilateral | d=9, sigmaColor=20, sigmaSpace=5 |
| FL-012 | Bilateral | d=9, sigmaColor=40, sigmaSpace=7 |
| FL-013 | Non-local Means | h=3, template=7, search=21 |
| FL-014 | Non-local Means | h=7, template=7, search=21 |
| FL-015 | Non-local Means | h=12, template=7, search=21 |

Toplam 16 filtre konfigürasyonu tanımlanmıştır.

### Görüntü Kalite Analizi

Filtrelerin görüntü üzerindeki etkisini
değerlendirmek amacıyla aşağıdaki teşhis
metrikleri kullanılmıştır:

- Background Mean
- Background Standard Deviation
- Background Std Reduction
- High-pass RMS
- High-pass RMS Reduction
- Edge Strength
- Edge Strength Retention
- Edge Cosine Similarity
- Laplacian Variance
- RMS Contrast
- Local Contrast
- Structural Similarity Index (SSIM)
- Mean Absolute Pixel Change (MAPC)
- Changed Pixel Ratio

Her filtre, seçilmiş 10 development görüntüsü
üzerinde değerlendirilmiştir.

Toplam görüntü kalite analizi: 160.

### Arka Plan Aday Bölgeleri

Orijinal görüntü 32x32 piksel boyutlu
bloklara ayrılmıştır.

Ortalama yoğunluğu en düşük olan blokların
yüzde 25'i arka plan adayı olarak seçilmiştir.

Aynı görüntünün bütün filtre konfigürasyonlarında
aynı arka plan bölgeleri kullanılmıştır.

Bu bölgeler Ground Truth kullanılarak
belirlenmemektedir.

Seçilen bölgelerin tamamen hücresiz olduğu
garanti edilmediği için gerçek arka plan
yerine arka plan proxy bölgeleri olarak
değerlendirilmektedir.

### Kenar Koruma Analizi

Görüntülere sigma=1.5 Gaussian yumuşatma
uygulanarak Sobel gradyanları hesaplanmıştır.

Sıfırdan büyük gradyan değerlerinin 95.
yüzdelik dilimi ve üzerindeki pikseller
güçlü gradyan bölgeleri olarak seçilmiştir.

Bu bölgeler orijinal görüntü üzerinden
belirlenmekte ve bütün filtre konfigürasyonlarında
sabit tutulmaktadır.

Güçlü gradyan bölgeleri hücre sınırlarının
yanında hücre içi dokuları da içerebilir.

Bu nedenle kenar koruma metrikleri doğrudan
hücre sınırı doğruluğu olarak yorumlanmamaktadır.

### Yüksek Frekans Analizi

Orijinal veya filtrelenmiş görüntüden
sigma=1.0 Gaussian ile yumuşatılmış görüntü
çıkarılarak residual görüntü hesaplanmaktadır.

Residual görüntünün arka plan aday bölgelerindeki
RMS değeri yüksek frekanslı yoğunluk
dalgalanmalarının göstergesi olarak kullanılmıştır.

Gürültüsüz referans görüntüler bulunmadığından
bu ölçüm gerçek gürültü miktarının kesin
ölçümü olarak değerlendirilmemektedir.

### Bağımsız Filtre Segmentasyon Deneyleri

Deneylerde yalnızca filtre konfigürasyonu
değiştirilmiştir.

Sabit deney koşulları:

- Görüntü dönüşümü: Yok
- Threshold: Global Otsu
- Connectivity: 8
- Morfolojik işlem: Yok
- Alan filtreleme: Yok
- Watershed: Yok

16 filtre x 10 development görüntüsü
olmak üzere 160 segmentasyon gerçekleştirilmiştir.

### Bağımsız Filtreleme Sonuçları

| Yöntem | MAE |
|---|---:|
| Identity | 807.20 |
| Mean 9x9 | 12.10 |
| Gaussian 9x9 | 12.10 |
| Median 9x9 | 22.30 |
| Non-local Means h=12 | 27.50 |
| Non-local Means h=3 | 805.80 |

En düşük bağımsız filtre MAE değeri: 12.10.

Baseline'a göre MAE azalması: yüzde 98.50.

Filtreleme küçük bağlı bileşenlerin sayısını
önemli ölçüde azaltmıştır.

Ancak bazı filtrelerde örtüşmeyen referans
bölgelerinin sayısı artmıştır.

### Görüntü Kalitesi ve Segmentasyon İlişkisi

Non-local Means h=3 konfigürasyonu yüksek
frekanslı arka plan dalgalanmalarını güçlü
biçimde azaltmasına rağmen mevcut Otsu
segmentasyonunda anlamlı sayım iyileşmesi
sağlamamıştır.

Bu sonuç, görüntü kalite metriklerinin tek
başına segmentasyon performansını belirlemek
için yeterli olmadığını göstermektedir.

Bu gözlem kullanılan veri ve deney
koşullarıyla sınırlıdır.

### Birleşik Pipeline Deneyleri

Görüntü dönüşümü ve filtreleme işlemleri
iki farklı sırada uygulanmıştır.

TF:

    Transformation
    Filtering
    Otsu Thresholding
    Connected Components

FT:

    Filtering
    Transformation
    Otsu Thresholding
    Connected Components

Negatif dönüşüm uygulanan görüntüler
segmentasyon öncesinde parlak ön plan
polaritesine dönüştürülmektedir.

### Birleşik Deney Konfigürasyonları

| Deney grubu | Konfigürasyon |
|---|---:|
| Identity | 1 |
| Yalnızca dönüşüm | 12 |
| Yalnızca filtreleme | 15 |
| TF | 180 |
| FT | 180 |
| Toplam | 388 |

388 konfigürasyon, 10 development görüntüsü
üzerinde değerlendirilmiştir.

- Kontrol segmentasyonları: 280
- TF segmentasyonları: 1800
- FT segmentasyonları: 1800
- Toplam segmentasyon: 3880
- Eşleştirilmiş karşılaştırma: 1800

Önceki bağımsız dönüşüm ve filtreleme
deneylerinin sonuçları kontrol
konfigürasyonlarıyla yeniden doğrulanmıştır.

### İşlem Sırası Karşılaştırması

| Sonuç | Karşılaştırma | Oran |
|---|---:|---:|
| FT daha düşük sayım hatası | 900 | %50.00 |
| TF daha düşük sayım hatası | 435 | %24.17 |
| Eşit sayım hatası | 465 | %25.83 |

Eşit sonuçlar dışarıda bırakıldığında FT,
karşılaştırmaların yüzde 67.42'sinde daha
düşük sayım hatası üretmiştir.

Bununla birlikte bütün yöntemler için
geçerli tek bir optimum işlem sırası
belirlenememiştir.

### En İyi Sabit Birleşik Pipeline

Experiment ID:

    MX-TR-007-FL-015-FT

İşlem sırası:

    Non-local Means h=12
    Log Transformation k=255
    Otsu Thresholding
    Connected Components

| Metrik | Değer |
|---|---:|
| MAE | 1.80 |
| Exact Count Accuracy | %20.00 |
| Ortalama referans kapsaması | %87.88 |
| Örtüşmeyen referans gözlemleri | 22 |
| Toplam referans gözlemleri | 222 |

Bu pipeline development kümesindeki
388 konfigürasyon arasından MAE
değerine göre belirlenmiştir.

Nihai algoritma olarak seçilmemiştir.

### Deney Aşamalarının Karşılaştırılması

| Deney | MAE |
|---|---:|
| Baseline | 807.20 |
| En iyi sabit dönüşüm | 596.10 |
| En iyi sabit filtre | 12.10 |
| En iyi sabit birleşik pipeline | 1.80 |

Baseline'a göre en iyi birleşik pipeline
MAE azalması yüzde 99.78'dir.

Bu oran hücre tespit doğruluğunu değil,
ortalama mutlak sayım hatasındaki
göreceli azalmayı ifade etmektedir.

### Count Oracle Analizi

Her development görüntüsü için Ground Truth
kullanılarak minimum sayım hatasına sahip
pipeline belirlenmiştir.

| Metrik | En iyi sabit pipeline | Count Oracle |
|---|---:|---:|
| MAE | 1.80 | 0.00 |
| Tam doğru sayım | %20 | %100 |
| Örtüşmeyen referans | 22 | 43 |
| Referans kapsaması | %87.88 | %73.69 |

Toplam 39 deney kaydı tam doğru sayım
sonucuna ulaşmıştır.

Count Oracle gerçek kullanım algoritması
değildir. Ground Truth bilgisi gerektiren
geriye dönük teorik bir karşılaştırmadır.

Sayım hatasının sıfırlanması, bütün gerçek
hücrelerin doğru tespit edildiğini
garanti etmemektedir.

### Çok Amaçlı Pareto Analizi

Kalite odaklı amaçlar:

- MAE minimizasyonu
- Örtüşmeyen referans sayısı minimizasyonu
- Referans kapsaması maksimizasyonu

İşlem maliyeti odaklı analizde bunlara
işlem süresi minimizasyonu eklenmiştir.

Sonuçlar:

- Kalite odaklı Pareto adayları: 13
- İşlem maliyeti dahil Pareto adayları: 59

Pareto kümesinde bulunmak bir pipeline'ın
gerçek kullanım için yeterli olduğunu
garanti etmemektedir.

Mevcut kapsama metrikleri yanlış pozitif
bölgeleri doğrudan cezalandırmamaktadır.

### İşlem Süresi

Filtreleme, görüntü dönüşümü ve segmentasyon
süreleri deney türüne göre ayrı veya
birleşik olarak kaydedilmiştir.

Diskten görüntü okuma, referans maske okuma,
sonuç değerlendirme ve grafik oluşturma
işlem süresine dahil edilmemiştir.

İşlem süreleri tek çalıştırmadan elde edilen
ön ölçümlerdir.

Donanım ve sistem yüküne bağlı olarak
işlem süreleri ve süre içeren Pareto
kümesi değişebilir.

### Akademik Sınırlamalar

- Deneyler aynı zaman serisinden seçilmiş
  10 development görüntüsüyle sınırlıdır.
- Deney kayıtları bağımsız mikroskop
  görüntüleri olarak yorumlanmamalıdır.
- GT/TRA anotasyonları kesin piksel seviyeli
  segmentasyon maskeleri olarak kabul edilmez.
- Referans örtüşmesi bire bir doğru nesne
  tespiti anlamına gelmez.
- Görüntü kalite metrikleri gerçek segmentasyon
  doğruluğunun yerine geçmez.
- En iyi development sonucu bağımsız test
  performansını garanti etmez.
- Oracle ve Pareto analizleri Ground Truth
  bağımsız otomatik seçim algoritması değildir.

### Veri Güvenliği

Bütün filtreleme ve birleşik pipeline
segmentasyon deneyleri yalnızca seçilmiş
development görüntülerinde gerçekleştirilmiştir.

Tahmin fonksiyonlarına Ground Truth
verilmemektedir.

Validation ve test görüntülerinde bu
aşamada segmentasyon yapılmamıştır.

Test referansları kullanılmamıştır.

Veri seçimi değiştirilmemiştir.

### Çalıştırma Komutları

Filtre matematiksel doğrulamaları:

    python -m src.filters

Filtre karşılaştırma görselleri:

    python -m src.filter_visualization

Görüntü kalite analizi:

    python -m src.filter_statistics

Bağımsız filtre segmentasyon deneyleri:

    python -m src.filter_experiment

Birleşik pipeline smoke testi:

    python -m src.filter_order_experiment --smoke

Birleşik pipeline tam deneyi:

    python -m src.filter_order_experiment

Karşılaştırmalı performans analizi:

    python -m src.filter_order_analysis

### Sayısal Çıktılar

- outputs/filter_image_statistics.csv
- outputs/filter_statistics_summary.csv
- outputs/filter_segmentation_results.csv
- outputs/filter_segmentation_summary.csv
- outputs/filter_order_registry.csv
- outputs/filter_order_results.csv
- outputs/filter_order_summary.csv
- outputs/filter_order_paired_results.csv
- outputs/filter_order_wins_by_frame.csv
- outputs/filter_order_wins_by_transformation.csv
- outputs/filter_order_wins_by_filter.csv
- outputs/filter_order_oracle_results.csv
- outputs/filter_order_oracle_summary.csv
- outputs/filter_order_quality_pareto.csv
- outputs/filter_order_runtime_pareto.csv

### Görsel Çıktılar

- outputs/figures/filters/t011_filters_full.png
- outputs/figures/filters/t011_filters_zoom_512.png
- outputs/figures/filters/t011_diagnostic_regions.png
- outputs/figures/filters/filter_statistics_comparison.png
- outputs/figures/filters/filter_order_comparison.png
- outputs/figures/filters/filter_order_quality_tradeoff.png
- outputs/figures/filters/filter_order_oracle.png

### Otomatik Testler

| Test kapsamı | Test sayısı |
|---|---:|
| Filter Pipeline | 45 |
| Filter Order Analysis | 22 |
| Yeni testler | 67 |
| Önceki testler | 143 |
| Toplam proje testleri | 210 |

    python -m pytest tests/test_filter_pipeline.py tests/test_filter_order_analysis.py -v

    python -m pytest tests/ -q

## Adaptive Dual Thresholding ve Zayıf Hücre Kurtarma

### Araştırmanın Amacı

Tek eşikli segmentasyon yöntemlerinin düşük yoğunluklu
hücreleri kaçırması ve hücre bölgelerini parçalı biçimde
tespit etmesi nedeniyle otomatik çift eşikleme yöntemleri
geliştirilmiştir.

Düşük ve yüksek eşik değerleri her görüntünün kendi
yoğunluk dağılımından otomatik olarak hesaplanmaktadır.

Tahmin sırasında Ground Truth bilgisi kullanılmamaktadır.

### Eşikleme Konfigürasyonları

| ID | Yöntem | Parametre |
|---|---|---|
| TH-000 | Otsu kontrolü | Tek eşik |
| TH-001 | Multi-Otsu | 3 sınıf |
| TH-002 | Otsu Ratio | 0.35 |
| TH-003 | Otsu Ratio | 0.50 |
| TH-004 | Otsu Ratio | 0.75 |
| TH-005 | Li + Otsu | Otomatik |
| TH-006 | Percentiles | P90 ve P98 |
| TH-007 | Background Statistics | k=2 ve k=4 |
| TH-008 | Nested Otsu | Otomatik |

TH-000 tek eşikli kontrol konfigürasyonudur.

TH-001 ile TH-008 arasındaki yöntemler çift eşik
hesaplaması yapmaktadır.

Otsu Ratio yöntemlerinde düşük eşik, görüntünün minimum
yoğunluğu ile Otsu eşiği arasındaki mesafe üzerinden
hesaplanmaktadır.

Background Statistics yönteminde Otsu eşiğinin altında
veya eşit yoğunluğa sahip pikseller arka planın
yaklaşık temsilcisi olarak kullanılmaktadır.

### Piksel Sınıflandırması

I: Piksel yoğunluğu

TL: Otomatik hesaplanan düşük eşik

TH: Otomatik hesaplanan yüksek eşik

- Background: I <= TL
- Weak foreground: TL < I <= TH
- Strong foreground: I > TH

Eşik değerlerinin geçerli olmadığı durumlarda fallback
mekanizması uygulanır ve nedeni kaydedilir.

Sabit yoğunluklu görüntüler ayrıca kontrol edilir.

### Segmentasyon Politikaları

- LOW: Düşük eşik üzerindeki bütün pikseller.
- HIGH: Yüksek eşik üzerindeki bütün pikseller.
- HYSTERESIS: Güçlü piksel içeren düşük eşik bileşenleri.

Hysteresis işlemi varsayılan olarak 8-komşuluk
bağlantısallığı kullanmaktadır.

Klasik Hysteresis, güçlü çekirdeği bulunmayan bağımsız
zayıf hücreleri kaybedebilir.

Bu nedenle ek bir zayıf hücre kurtarma mekanizması
geliştirilmiştir.

### Zayıf Hücre Kurtarma Politikaları

| ID | Adaptif alan | Geometrik doluluk | Yerel kontrast |
|---|---|---|---|
| WR-000 | Hayır | Hayır | Hayır |
| WR-001 | Evet | Hayır | Hayır |
| WR-002 | Evet | Evet | Hayır |
| WR-003 | Evet | Evet | Evet |

WR-000, kurtarma uygulanmamış Hysteresis kontrolüdür.

Alan kriterleri mevcut görüntünün tespit edilen
bileşenlerinden adaptif olarak belirlenmektedir.

Geometrik doluluk ve yerel kontrast kriterleri,
gürültü bileşenlerinin hücre olarak kabul edilmesini
azaltmayı amaçlamaktadır.

Kurtarma işlemi mevcut Hysteresis maskesini korur.

### Marker-Based Hücre Tespit Değerlendirmesi

GT/TRA anotasyonları hücre tespiti ve sayım
değerlendirmesinde kullanılmıştır.

Bir tahmin bileşeninin bir referans hücreyle
eşleşebilmesi için referans bölgesinin yüzde 50'sinden
fazlasını kapsaması gerekmektedir.

Maximum bipartite matching kullanılarak bire bir
eşleşme sağlanmaktadır.

- TP: Eşleştirilen tahmin ve referans çiftleri.
- FP: Eşleşmeyen tahmin bileşenleri.
- FN: Eşleşmeyen referans hücreler.

Bu yaklaşım birleşmiş veya parçalanmış hücrelerin
birden fazla doğru tespit olarak sayılmasını önler.

Hesaplanan metrikler:

- Marker Precision
- Marker Recall
- Marker F1
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Bias
- Exact Count Accuracy
- Reference Region Coverage

GT/TRA bölgeleri kesin hücre sınırı anotasyonları
olarak değerlendirilmemektedir.

Marker F1 ve referans bölgesi kapsaması, piksel
seviyesindeki Dice veya IoU ile eşdeğer değildir.

### Deneysel Tasarım

Tüm deneyler seçilmiş 10 development görüntüsü
üzerinde gerçekleştirilmiştir.

| Deney | Konfigürasyon | Değerlendirme |
|---|---:|---:|
| Eşik diagnostikleri | 45 | 450 |
| LOW/HIGH/HYSTERESIS | 135 | 1350 |
| İlk zayıf hücre kurtarma | 24 | 240 |
| Birleşik çift eşikleme | 3492 | 34920 |
| Birleşik kurtarma | 136 | 1360 |

Birleşik çift eşikleme deneyinde 388 ön işleme
konfigürasyonu ile 9 eşikleme konfigürasyonu
karşılaştırılmıştır.

Birleşik kurtarma deneyinde deterministik kriterlerle
seçilmiş 34 temel pipeline ve 4 kurtarma politikası
değerlendirilmiştir.

Aday seçimi development performansına dayanmaktadır.

Bütün olası kurtarma konfigürasyonlarının global
optimumunun bulunduğu iddia edilmemektedir.

Tekrarlanan 34 WR-000 kontrol konfigürasyonu
birleşik analizde çıkarılmıştır.

Sonuç olarak:

- 3594 benzersiz pipeline konfigürasyonu
- 35940 benzersiz deney değerlendirmesi
- 44 Pareto-optimal konfigürasyon

Buradaki benzersizlik pipeline konfigürasyonlarının
kimliklerine dayanmaktadır. Farklı konfigürasyonlar
aynı segmentasyon maskesini üretebilir.

### Önceki Deneylerle Regresyon Uyumluluğu

Birleşik deneylerde TH-000 kontrolü, Commit 07 ile
uyumluluğu korumak için OpenCV Otsu kullanmaktadır.

Diğer eşikleme yöntemlerinde mevcut scikit-image
tabanlı eşik hesaplama yaklaşımı korunmuştur.

Farklı Otsu implementasyonlarının eşik değerlerinde
oluşturabileceği farklılıklar regresyon kontrolleriyle
tespit edilmektedir.

Regresyon kontrol sonuçları:

- Commit 07 kontrolleri: 3880/3880
- Önceki maske deneyleri: 450/450
- Birleşik kurtarma, Adım 5A: 340/340
- Birleşik kurtarma, Adım 4: 240/240

### Deneysel Sonuçlar

| Metrik | Hysteresis Grid | Combined Grid |
|---|---:|---:|
| En düşük sabit MAE | 0.80 | 0.70 |
| En yüksek sabit Micro F1 | 93.3628% | 93.8053% |
| En yüksek sabit Macro F1 | 93.4331% | 93.8775% |
| Count Oracle MAE | 0.00 | 0.00 |
| Macro F1 Oracle | 94.6300% | 95.0597% |

Her sütundaki en iyi MAE ve F1 değerlerinin aynı
pipeline tarafından elde edilmesi zorunlu değildir.

### En Yüksek Marker F1 Konfigürasyonu

- Pipeline: MX-TR-007-FL-015-FT
- Filtre: Non-local Means
- Filtre parametresi: h=12
- Template window: 7
- Search window: 21
- Dönüşüm: Logarithmic Transformation
- Log parametresi: k=255
- İşlem sırası: Filter -> Transformation
- Eşikleme: TH-004
- Kurtarma: WR-001 veya WR-002

| Metrik | Sonuç |
|---|---:|
| Referans hücre gözlemleri | 222 |
| Tahmin edilen nesneler | 230 |
| TP | 212 |
| FP | 18 |
| FN | 10 |
| Marker Precision | 92.1739% |
| Marker Recall | 95.4955% |
| Marker F1 Micro | 93.8053% |
| Marker F1 Macro | 93.8775% |
| MAE | 1.20 |
| RMSE | 1.414214 |
| Reference Region Coverage | 97.394948% |

### Kurtarma Politikalarının Karşılaştırılması

WR-000 kontrolüne göre 34 temel pipeline üzerinde
elde edilen sonuçlar:

| Politika | İyileşen | Değişmeyen | Kötüleşen | Ortalama F1 |
|---|---:|---:|---:|---:|
| WR-000 | 0 | 34 | 0 | 89.7143% |
| WR-001 | 12 | 3 | 19 | 88.9198% |
| WR-002 | 13 | 4 | 17 | 89.8344% |
| WR-003 | 12 | 19 | 3 | 89.9397% |

| Politika | Ek bileşen | Delta TP | Delta FP |
|---|---:|---:|---:|
| WR-001 | 600 | 188 | 412 |
| WR-002 | 413 | 186 | 227 |
| WR-003 | 202 | 103 | 99 |

Bu toplamlar farklı pipeline'larda tekrarlanan
deneysel hücre gözlemlerini içermektedir.

Benzersiz biyolojik hücre sayıları değildir.

Geometrik kriterler yanlış pozitiflerin azaltılmasında
faydalı bulunmuştur.

Yerel kontrast kriteri daha korumacı davranmakta,
ancak bazı doğru tespitlerin de kaybedilmesine
neden olabilmektedir.

Kurtarma politikasının her görüntü için zorunlu
olması gerektiği sonucuna ulaşılmamıştır.

### Oracle Analizi

Count Oracle ve F1 Oracle ayrı amaç fonksiyonları
kullanılarak hesaplanmıştır.

Oracle, her görüntü için gerçek referans bilgisinden
yararlanarak mevcut adaylar arasındaki en iyi
sonucu seçmektedir.

Oracle gerçek hayatta kullanılabilir bir tahmin
algoritması değildir.

Mevcut aday uzayının development kümesindeki
teorik performans sınırını göstermektedir.

En iyi sabit Macro F1 ile birleşik Macro F1 Oracle
arasındaki fark yaklaşık 1.18 yüzde puanıdır.

### Pareto Analizi

Birleşik deney sonuçları üç amaç fonksiyonu
kullanılarak değerlendirilmiştir:

- Minimum MAE
- Minimum False Positive
- Minimum False Negative

3594 konfigürasyon içerisinden 44 Pareto-optimal
konfigürasyon elde edilmiştir.

Aynı amaç fonksiyonu değerlerine sahip farklı
konfigürasyonlar korunmuştur.

Pareto-optimal olmak tek başına bir yöntemin
kullanılabilir veya yeterince doğru olduğunu
göstermemektedir.

Nihai aday seçiminde minimum kalite kriterleri
ayrıca değerlendirilmelidir.

### Akademik Sınırlamalar

Bütün performans sonuçları development kümesinden
elde edilmiştir.

Development kümesinin yalnızca 10 görüntüden
oluşması ve görüntülerin zamansal ilişkisi
nedeniyle genelleme performansı henüz kanıtlanmamıştır.

35940 deney değerlendirmesi, 35940 bağımsız
görüntü veya biyolojik örnek anlamına gelmemektedir.

Nihai otomatik pipeline seçim mekanizması henüz
tamamlanmamıştır.

Test kümesi üzerinde performans değerlendirmesi
yapılmamıştır.

Bu aşamada morfolojik işlemler ve nihai bağlı
bileşen alan filtrelemesi uygulanmamıştır.

Zayıf hücre kurtarma sırasında kullanılan adaptif
alan kriterleri bu kapsamın dışındadır.

### Çalıştırma Komutları

Matematiksel eşikleme kontrolleri:

    python -m src.thresholds

Eşikleme diagnostikleri ve histogramlar:

    python -m src.threshold_visualization

Segmentasyon politikalarının karşılaştırılması:

    python -m src.threshold_mask_experiment

Bağımsız zayıf hücre kurtarma:

    python -m src.weak_cell_recovery

Birleşik çift eşikleme preflight:

    python -m src.dual_threshold_grid --preflight

Hedefli Otsu regresyon preflight:

    python -m src.dual_threshold_grid --preflight --preflight-frame 15

Birleşik çift eşikleme deneyleri:

    python -m src.dual_threshold_grid

Birleşik kurtarma preflight:

    python -m src.dual_threshold_recovery_grid --preflight

Birleşik kurtarma deneyleri:

    python -m src.dual_threshold_recovery_grid

Karşılaştırmalı analiz:

    python -m src.dual_threshold_analysis

### Sayısal Çıktılar

- outputs/threshold_diagnostics.csv
- outputs/threshold_diagnostics_summary.csv
- outputs/threshold_mask_results.csv
- outputs/threshold_mask_summary.csv
- outputs/weak_recovery_candidates.csv
- outputs/weak_recovery_results.csv
- outputs/weak_recovery_summary.csv
- outputs/dual_threshold_grid_results.csv
- outputs/dual_threshold_grid_summary.csv
- outputs/dual_recovery_grid_registry.csv
- outputs/dual_recovery_grid_results.csv
- outputs/dual_recovery_grid_summary.csv
- outputs/dual_recovery_grid_candidates.csv
- outputs/dual_analysis_summary.csv
- outputs/dual_analysis_pareto.csv
- outputs/dual_analysis_oracle.csv
- outputs/dual_analysis_oracle_summary.csv
- outputs/dual_analysis_recovery_policies.csv

### Görsel Çıktılar

Görseller outputs/figures/thresholds/ altında
oluşturulmaktadır.

- Ön işleme karşılaştırmaları
- Eşikleme histogramları
- LOW/HIGH/HYSTERESIS maskeleri
- Zayıf hücre kurtarma karşılaştırmaları
- dual_analysis_pareto.png
- dual_analysis_policies.png
- dual_analysis_oracle.png

Görsel çıktılar GitHub deposuna yüklenmemektedir.
İlgili modüller çalıştırılarak yeniden üretilebilir.

### Veri Güvenliği ve Tekrarlanabilirlik

Bütün yeni segmentasyon deneyleri yalnızca
development kümesi üzerinde gerçekleştirilmiştir.

Tahmin fonksiyonları Ground Truth bağımsızdır.

Ground Truth yalnızca tahmin sonuçlarının
değerlendirilmesinde kullanılmıştır.

Validation ve test görüntüleri üzerinde bu aşamada
segmentasyon yapılmamıştır.

Test referanslarına erişilmemiştir.

Veri seçimi ve random seed değiştirilmemiştir.

Oracle sonuçları gerçek tahmin performansı
olarak sunulmamaktadır.

### Otomatik Testler

Yeni test dosyası:

    tests/test_dual_thresholds.py

Yeni testler: 60

Önceki regresyon testleri: 210

Toplam proje testleri: 270

    python -m pytest tests/test_dual_thresholds.py -v

    python -m pytest tests/ -q

## Adaptive Morphological Processing and Geometric Filtering

Commit 09 kapsamında, çift eşikleme ve zayıf hücre
kurtarma yöntemlerinden elde edilen segmentasyon
maskelerinin matematiksel morfoloji ve geometrik
filtreleme yöntemleriyle iyileştirilmesi araştırılmıştır.

### Araştırma Soruları

1. Matematiksel morfoloji hücre tespit performansını
   artırabilir mi?
2. Morfolojik işlem parametreleri görüntüden elde
   edilen nesne ölçeğine göre belirlenebilir mi?
3. Alan ve şekil özellikleri yanlış pozitif nesnelerin
   azaltılmasını sağlayabilir mi?
4. Morfoloji ve geometrik filtreleme işlemlerinin
   uygulanma sırası performansı etkiler mi?
5. Sabit ve adaptif parametreler arasında performans
   farkı bulunmakta mıdır?
6. Sayım doğruluğu ile nesne tespit doğruluğu
   aynı yönde değişmekte midir?

### Matematiksel Morfoloji

Aşağıdaki işlemler deneysel olarak incelenmiştir:

- Identity
- Erosion
- Dilation
- Opening
- Closing
- Hole filling
- Opening followed by closing
- Closing followed by opening

Dairesel yapısal elemanlar kullanılmıştır.

Sabit yarıçaplar:

- 1 piksel
- 2 piksel
- 4 piksel

Adaptif yarıçaplar:

- Tahmin edilen nesne yarıçapının %5'i
- Tahmin edilen nesne yarıçapının %10'u
- Tahmin edilen nesne yarıçapının %20'si

Ön plan için 8-connectivity, boşluk doldurma
işleminde arka plan için 4-connectivity
kullanılmıştır.

### Adaptif Nesne Ölçeği

Nesne ölçeği, Ground Truth kullanılmadan mevcut
segmentasyon maskesindeki bağlı bileşenlerin
geometrik özelliklerinden tahmin edilmektedir.

Eşdeğer nesne yarıçapı:

    r = sqrt(A / pi)

Burada A, nesnenin piksel cinsinden alanıdır.

Güvenilir ölçek tahmininde kompakt nesne
popülasyonları, logaritmik alan dağılımı ve
robust istatistikler kullanılmaktadır.

Sınırla temas eden nesneler ölçek tahmini için
anchor olarak kullanılmaz. Ancak bu özellik tek
başına nesnenin reddedilmesine neden olmaz.

Güvenilir ölçek belirlenemediğinde adaptif işlem
için abstention mekanizması uygulanmaktadır.

Bu kayıtlar başarılı segmentasyon sonuçları olarak
değerlendirilmemektedir.

### Geometrik Filtreleme

Dokuz geometrik filtreleme konfigürasyonu
incelenmiştir.

| ID | Yöntem |
|---|---|
| GF-000 | Identity |
| GF-001 | Sabit minimum alan: 10 piksel |
| GF-002 | Adaptif minimum alan: %5 |
| GF-003 | Adaptif minimum alan: %10 |
| GF-004 | Adaptif minimum alan: %15 |
| GF-005 | Adaptif minimum alan: %25 |
| GF-006 | Küçük ve düzensiz nesneler |
| GF-007 | Küçük ve düzensiz nesneler |
| GF-008 | Küçük ve düzensiz nesneler |

Adaptif alan eşikleri tahmin edilen karakteristik
nesne alanına göre hesaplanmaktadır.

Geometrik filtreleme, reddedilen bağlı bileşenlerin
tamamını kaldırmaktadır. Kalan bileşenlerin
piksellerini doğrudan değiştirmemektedir.

Güvenilir anchor nesneler, sınır nesneleri ve
büyük nesneler için koruma mekanizmaları
uygulanmaktadır.

Büyük nesneler yalnızca büyük olmaları nedeniyle
reddedilmemektedir.

### Birleşik Deney Tasarımı

Dört temel segmentasyon pipeline'ı kullanılmıştır.

| ID | Preprocessing | Threshold | Mask Policy |
|---|---|---|---|
| MP-000 | MX-TR-000-FL-000-CONTROL | TH-000 | HYSTERESIS |
| MP-001 | MX-TR-007-FL-015-FT | TH-004 | WR-002 |
| MP-002 | MX-TR-003-FL-002-FT | TH-005 | WR-002 |
| MP-003 | MX-TR-012-FL-015-FT | TH-007 | HYSTERESIS |

Beş deney kolu oluşturulmuştur.

| Deney kolu | Açıklama |
|---|---|
| NONE | Ek işlem uygulanmaz |
| M_ONLY | Yalnızca morfoloji |
| G_ONLY | Yalnızca geometrik filtreleme |
| MG | Morfoloji ardından geometrik filtreleme |
| GM | Geometrik filtreleme ardından morfoloji |

Adaptif parametreler ilgili işlem aşamasının
güncel maskesinden hesaplanmaktadır.

Ground Truth, tahmin ve parametre hesaplama
işlemlerinin girdisi olarak kullanılmamaktadır.

### Deney Kapsamı

- Development görüntüsü: 10
- Temel pipeline: 4
- Pipeline başına konfigürasyon: 366
- Planlanan toplam konfigürasyon: 1464
- Tam kapsamlı konfigürasyon: 1436
- Eşleştirilmiş MG/GM değerlendirmesi: 6636
- Her iki işlemin tam uygulandığı karşılaştırma: 6440
- Pareto konfigürasyonu: 55
- Benzersiz Pareto amaç üçlüsü: 10
- Ablation kaydı: 20

Tam kapsamlı konfigürasyonlar, seçilmiş bütün
development görüntülerinde gerekli işlemlerin
uygulanabildiği konfigürasyonlardır.

### Development Performansı

| Yöntem | MAE | Marker Micro F1 |
|---|---:|---:|
| Baseline | 807.20 | 0.023485 |
| En iyi dönüşüm (MAE) | 596.10 | - |
| Çift eşikleme ve recovery (en iyi F1) | 1.20 | 0.938053 |
| Morfoloji ve geometri (en iyi F1) | 1.20 | 0.963801 |
| Morfoloji ve geometri (düşük MAE adayı) | 0.70 | 0.953020 |

Farklı amaç fonksiyonlarında elde edilen en iyi
sonuçlar aynı konfigürasyona ait olmayabilir.

En yüksek Marker Micro F1 sağlayan konfigürasyon:

- Temel pipeline: MP-001
- İşlem sırası: MG
- Morfoloji: MO-003 (erosion, r=4)
- Geometrik filtre: GF-005
- Adaptif minimum alan: %25

| Metrik | Değer |
|---|---:|
| Referans hücre gözlemi | 222 |
| Tahmin edilen nesne | 220 |
| True Positive | 213 |
| False Positive | 7 |
| False Negative | 9 |
| Marker Micro Precision | 0.968182 |
| Marker Micro Recall | 0.959459 |
| Marker Micro F1 | 0.963801 |
| Marker Macro F1 | 0.964186 |
| MAE | 1.20 |
| RMSE | 1.341641 |
| Bias | -0.20 |
| Exact count accuracy | %10 |
| Mean reference-region coverage | %96.032219 |

Bu konfigürasyon henüz nihai algoritma olarak
belirlenmemiştir.

### Ablation Study

Her temel pipeline için beş deney kolunun
en yüksek sabit Marker Micro F1 sonuçları:

| Pipeline | NONE | M_ONLY | G_ONLY | MG | GM |
|---|---:|---:|---:|---:|---:|
| MP-000 | 2.35% | 59.93% | 56.98% | 84.40% | 70.76% |
| MP-001 | 93.81% | 95.30% | 95.07% | 96.38% | 95.30% |
| MP-002 | 89.29% | 90.49% | 92.45% | 92.67% | 92.45% |
| MP-003 | 93.36% | 94.62% | 94.62% | 95.91% | 94.62% |

Dört temel pipeline'ın tamamında en yüksek
development Marker Micro F1 değeri MG deney
kolunda elde edilmiştir.

Bu karşılaştırma her deney kolundaki en iyi
sabit konfigürasyonu göstermektedir.

### İşlem Sırası Analizi

| Metrik | MG | GM | Eşit |
|---|---:|---:|---:|
| Marker F1 | 1709 | 248 | 4679 |
| Mutlak sayım hatası | 1230 | 643 | 4763 |

Toplam 6636 eşleştirilmiş değerlendirme
gerçekleştirilmiştir.

MG sıralaması özellikle parçalanmış ve düşük
kaliteli başlangıç maskelerinde avantaj
sağlamıştır.

Bununla birlikte MG sıralamasının her görüntü,
pipeline veya amaç fonksiyonu için üstün
olduğu sonucuna varılamaz.

### Pareto Analizi

Çok amaçlı karşılaştırmada aşağıdaki üç metrik
birlikte değerlendirilmiştir:

- Mean Absolute Error minimizasyonu
- False Positive minimizasyonu
- False Negative minimizasyonu

55 Pareto konfigürasyonu içerisinde 10 farklı
amaç üçlüsü belirlenmiştir.

Aynı amaç değerlerine sahip konfigürasyonlar
ayrı deneysel kayıtlar olarak korunmuştur.

### Oracle Analizi

| Metrik | Değer |
|---|---:|
| Count Oracle MAE | 0.000000 |
| F1 Oracle Macro | 0.964186 |
| En iyi sabit konfigürasyon Macro F1 | 0.964186 |

Oracle, referans bilgilerini kullanarak her
görüntü için en iyi mevcut deney sonucunu seçen
retrospektif bir analiz yöntemidir.

Oracle gerçek kullanımda çalıştırılabilir bir
hücre sayım algoritması değildir.

Count Oracle ile F1 Oracle farklı konfigürasyonlar
seçebilir.

Mevcut development deney uzayında, en iyi
sabit konfigürasyon ile F1 Oracle arasında
raporlanan hassasiyette Macro F1 farkı
bulunmamıştır.

Bu sonuç mevcut deney uzayıyla sınırlıdır ve
başka yöntemlerin daha iyi sonuç veremeyeceğini
göstermez.

### Bilimsel Bulgular

1. Matematiksel morfoloji, başlangıç maskesinin
   kalitesine bağlı olarak hücre tespit
   performansını iyileştirebilmektedir.

2. Geometrik filtreleme, yanlış pozitif
   bileşenlerin azaltılmasını sağlayabilmektedir.

3. Morfoloji ve geometrik filtreleme işlemlerinin
   birlikte kullanılması development verisinde
   en yüksek Marker Micro F1 sonucunu vermiştir.

4. Nesne ölçeğine göre adaptif parametreler
   belirlemek mümkündür. Ancak adaptif yöntemler
   her durumda sabit yöntemlerden üstün değildir.

5. Doğru toplam hücre sayısı, bütün hücrelerin
   doğru tespit edildiğini göstermemektedir.
   Yanlış pozitif ve yanlış negatif hatalar
   sayım hatasında birbirini dengeleyebilir.

6. Yüksek referans bölgesi kapsama oranı,
   tek başına doğru nesne tespiti veya doğru
   hücre sınırı segmentasyonu anlamına gelmez.

### Metodolojik Sınırlamalar

Development kümesi yalnızca 10 görüntüden ve
222 hücre gözleminden oluşmaktadır.

Görüntüler aynı zaman serisinden seçildiği için
istatistiksel olarak bağımsız örnekler olarak
değerlendirilmemelidir.

Çok sayıda konfigürasyonun development verisinde
değerlendirilmesi seçim yanlılığı ve aşırı uyum
riski oluşturmaktadır.

Marker tabanlı değerlendirme, tam hücre sınırı
segmentasyon doğruluğunun ölçümü değildir.

Development sonuçları bağımsız test
performansı veya genelleme başarısı olarak
yorumlanmamalıdır.

### Çalıştırma

Matematiksel morfoloji:

    python -m src.morphology

Nesne geometrisi ve adaptif ölçek:

    python -m src.object_geometry

Morfolojik pilot görselleştirmesi:

    python -m src.morphology_visualization

Birleşik deneyler:

    python -m src.morphology_geometry_experiment

Performans ve bilimsel analiz:

    python -m src.morphology_geometry_analysis

### Sayısal Çıktılar

- outputs/geometry_pilot_objects.csv
- outputs/geometry_pilot_results.csv
- outputs/geometry_pilot_summary.csv
- outputs/morphology_pilot_results.csv
- outputs/morphology_pilot_scales.csv
- outputs/morphology_geometry_results.csv
- outputs/morphology_geometry_summary.csv
- outputs/morphology_analysis_ablation.csv
- outputs/morphology_analysis_abstentions.csv
- outputs/morphology_analysis_oracle.csv
- outputs/morphology_analysis_order_wins.csv
- outputs/morphology_analysis_paired.csv
- outputs/morphology_analysis_pareto.csv

### Görsel Çıktılar

- outputs/figures/morphology/morphology_analysis_pareto.png
- outputs/figures/morphology/morphology_analysis_ablation.png
- outputs/figures/morphology/morphology_analysis_order.png
- outputs/figures/morphology/morphology_analysis_oracle.png

Pilot karşılaştırma görselleri de morphology
çıktı dizininde üretilmektedir.

### Veri Güvenliği

Bütün deneyler yalnızca seçilmiş 10 development
görüntüsü üzerinde gerçekleştirilmiştir.

Validation ve test görüntüleri bu aşamada
işlenmemiştir.

Test referanslarına erişilmemiştir.

Veri seçimi değiştirilmemiştir.

### Otomatik Testler

| Test kapsamı | Test sayısı |
|---|---:|
| Matematiksel morfoloji | 27 |
| Nesne geometrisi ve adaptif ölçek | 5 |
| Geometrik filtreleme | 18 |
| Birleşik pipeline deneyleri | 6 |
| Performans ve bilimsel analiz | 7 |
| Yeni testler | 63 |
| Toplam proje testleri | 333 |

    python -m pytest tests/test_morphology_pipeline.py -v

    python -m pytest tests/ -q


## Commit 10 — Nesne seviyesinde hata analizi ve hedefe yönelik düzeltmeler

### 10.1. Amaç ve deney protokolü

Commit 09 sonunda en yüksek Marker Micro F1 üreten MP-001 / MG / MO-003 / GF-005 konfigürasyonunda 213 TP, 7 FP ve 9 FN elde edildi. Bu aşamada kalan hataların nedenleri nesne seviyesinde araştırıldı ve dört hedefe yönelik yöntem ailesi kontrollü olarak karşılaştırıldı.

- Yalnızca sequence 01 development kareleri: 011, 012, 015, 043, 046, 053, 054, 055, 059, 061 (222 referans gözlemi).
- Seed: 31426. `selected_frames.csv` SHA-256: `8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a`.
- Bu aşamada validation/test görüntüleri segmentasyona alınmadı; test referansları okunmadı. Önceki seçim ve algoritma modülleri değiştirilmedi.
- Tahminler GT/TRA bilgisi olmadan üretilir; referans kimlikleri ve konumları yalnızca değerlendirme ve retrospektif hata analizinde kullanılır.
- GT/TRA bölgeleri tam hücre sınırı ground truth'u değildir. Marker eşleştirmesinde bir instance'ın ilgili referans alanının %50'sinden fazlasını örtmesi gerekir; bire bir maksimum kardinaliteli eşleştirme uygulanır. Marker F1 ve referans kapsaması, tam sınır segmentasyonu Dice/IoU ölçütleri değildir.
- Binary maskelerde 8-bağlantılı bileşenler; Watershed sonrasında ise birbirine temas edebilen ayrı instance etiketleri değerlendirilir. Instance haritasını binary maskeye dönüştürüp yeniden etiketlemek ayrıştırmayı kaybettirebilir.

### 10.2. Nesne ve aşama izleme

`object_error_analysis.py` referans ve tahmin nesnelerinin TP/FN veya TP/FP durumlarını, alan, merkez, bounding box ve örtüşme ilişkilerini kaydeder. `pipeline_error_trace.py` LOW, HIGH, HYSTERESIS, RECOVERY, MORPHOLOGY ve GEOMETRY maskelerini inceler. LOW bağımsız tanısal daldır, doğrusal zincirin bir önceki adımı değildir. Referanslar kimlikleriyle; tahmin bileşenleri aşamalar arasında uzamsal örtüşme ile takip edilir.

| Aşama | TP | FP | FN | Marker Micro F1 |
|---|---:|---:|---:|---:|
| LOW | 212 | 49 | 10 | 0.877847 |
| HIGH | 195 | 35 | 27 | 0.862832 |
| HYSTERESIS | 200 | 18 | 22 | 0.909091 |
| RECOVERY | 212 | 18 | 10 | 0.938053 |
| MORPHOLOGY | 213 | 13 | 9 | 0.950893 |
| GEOMETRY | 213 | 7 | 9 | 0.963801 |

60 aşama değerlendirmesi, 40 geçmiş deney kontrolü ve 60 evaluator kontrolü tamamlandı. 1.332 referans, 1.385 tahmin, 1.288 örtüşme ve 47 FP lineage kaydı üretildi. `object_error_visualization.py` 16 hata atlası ve bir genel görünüm oluşturdu (gamma=0,5 yalnızca görüntüleme içindir).

### 10.3. Hata nedenlerine ilişkin kanıtlar

| Hata sınıfı | Gözlem sayısı | Bulgular |
|---|---:|---|
| Nihai örtüşme yok, LOW eşleşmesi yok | 5 FN | Referans ID 10, kareler 011/012/015/043/046 |
| Eşleşme çatışması | 3 FN | ID 9, kareler 012/015/043; birleşik bileşen |
| Morfoloji sonrası eşleşme kaybı | 1 FN | ID 8, kare 011; recovery kapsaması %73,80 → %49,13 |
| Anotasyonsuz sınır nesnesi adayı | 7 FP | Kareler 043/046/053/054/055/059/061 |

`object_error_diagnostics.py` ham uint8 TIFF üzerinde yerel arka planı referans sınırından 5–20 px uzaklıkta, diğer referans bölgelerini dışlayarak ölçer. Ortalama kontrast = marker ortalaması − yerel arka plan ortalaması; CNR = kontrast / yerel arka plan standart sapması. 213 TP ve 9 FN için ayrı ayrı hesaplandı. Medyan kontrast TP: 23,334481; FN: 1,067272. Medyan CNR TP: 2,061086; FN: 0,367493. ID 10 gözlemlerinde kontrast 0,683–1,067 gri seviyedir. Arka plan halkası anotasyonsuz yapılar içerebilir; bu tanısal ölçümler tahmin eşiği değildir. Aynı referans kimliğinin tekrar eden gözlemleri bağımsız hücreler olarak yorumlanmamalıdır.

### 10.4. Adaptif marker-controlled Watershed

`adaptive_watershed.py` güvenilir ölçek tahmini A* (alan), R* (yarıçap) üzerinden iki marker'lı ayrıştırma gerçekleştirir. Geometry ve Recovery kaynakları; minimum aday alanı 0,8 / 1,2 / 1,6 × A*; h-maxima prominence 0,08 / 0,16 × R* karşılaştırıldı. Minimum marker mesafesi 0,65 × R*, minimum çocuk alanı 0,20 × A*, çocuk bağlantılılığı 8'dir. Kaynak sınır bileşenleri korunur; belirsiz kaynak ilişkisi veya başarısız kriter mevcut tahmini korur. Recovery-guided yöntem yalnızca başarılı ayrıştırmada ilgili bileşenin önceki piksellerini geri getirir; diğer nesneleri değiştirmez. Delik doldurma marker geometrisi içindir, doğrudan çıktı maskesine eklenmez.

13 politika × 10 kare = 130 değerlendirme, 2.640 ebeveyn karar kaydı. En iyi aday WS-007 (Recovery, 0,8 A*, 0,08 R*) dört ayrıştırma ve 4.989 ek piksel ile t011 ID 8, t012/t015/t043 ID 9 gözlemlerini geri kazandı. 217 TP, 7 FP, 5 FN; yeni FP veya TP kaybı yok. Geometry tabanlı WS-003 üç TP kazandırdı. WS-001 ve WS-002 birer ilave FP oluşturdu. Diğer karelerde WS-007 ayrıştırma yapmadı.

### 10.5. Çok ölçekli düşük kontrast recovery (DoG/LoG)

`low_contrast_recovery.py` tam ham görüntü üzerinde DoG (G_sigma − G_2sigma) ve ölçek normalize LoG (−sigma² Laplacian) yanıtlarını hesaplar. Sigma oranları 0,35 / 0,50 / 0,70 × R*, robust arka plan Z eşikleri 3 / 5 / 7 ve destek oranları 0,20 / 0,35. Mevcut instance etiketleri korunur; aday bölge alanı, solidity, mesafe ve pozitif yerel kontrast kontrolleri uygulanır. 13 politika × 10 kare = 130 değerlendirme, 1.932 aday kararı. Aktif yöntemlerin hiçbiri kalan beş FN'yi geri kazanmadı. En iyi aktif DoG LC-005 ve LC-006 bir yeni FP oluşturdu; en iyi LoG LC-011 üç yeni FP oluşturdu. Kontrol LC-000 korunur. Aday yakınlığı tanısı filtre tepesinin nesne segmentasyonu ile eşdeğer olmadığını gösterir.

### 10.6. Sınır duyarlılığı

`boundary_object_analysis.py` nihai instance ve Recovery öncülünün sınır temasını ayrı kaydeder. Erosion nedeniyle 14 nesnenin sınır teması kaybolmuştur; bunların yedisi eşleşen TP ve yedisi eşleşmeyen FP gözlemidir. BO-001 nihai sınır teması üzerinden hiçbir nesne kaldırmaz. BO-002 Recovery sınır geçmişine göre 14 nesne (26.375 piksel) kaldırır; FP=0 fakat TP=210, FN=12, MAE=1,20. Referans paydası değişmez. BO-001 ve BO-002 yalnızca duyarlılık analizleridir; BO-000 resmî kontrol olarak tüm instance'ları korur. Anotasyonsuz sınır yapısının gerçek bir hücre olup olmadığı kesinleştirilmemiştir; FP kayıtları resmî metriklerden çıkarılmaz. Sabit konum veya referans kimliğine özel silme kuralı uygulanmaz.

### 10.7. Halka duyarlı eşleşmiş filtreleme

`annular_recovery.py` tam görüntüde FFT convolution ile halka/arka plan ve halka/merkez-arka plan farkı kullanır. Filtre çekirdekleri sıfır toplamlıdır. Ölçekler 0,75 / 1,00 / 1,25 × R*; robust Z eşikleri 3 / 5 / 7; sekiz açısal sektörden minimum 5 veya 7 pozitif sektör. Mevcut instance etiketleri değiştirilmez. 13 politika × 10 kare = 130 değerlendirme, 6.186 aday kararı. Tüm 12 aktif politika beş FN gözlemini geri kazandı ancak yeni FP üretti. AR-012 (Center BG, Z=7, 7/8 sektör) en iyi aktif yöntemdir: 13 yeni instance, 5 doğru yeni eşleşme, 8 yeni FP, 33.125 ek piksel; TP=222, FP=15, FN=0. Aday diskleri geometrik hipotezdir, ölçülmüş tam hücre sınırı değildir. %100 Recall yalnızca development TRA eşleşmelerini ifade eder. AR-012 ayrı araştırma adayı olarak saklanır; WS-007 kontrolünün yerini almaz.

### 10.8. Kontrollü karşılaştırma ve ablation

`targeted_correction_comparison.py` dört deney ailesinin 420 kare-politika kaydını, 42 özetini ve 10.982 ayrıntılı karar/instance kaydını çapraz doğrular; 380 eşleştirilmiş aktif karşılaştırma ve 8 ablation kaydı üretir. Bu çalışma ortak kontrol noktalarına dayalı koşullu ablation'dır; yöntemlerin tüm kombinasyonlarını kapsayan faktöriyel deney değildir. Yeni görüntü veya referans okuması yoktur.

| Aday | TP | FP | FN | Micro F1 | Macro F1 | MAE | RMSE | Exact count (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WS-000 | 213 | 7 | 9 | 0.963801 | 0.964186 | 1.20 | 1.341641 | 10 |
| WS-007 | 217 | 7 | 5 | 0.973094 | 0.973372 | 0.80 | 0.894427 | 20 |
| LC-005 | 217 | 8 | 5 | 0.970917 | 0.971416 | 0.90 | 0.948683 | 10 |
| LC-011 | 217 | 10 | 5 | 0.966592 | 0.966807 | 0.90 | 1.140175 | 30 |
| BO-001 | 217 | 7 | 5 | 0.973094 | 0.973372 | 0.80 | 0.894427 | 20 |
| BO-002 | 210 | 0 | 12 | 0.972222 | 0.972443 | 1.20 | 1.264911 | 0 |
| AR-012 | 222 | 15 | 0 | 0.967320 | 0.967152 | 1.50 | 1.816590 | 30 |

WS-007: F1 açısından 4 iyileşen / 0 kötüleşen / 6 eşit kare; LC-005: 0/1/9; BO-001: 0/0/10; AR-012: 5/5/0. WS-007 Micro F1 artışı +0,9293 yüzde puan, MAE azalması 0,40. WS-007'nin precision 0,968750, recall 0,977477, ortalama referans kapsaması %96,512013'tür.

### 10.9. Pareto ve retrospektif Oracle

`targeted_correction_analysis.py` MAE, FP, FN minimizasyonu ile Pareto analizi yapar. Ana araştırma kümesinde 40 kayıt, 5 Pareto kaydı ve 2 benzersiz amaç üçlüsü vardır: WS-007 ve aynı kontrolü temsil eden LC-000/BO-000/AR-000 (0,8;7;5), AR-012 (1,5;15;0). Duyarlılık dahil 42 kayıtta 7 Pareto kaydı, 3 benzersiz üçlü: BO-001 eşdeğer kontrol, BO-002 (1,2;0;12) eklenir. Eşit metrikler tek başına aynı piksel maskesini kanıtlamaz; zincir kontrolleri ayrıca uygulanır.

| Ana araştırma kümesi | TP | FP | FN | Micro F1 | Macro F1 | MAE |
|---|---:|---:|---:|---:|---:|---:|
| En iyi sabit (WS-007 / AR-000 kontrol) | 217 | 7 | 5 | 0.973094 | 0.973372 | 0.80 |
| Count Oracle | 220 | 7 | 2 | 0.979955 | 0.980039 | 0.50 |
| F1 Oracle | 222 | 9 | 0 | 0.980132 | 0.980372 | 0.90 |

Oracle her karede referans bilgisiyle en iyi konfigürasyonu retrospektif seçer; uygulanabilir tahmin algoritması değildir. F1 Oracle kare bazında F1'i (dolayısıyla Macro F1'i) optimize eder; Micro F1 için ayrıca optimizasyon yapılmamıştır. Duyarlılık politikalarının dahil edilmesi bu Oracle sonuçlarını değiştirmemiştir. Commit 09 ve Commit 10 farklı deney uzaylarıdır; önceki konfigürasyonlarla birleşik Oracle hesaplanmamıştır. %98 F1 hedefi sabit bir konfigürasyonla karşılanmamıştır.

### 10.10. Geçici adaylar ve sonraki aşama

En yüksek development F1 adayı: FL-015 NLM h=12 → TR-007 log k=255 (FT) → TH-004 dual threshold → hysteresis → WR-002 → MO-003 erosion r=4 → GF-005 adaptif geometri → WS-007 recovery-guided Watershed → instance sayımı. LC-000, BO-000, AR-000 yeni müdahale uygulamaz. Bu konfigürasyon nihai seçilmiş model değildir. Validation için Commit 09 MP-001/M_ONLY/MA-003 (MAE 0,70), MP-001/MG/MO-003/GF-005, Commit 10 WS-007 ve AR-012 adaylarının ayrı değerlendirilmesi önerilir. Seçim metriği ve karar kuralı validation çalıştırılmadan önce belirlenmelidir. Test tahminleri kilitlenmeden test referansları açılmamalıdır. Development karelerinin zamansal bağımlılığı ve aynı referans kimliklerinin tekrarları nedeniyle bu sonuçlar bağımsız genelleme performansı olarak yorumlanamaz.

### 10.11. Tekrar üretme

Önceki commit'lerin çıktıları hazır olmalıdır. Proje kökünde aktif sanal ortam ile aşağıdaki sırayı kullanın:

```bash
python -m src.object_error_analysis
python -m src.pipeline_error_trace --preflight
python -m src.pipeline_error_trace
python -m src.object_error_visualization --preflight
python -m src.object_error_visualization
python -m src.object_error_diagnostics --smoke
python -m src.object_error_diagnostics --preflight
python -m src.object_error_diagnostics
python -m src.adaptive_watershed --smoke
python -m src.adaptive_watershed --preflight
python -m src.adaptive_watershed
python -m src.low_contrast_recovery --smoke
python -m src.low_contrast_recovery --preflight
python -m src.low_contrast_recovery
python -m src.boundary_object_analysis --smoke
python -m src.boundary_object_analysis --preflight
python -m src.boundary_object_analysis
python -m src.annular_recovery --smoke
python -m src.annular_recovery --preflight
python -m src.annular_recovery
python -m src.targeted_correction_comparison --check-only
python -m src.targeted_correction_comparison
python -m src.targeted_correction_analysis --check-only
python -m src.targeted_correction_analysis
python -m pytest tests/test_targeted_correction.py -v
python -m pytest tests/ -q
python -m pip check
shasum -a 256 selected_frames.csv
```

### 10.12. Çıktılar

| CSV (`outputs/`) | Veri satırı (başlık hariç) |
|---|---:|
| `pipeline_error_trace_fp_lineage.csv` | 47 |
| `pipeline_error_trace_overlaps.csv` | 1288 |
| `pipeline_error_trace_predictions.csv` | 1385 |
| `pipeline_error_trace_references.csv` | 1332 |
| `pipeline_error_trace_stages.csv` | 60 |
| `object_error_visualization_index.csv` | 16 |
| `object_error_diagnostics_fn_cases.csv` | 9 |
| `object_error_diagnostics_fp_boundary.csv` | 42 |
| `object_error_diagnostics_reference_intensity.csv` | 222 |
| `adaptive_watershed_parent_decisions.csv` | 2640 |
| `adaptive_watershed_results.csv` | 130 |
| `adaptive_watershed_summary.csv` | 13 |
| `low_contrast_candidate_decisions.csv` | 1932 |
| `low_contrast_results.csv` | 130 |
| `low_contrast_summary.csv` | 13 |
| `boundary_object_instances.csv` | 224 |
| `boundary_object_results.csv` | 30 |
| `boundary_object_summary.csv` | 3 |
| `annular_recovery_candidate_decisions.csv` | 6186 |
| `annular_recovery_results.csv` | 130 |
| `annular_recovery_summary.csv` | 13 |
| `targeted_correction_ablation.csv` | 8 |
| `targeted_correction_paired.csv` | 380 |
| `targeted_correction_results.csv` | 420 |
| `targeted_correction_summary.csv` | 42 |
| `targeted_analysis_oracle.csv` | 20 |
| `targeted_analysis_oracle_summary.csv` | 4 |
| `targeted_analysis_pareto.csv` | 12 |

Grafikler: `outputs/figures/object_errors/` altında 16 hata paneli ve `error_overview.png`; `outputs/figures/targeted_correction/` altında `targeted_analysis_pareto.png` (precision/recall görünümü) ve `targeted_analysis_oracle.png` (kare bazlı mutlak sayım hatası). Veri seti ve üretilen figürler Git dışında tutulur.

### 10.13. Testler ve bilinen bağımlılık uyarısı

`tests/test_targeted_correction.py`: 78 yeni test, 78 başarılı (1,95 s). Tam regresyon: 411 başarılı (10,95 s), başarısız test yok. macOS / Python 3.14.6 / pytest 9.2.0 ortamında 7 `DeprecationWarning` görüldü: scikit-image `morphology/grayreconstruct.py:216`, `rec_img.shape = ...` kullanımının NumPy 2.5'te deprecated olması. Uyarılar `test_watershed_smoke` sırasında oluşur; mevcut testleri başarısız kılmaz. Bağımlılıklar değiştirilmedi ve uyarılar bastırılmadı. Gelecekteki NumPy/scikit-image sürüm yükseltmelerinde regresyon kontrolü yapılmalıdır. `pip check` başarılı, seçim hash'i değişmedi. Commit kapsamı: 10 yeni kaynak modülü, 28 yeni CSV, 1 yeni test dosyası ve README güncellemesi.

## Commit 11 — Candidate Pipeline Selection and Validation

### 11.1. Amaç ve deney protokolü

Bu aşamada development deneyleri tamamlanmış dört sabit aday, önceden belirlenen validation kümesinde karşılaştırılmıştır. Yeni parametre taraması veya validation sonucuna göre algoritma değişikliği yapılmamıştır. Aday kayıtları `candidate_registry.json`, nihai seçim `final_pipeline.json` içinde tutulur. Kaynak başlangıç commit'i `ab1d637` ve seed 31426'dır.

- Development: Sequence 01, 10 kare (11, 12, 15, 43, 46, 53, 54, 55, 59, 61).
- Validation: Sequence 01, 5 kare (21, 24, 31, 71, 90).
- Test: Sequence 02, 15 kare (8–12, 59–63, 71–75); bu commit kapsamında işlenmemiştir ve test referansları okunmamıştır.

Validation ve development aynı zaman serisinden geldiğinden bağımsız biyolojik örnekler olarak yorumlanamaz. Validation referans sayıları daha önce veri inceleme aşamasında belirlenmiş olmakla birlikte burada adayların bütün instance tahminleri, validation referans görüntüleri ile eşleştirme yapılmadan önce saklanmıştır.

### 11.2. Aday pipeline'lar

Ortak ön işleme: `MX-TR-007-FL-015-FT` (NLM h=12, ardından log dönüşümü k=255), TH-004 adaptif çift eşikleme (0,75 oranı), hysteresis ve WR-002 weak recovery. Tüm adaylar MP-001 tabanını kullanır.

| Aday | İşlem sırası | Morfoloji | Geometri | Watershed | Annular | Karmaşıklık sırası |
|---|---|---|---|---|---|---:|
| CP-001 | M_ONLY | MA-003 | GF-000 | WS-000 | AR-000 | 1 |
| CP-002 | MG | MO-003 | GF-005 | WS-000 | AR-000 | 2 |
| CP-003 | MG | MO-003 | GF-005 | WS-007 | AR-000 | 3 |
| CP-004 | MG | MO-003 | GF-005 | WS-007 | AR-012 | 4 |

`candidate_pipeline.py` ham uint8 görüntü ve aday ID'sinden referanstan bağımsız int32 instance label map ve hücre sayısı üretir. Sayım benzersiz pozitif etiketler üzerinden yapılır; temas eden farklı instance etiketleri birleştirilmez. Binary bileşenlerde 8-bağlantılılık kullanılır. Adaptif morfoloji/geometri açıkça abstain ederse ilgili aşamanın girişi korunur ve fallback kaydedilir. Watershed/Annular kendi identity fallback kurallarını kullanır. Beklenmeyen hata deneyi durdurur; sıfır tahminle örtülmez.

### 11.3. Development replay

Dört adayın 10 development görüntüsünde toplam 40 tahmini yeniden üretilmiştir. 40/40 geçmiş metrik karşılaştırması başarılı, yeni fallback yoktur. Geçmiş maskeler saklanmadığı için geçmiş deneylerle piksel düzeyinde eşitlik iddia edilmez; mevcut sayısal kayıtlarla uyum doğrulanır. Replay çıktılarındaki label SHA-256 değerleri daha sonraki preflight ve warm-up kontrollerinde kullanılmıştır.

| Aday | TP | FP | FN | MAE | RMSE | Marker Micro F1 | Exact count (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CP-001 | 213 | 12 | 9 | 0,70 | 0,836660 | 0,953020 | 30 |
| CP-002 | 213 | 7 | 9 | 1,20 | 1,341641 | 0,963801 | 10 |
| CP-003 | 217 | 7 | 5 | 0,80 | 0,894427 | 0,973094 | 20 |
| CP-004 | 222 | 15 | 0 | 1,50 | 1,816590 | 0,967320 | 30 |

### 11.4. Validation tahminleri ve zaman protokolü

Beş validation görüntüsünde dört aday için 20 kalıcı instance haritası oluşturulmuştur. Aday başına bir development warm-up, görüntü başına üç zaman ölçümü: toplam 4 warm-up, 60 zaman kaydı. Tüm 20 tekrar grubu etiket düzeyinde deterministiktir. Fallback oluşmamıştır. İşlem süresi ham görüntü belleğe yüklendikten sonra `predict_candidate` çağrısının tamamını kapsar; dosya I/O, referans değerlendirmesi ve figür üretimi hariçtir. Ortak ara sonuç önbelleği kullanılmamış, aday yürütme sırası kare indeksine göre döndürülmüştür. Süreler bu yerel donanım ve yazılım ortamına aittir.

`outputs/validation_predictions/` paketi 20 sıkıştırılmış NPZ, `manifest.csv` (20 veri kaydı), `timings.csv` (60 veri kaydı) ve `provenance.json` içerir. Ham piksel, instance etiketi, NPZ, tablolar, giriş kayıtları ve ilgili kaynak dosyalarının hash'leri tutulur. Mevcut paket farklı bir içerikle yeniden yazılmaz. Değerlendirme öncesi paket bütünlüğü ve ham görüntü hash'leri doğrulanır.

### 11.5. Validation sonuçları

Referans toplamı her aday için 114 gözlemdir. TRA marker eşleştirmesi, tek tahmin nesnesinin referans marker alanının kesin olarak %50'sinden fazlasını kapsaması ve bire bir maksimum kardinalite eşleştirmesi ile değerlendirilir. Marker F1 tam hücre sınırı segmentasyon metriği, Dice veya SEG skoru değildir.

| Aday | TP | FP | FN | MAE | RMSE | Micro F1 | Macro F1 | Precision | Recall | Bias | Exact count (%) | Ortalama ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CP-001 | 108 | 8 | 6 | 1,20 | 1,549193 | 0,939130 | 0,939817 | 0,931034 | 0,947368 | +0,40 | 20 | 166,6 |
| CP-002 | 106 | 3 | 8 | 1,80 | 1,949359 | 0,950673 | 0,951277 | 0,972477 | 0,929825 | -1,00 | 0 | 132,7 |
| CP-003 | 108 | 3 | 6 | 1,40 | 1,483240 | 0,960000 | 0,960540 | 0,972973 | 0,947368 | -0,60 | 0 | 187,5 |
| CP-004 | 111 | 8 | 3 | 1,00 | 1,612452 | 0,952790 | 0,952576 | 0,932773 | 0,973684 | +1,00 | 60 | 357,6 |

| Kare | Referans | CP-001 | CP-002 | CP-003 | CP-004 |
|---|---:|---:|---:|---:|---:|
| t021 | 24 | 24 | 21 | 22 | 24 |
| t024 | 24 | 23 | 22 | 22 | 24 |
| t031 | 24 | 23 | 22 | 23 | 24 |
| t071 | 21 | 22 | 22 | 22 | 24 |
| t090 | 21 | 24 | 22 | 22 | 23 |
| Toplam | 114 | 116 | 109 | 111 | 119 |

CP-004, CP-003'e kıyasla validation'da 8 ek instance, net 3 TP ve 5 FP artışı, 3 FN azalması üretmiştir. MAE 1,40'tan 1,00'a düşmüş, Micro F1 0,960000'den 0,952790'a gerilemiştir. İlk üç validation karesinde CP-004 sayımı doğru olsa da her birinde 1 FP ve 1 FN vardır. Son iki karede bütün referanslar eşleşmiş ancak ek FP oluşmuştur. Annular Recovery dairesel geometrik nesne hipotezleri üretir; gerçek hücre sınırlarının tam ölçümü olarak yorumlanmaz.

### 11.6. Nihai seçim ve sabitleme

Önceden belirlenen leksikografik sıralama: aynı beş karede mutlak hata toplamı (MAE), kare hata toplamı (RMSE), 0,1 ms hassasiyetinde ortalama işlem süresi, karmaşıklık sırası ve aday ID'si. F1, precision, recall ve diğer metrikler destekleyicidir; seçim kuralının yerine geçmez.

| Sıra | Aday | SAE | SSE | MAE |
|---:|---|---:|---:|---:|
| 1 | CP-004 | 5 | 13 | 1,00 |
| 2 | CP-001 | 6 | 12 | 1,20 |
| 3 | CP-003 | 7 | 11 | 1,40 |
| 4 | CP-002 | 9 | 19 | 1,80 |

Nihai aday CP-004 (`lowest_validation_mae`) olarak seçilmiştir. MAE eşitliği olmadığından diğer kriterlere ihtiyaç duyulmamıştır. CP-003 daha yüksek F1 ve daha düşük RMSE üretmesine rağmen seçim ölçütü sonradan değiştirilmemiştir. CP-004'ün validation MAE'si CP-003'ten %28,57 daha düşük, Micro F1'i yaklaşık 0,721 yüzde puan daha düşük ve ortalama işlem süresi yaklaşık %90,69 daha yüksektir.

Nihai algoritma: FL-015 → TR-007 → TH-004 → hysteresis → WR-002 → MO-003 (erosion r=4) → GF-005 (adaptif geometri, minimum alan 0,25 × tahmini nesne alanı) → WS-007 (recovery-guided watershed, alan oranı 0,8, prominence 0,08 × tahmini yarıçap) → AR-012 (Annular Center–Background, Z≥7, en az 7/8 pozitif sektör) → instance counting. Kesin parametrelerin yetkili kaynağı sabit registry ve ilgili kaynak modülleridir.

`final_pipeline.json` içindeki `frozen_source_sha256` ve giriş/evaluation hash'leri korunur. Sonraki aşamalarda yeni modüller eklenebilir ancak kilitli algoritma ve kaynak dosyaları değiştirilmez. Baseline Otsu + 8-connected components olarak değiştirilmeden kalır.

### 11.7. Bütünlük kayıtları

```text
selected_frames.csv
8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a
candidate_registry.json
6ad2c2b38bc696bfd2a47b4521c0847bc24196a91487dfcd562a39f460456d70
outputs/validation_predictions/provenance.json
8b7d1eeef293aa6fe4c4b446775089e58755fc35875b2cc0f66a7b6b4208fb97
final_pipeline.json
9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9
```

### 11.8. Dosyalar ve tekrar üretilebilirlik

Yeni kaynak modülleri: `candidate_registry.py`, `candidate_pipeline.py`, `candidate_development_replay.py`, `candidate_validation_predictions.py`, `candidate_validation_evaluation.py`, `final_pipeline_selection.py` (`src/` altında).

| Çıktı | Veri kaydı / dosya sayısı |
|---|---:|
| `candidate_development_replay_results.csv` | 40 |
| `candidate_development_replay_summary.csv` | 4 |
| `candidate_validation_results.csv` | 20 |
| `candidate_validation_summary.csv` | 4 |
| `validation_predictions/manifest.csv` | 20 |
| `validation_predictions/timings.csv` | 60 |
| `validation_predictions/provenance.json` | 1 dosya |
| `validation_predictions/*.npz` | 20 dosya |

Grafikler `outputs/figures/candidate_validation/` altında beş kare karşılaştırması ve `validation_count_comparison.png` olarak üretilmiştir. Veri seti ve figürler Git dışında kalır; validation tahmin paketi ise deney kanıtı olarak Git'e eklenir.

Mevcut deneyin bütünlük doğrulaması (yeni tahmin veya referans görüntüsü erişimi olmadan):

```bash
python -m src.candidate_registry --check-only
python -m src.candidate_development_replay --check-only
python -m src.candidate_validation_predictions --check-only
python -m src.candidate_validation_evaluation --check-only
python -m src.final_pipeline_selection --check-only
python -m pytest tests/ -q
python -m pip check
```

Zaman ölçümleri yeni çalıştırmalarda farklılaşabileceğinden kilitli validation paketinin bayt düzeyinde yeniden üretileceği varsayılmaz. Mevcut kanıt paketi değiştirilmeden doğrulanmalıdır.

### 11.9. Otomatik testler ve bilinen uyarı

`tests/test_candidate_selection.py`: 82 yeni test, tamamı başarılı (2,31 s), 84 uyarı. Tam regresyon: 493 başarılı, 91 uyarı (12,25 s). macOS / Python 3.14.6 / pytest 9.2.0; NumPy 2.5.5, scikit-image 0.26.0. Uyarıların tamamı scikit-image `morphology/grayreconstruct.py:216` satırındaki `rec_img.shape = ...` kullanımının NumPy 2.5'te deprecated olmasından kaynaklanır (84 yeni paket, 7 önceki paket). Başarısız test yoktur. Uyarılar bastırılmamış, bağımlılıklar değiştirilmemiştir. `pip check` başarılıdır. Commit kapsamı: 6 yeni kaynak modülü, 2 JSON kayıt dosyası, 4 deney CSV'si, 23 validation tahmin paketi dosyası, 1 test dosyası ve README güncellemesi (37 dosya).

### 11.10. Bağımsız test erişim kapısı

CP-004 ve baseline dışında yeni test adayı seçilmeyecektir. Commit 12'de yalnızca seçilmiş 15 Sequence 02 ham görüntüsünde iki algoritmanın tahminleri oluşturulacak (30 instance haritası), hash'leri saklanacak ve ayrı Git commit ile kilitlenecektir. Bu commit doğrulanmadan test TRA referansları okunmayacaktır. Commit 13'te saklanan tahminler değerlendirilecek; test sonuçlarına göre algoritma parametreleri değiştirilmeyecektir. Test performansı henüz bilinmemektedir. Küçük ve zamansal olarak ilişkili örneklem nedeniyle sonuçlar veri seti kapsamıyla sınırlı yorumlanacaktır.

## Commit 12 — Independent Test Prediction and Artifact Freeze

### 12.1. Amaç ve deney protokolü

Commit 11 (`a516c439ab745ec14884ed512f8aaebd6940e72d`) ile sabitlenen CP-004 pipeline'ı ve Commit 05'te tanımlanan orijinal baseline, bağımsız Sequence 02 test görüntülerinde referans erişimi olmadan çalıştırılmıştır. Bu aşama yalnızca tahmin üretimi ve deney kanıtlarının sabitlenmesidir; test performansı değerlendirilmemiştir.

- Seed: 31426; veri seçimi ve aday registry değişmemiştir.
- Test görüntüleri: Sequence 02, 15 kare; üç blok (008–012, 059–063, 071–075), her blokta beş kare.
- Baseline: orijinal `run_baseline()` (Otsu + 8-connected components).
- Final: `predict_candidate(raw, "CP-004")`; FL-015 → TR-007 → TH-004 → hysteresis → WR-002 → MO-003 → GF-005 → WS-007 → AR-012 → instance counting.
- Yeni parametre taraması, yeni aday seçimi, test referans erişimi ve referansa dayalı değerlendirme yapılmamıştır.

### 12.2. Kilitlenmiş algoritma ve çalışma güvenliği

`src/test_prediction_generation.py`, mevcut baseline ve ortak aday motorunu yeniden implement etmeden çağırır. Tahmin üretimi için HEAD'in Commit 11 olması, takip edilen çalışma ağacı ve index'in temiz olması, nihai seçim kaydının ve 53 mevcut kaynak dosyasının SHA-256 değerlerinin korunması gerekir. Validation paketi, geçmiş baseline kontrolü ve kayıtlı deney girdileri doğrulanır. Yeni modülün hash'i de test provenance kaydına eklenir (54 kaynak kaydı).

Development preflight, Sequence 01 `t011.tif` üzerinde her iki algoritmayı üçer kez çalıştırmıştır. Baseline 1.033 nesne, 24.420 foreground pikseli ve Otsu eşiği 34 ile geçmiş kaydı; CP-004 23 nesne ve önceki instance hash'i ile development replay kaydını korumuştur. Preflight test görüntüsü veya referans okumamıştır.

Her test görüntüsünde iki algoritma üçer kez çalıştırılmıştır. İlk çalıştırmanın instance etiketleri kopyalanarak sonraki tekrarlarla karşılaştırılmıştır. Girdi piksel bütünlüğü, etiket tipi/şekli, benzersiz pozitif etiket sayısı, fallback kayıtları ve baseline eşik değerinin tutarlılığı kontrol edilmiştir. Başarısız bir kontrol işlemi durdurur. Paket geçici dizinde oluşturulur, doğrulanır ve tamamlandığında nihai dizine taşınır; mevcut paketin üzerine yazılmaz.

Bu kontroller deney protokolünü destekleyen yazılım kontrolleridir; işletim sistemi düzeyinde veri erişim yasağı veya geçmişteki tüm erişimlerin bağımsız ispatı değildir.

### 12.3. Tahmin ve zaman ölçümü protokolü

- 15 görüntü × 2 algoritma = 30 kalıcı instance haritası.
- 15 görüntü × 2 algoritma × 3 tekrar = 90 zaman ölçümü.
- Sequence 01 development görüntüsünde algoritma başına bir warm-up (toplam 2); test zaman ölçümlerine dahil değildir.
- Algoritma sırası seçilen karelerin indeksine göre dönüşümlü değiştirilir.
- `perf_counter_ns()` ile `predict_method()` çağrısı ölçülür; algoritma ve wrapper işlemleri dahil, dosya I/O, tekrarlar arası doğrulama ve referans değerlendirmesi hariçtir. Ortak önbellek kullanılmaz.
- Üç tekrarın tamamında instance etiketleri eşittir (30/30). Her iki yöntemde fallback gözlemi 0'dır.

### 12.4. Referansla karşılaştırılmamış tahmin sayıları

| Test karesi | Baseline | CP-004 |
|---|---:|---:|
| t008 | 1605 | 23 |
| t009 | 1546 | 24 |
| t010 | 1642 | 26 |
| t011 | 1585 | 23 |
| t012 | 1624 | 23 |
| t059 | 2217 | 32 |
| t060 | 2081 | 32 |
| t061 | 2098 | 32 |
| t062 | 2124 | 33 |
| t063 | 2124 | 30 |
| t071 | 2067 | 31 |
| t072 | 2024 | 32 |
| t073 | 2123 | 29 |
| t074 | 2183 | 29 |
| t075 | 2189 | 32 |
| Toplam | 29232 | 431 |
| Ortalama | 1948,80 | 28,73 |

Bunlar yalnızca tahmin edilen instance sayılarıdır; gerçek hücre sayıları, TP/FP/FN, MAE, RMSE ve Marker F1 bu aşamada hesaplanmamıştır. Tahmin sayılarının birbirinden farklı olması tek başına doğruluk kanıtı değildir. Test tahminlerinden hareketle parametreler değiştirilmemiştir.

### 12.5. İşlem süresi

| Metrik | Baseline | CP-004 |
|---|---:|---:|
| Ölçüm sayısı | 45 | 45 |
| Ortalama (ms) | 2,241466 | 376,793803 |
| Minimum (ms) | 1,991084 | 347,512125 |
| Maksimum (ms) | 3,483666 | 429,440000 |

CP-004 ortalama süre bakımından baseline'ın yaklaşık 168,1 katıdır. Bu süreler yerel macOS/ARM64 ortamında ölçülmüş, başka donanımlara genellenmemiştir. Yeni ölçümlerin aynı nanosaniye değerlerini üretmesi beklenmez. Mevcut deney kanıtları yeniden üretilerek üzerine yazılmamalıdır.

### 12.6. Tahmin paketi ve SHA-256 bütünlüğü

`outputs/test_predictions/` toplam 33 dosya içerir:

| Dosya | Kapsam |
|---|---|
| `manifest.csv` | 30 tahmin kaydı |
| `timings.csv` | 90 zaman kaydı |
| `provenance.json` | Deney kapsamı, ortam, kaynak ve girdi hash'leri |
| `t{frame}_{method}.npz` | 30 adet 1024 × 1024 int32 instance haritası; `labels` üyesi |

Manifest, tahmin ve foreground piksel sayısı, boyut, fallback, baseline eşiği, ham görüntü piksel hash'i, instance label hash'i ve NPZ dosya hash'ini içerir. Zaman kayıtları tahmin hash'lerine bağlıdır. Provenance, manifest ve timing dosyalarının hash'lerini de içerir. Orijinal ham görüntüler ve TRA referansları Git'e dahil edilmez; tahmin paketi deney kanıtı olarak takip edilir.

| Dosya | SHA-256 |
|---|---|
| `selected_frames.csv` | `8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a` |
| `candidate_registry.json` | `6ad2c2b38bc696bfd2a47b4521c0847bc24196a91487dfcd562a39f460456d70` |
| `final_pipeline.json` | `9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9` |
| `outputs/validation_predictions/provenance.json` | `8b7d1eeef293aa6fe4c4b446775089e58755fc35875b2cc0f66a7b6b4208fb97` |
| `outputs/test_predictions/provenance.json` | `c4ef2273712d8b1cfda709e02f06b4d5f58962c8c4f8de0f0e3c9e7de98119d3` |
| Test `manifest.csv` | `5e9c91610a3f8036fe9394d21e1196d8c24f0a2508e61b2736858640c4dc7841` |
| Test `timings.csv` | `8ee1a02b456862fc9058a2e542440a913d000869db58dfe3d0a87efa5aa9e936` |
| `src/test_prediction_generation.py` | `2457b7052d183594ce798f22bba044add1755b4c1d79bf50aa0d1872f8bd320c` |

### 12.7. Otomatik testler ve tekrar doğrulama

`tests/test_independent_test_predictions.py`: 58 yeni test, tamamı başarılı (1,63 s), yeni uyarı yok. Test kapsamı: giriş doğrulama, deterministik çıktı, girdi mutasyonu, dosya ve kayıt bütünlüğü, yeniden hash'lenmiş tutarsız içeriklerin reddi, gerçek test paketi, Git freeze ve check-only sırasında görüntü erişiminin engellenmesi.

Tam regresyon: 551 başarılı, 91 bilinen uyarı (13,48 s). Önceki paketlerdeki 84 + 7 scikit-image/NumPy `DeprecationWarning` devam etmektedir; bağımlılıklar değiştirilmemiş ve uyarılar bastırılmamıştır. `pip check` başarılıdır.

Deney ortamı (provenance ve terminal kayıtları): Python 3.14.6, pytest 9.2.0, NumPy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-image 0.26.0, tifffile 2026.11.16; macOS ARM64.

Mevcut paketin görüntü ve referans okumadan doğrulanması:

```bash
python -m src.final_pipeline_selection --check-only
python -m src.test_prediction_generation --check-only
python -m pytest tests/ -q
python -m pip check
```

Tahmin üretme komutu (`python -m src.test_prediction_generation`) tamamlanmış pakette yeniden çalıştırılmamalıdır. Commit kapsamı: 33 tahmin paketi dosyası, 1 kaynak modülü, 1 test dosyası ve README değişikliği (36 dosya).

### 12.8. Commit 13 — Test referans erişim kapısı

Bu tahmin paketi ayrı bir Git commit ile sabitlenip push ve çalışma ağacı bütünlüğü doğrulanmadan test TRA referanslarının içeriği okunmayacaktır. Commit 13, sabitlenmiş 30 haritayı kullanarak 15 test görüntüsünün referanslarıyla iki yöntemi karşılaştıracaktır. Yeni segmentasyon, aday seçimi veya parametre ayarlaması yapılmayacaktır.

Birincil performans ölçütü MAE; destekleyici ölçütler RMSE, bias, exact-count accuracy, marker precision/recall/F1 ve işlem süresidir. TRA marker eşleştirmesi tam hücre sınırı segmentasyon başarısı veya gerçek Dice/IoU olarak yorumlanmayacaktır. Test kümesi tek bir sekans ve zamansal olarak ilişkili üç bloktan oluştuğu için geniş biyolojik genelleme veya bağımsız örneklem iddiası yapılmayacaktır.

## Commit 13 — Independent Test Evaluation and Final Performance Analysis

### 13.1. Amaç ve bağımsız test protokolü

Commit 11 (`a516c43`) ile CP-004 konfigürasyonu ve 53 kaynak dosyası sabitlenmiştir. Commit 12 (`1d7f881`) ile Sequence 02 üzerindeki 15 test karesine ait 30 instance haritası ve 90 zaman ölçümü, test TRA referansları değerlendirilmeden önce Git'e kaydedilip GitHub'a gönderilmiştir. Commit 13'te yalnızca sabitlenmiş tahminler değerlendirilmiştir; yeni segmentasyon, aday seçimi, eşik optimizasyonu veya zamansal yumuşatma yapılmamıştır.

- Seed: 31426. Development: Sequence 01, 10 kare; validation: Sequence 01, 5 kare; test: Sequence 02, 15 kare.
- Test blokları: B01 (008–012), B02 (059–063), B03 (071–075).
- Baseline: orijinal Otsu + 8-connected components. Final: validation MAE ölçütüyle seçilmiş CP-004.
- Git erişim kapısı, tahmin commit'inin HEAD ve yerel `origin/main` geçmişindeki varlığını, 33 paket dosyasının ve tahmin modülünün ilgili commit blob'larıyla eşitliğini, kilitli girdileri ve tahmin paketi hash'lerini doğrular. Uzak depoya ağ üzerinden bağlanmaz; push kanıtı Commit 12 terminal kaydıdır.
- İlk test referansı okunmadan önce 15 ham görüntünün piksel hash'leri ve 30 instance haritası kontrol edilir.
- Ödevin istediği `test_predictions_locked.csv`, Commit 12'de sabitlenen `outputs/test_predictions/manifest.csv` dosyasının byte-identical kopyasıdır. Bu isimdeki kopya değerlendirme öncesinde oluşturulmuş, Commit 12'de ise orijinal manifest adıyla kilitlenmiştir. Yeni tahmin üretmez.

### 13.2. Değerlendirme ölçütleri

Sayım hatası `e = predicted_count - reference_count` olarak tanımlanır. MAE, mutlak hataların ortalaması; RMSE, kare hataların ortalamasının karekökü; bias, işaretli hataların ortalaması; exact count accuracy, hatası sıfır olan karelerin oranıdır.

TRA referansları hücre sınırlarının eksiksiz segmentasyon maskesi değildir. Pozitif instance etiketleri ayrı nesneler olarak korunur. Bir tahmin, referans marker alanının kesinlikle %50'sinden fazlasını kapsadığında eşleştirmeye uygun kabul edilir; maksimum kardinaliteli birebir eşleştirme uygulanır. TP, FP ve FN bu ölçüte göredir. Micro precision = TP/(TP+FP), micro recall = TP/(TP+FN), micro F1 = 2TP/(2TP+FP+FN); macro F1, kare bazındaki F1 değerlerinin aritmetik ortalamasıdır. Bu metrik resmi CTC tracking/segmentation skoru veya gerçek Dice/IoU değildir.

İşlem süresi, Commit 12'de her yöntem için kaydedilen 45 çalıştırmanın ortalamasıdır; dosya okuma/yazma ve referans değerlendirmesi dahil değildir. Referans gözlemleri kare bazında sayılmıştır, benzersiz biyolojik hücre sayısı değildir.

### 13.3. Bağımsız test sonuçları

| Metrik | Baseline | CP-004 |
|---|---:|---:|
| Görüntü | 15 | 15 |
| Referans gözlemi | 421 | 421 |
| Tahmin edilen instance | 29232 | 431 |
| Mutlak hata toplamı | 28811 | 14 |
| Kare hata toplamı | 56260719 | 20 |
| MAE | 1920.733333 | 0.933333 |
| RMSE | 1936.676173 | 1.154701 |
| Bias | +1920.733333 | +0.666667 |
| Exact count accuracy (%) | 0 | 26.666667 |
| TP / FP / FN | 143 / 29089 / 278 | 418 / 13 / 3 |
| Micro precision (%) | 0.489190 | 96.983759 |
| Micro recall (%) | 33.966746 | 99.287411 |
| Micro F1 (%) | 0.964489 | 98.122066 |
| Macro F1 (%) | 0.966970 | 98.187321 |
| Örtüşmesiz referans | 35 | 3 |
| Ortalama referans kapsaması (%) | 36.534858 | 98.322194 |
| Ortalama işlem süresi (ms) | 2.241466 | 376.793803 |
| Fallback oluşan kare | 0 | 0 |

Ortalama referans kapsaması, kare bazındaki referans kapsaması ortalamalarının aritmetik ortalamasıdır. CP-004, 15/15 karede baseline'dan düşük mutlak hata üretmiştir. Dört karede tam doğru, sekiz karede bir hücre, üç karede iki hücre mutlak sayım hatası vardır. En büyük mutlak hata 2'dir. Pozitif bias, toplam 10 fazla sayımdan kaynaklanır.

### 13.4. Nesne seviyesinde hata analizi

CP-004 için 421 referans ve 431 tahmin olmak üzere 852 nesne gözlemi denetlenmiştir. 418 eşleşmenin iki tarafı da kayda alınmıştır (836 eşleşmiş kayıt); 13 FP ve 3 FN toplam 16 eşleşmemiş kayıttır. Hataların tamamında karşı taraftaki etiketlerle örtüşme yoktur (`no_overlap`); eşleşme çatışması ve sınır teması gösteren hatalı gözlem yoktur.

| Kaçırılan referans | Marker ID | Alan (px²) | Merkez X | Merkez Y |
|---|---:|---:|---:|---:|
| t063 | 59 | 873 | 53.66 | 246.65 |
| t073 | 61 | 793 | 90.00 | 105.00 |
| t074 | 59 | 934 | 28.98 | 284.32 |

Görsel montajda kaçırılan marker'lar düşük kontrastlıdır; 13 FP'nin 12'si dairesel görünüm gösterir. Bu görünüm annular disk önerileriyle uyumludur, ancak testte ara aşama haritaları saklanmadığı için FP'lerin hangi işlemden kaynaklandığı kesin olarak belirlenemez. Bazı FP'ler yakın konumlarda farklı karelerde tekrarlanır (t059/t062/t063 ve t060/t061). Bu gözlem aynı biyolojik nesnenin izlendiğini veya referansın eksik olduğunu kanıtlamaz.

t063'te sayım tam doğrudur (30/30), ancak TP=29, FP=1, FN=1'dir. Bu örnek, sayım doğruluğunun nesne tespit doğruluğuyla eşdeğer olmadığını gösterir. Baseline panellerindeki turuncu çizgiler baseline tahmin sınırlarını; final panellerindeki turuncu ve kırmızı çizgiler sırasıyla FP ve FN'leri gösterir. Referans sınırları cyan, final tahmin sınırları yeşildir.

### 13.5. Zamansal hücre sayımı

Yalnızca blok içindeki ardışık kareler değerlendirilmiştir: her blokta 4, toplam 12 geçiş; iki yöntem için 24 kayıt. Bloklar arası boşluklar geçiş hesabına dahil edilmez. `delta = N(t) - N(t-1)`; değişim hatası `predicted_delta - reference_delta` olarak hesaplanır. Yön uyumu, azalma/sabit/artış olmak üzere üç durumu karşılaştırır.

| Blok | Baseline değişim MAE | CP-004 değişim MAE | CP-004 değişim RMSE | CP-004 yön uyumu | CP-004 tam değişim |
|---|---:|---:|---:|---:|---:|
| B01 | 62.25 | 1.00 | 1.224745 | 3/4 | 1/4 |
| B02 | 45.00 | 0.75 | 1.118034 | 3/4 | 2/4 |
| B03 | 51.75 | 1.50 | 1.870829 | 2/4 | 1/4 |
| ALL | 53.00 | 1.083333 | 1.443376 | 8/12 | 4/12 |

Baseline değişim RMSE=65.764732, yön uyumu=3/12, tam değişim=0/12. Gerçek sayımın sabit kaldığı sekiz geçişin baseline'da sekizinde, CP-004'te dördünde yapay değişim görülmüştür. Gerçek toplam mutlak hareket 4, baseline 638, CP-004 17'dir. CP-004'ün maksimum değişim hatası 3'tür.

Her geçişte `delta_error = delta_FP - delta_FN` eşitliği doğrulanmıştır. Örneğin t072→t073: gerçek değişim 0, tahmin değişimi -3, delta_FP=-2 ve delta_FN=+1. t063 gibi sayım hatalarının birbirini dengelemesi mümkündür; bu analiz bireysel hücre takibi değildir. Blok grafiklerinin üst panelinde üç seri aynı doğrusal ölçektedir, alt panelde yalnızca TRA ve CP-004 yakınlaştırılmıştır.

### 13.6. Nihai karşılaştırma ve genelleme

| Veri grubu / yöntem | MAE | RMSE | Micro F1 (%) | Exact count (%) | Bias | Ortalama ms |
|---|---:|---:|---:|---:|---:|---:|
| Development / CP-004 | 1.50 | 1.816590 | 96.732026 | 30 | +1.50 | — |
| Validation / CP-004 | 1.00 | 1.612452 | 95.278970 | 60 | +1.00 | 357.580300 |
| Test / Baseline | 1920.733333 | 1936.676173 | 0.964489 | 0 | +1920.733333 | 2.241466 |
| Test / CP-004 | 0.933333 | 1.154701 | 98.122066 | 26.666667 | +0.666667 | 376.793803 |

Development için eşdeğer zaman ölçümü protokolü uygulanmadığından süre boş bırakılmıştır. Testte MAE azalması %99.951407, RMSE azalması %99.940377, FP azalması %99.955310, FN azalması %98.920863, mutlak bias azalması %99.965291, micro F1 artışı 97.157576 yüzde puan, zamansal MAE azalması %97.955975'tir. CP-004 işlem süresi baseline'ın 168.101521 katıdır. Baseline'a göre üstünlük, diğer gelişmiş yöntemlere karşı üstünlük anlamına gelmez.

Test MAE ve micro F1 değerleri development/validation değerlerinden daha iyidir; exact count accuracy ise validation'dan düşüktür. Bu, seçilmiş bağımsız sekans üzerinde performansın korunduğunu destekler. Tek test sekansı, zamansal bağımlılık, marker tabanlı değerlendirme ve 15 karelik örneklem nedeniyle geniş biyolojik genelleme, istatistiksel bağımsızlık veya gerçek hücre sınırı doğruluğu iddia edilmez. Gelecekte farklı veri setleriyle dış doğrulama, daha seçici düşük kontrast tespiti ve zamansal tutarlılık araştırılabilir; mevcut test sonuçları üzerinden yeniden optimizasyon yapılmaz.

### 13.7. Kaynak ve çıktı dosyaları

| Modül | İşlev |
|---|---|
| `src/independent_test_evaluation.py` | Git erişim kapısı, sabit tahminlerin değerlendirilmesi |
| `src/independent_test_error_analysis.py` | Instance bazlı denetim ve görseller |
| `src/independent_test_temporal_analysis.py` | Blok içi zamansal değişim analizi |
| `src/final_performance_comparison.py` | Veri grupları ve baseline iyileştirmesi |
| `tests/test_final_evaluation.py` | 67 otomatik test |

| CSV dosyası | Veri kaydı |
|---|---:|
| `test_predictions_locked.csv` | 30 |
| `test_results.csv` | 15 |
| `outputs/independent_test_results.csv` | 30 |
| `outputs/independent_test_summary.csv` | 2 |
| `outputs/independent_test_final_objects.csv` | 852 |
| `outputs/independent_test_final_errors.csv` | 16 |
| `outputs/independent_test_temporal_transitions.csv` | 24 |
| `outputs/independent_test_temporal_summary.csv` | 8 |
| `outputs/final_performance_by_group.csv` | 4 |
| `outputs/final_baseline_improvements.csv` | 12 |
| `outputs/final_test_paired_comparison.csv` | 15 |

Görseller (Git dışında, tekrar üretilebilir): `outputs/figures/independent_test_errors/` (15 kare karşılaştırması + hata montajı), `outputs/figures/independent_test_temporal/` (3 blok grafiği), `outputs/figures/final_performance/` (2 karşılaştırma). Toplam 21 PNG.

### 13.8. SHA-256 bütünlüğü

| Dosya | SHA-256 |
|---|---|
| `selected_frames.csv` | `8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a` |
| `candidate_registry.json` | `6ad2c2b38bc696bfd2a47b4521c0847bc24196a91487dfcd562a39f460456d70` |
| `final_pipeline.json` | `9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9` |
| `outputs/validation_predictions/provenance.json` | `8b7d1eeef293aa6fe4c4b446775089e58755fc35875b2cc0f66a7b6b4208fb97` |
| `outputs/test_predictions/provenance.json` | `c4ef2273712d8b1cfda709e02f06b4d5f58962c8c4f8de0f0e3c9e7de98119d3` |
| `test_predictions_locked.csv` | `5e9c91610a3f8036fe9394d21e1196d8c24f0a2508e61b2736858640c4dc7841` |
| `test_results.csv` | `cc13ba87f911d482bacc1fca49b7045014259a2618b906352cc317419d95441d` |
| `outputs/independent_test_results.csv` | `1a7c418b87123dc5d804620317715f3e25db1171307a302c83ac9adb847f6730` |
| `outputs/independent_test_summary.csv` | `bcfc760b62ec6457ca5abaac49b9123df9736277d4962be48e03ac0734951efd` |
| `outputs/independent_test_final_objects.csv` | `7d36307c52ae7dbe9cb17e6506261c9ad06c4bd8535d142d6276a15c952b6de5` |
| `outputs/independent_test_final_errors.csv` | `2da9fff3e909417c8e46fd477ff548cf19d2b60a9f1ab3ad32f3669a855b8f39` |
| `outputs/independent_test_temporal_transitions.csv` | `a9bc50c371d0cabdeefc050fc2a47b4fed7b198ade04779feec47bd1d9cf8e4d` |
| `outputs/independent_test_temporal_summary.csv` | `3d7fefe6e4097e33db1ed3a94a593873f3925acbc93018b8b8107c0e4341fd8e` |
| `outputs/final_performance_by_group.csv` | `6ec1fdda10d70dbbd90b68a0a1aa731ed98c56e389be2209461480507be5c3e9` |
| `outputs/final_baseline_improvements.csv` | `49182b11079c1c1e4dd463701f74e75c237c3ad515bcb4e1d061e784a096c603` |
| `outputs/final_test_paired_comparison.csv` | `011377b399dcb85679d126c37be560bd6733cf5e26e7bcb9fef4e661d7bba895` |

### 13.9. Otomatik testler ve tekrar üretilebilirlik

Yeni test paketi: 67/67 başarılı (3.81 s). Tam regresyon: 618/618 başarılı (16.98 s). Önceki testlerden gelen 91 bilinen scikit-image/NumPy `DeprecationWarning` (84 + 7) devam etmektedir; yeni uyarı yoktur. `pip check` başarılıdır. On modülün check-only kontrolleri ve yukarıdaki 16 SHA-256 kontrolü başarılıdır. Testler arasında Git ancestry, hash bozulması, %50 marker eşik sınırı, birebir eşleştirme, instance korunması, blok sınırları, sonuç tutarlılığı ve görüntü okumadan ön kontrol bulunur.

Mevcut kayıtları doğrulama (yeni tahmin veya ham/referans görüntü okuması yok):

```bash
python -m src.candidate_registry --check-only
python -m src.candidate_development_replay --check-only
python -m src.candidate_validation_predictions --check-only
python -m src.candidate_validation_evaluation --check-only
python -m src.final_pipeline_selection --check-only
python -m src.test_prediction_generation --check-only
python -m src.independent_test_evaluation --check-only
python -m src.independent_test_error_analysis --check-only
python -m src.independent_test_temporal_analysis --check-only
python -m src.final_performance_comparison --check-only
python -m pytest tests/ -q
python -m pip check
```

Sabit tahminleri yeniden değerlendirme ve grafikleri üretme (Commit 12 erişim koşulları sağlanmalı; yeni segmentasyon yok):

```bash
python -m src.independent_test_evaluation
python -m src.independent_test_error_analysis
python -m src.independent_test_temporal_analysis
python -m src.final_performance_comparison
```

Mevcut sonuç CSV'leri farklı içerikle değiştirilmez. Grafikler tekrar üretilebilir. `test_prediction_generation` tam tahmin üretme komutu yeniden çalıştırılmamalıdır. Commit kapsamı: 4 kaynak modülü, 9 `outputs/` CSV'si, kökte 2 teslim CSV'si, 1 test dosyası ve README değişikliği (17 dosya).

### 13.10. Sonraki aşama — Teslim gereksinimleri

Algoritmik araştırma ve bağımsız test değerlendirmesi tamamlanmıştır. Sonraki aşamada orijinal ödev dokümanına göre gereksinim–uygulama–kanıt–teslim matrisi oluşturulacak, `experiments.csv` ve `validation_results.csv` teslim biçimleri, `main.ipynb`, bağımlılık/README talimatları, teknik rapor ve nihai teslim kapsamı denetlenecektir. Bu işlemler sabit algoritmayı, seçim kararını veya test tahminlerini değiştirmeyecektir.

## Commit 15 — Supplementary Experiments and Submission CSVs

### 15.1. Amaç ve deney protokolü

Commit 14 (`a064b86`) uygunluk denetiminde belirlenen iki zorunlu yöntem karşılaştırması (konvolüsyon temelli keskinleştirme ve sabit eşikleme) tamamlanmıştır. Bu deneyler bağımsız test değerlendirmesinden (`4d28f63`) sonra gerçekleştirilmiştir; ilk aday seçim sürecinin parçası değildir. Yalnızca Sequence 01 development grubundaki 10 sabit kare kullanılmıştır (seed 31426). Yeni validation veya test görüntüsü/referansı okunmamış, CP-004 seçimi ve kilitli tahminler değiştirilmemiştir.

Tamamlayıcı deney kayıtlarında `experiment_phase=post_test_supplementary_development` ve `eligible_for_final_selection=False` alanları yer alır. Sonradan yapılan bu deneylerin öğretim elemanı tarafından kabulü garanti edilmez; zamanlama açıkça raporlanmalıdır.

### 15.2. Tamamlayıcı yöntemler

Ortak sayım yaklaşımı 8-bağlı bileşen etiketlemesidir. BASELINE orijinal Otsu yöntemini kullanır. SH-001, ham uint8 görüntüye aşağıdaki konvolüsyon kernel'ini uygular, ardından aynı Otsu baseline ile sayım yapar:

```text
 0 -1  0
-1  5 -1
 0 -1  0
```

Konvolüsyon `scipy.ndimage.convolve`, int32 ara hesaplama, `mirror` sınır modu, [0,255] kırpma ve uint8 dönüşümüyle uygulanır. FT-001–004 ham görüntüde sırasıyla `I > 16`, `I > 32`, `I > 64`, `I > 128` maskelerini kullanır. Eşikler görüntüye göre değişmez. Eşiğe eşit piksel background kabul edilir.

Altı konfigürasyon × 10 development kare = 60 kayıt (10 tekrarlanan baseline kontrolü, 50 tamamlayıcı yöntem kaydı). Her konfigürasyon için 222 TRA referans gözlemi değerlendirilmiştir. Marker eşleşmesi, bir tahminin referans marker alanının %50'sinden fazlasını kapsaması ve birebir eşleştirme kuralına dayanır; gerçek hücre sınırı Dice metriği değildir.

| Yöntem | Tahmin toplamı | TP | FP | FN | MAE | RMSE | Micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 8294 | 100 | 8194 | 122 | 807.2 | 821.241864 | 0.023485 |
| SH-001 | 33803 | 20 | 33783 | 202 | 3358.1 | 3373.855347 | 0.001176 |
| FT-001 | 12018 | 163 | 11855 | 59 | 1179.6 | 1194.263288 | 0.026634 |
| FT-002 | 8183 | 100 | 8083 | 122 | 796.1 | 807.791743 | 0.023795 |
| FT-003 | 8717 | 20 | 8697 | 202 | 849.5 | 864.738515 | 0.004475 |
| FT-004 | 2989 | 0 | 2989 | 222 | 276.7 | 279.106610 | 0.000000 |

On baseline kontrolü tarihsel kayıtlarla eşleşmiştir. Keskinleştirme sonrası MAE artışı gürültünün güçlendirilmesiyle uyumludur; bu tek kernel deneyi bütün keskinleştirme yöntemlerinin başarısız olduğunu göstermez. FT-004 en düşük sayım MAE'sine rağmen hiçbir referansı eşleştirememiştir. T32'den T64'e geçişte tahmin toplamının artması, eşik yükseldikçe foreground alanı azalsa da bağlı bileşenlerin parçalanabileceğini gösterir. Tamamlayıcı yöntemler yeni nihai aday olarak kullanılmaz.

### 15.3. Bütünleşik deney envanteri (`experiments.csv`)

Kök dizindeki `experiments.csv`, mevcut development deney CSV'lerinden deterministik biçimde üretilir. Bir satır bir kaynak-yerel konfigürasyon kaydıdır; benzersiz algoritma veya bağımsız deney sayısı değildir. 40 sütun; yöntem, parametre JSON'u, kapsam, sayım/marker metrikleri, süre ölçüm kapsamı, seçim uygunluğu ve kaynak dosya/hash alanlarını içerir. Ölçülmemiş değerler boş kalır. Aşama süreleri tam pipeline sürelerinden ayrı tutulur.

| Kayıt türü | Adet |
|---|---:|
| baseline | 1 |
| control | 386 |
| controlled_experiment | 4862 |
| repeated_control | 461 |
| pilot_subset | 124 |
| diagnostic_replay | 6 |
| sensitivity_only | 2 |
| candidate_replay | 4 |
| supplementary | 5 |
| oracle_non_deployable | 10 |
| Toplam | 5861 |

18 deney ailesindeki 5851 konfigürasyon kaydına 10 retrospektif oracle kaydı eklenmiştir. Toplam 57618 kaynak kare kaydı, 100 oracle kaydını da kapsar; yeni segmentasyon sayısı olarak yorumlanmaz. Durum dağılımı: 5823 complete, 28 partial_abstention, 10 retrospective_only. Kısmi konfigürasyonlarda toplam 84 uygulanamayan kare kapsam dışında tutulur. Pilot çalışmalar iki development karesiyle sınırlıdır. Yalnızca dört tarihsel aday replay kaydı nihai seçim kapsamını temsil eder; oracle sonuçları deploy edilebilir yöntem değildir.

### 15.4. Validation teslim dosyası (`validation_results.csv`)

Kök dizindeki 44 sütunlu dosyada dört adayın sabitlenmiş sonuçları, konfigürasyonları, beş kareye ait ayrıntılar (JSON), 60 zaman ölçümünün özeti, seçim protokolü ve kaynak hash'leri bulunur. Kaynak `outputs/candidate_validation_results.csv` (20 kayıt) ve `outputs/candidate_validation_summary.csv` korunur. Yeniden tahmin veya yeniden seçim yapılmaz.

| Sıra | Aday | MAE | RMSE | Ortalama ms | Micro F1 | Seçim |
|---:|---|---:|---:|---:|---:|---|
| 1 | CP-004 | 1.0 | 1.612452 | 357.580300 | 0.952790 | lowest_validation_mae |
| 2 | CP-001 | 1.2 | 1.549193 | 166.599811 | 0.939130 | higher_validation_mae |
| 3 | CP-003 | 1.4 | 1.483240 | 187.516239 | 0.960000 | higher_validation_mae |
| 4 | CP-002 | 1.8 | 1.949359 | 132.657147 | 0.950673 | higher_validation_mae |

CP-004 en düşük validation MAE nedeniyle seçilmiştir; CP-003'ün daha yüksek F1 ve daha düşük RMSE değerleri seçim kuralını değiştirmez.

### 15.5. Kaynaklar, çıktılar ve bütünlük

| Dosya | Görev |
|---|---|
| `src/supplementary_method_experiments.py` | Development kapsam koruması, keskinleştirme ve sabit eşikleme |
| `src/export_experiments.py` | Kaynak deney tablolarından teslim indeksi |
| `src/export_validation_results.py` | Sabit validation kayıtlarından teslim özeti |
| `tests/test_submission_exports.py` | 49 otomatik test |
| `outputs/supplementary_method_results.csv` | 60 kare-konfigürasyon kaydı |
| `outputs/supplementary_method_summary.csv` | 6 konfigürasyon özeti |
| `experiments.csv` | 5861 × 40 deney indeksi |
| `validation_results.csv` | 4 × 44 aday özeti |
| `assignment_compliance_matrix.md` | Revizyon 3; 65 gereksinim, adım 1–4 kanıtları |

Yerelde üretilen `outputs/figures/supplementary_methods/t011_method_comparison.png` ve `supplementary_summary.png` Git dışında tutulur.

| Dosya | SHA-256 |
|---|---|
| `experiments.csv` | `071be864b8ee3dc428ed52ece89027feb2746754b74603eccb97b09d404db446` |
| `validation_results.csv` | `05a08c95f4693d1842bdc299690bb07cf82fa98f461b6728035d104e530df452` |
| `outputs/supplementary_method_results.csv` | `661127aa8693db47c8e0d53bf056e59d4fce5584a701514c183f28c51872c40d` |
| `outputs/supplementary_method_summary.csv` | `2af534c3a428447034617e959e1ae6959f1ff4ecf55be1d145e993dad3d0f7b7` |
| `assignment_compliance_matrix.md` | `664770857bbe133b281273cf4e77d983c355af1ac732c4a44a4fecaed353f01f` |
| `tests/test_submission_exports.py` | `efe99b6eaa9d01fb31505e8a157e41befb4890b49889e2633c335fc156baa70a` |

### 15.6. Doğrulama ve yeniden üretilebilirlik

Yerel ortamda 49 yeni testin tamamı (6.00 s) ve tam 667 test (23.12 s) başarılıdır. 91 bilinen scikit-image/NumPy deprecation uyarısı önceki paketlerden gelir; yeni uyarı yoktur. `pip check` başarılıdır. Altı modülün ön kontrolü ve altı yeni dosyanın hash kontrolü başarılıdır. Kilitli algoritma, tahmin ve test değerlendirme dosyaları ilgili tarihsel commit'lerle karşılaştırılmış ve değişiklik görülmemiştir. Bu doğrulamalar yerel terminal kayıtlarına dayanır; temiz platformlar arası kurulum henüz yapılmamıştır.

```bash
python -m src.supplementary_method_experiments --smoke
python -m src.supplementary_method_experiments --check-only
python -m src.export_experiments --check-only
python -m src.export_validation_results --check-only
python -m src.final_pipeline_selection --check-only
python -m src.test_prediction_generation --check-only
python -m src.final_performance_comparison --check-only
python -m pytest tests/ -q
python -m pip check
```

Teslim CSV'lerinin eksik olması durumunda mevcut kaynak kayıtlarından `python -m src.export_experiments` ve `python -m src.export_validation_results` ile aynı içerik oluşturulabilir. Bu modüller mevcut farklı içeriğin üzerine yazmayı reddeder. Tamamlayıcı deneylerin süreleri ortama bağlıdır; hash ile sabitlenen orijinal CSV'leri silip yeniden üretmek teslim doğrulaması değildir. `supplementary_method_experiments` tam deney komutu mevcut CSV'ler varsa yeniden üretimi reddeder. Kilitli tahmin üretimi yeniden çalıştırılmaz.

### 15.7. Uygunluk matrisi ve kalan teslim işleri

Revizyon 3, REQ-014, REQ-015, DEL-05 ve DEL-06 maddelerini KANITLI olarak günceller: 30 KANITLI, 18 RAPOR, 8 AÇIK, 7 DOĞRULA, 2 SAPMA (65 kontrol). Matris adım 4 ve ön test durumunun tarihsel kaydıdır; bu README bölümü 49/49 ve 667/667 yerel sonuçlarıyla adım 5 doğrulamasını tamamlar. Bu sayıların hiçbiri ödev puanı değildir. `test_predictions_locked.csv` dosyasının adı Commit 13'te eklenmiş, içeriği Commit 12'de manifest olarak sabitlenmiştir; biçimsel sapma korunur. Türetilmiş NPZ haritalarının ve test sonrası tamamlayıcı deneylerin öğretim elemanı tarafından kabulü garanti edilmez.

Kalan işler: `main.ipynb`, bütünleşik çalışma talimatları ve temiz kurulum; 6–8 sayfalık teknik rapor, zorunlu tablolar/şekiller ve kaynakça; nihai teslim denetimi. Bunlar sabit CP-004'ü ve test sonuçlarını değiştirmeyecektir. Commit 15 kapsamı: 3 kaynak modülü, 2 deney CSV'si, 2 kök teslim CSV'si, 1 test dosyası, uygunluk matrisi ve README (10 dosya).

## Commit 16 — Jupyter Notebook ve tekrar üretilebilirlik

### 16.1. Güncel çalışma başlangıcı

Bu bölüm, tamamlanmış araştırmanın güncel kullanım talimatıdır. Önceki commit bölümlerinde yer alan geliştirme komutları tarihsel araştırma kaydıdır; mevcut teslim deposunda tüm deneyleri veya tahminleri baştan çalıştırmak gerekmez. Nihai yöntem CP-004, seed 31426, development/validation/test ayrımı ve bağımsız test sonuçları değiştirilmez.

Veri seti: Cell Tracking Challenge Fluo-N2DH-GOWT1, eğitim arşivi (01, 01_GT, 02, 02_GT). Resmî indirme sayfası: https://celltrackingchallenge.net/2d-datasets/. Veri seti ve referansları repository'ye eklenmez. Veri setini kullanan çalışma için arşivi `data/Fluo-N2DH-GOWT1/` altında, bu dört klasör doğrudan görülecek şekilde açın. Varsayılan notebook incelemesi arşiv olmadan mevcut CSV/JSON dosyalarını kullanır. Git geçmişi gerektiren doğrulamalar için tam Git clone ve ilgili `origin/main` referansı gerekir; ZIP indirmesi tek başına yeterli değildir.

### 16.2. Kurulum profilleri

Referans yorumlayıcı CPython 3.14.6'dır. `requirements.txt` tarihsel macOS ortamının tam sürüm dökümüdür ve değiştirilmemiştir. `requirements-portable.txt` 17 temel bağımlılığı aynı sürümlerde sabitler; dolaylı bağımlılıkları hedef ortama göre çözer. Bu ikinci dosya tam transitif lock değildir. Temiz kurulum macOS'ta doğrulandı; Windows/Linux için kurulum ve sayısal eşdeğerlik henüz sınanmadı. LZW TIFF desteği için `imagecodecs` dahil edilmiştir.

Proje kök dizininde (macOS/Linux shell):

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-portable.txt
python -m pip check
python -m ipykernel install --sys-prefix --name ctc-project --display-name "CTC Project"
```

İlk komutun Python 3.14.6 göstermesi beklenir; başka sürüm kullanılırsa aynı sonuçlar garanti edilmez. Var olan araştırma ortamını değiştirmek yerine gerektiğinde ayrı sanal ortam kullanın. Tam tarihsel ortamı kurmak isterseniz uygun platformda `requirements.txt` profilini seçin; iki profili aynı ortamda ardışık olarak kurmanız gerekmez.

### 16.3. Ana notebook — iki çalışma modu

`main.ipynb`, 19 bölüm, 39 hücre (19 kod hücresi) içerir. GitHub sürümünde execution count ve hücre çıktıları temizdir; gömülü veri görüntüsü veya attachment bulunmaz. Varsayılan mod kayıtlı sonuçları okur, kritik SHA-256 değerlerini denetler, tabloları ve grafikleri hesaplar; yeni tahmin veya görüntü okuma yapmaz. Development örneği açıkça etkinleştirilirse yalnızca Sequence 01 t011 ham görüntüsünde gerçek CP-004 çalıştırılır, tarihsel instance hash'i doğrulanır; TRA ve validation/test görüntüsü okunmaz.

Etkileşimli çalışma için proje kökünden `jupyter notebook main.ipynb` açın, CTC Project kernel'ini seçin ve Run All kullanın. Development örneği için Jupyter'i `RUN_DEVELOPMENT_EXAMPLE=1 jupyter notebook main.ipynb` ile başlatın. Kaynak notebook'u çıktı gömerek Git'e kaydetmeyin; çalıştırılmış özel kopyayı repository dışında tutun.

Otomatik yürütme (çıktılar geçici dizinde):

```bash
NOTEBOOK_CHECK_DIR=$(mktemp -d)
RUN_DEVELOPMENT_EXAMPLE=0 python -m nbconvert --to notebook --execute main.ipynb --ExecutePreprocessor.kernel_name=ctc-project --ExecutePreprocessor.timeout=600 --output main.executed.ipynb --output-dir "$NOTEBOOK_CHECK_DIR"
RUN_DEVELOPMENT_EXAMPLE=1 python -m nbconvert --to notebook --execute main.ipynb --ExecutePreprocessor.kernel_name=ctc-project --ExecutePreprocessor.timeout=600 --output main.development.executed.ipynb --output-dir "$NOTEBOOK_CHECK_DIR"
```

İkinci komut için veri seti gereklidir. Her notebook'ta 19/19 kod hücresi ve sıfır yürütme hatası beklenir. Gömülü görüntüleri içeren özel kopya GitHub'a yüklenmez.

### 16.4. Teslim sürümünde önerilen doğrulama sırası

Aşağıdaki komutlar mevcut kayıtları doğrular. Tam otomatik test paketi veri seti ve Git geçmişi gerektirir. Check-only komutları ham görüntü veya referans okumadan mevcut dosyaları denetler; eksik kayıtları otomatik üretmez.

```bash
python -m src.candidate_registry --check-only
python -m src.candidate_development_replay --check-only
python -m src.candidate_validation_predictions --check-only
python -m src.candidate_validation_evaluation --check-only
python -m src.final_pipeline_selection --check-only
python -m src.test_prediction_generation --check-only
python -m src.independent_test_evaluation --check-only
python -m src.independent_test_error_analysis --check-only
python -m src.independent_test_temporal_analysis --check-only
python -m src.final_performance_comparison --check-only
python -m src.supplementary_method_experiments --check-only
python -m src.export_experiments --check-only
python -m src.export_validation_results --check-only
python -m src.final_pipeline_visualization --check-only
python -m pytest tests/ -q
python -m pip check
```

Notebook çalıştırmadan önce bu kontrolleri yapmak, mevcut deney ve test kayıtlarının değiştirilmediğini doğrular. Veri seti olmayan inceleme için yalnızca varsayılan notebook modu kullanılabilir. Özel ara aşama görselini üretmek için veri seti yerleştirildikten sonra:

```bash
python -m src.final_pipeline_visualization --preflight
python -m src.final_pipeline_visualization
```

Çıktı `outputs/figures/final_pipeline/t011_final_pipeline_stages.png` (12 panel); Git ignore kontrolü modül tarafından yapılır. Örnek t011 sonucunda 23 instance, 57787 foreground piksel ve sıfır fallback beklenir. Label SHA-256: `4843d24c9fa52899ab19efdf8e76a5acb48f9d79a7548329bbdeb2fc94f34fb7`.

### 16.5. Tarihsel araştırma sırası ve yeniden üretme sınırı

Bu tablo normatif işlem sırasını ve kod giriş noktalarını gösterir. Önceki README commit bölümlerindeki parametre/komut ayrıntıları geçerlidir. Tarihsel deneylerin tam yeniden üretimi ayrı bir çalışma kopyasında ilgili commit ve veri erişim protokolüne göre yapılmalıdır. Aşağıdaki modül isimleri tümünü mevcut teslim ağacında arka arkaya çalıştırma talimatı değildir; bazı modüller mevcut kayıtların üzerine yazmayı reddeder veya tarihsel Git kapısı gerektirir.

| Aşama | Kaynak modüller / kayıtlar | Tarihsel commit |
|---|---|---|
| Veri keşfi ve envanter | `dataset`, `inventory` | `53eb051` |
| Deterministik seçim | `selection` | `56c0717` |
| Dev/val referansları | `ground_truth`, `reference_statistics` | `539a45e` |
| Baseline | `baseline_experiment`, `baseline_visualization` | `3a16dc1` |
| Yoğunluk dönüşümleri | `transformation_experiment`, `transformation_analysis` | `a1f45d6` |
| Filtre ve işlem sırası | `filter_experiment`, `filter_order_experiment`, `filter_order_analysis` | `8784e6f` |
| Adaptif eşik ve recovery | `threshold_mask_experiment`, `dual_threshold_grid`, `dual_threshold_recovery_grid`, `dual_threshold_analysis` | `a1cd0fe` |
| Morfoloji ve geometri | `morphology_geometry_experiment`, `morphology_geometry_analysis` | `a6b9467` |
| Nesne analizi ve düzeltmeler | `pipeline_error_trace`, `adaptive_watershed`, `low_contrast_recovery`, `boundary_object_analysis`, `annular_recovery`, `targeted_correction_comparison`, `targeted_correction_analysis` | `ab1d637` |
| Aday, validation ve seçim kilidi | `candidate_registry`, `candidate_development_replay`, `candidate_validation_predictions`, `candidate_validation_evaluation`, `final_pipeline_selection` | `a516c43` |
| Referanslardan bağımsız test tahmini kilidi | `test_prediction_generation` | `1d7f881` |
| Test değerlendirmesi, hata, temporal ve karşılaştırma | `independent_test_evaluation`, `independent_test_error_analysis`, `independent_test_temporal_analysis`, `final_performance_comparison` | `4d28f63` |
| Test sonrası tamamlayıcı dev deneyleri ve teslim CSV'leri | `supplementary_method_experiments`, `export_experiments`, `export_validation_results` | `dd261a9` |

Kilitli tahmin üretimini mevcut teslim ağacında yeniden başlatmayın. `test_prediction_generation` üretim modu tarihsel freeze HEAD, temiz ağaç ve kaynak bütünlüğü gerektirir. Bu aşamanın gerçekten yeniden oluşturulması ayrı tarihsel deney protokolü gerektirir; mevcut test sonuçlarıyla yeni seçim yapılmaz. `test_predictions_locked.csv` adı Commit 13'te, aynı içerik manifest olarak Commit 12'de sabitlenmiştir. Bilinen isim sapması korunur. Test sonrası tamamlayıcı deneyler aday seçimine dahil değildir.

### 16.6. Nihai yöntem ve çıktı haritası

CP-004: NLM h=12 → log k=255 → TH-004 adaptif çift eşik (Otsu yüksek, 0,75 düşük oran) → hysteresis → WR-002 → MO-003 erozyon (r=4) → GF-005 adaptif geometri → WS-007 recovery-guided watershed → AR-012 annular recovery. Parametrelerin bağlayıcı kaydı `final_pipeline.json` ve `candidate_registry.json` dosyalarıdır. Validation MAE 1,00, bağımsız test MAE 0,933333 ve marker micro F1 0,981221. Marker eşleştirme tam hücre sınırı segmentasyon metriği veya resmi CTC SEG/TRA skoru değildir.

| Çıktı | İçerik |
|---|---|
| `selected_frames.csv` | Seed ve sabit 30 görüntü seçimi |
| `experiments.csv` | 5861 konfigürasyon/retrospektif kayıt, 40 sütun; pilot, tekrar, oracle ve kısmi uygulama ayrı |
| `validation_results.csv` | 4 aday, 44 sütun, sıralama ve kare ayrıntıları |
| `final_pipeline.json` | Dondurulmuş nihai konfigürasyon ve kaynak hash'leri |
| `test_predictions_locked.csv` | 30 tahmin kaydı, tarihsel manifestin birebir kopyası |
| `test_results.csv` | 15 test karesi, referans, baseline ve final sayım/hata karşılaştırması |
| `outputs/*_results.csv`, `*_summary.csv` | Ayrıntılı deney ve değerlendirme tabloları |
| `outputs/validation_predictions/`, `outputs/test_predictions/` | Tahmin manifestleri, zamanlamalar ve türetilmiş instance haritaları; orijinal/GT kopyası değildir. NPZ kabulü öğretim elemanından doğrulanmalıdır. |
| `outputs/figures/` | Yerel veri görselleri, histogramlar, karşılaştırmalar, hata montajları ve üç temporal blok grafiği; Git dışında tutulur. Üretici modüller önceki README bölümlerinde listelenir. |
| `main.ipynb` | Araştırma incelemesi ve isteğe bağlı tek development örneği |

Eksik teslim CSV'leri, kaynak kayıtları mevcut ve hash kontrolleri başarılı ise `python -m src.export_experiments` ve `python -m src.export_validation_results` ile aynı içerikte üretilebilir. Zaman ölçümleri donanıma bağlıdır; mevcut sabit kayıtlar değiştirilmez.

### 16.7. Doğrulama kanıtı ve kalan işler

Yerel terminal kayıtları: 27 yeni test (18 uyarı, 2,23 s); orijinal ortam 694/694 (109 uyarı, 24,47 s); temiz macOS ortamı 694/694 (109 uyarı, 34,93 s); iki ortamda pip check PASS; 17 bağımlılık sürümü ve import PASS. 109 uyarının tümü scikit-image grayreconstruct/NumPy deprecation uyarısıdır; önceki 91 uyarıya gerçek pipeline testlerinden 18 uyarı eklenmiştir. Her iki ortamda her iki notebook modu 19/19 hücre, sıfır hata; temiz kernel ayrı Python yorumlayıcısına bağlanmıştır. CP-004 t011 ara aşama ölçümleri ve nihai label hash'i birebir eşleşmiştir. Son Git diff kontrollerinde dondurulmuş algoritma, tahmin paketi ve orijinal requirements değişmemiştir.

Bu kanıt aynı macOS bilgisayarında iki bağımsız Python ortamını ve örnek CP-004 çıktısını kapsar. Bütün tarihsel grid deneyleri temiz ortamda baştan çalıştırılmadı; Windows/Linux testi ve öğretim elemanının depo erişimi henüz doğrulanmadı. Teknik PDF, zorunlu tablo/şekiller ve kaynakça Commit 17; nihai teslim denetimi Commit 18 kapsamındadır. Veri görüntüleri içeren rapor ve çalıştırılmış notebook çıktıları özel teslim içindir, GitHub'a yüklenmez.

## Commit 17 — Akademik teknik rapor ve kaynak doğrulaması

Veri kaynağı: CTC Fluo-N2DH-GOWT1 v1 eğitim arşivi, https://doi.org/10.5281/zenodo.15608211; katalog https://celltrackingchallenge.net/2d-datasets/. Arşiv MD5 `ac11ba7b39fddcaf27fc1998eaa5f76c` resmi kayıtla eşleşmiştir. CC BY 4.0 lisansına rağmen ödev §18.5 daha sıkı paylaşım koşulu getirir. Projenin bağımsız test alt kümesi CTC'nin resmi yarışma test kümesi değildir.

Özel teslim PDF'si `Hakan_Arik_Goruntu_Isleme_Rapor.pdf`: 8 ana metin + 1 kaynakça + 8 ek = 17 sayfa; 5 tablo, 6 numaralı şekil, 9 tartışma sorusu ve 19 kaynak. SHA-256 `588711e6afa849b13873e6b4621630132ea0315fd100c48fbbb8a5b6d0349c32`. PDF, DOCX, mikroskopi görselleri, arşivler ve çalıştırılmış özel Notebook kopyaları GitHub'a eklenmez.

Yüklenen tam seçim CSV'si 30×6 ve deney indeksi 5861×40 tarihsel hash'lerle eşleşmiştir. Tablo 1 30/30 kare ve Tablo 2 28/28 MAE satırı doğrulanmıştır. 57618 kaynak kare kaydı (100 oracle kaydı dahil) bağımsız algoritma veya örnek sayısı değildir. Validation/test metrikleri sabit kayıtlarla karşılaştırılmıştır. Şekil 4 gerçek dondurulmuş kaynaklarla üretilen t011 PNG'sidir: 23 instance, 57787 piksel, sıfır fallback; tarihsel label hash PASS.

CP-004 test MAE 0,9333, RMSE 1,1547, bias +0,6667, tam sayım 4/15, marker micro F1 0,981221 (418 TP, 13 FP, 3 FN). Baseline MAE 1920,7333; azalma %99,9514. Süre 376,794 ms ve 2,241 ms; marker F1 resmi CTC DET/SEG/TRA veya tam piksel segmentasyon skoru değildir.

Commit 16 `5bba6dc`: 694 test, iki macOS ortamı ve iki Notebook modu PASS. Commit 17 yalnız README ve uygunluk matrisi Revizyon 5 güncellemesidir. Kilitli araştırma dosyaları değişmez. Biçimsel isim sapması, test sonrası tamamlayıcı deneylerin kabulü, NPZ paylaşımının §18.5 kapsamındaki kabulü ve diğer platformların doğrulanmamış olması açıkça belgelenir. Öğretim elemanının GitHub erişimi ve ders teslimi öğrenci tarafından tamamlanır. Commit 18 nihai denetim için ayrılmıştır.

## Commit 18 — Nihai teslim denetimi

Commit 17 `dfa095e` main/origin/main senkron ve çalışma ağacı temizken salt okunur yerel denetim tamamlandı: `AUTOMATED AUDIT: PASS | failures: 0`. 13 kritik dosyanın çalışma ağacı ve HEAD SHA-256 değerleri, 5 tarihsel baseline diff'i, 39 hücreli notebook (19 kod, gömülü çıktı/attachment yok), README'nin §18.3 kapsamındaki sekiz içerik maddesi ve 59 modül giriş noktası doğrulandı. HEAD ve erişilebilir yerel ref geçmişinde 256 benzersiz yol, 0 görüntü/arşiv/belge adayı ve 50 türetilmiş NPZ (20 validation, 30 test) bulundu. Yol taraması dosya içeriklerinin eksiksiz denetimi değildir.

Nihai özel PDF `Hakan_Arik_Goruntu_Isleme_Rapor.pdf` SHA-256: `588711e6afa849b13873e6b4621630132ea0315fd100c48fbbb8a5b6d0349c32`. PDF'nin orijinal baytları ZIP ile aktarılmış ve yerel hash doğrulanmıştır. PDF ve görüntü içeren özel çalışma dosyaları GitHub'a eklenmez. Ders teslimine PDF ve depo bağlantısı eklenir; çalışma talimatları §16'da, altı kök CSV/JSON ve notebook repo kökündedir.

694 otomatik test iki ayrı macOS Python 3.14.6 ortamında başarılıdır; 109 bilinen scikit-image/NumPy uyarısı vardır. Tarihsel gridlerin tamamı sıfırdan yeniden yürütülmemiş, Windows/Linux uyumluluğu sınanmamıştır. `assignment_compliance_matrix.md` Revizyon 6: 59 KANITLI, 4 DOĞRULA, 2 SAPMA (65 kontrol; ödev notu değildir). Kalan doğrulamalar bireysel çalışma/yapay zeka kullanımı kuralları, tam tarihsel yeniden yürütme, türetilmiş NPZ paylaşımı ve öğretim elemanının GitHub erişimidir. Araştırma sürecinde yapay zeka desteği kullanılmıştır; dersin ilgili kuralları öğrenci tarafından kontrol edilmelidir. Önceden belgelenen dosya adı sapması ve test sonrası tamamlayıcı deneylerin kabul belirsizliği korunur. Öğretim elemanı erişimi ve gerçek ders teslimi otomatik denetimle onaylanmış değildir.

Commit 18 kapsamı yalnız README ve uygunluk matrisi güncellemesidir; kilitlenmiş kaynak, tahmin, deney ve test sonuçları değiştirilmez.
