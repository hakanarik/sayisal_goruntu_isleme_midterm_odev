# Ödev gereksinimleri – uygulama – kanıt – teslim matrisi

**Proje:** Klasik görüntü işleme yöntemleriyle mikroskobik görüntülerde hücre segmentasyonu, sayımı ve zamansal analizi
**Denetim tarihi:** 7 Aralık 2026
**Denetim baseline'ı:** `4d28f63` (Commit 13); algoritma kilidi `a516c43`; tahmin kilidi `1d7f881`
**Normatif kaynak:** `Goruntu_Isleme_Yuksek_Lisans_Midterm_Odevi.docx`, Bölüm 1–21.
**Kapsam:** Orijinal ödev metni, paylaşılan deney CSV'leri, mevcut kaynak modülleri, görseller ve yerel terminal kayıtları. Commit 14 yerel dosya envanteri, anahtar sözcük taraması, requirements içeriği ve README başlangıcı incelendi. Commit 18: tam README metni incelendi; yerel Git envanteri, iki macOS ortamı ve kritik hash kontrolleri öğrencinin terminal kayıtlarıyla doğrulandı. Bu ortamda tam fiziksel Git deposu bağımsız olarak yeniden yürütülmedi; bu belge öğretim elemanının kabul onayı değildir.
**Revizyon:** 6 — Commit 17 kapanışı ve Commit 18 nihai otomatik denetimi; son commit/push ve ders teslimi bekliyor.

## Durum anahtarı

- **KANITLI:** Uygulama ve deney kanıtı mevcut; raporda sunulması yine gerekebilir.
- **AÇIK:** Zorunlu gereksinim için teslim materyali veya deney eksik; kapatılmalıdır.
- **DOĞRULA:** Mevcut kanıt yetersiz; yerel depo veya dosya içeriği kontrol edilmelidir.
- **SAPMA:** Gereksinimden bilinen ayrım; geriye dönük gizleme veya Git geçmişini yeniden yazma yapılmamalıdır.
- **RAPOR:** Uygulama kanıtı mevcut, ancak zorunlu rapor metni/tablosu/şekli henüz hazırlanmadı.

Dosya adları proje köküne göre yazılmıştır. Deney CSV'leri `outputs/` altındadır; görsellerin Git dışında üretilmesi amaçlanmıştır. Bu belge bir denetim kaydıdır; hocanın vereceği notu öngörmez.

**Revizyon 6 durum dağılımı:** 59 KANITLI, 0 RAPOR, 0 AÇIK, 4 DOĞRULA, 2 SAPMA; toplam 65. Bu sayılar teslim notu değildir.

## A. Araştırma, deneyler ve bilimsel protokol

| ID | Ödev maddesi | Gereksinim | Uygulama / kanıt | Durum | Kapatma ölçütü |
|---|---|---|---|---|---|
| REQ-001 | 1, 20.2–3 | Klasik görüntü işleme; pretrained/DL yok | CP-004; `final_pipeline.json`, `src/candidate_pipeline.py`, kaynak kayıtları | KANITLI | Rapor yöntem bölümünde klasik algoritmalar açıklanır. |
| REQ-002 | 2.1–2 | CTC Fluo-N2DH-GOWT1 eğitim arşivi, iki sekans | Arşiv ve `outputs/dataset_inventory.csv`: 184 görüntü, 92+92 | KANITLI | Resmî kaynak ve eğitim/test arşivi ayrımı raporda belirtilir. |
| REQ-003 | 2.3–5 | Boyut, dtype, yoğunluk/histogram, morfoloji ve güçlükler | Inventory: 1024×1024 uint8; histogram ve development görselleri; nesne hata analizi | KANITLI | Rapor veri tanımı, temsilî histogram ve güçlük açıklaması. |
| REQ-004 | 3 | Seed = son 5 hane + 2026 | 29400 + 2026 = 31426; `selected_frames.csv` hash'i | KANITLI | Seed ve seçim yöntemi Tablo 1'de gösterilir. |
| REQ-005 | 3.1–6 | 10 dev, 5 val, 15 test; ayrık gruplar ve bloklar | Dev: 11,12,15,43,46,53,54,55,59,61; val: 21,24,31,71,90; test: 8–12,59–63,71–75. Commit `56c0717`; `src/selection.py` | KANITLI | Yerel deterministik yeniden seçim, minimum boşluk ve tekrar prosedürü kontrolü. |
| REQ-006 | 3.7 | Dosya adı, kare, grup, seed; seçim önceden sabit | `selected_frames.csv`; commit `56c0717` öncesi deney yok; SHA-256 `8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a` | KANITLI | Teslim dosyası değişmeden kalır. |
| REQ-007 | 4.1–3 | TRA pozitif benzersiz ID sayımı | Dev 222, val 114, test 421 gözlem; replay/validation/test CSV'leri; `539a45e` | KANITLI | Biyolojik benzersiz hücre sayısı değil, kare bazlı gözlem olduğu açıklanır. |
| REQ-008 | 4.4–5 | Belirsiz anotasyonlar ve görsel kontrol | Dev/val referans görselleri; `independent_test_final_errors.csv`, 16 hata | KANITLI | Anotasyon eksikliği kesinleştirilmeden belirsizlik tartışılır. |
| REQ-009 | 4, 12, 20.6–8 | Test referansları tahmin kilidinden sonra; test ile ayarlama yok | `a516c43` → `1d7f881` → `4d28f63`, hash'ler ve erişim kapısı; `manifest.csv` | KANITLI | Test tahminleri/algoritma değişmez; isim sapması REQ-029'da. |
| REQ-010 | 5 | Gri görüntü, Otsu, CCL, sayım ve görsel | Orijinal baseline `3a16dc1`; dev MAE 807,2; testte aynı yöntem; 15 test görseli | KANITLI | Baseline yeniden tanımlanmaz; rapor yöntem ve şekiller. |
| REQ-011 | 6 | En az 3 yoğunluk konfigürasyonu, identity dahil | `transformation_combined_analysis.csv`: 13 konfigürasyon × 10 kare; gamma, log, stretch, HE, CLAHE, negative, identity | KANITLI | Tablo 2 ve Şekil 2; yöntem ve parametre gerekçesi. Histogram matching isteğe bağlı, zorunlu değil. |
| REQ-012 | 6.1–4 | Önce/sonra, histogramlar, segmentasyon etkisi | `t011_transformations`, histogram/preprocessing görselleri, transformation CSV'leri | KANITLI | Aynı dev görüntüsünde karşılaştırma; yöntem parametreleri başlıklarda. Her deneyin kayıtları erişilebilir. |
| REQ-013 | 7.1–2, 7.4 | Gaussian ≥2 kernel, median/alternatif, identity | `filter_segmentation_summary.csv`: 16 konfigürasyon; Gaussian 3/5/9, median 3/5/9, mean, bilateral, NLM | KANITLI | Kernel ve kenar/gürültü etkisini Tablo 2 ve tartışmada sun. |
| REQ-014 | 7.3 | Konvolüsyon temelli en az bir keskinleştirme | SH-001, 3×3 Laplacian tabanlı kernel; signed int32, mirror, clip; 10 dev kare, MAE 3358,1, F1 0,001176; `src/supplementary_method_experiments.py`, `outputs/supplementary_method_results.csv` ve özet/görseller | KANITLI | Test sonrası tamamlayıcı deney olarak raporla; final seçimine dahil edilmedi. Öğretim elemanının zamanlama kabulü garanti değildir. |
| REQ-015 | 8.1 | Sabit eşikleme (fixed thresholding) | FT-001–004, ham uint8 üzerinde I > 16/32/64/128; 8-bağlı bileşen sayımı; her biri 10 dev kare; `outputs/supplementary_method_results.csv` ve özet | KANITLI | Test sonrası tamamlayıcı deney olarak raporla; T128 MAE 276,7 fakat F1=0. Final seçimi değişmedi. |
| REQ-016 | 8.2–3 | Otsu, adaptif/diğer klasik yöntem, ≥3 konfigürasyon | Otsu, multi-Otsu, otsu_ratio, Li-Otsu, percentiles, background statistics, nested Otsu, hysteresis, watershed; `threshold_mask_summary.csv` | KANITLI | Adaptif global çift eşik, yerel adaptif eşik olarak yanlış tanımlanmaz. REQ-015 ayrı zorunluluktur. |
| REQ-017 | 9 | Erosion, dilation, opening, closing, ≥2 boyut ve sıralar | `src/morphology.py` MO-001–012; r=1,2,4; MO-014/015 opening-closing/closing-opening; `morphology_geometry_summary.csv` | KANITLI | Temsilî morfoloji sonuçları ve sıra/kernel etkisi. |
| REQ-018 | 9 | Temas eden hücrelerin ayrıştırılması | WS-007; `adaptive_watershed_results.csv`, `adaptive_watershed_parent_decisions.csv`; dört ek dev TP | KANITLI | Watershed çalışma mantığı ve örnek dev çıktısı. |
| REQ-019 | 10.1–5 | ≥10 kontrollü konfigürasyon, ≥3 tam pipeline, tüm dev kareleri, parametre/sıra | 388 filtre-dönüşüm zinciri; 1.436 eksiksiz morfoloji/geometri kombinasyonu; dört CP × 10 replay; registry ve CSV'ler | KANITLI | `experiments.csv` teslim indeksi hazır; en az 10 temsilî deney tablosu hazırlanacak. Abstention içeren deneyler tam uygulanmış gibi gösterilmez. |
| REQ-020 | 10.6 | Tüm dev görüntülerini görsel inceleme, temsilî rapor | İki development montajı incelendi; 10/10 kare mevcut; t011 rapor Şekil 2–4. | KANITLI | Görsel denetim, tam piksel segmentasyon doğrulaması değildir. |
| REQ-021 | 11 | ≥3 aday × 5 validation, MAE/RMSE/süre | Dört aday × 5 kare, 20 tahmin, 60 zaman ölçümü; `candidate_validation_results.csv`, `candidate_validation_summary.csv` | KANITLI | Kökte `validation_results.csv` hazır; Tablo 3 hazırlanacak. |
| REQ-022 | 11 | En düşük MAE ile seçim; eşitlikte RMSE/süre/karmaşıklık | CP-004 MAE 1,00; CP-001 1,20; CP-003 1,40; CP-002 1,80; `final_pipeline.json`, `a516c43` | KANITLI | CP-003 F1 lideri olsa da MAE kuralı değişmez. |
| REQ-023 | 12.1–4 | Nihai parametreler ve baseline sabit; 15×2 tahmin | `final_pipeline.json`, 53 kaynak hash'i, `outputs/test_predictions/` 33 dosya ve `1d7f881` | KANITLI | Parametrelerin tamamı ID'lerle sınırlı bırakılmadan rapor/eklerde açılır. |
| REQ-024 | 13 | 15 test karesinin zorunlu MAE, RMSE, bias, exact-count, süre | `test_results.csv`, `independent_test_summary.csv`; MAE 0,9333, RMSE 1,1547, bias +0,6667, exact %26,67, süre 376,794 ms | KANITLI | Tablo 4 ve 5; marker F1 destekleyici metrik. |
| REQ-025 | 14 | Üç ayrı blok, üç seri aynı grafikte, değişim ve ani hatalar | `independent_test_temporal_transitions.csv` (24 kayıt), `independent_test_temporal_summary.csv` (8 kayıt), 3 blok grafiği | KANITLI | Şekil 5 (a–c); 12 ardışık geçiş; delta MAE 1,0833. |
| REQ-026 | 15 | 9 tartışma sorusu, nicel + görsel kanıt | PDF §4.1–4.3, §5.1, §6–6.2, §7.1; dokuz soru yanıtlandı. | KANITLI | Sınırlamalar ve tamamlayıcı deney etiketi korunur. |
| REQ-027 | 20.4–5, 20.9–10 | Deneysel gerekçe, kodla metrik, tekrarlanabilirlik | Commit 15 dd261a9: 667 test; Commit 16: orijinal ve temiz macOS ortamında 694/694, pip check, iki notebook modu ve tarihsel CP-004 hash kontrolü PASS. | KANITLI | Rapor ve teslim kontrolünde sun; 109 bilinen bağımlılık uyarısını açıkla. Tüm tarihsel gridler temiz ortamda yeniden yürütülmedi. |
| REQ-028 | 20.1 | Bireysel çalışma | Ödevin bireysel teslim koşulu | DOĞRULA | Öğrenci çalışmayı ve yöntemleri bizzat açıklayabilmeli; varsa dersin AI kullanım kurallarına uygun davranmalı. |
| REQ-029 | 12.5–6, 18.4 | `test_predictions_locked.csv` adıyla test referansları öncesinde kayıt ve ayrı commit | `1d7f881` içinde `outputs/test_predictions/manifest.csv`; kökteki birebir alias `4d28f63` içinde. İki dosya SHA-256 `5e9c91610a3f8036fe9394d21e1196d8c24f0a2508e61b2736858640c4dc7841` | SAPMA | İçerik önceden kilitli, zorunlu dosya adı geç oluşturulmuş. README/raporda dürüstçe açıkla; geçmişi değiştirme. Hocanın biçimsel kabulü garanti değildir. |

## B. Rapor: Bölüm 16 ve 17

Yaklaşık **6–8 sayfa** ana metin; kaynakça ve ekler bu sınıra dahil değildir. Uzun deney kayıtları eklerde veya repository'de kalabilir. Rapor Türkçe hazırlanması önerilen bir sunum kararıdır; kaynak belge dil zorunluluğu belirtmiyor.

| ID | Gereksinim | Kaynak / kanıt | Durum |
|---|---|---|---|
| REP-01 | 16.1 Giriş ve problem tanımı | Problem, klasik yöntemler, amaç/kapsam; PDF s.1. | KANITLI |
| REP-02 | 16.2 Veri seti ve deney tasarımı | Inventory, seed, 30 kare, TRA sayım kuralı; PDF s.1. | KANITLI |
| REP-03 | 16.3 Yöntem ve pipeline | Baseline, dört aday, nihai konfigürasyon; PDF s.2,5 ve Ek A. | KANITLI |
| REP-04 | 16.4 Kontrollü deneyler ve parametre analizi | Deney kayıtları; REQ-014/015 tamamlayıcı deneyler dahil; PDF s.3–5 ve Ek B–D. | KANITLI |
| REP-05 | 16.5 Validation ve seçim | 4 aday, 20 kayıt, MAE/RMSE/süre; PDF s.5. | KANITLI |
| REP-06 | 16.6 Test sonuçları | 15 kare, zorunlu metrikler, örnekler, üç blok; PDF s.6–7 ve Ek E. | KANITLI |
| REP-07 | 16.7 Tartışma ve sonuç | 9 soru, sınırlamalar, hata analizi; PDF s.7–8. | KANITLI |
| REP-08 | 16.8 Kaynakça | CTC veri seti, algoritmalar ve kullanılan bilimsel kaynaklar; PDF s.9, 19 kayıt. | KANITLI |
| TAB-01 | Tablo 1: seçilen görüntüler/gruplar | `selected_frames.csv`; PDF s.1, 30/30 CSV eşleşmesi. | KANITLI |
| TAB-02 | Tablo 2: ≥10 deney, yöntem/parametre/MAE | `experiments.csv` hazır; temsilî ≥10 kontrollü konfigürasyon rapora seçilecek; PDF s.3–4, 28/28 CSV eşleşmesi. | KANITLI |
| TAB-03 | Tablo 3: ≥3 adayın validation performansı | Dört adayın doğrulanmış özeti; PDF s.5. | KANITLI |
| TAB-04 | Tablo 4: 15 test karesi, GT/baseline/final ve mutlak hatalar | `test_results.csv`; PDF s.6. | KANITLI |
| TAB-05 | Tablo 5: baseline/final test özet metrikleri | `independent_test_summary.csv`; PDF s.6. | KANITLI |
| FIG-01 | Şekil 1: final akış diyagramı | `final_pipeline.json` ve yürütme sırası; PDF s.2. | KANITLI |
| FIG-02 | Şekil 2: orijinal/dönüşüm/histogram | Development t011 dönüşüm/histogram grafikleri; PDF s.11–12. | KANITLI |
| FIG-03 | Şekil 3: segmentasyon/morfoloji karşılaştırması | Development threshold ve morphology görselleri; PDF s.13–14. | KANITLI |
| FIG-04 | Şekil 4: nihai pipeline'ın aşama aşama çıktıları | `src/final_pipeline_visualization.py`: t011 için 11 aşama, 12 panel; yerel PNG üretimi, git ignore ve tarihsel label hash PASS.; PDF s.15, gerçek yerel PNG. | KANITLI |
| FIG-05 | Şekil 5: üç ayrı test bloğu, üç seri | `B01/B02/B03_temporal_counts.png`; PDF s.7, üç seri birlikte ve yakınlaştırma. | KANITLI |
| FIG-06 | Şekil 6: başarılı, hatalı, zor örnekler | t008/t011/t063/t073/t074, hata montajı; PDF s.16–17. | KANITLI |
| REP-09 | 17: Bütün şekil/tablolara numaralı atıf ve yorum | Son PDF üzerinden denetim; PDF ana metinde tüm numaralı atıflar doğrulandı. | KANITLI |

FIG-04 için gerekirse yalnızca development t011 üzerinde sabit CP-004 aşamaları gösterilir. Yeni parametre araması yapılmaz; test tahmini üretilmez. Orijinal görüntü içeren şekiller özel teslim PDF'sinde tutulur.

## C. Repository, notebook ve teslim koşulları (18–19)

| ID | Gereksinim | Kanıt / mevcut durum | Durum | Kapatma ölçütü |
|---|---|---|---|---|
| DEL-01 | README.md: amaç, veri linki, seed, gereksinimler, notebook ve sıra, final, CSV/grafik açıklaması | Tam README 2774 satır; §18.3 içerik kontrolü 8/8; yerel denetimde 59 modül komutunun giriş noktaları mevcut. | KANITLI | Güncel çalışma yolu §16; tarihsel komutların yeniden yürütülmesi DEL-10 kapsamında sınırlı. |
| DEL-02 | requirements.txt, sürümler | Orijinal requirements.txt değişmedi; requirements-portable.txt 17 temel sürüm, temiz macOS kurulumu, 17/17 sürüm/import, pip check ve 694 test PASS. | KANITLI | İki profil ve Python 3.14.6 belgelenir; Windows/Linux uyumluluğu doğrulanmadı. |
| DEL-03 | main.ipynb | 39 hücre, 19 kod hücresi; iki macOS ortamında iki mod 19/19, sıfır hata; 5bba6dc push PASS. | KANITLI | Öğretim elemanı erişimi DEL-15. |
| DEL-04 | selected_frames.csv | Yüklenen CSV 30×6, seed 31426; SHA-256 `8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a`; Tablo 1 eşleşti. | KANITLI | Korunur. |
| DEL-05 | experiments.csv | Yüklenen tam CSV 5861×40, 57618 kaynak kare kaydı; SHA-256 `071be864b8ee3dc428ed52ece89027feb2746754b74603eccb97b09d404db446`; Tablo 2 28/28 eşleşti. | KANITLI | 5823 tam, 28 kısmi/84 abstention, 10 retrospektif oracle kaydı ayrı tutulur. |
| DEL-06 | validation_results.csv | Kökte 4 aday × 44 sütun; 20 kare-aday kaydı ve 60 zaman ölçümüne dayalı; SHA-256 `05a08c95f4693d1842bdc299690bb07cf82fa98f461b6728035d104e530df452` bağımsız ve yerel üretimde aynı. | KANITLI | CP-004 ve tarihsel sıralama korunur; Tablo 3 hazırlanır. |
| DEL-07 | final_pipeline.json | SHA-256 `9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9` | KANITLI | Korunur. |
| DEL-08 | test_predictions_locked.csv | Kökte mevcut, manifestle byte-identical | SAPMA | REQ-029'a bak. |
| DEL-09 | test_results.csv | 15 kare + başlık; zorunlu sayım/hata sütunları | KANITLI | Korunur. |
| DEL-10 | 18.1: 10 işlevin tekrar üretilebilirliği | Modüler kaynaklar, 694 test iki ortamda PASS; iki notebook modu, gerçek t011 hash ve kayıt denetimleri PASS. README tarihsel sıra ve 59 mevcut giriş noktası içerir. | DOĞRULA | Tüm tarihsel deney gridleri baştan yürütülmedi; giriş noktası varlığı tam yürütme kanıtı değildir. Ayrı tarihsel çalışma kopyası gerekir; kilitli tahminler değiştirilmez. |
| DEL-11 | 18.4: ayrı commit'ler | a516c43 / 1d7f881 / 4d28f63 | KANITLI | Git geçmişi korunur; REQ-029 açıklanır. |
| DEL-12 | 18.5: orijinal görüntü ve referans maskesi Git’e konmaz | HEAD ve erişilebilir yerel ref geçmişi: 256 benzersiz yol, 0 görüntü/arşiv/belge adayı; 20 validation + 30 test türetilmiş NPZ. Notebook çıktı/attachment yok. | DOĞRULA | Yol taraması tüm içeriklerin semantik denetimi değildir. NPZ paylaşımının §18.5 kapsamında kabulü öğretim elemanından doğrulanmalı; geçmiş yeniden yazılmaz. |
| DEL-13 | 18.5: notebook çıktılarını temizleme | main.ipynb gömülü çıktı/attachment kontrolü otomatik testte PASS; çalıştırılmış kopyalar geçici dizinde; özel PNG Git ignore PASS. | KANITLI | Commit 16 ve nihai Git ağacında kontrolü tekrarla. |
| DEL-14 | 19.1: teknik PDF | `Hakan_Arik_Goruntu_Isleme_Rapor.pdf`, 8 ana metin + 1 kaynakça + 8 ek = 17 sayfa; SHA-256 `588711e6afa849b13873e6b4621630132ea0315fd100c48fbbb8a5b6d0349c32`. | KANITLI | PDF ve DOCX özel teslim; GitHub’a eklenmez. |
| DEL-15 | 19.2–3: GitHub ve erişilebilir notebook | Commit 17 `dfa095e` push PASS; HEAD ve yerel origin/main eşit; Notebook takip ediliyor. | DOĞRULA | Yerel ref eşitliği öğretim elemanının GitHub erişimini kanıtlamaz. Öğrenci erişimi ve gerçek ders teslimini tamamlar. |
| DEL-16 | 19.4–5: CSV ve tekrar üretilebilirlik bilgileri | Altı kök CSV/JSON, 694 test iki macOS ortamında PASS; rapor tabloları çapraz doğrulandı; nihai denetim 13 hash ve 5 tarihsel baseline PASS, özel PDF hash PASS. | KANITLI | Teslim kayıtları ve belgelenmiş ortam tutarlıdır; tam tarihsel yeniden yürütme DEL-10 kapsamında, süreler donanıma bağlı. Gerçek ders teslimi bekliyor. |

## D. Rubrik (Bölüm 21) – kanıt yerleşimi

| Kriter | Ağırlık | İlgili kanıtlar / kalan iş |
|---|---:|---|
| Veri seçimi, referanslar, tekrarlanabilirlik | 10 | REQ-002–009, DEL-04, DEL-10 |
| Sistematik karşılaştırma ve parametre analizi | 25 | REQ-011–020; özellikle zorunlu sharpening ve fixed threshold kontrolü |
| Pipeline ve hücre sayımı | 20 | REQ-010, REQ-017–019, REQ-023; FIG-01/04 |
| Validation ve bilimsel seçim | 15 | REQ-021/022, TAB-03, DEL-06 |
| Bağımsız test, baseline ve temporal | 20 | REQ-024/025/029, TAB-04/05, FIG-05/06 |
| Teknik rapor, şekil/tablo, Git ve tekrar üretilebilirlik | 10 | REP/TAB/FIG ve DEL kayıtları |

Bu ağırlıklar öğretim elemanının rubriğidir; öğrenci notu hesaplanmamıştır.

## E. Commit 14 sırasında belirlenen iş sırası (tarihsel plan)

1. Commit 14: Yerel depo kanıtları işlendi; eksik deneyler ve biçimsel sapmalar kayda alındı. Yalnızca bu denetim belgesi commit edilir.
2. Commit 15: Eksik zorunlu deneyler için gerekirse yalnızca development üzerinde, test sonrası tamamlayıcı deney olarak etiketli ayrı modül ve kayıtlar; önceden sabit konfigürasyonlar. Nihai algoritma ve test çıktıları değişmez. `experiments.csv`, `validation_results.csv` teslim dosyaları.
3. Commit 16: `main.ipynb`, README ve requirements; güvenli tekrar üretilebilirlik ve gömülü çıktı temizliği.
4. Commit 17: Teknik PDF, zorunlu tablo/şekiller ve kaynakça. 6–8 sayfa ana metin; ekler ayrı.
5. Commit 18: Nihai teslim kontrolü (Git, erişim, dosya kapsamı, rapor ve kod tutarlılığı).

Ek development deneyleri, ilk seçim sürecinin parçası gibi gösterilemez. Önceki test sonuçları değiştirilmez; ek deneyler validation veya test üzerinde aday olarak çalıştırılmaz. Öğretim elemanının sonradan eklenen deneyler hakkındaki kabulü bilinmemektedir.

## F. Commit 14 yerel depo denetimi — tarihsel kapanış kaydı

**Kanıt:** Kullanıcının Commit 13 sonrasında paylaştığı `git ls-files`, `git grep`, `cat requirements.txt`, `head -120 README.md`, `git log --all --oneline -- data/` ve `git status --short --branch` çıktıları.

| Kontrol | Sonuç | Sınır / aksiyon |
|---|---|---|
| Depo baseline | `4d28f63`, main/origin/main senkron | Tek untracked dosya bu matristir. |
| Keskinleştirme ve sabit eşik | İlgili anahtar sözcük taraması boş; önceki deney tablolarıyla uyumlu | Eksik deneyler Commit 15'te tamamlanacak. Tarama tek başına tüm olası kod biçimlerini dışlamaz. |
| Kök teslim dosyaları | `selected_frames.csv`, `final_pipeline.json`, `test_predictions_locked.csv`, `test_results.csv`, README, requirements mevcut | `experiments.csv`, `validation_results.csv`, `main.ipynb` eksik. |
| Bağımlılıklar | Sabit sürümlü tam ortam listesi mevcut; önceki `pip check` başarılı | Temiz kurulum ve platform bağımsızlığı henüz test edilmedi. |
| README | İlk 120 satır incelendi | Kurulum mevcut; notebook ile uçtan uca kullanım talimatı açık. |
| Veri dağıtımı | data/ altında takip edilen dosya veya commit kaydı yok; TIFF/PNG/JPG/ZIP taraması mevcut ağaçta boş | 50 NPZ türetilmiş tahmin haritası mevcut; 18.5 kabulü açık. Diğer geçmiş yolları bu komutlarla bütünüyle taranmadı. |
| Akademik çalışma | Bireysel ödev | Öğrencinin kendi yöntem ve bulgularını açıklayabilmesi ve dersin AI kullanım kurallarına uyması gerekir. |

### F.1. Commit 15 için önerilmiş sabit tamamlayıcı deney protokolü (tarihsel kayıt)

Bu plan Commit 14'te belgelenir; deney henüz uygulanmış değildir. Kullanılacak görüntüler sabit development listesindeki 10 Sequence 01 karesidir. Validation/test görüntüleri ve referansları okunmaz. Orijinal baseline kontrolü değiştirilmeden tekrar çalıştırılır; geçmiş sayım ve eşik kayıtlarıyla karşılaştırılır.

| Deney ID | Ön işleme | Segmentasyon |
|---|---|---|
| SUP-CTRL | Ham uint8 | Orijinal Otsu |
| SH-001 | 3×3 Laplacian tabanlı keskinleştirme: [[0,-1,0],[-1,5,-1],[0,-1,0]] | Otsu |
| FT-001 | Ham uint8 | I > 16 |
| FT-002 | Ham uint8 | I > 32 |
| FT-003 | Ham uint8 | I > 64 |
| FT-004 | Ham uint8 | I > 128 |

Keskinleştirme işaretli veya kayan noktalı aritmetik ile hesaplanır; sonuç [0,255] aralığına kırpılır, uint8'e dönüştürülür. Sınır kuralı yansıtmalı olacak ve uygulamada açıkça kaydedilecektir. Tüm yöntemlerde ortak 8-bağlı bileşen sayımı, aynı TRA marker eşleştirme ölçütü ve aynı development görüntüleri kullanılacaktır. 6×10 = 60 kayıt (10 kontrol, 50 yeni yöntem kaydı); sayım, hata, MAE/RMSE ve destekleyici marker metrikleri üretilecektir. Parametreler test sonuçlarına göre değiştirilmez. Önerilen bu değerler yeni seçim adayı değildir. Ek deneylerin tamamı `post_test_supplementary` olarak işaretlenir. CP-004, validation seçimi, orijinal deney çıktıları ve kilitli test tahminleri değiştirilmeyecektir.

### F.2. Commit 14 kapanış kararı (tarihsel kayıt)

Denetim belgesi tamamlanmıştır, teslim henüz tamamlanmamıştır. İki zorunlu yöntem, üç kök teslim dosyası, README, rapor ve görseller için açık işler devam etmektedir. `test_predictions_locked.csv` isim sapması değişmeden açıklanır. 18.5 kapsamında NPZ kabulü ve öğretim elemanının test sonrası tamamlayıcı deneyleri kabulü bu denetimle garanti edilemez.

## G. Commit 15 adım 1–4 — tarihsel ara denetim kaydı

Commit 14 `a064b86` ile denetim belgesi push edildi. Commit 15 yerel kayıtları: smoke, check-only ve preflight başarılı; 10 development görüntüsünde 6 yöntem × 10 = 60 kayıt; 6 özet; 2 görsel. Baseline 10/10 geçmiş kontrollerle uyumlu. Yeni validation/test görüntüsü veya referansı okunmadı; CP-004 seçimi değişmedi. Tamamlayıcı kayıtların gerçek faz etiketi `post_test_supplementary_development`, seçim uygunluğu `False`.

| Dosya | SHA-256 |
|---|---|
| `outputs/supplementary_method_results.csv` | `661127aa8693db47c8e0d53bf056e59d4fce5584a701514c183f28c51872c40d` |
| `outputs/supplementary_method_summary.csv` | `2af534c3a428447034617e959e1ae6959f1ff4ecf55be1d145e993dad3d0f7b7` |
| `experiments.csv` | `071be864b8ee3dc428ed52ece89027feb2746754b74603eccb97b09d404db446` |
| `validation_results.csv` | `05a08c95f4693d1842bdc299690bb07cf82fa98f461b6728035d104e530df452` |

İlk iki CSV doğrudan incelenip özet metrikler doğrulandı; validation export bağımsız üretimle hash eşleşmesi gösterdi. `experiments.csv` kapsamı ve hash kontrolü kullanıcının yerel terminal çıktısına dayanıyor; tam dosyanın bu ortamda bağımsız incelemesi henüz yapılmadı. 5861 kayıt benzersiz algoritma sayısı değildir. 57618 kaynak kare kaydı 100 retrospektif oracle kaydını da içerir.

Commit 15 adım 4 sonunda 618/618 mevcut test ve pip check başarılı; 91 bilinen uyarı değişmedi. Yeni `tests/test_submission_exports.py` paketinde bağımsız ortamda 43 test başarılı, tam yerel depo gerektiren 6 test henüz bekliyor. Bu kayıt commit/push onayı değildir.

Kalan kapsam: Commit 15 test ve README kapanışı; Commit 16 notebook, README, temiz kurulum ve yeniden üretilebilirlik; Commit 17 rapor, şekiller ve kaynakça; Commit 18 nihai teslim. REQ-029/DEL-08 isim sapması ve DEL-12 NPZ kabulü değişmedi; test sonrası deneylerin öğretim elemanı tarafından kabulü de açık kalır.

## H. Commit 15 kapanışı ve Commit 16 adım 1–4 kanıtı

Commit 15 `dd261a9` main/origin/main senkron; 10 dosya, 667 test, 9 hash doğrulaması ve kilitli dosya diff kontrolleri PASS. G bölümü önceki ara durumu tarihsel olarak korur.

| Kontrol | Orijinal macOS ortamı | Temiz macOS ortamı |
|---|---|---|
| Python | 3.14.6 | 3.14.6 |
| Tam test paketi | 694/694, 24,47 s | 694/694, 34,93 s |
| Pip check | PASS | PASS |
| Notebook varsayılan | 19/19, 0 hata | 19/19, 0 hata |
| Notebook development | 19/19, 0 hata | 19/19, 0 hata |
| CP-004 t011 | 23 instance, 57787 piksel, 0 fallback | Aynı |
| Label SHA-256 | Tarihsel hash eşleşti | Tarihsel hash eşleşti |

27 yeni test 2,23 s içinde PASS. İki ortamda 109 uyarı (84 candidate, 7 targeted, 18 notebook); hepsi bilinen scikit-image/NumPy deprecation uyarısı. Temiz ortam 17 temel paket sürümü ve import PASS. Kernel argv temiz yorumlayıcıyı gösteriyor. Check-only ve Git diff kayıtları kilitli araştırmanın değişmediğini gösteriyor.

Tarihsel t011 label SHA-256: `4843d24c9fa52899ab19efdf8e76a5acb48f9d79a7548329bbdeb2fc94f34fb7`. Özel 12 panelli PNG yerelde üretildi ve ignore doğrulandı; yerelde üretilen son görsel dosyası bu denetim ortamında ayrıca incelenmedi. GitHub notebook gömülü çıktı/attachment içermeyecek; çalıştırılmış kopyalar geçici dizinde kalır.

Kapsam sınırı: Aynı macOS bilgisayarında iki ayrı ortam sınandı, diğer işletim sistemleri ve tüm tarihsel gridlerin sıfırdan yeniden yürütülmesi doğrulanmadı. README eki hazır ancak tam README yerel uygulaması ve commit/push henüz bekliyor. Şekil 4 görseli hazır; rapora yerleştirilmesi gerekiyor. REQ-029/DEL-08 isim sapması, DEL-12 NPZ kabulü, test sonrası deneylerin kabulü ve bireysel çalışma koşulu korunur.

## I. Commit 16 kapanışı ve Commit 17 rapor kanıtı

Commit 16 `5bba6dc` main/origin/main senkron; altı dosya, 694 test, 109 bilinen uyarı, temiz Git durumu ve kilitli dosya diff kontrolleri PASS. README uygulandı; Notebook gömülü çıktı ve attachment içermiyor. H bölümü tarihsel ara durum olarak korunur.

Özel kanıt arşivindeki `selected_frames.csv` (30×6), `experiments.csv` (5861×40) ve yerel `t011_final_pipeline_stages.png` incelendi. İlk iki CSV SHA-256 değerleri tarihsel kayıtlarla eşleşti. Tablo 1’in 30 karesi ve Tablo 2’nin 28 MAE satırı tam CSV’lerle eşleşti. 57618 kaynak kare kaydı, 5823 tam/28 kısmi/10 retrospektif kayıt, 84 abstention doğrulandı. Şekil 4 gerçek yerel PNG ile değiştirildi; 12 panel, 23 instance, 57787 piksel, tarihsel label hash eşitliği yerel preflight kaydına dayanır. İki development montajında 10/10 kare görüldü.

PDF üzerinde 8 ana metin + 1 kaynakça + 8 ek sayfası doğrulandı; 5 tablo, 6 şekil, 9 tartışma sorusu ve 19 kaynak kaydı. Validation/test metrikleri mevcut sonuçlardan hesaplanarak doğrulandı. Kaynakça bibliyografik ve resmi kayıtlarla kontrol edildi, bütün yayınların tam metni okunmuş değildir. PDF/DOCX özel teslimde tutulur.

Kalan DOĞRULA: REQ-028, DEL-01, DEL-10, DEL-12, DEL-15, DEL-16. Öğretim elemanı erişimi, bireysel çalışma ve varsa AI kullanım koşulları, tam tarihsel yeniden yürütme ve platformlar arası eşdeğerlik garanti edilmez. REQ-029/DEL-08 aynı biçimsel isim sapmasının iki kontrol kaydıdır. Test sonrası tamamlayıcı deneyler ve türetilmiş NPZ kabulü belirsizdir. Nihai teslim öğrenci tarafından yapılır.

## J. Commit 17 kapanışı ve Commit 18 nihai otomatik denetim kanıtı

Commit 17 `dfa095e814c9d7f03eefbc2e17209cbf09055c89` GitHub push PASS; yalnız README ve uygunluk matrisi değişti. İki takip edilmeyen özel çalışma dosyası depo dışına taşındı; denetimde çalışma ağacı temiz. Commit 17 öncesi 694 test (109 bilinen uyarı, 23,57 s), pip check ve beş check-only PASS. I bölümü tarihsel ara kayıt olarak korunur.

| Kontrol | Sonuç |
|---|---|
| HEAD / yerel origin/main | Eşit; dfa095e |
| Kritik dosyalar | 13/13 SHA-256, çalışma ağacı ve HEAD PASS |
| Tarihsel baseline'lar | 5/5 değişmedi: a516c43, 1d7f881, 4d28f63, dd261a9, 5bba6dc |
| Dosya yolları | HEAD ve erişilebilir yerel ref geçmişinde 256 benzersiz yol, 0 görüntü/arşiv/belge adayı |
| NPZ | 20 validation, 30 test; türetilmiş tahmin haritaları; öğretim elemanı kabulü bekliyor |
| Notebook | 39 hücre, 19 kod, gömülü çıktı/attachment yok |
| README | 2774 satır, §18.3 8/8; 59 modül komutu, eksik giriş noktası yok |
| Özel PDF | SHA-256 `588711e6afa849b13873e6b4621630132ea0315fd100c48fbbb8a5b6d0349c32` PASS |
| Otomatik denetim | `AUTOMATED AUDIT: PASS | failures: 0` |

Kanıt, öğrencinin yerel terminal çıktıları ve paylaşılan tam README ile özel PDF arşivine dayanır. İlk iki PDF aktarımında farklı dosya baytları nedeniyle hash kontrolü başarısız oldu; orijinal PDF ZIP ile aktarıldı, beklenen hash değiştirilmeden son yerel denetim PASS oldu. Otomatik denetim yeni tahmin üretmedi ve veri setini okumadı. Yol taraması içerik türlerinin tamamını kanıtlamaz; yerel origin/main eşitliği uzak sunucunun anlık erişim yetkilerini kanıtlamaz.

**Son açık doğrulamalar:** REQ-028 (bireysel çalışma ve varsa dersin yapay zeka kullanımı kuralları), DEL-10 (tam tarihsel yeniden yürütme), DEL-12 (türetilmiş NPZ kabulü), DEL-15 (öğretim elemanı erişimi). REQ-029/DEL-08 aynı isimlendirme sapmasının iki kaydıdır; tamamlayıcı test sonrası development deneylerinin kabulü de garanti edilmez. Bu koşullar otomatik PASS ile kapatılmaz. Araştırma sürecinde yapay zeka desteği kullanılmıştır; öğrenci ders kurallarını kontrol etmeli, desteği gerektiği şekilde açıklamalı ve çalışmayı bizzat savunabilmelidir. Teslim henüz gerçekleştirilmedi; Commit 18 dokümantasyon push'u ve özel ders teslimi öğrencinin sorumluluğundadır.
