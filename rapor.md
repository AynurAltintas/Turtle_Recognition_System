# CENG302 Kaplumbağa Tanıma Sistemi

**Aynur Altıntaş** | **23253053**

## Özet

Bu proje kapsamında, doğadaki kaplumbağaların kabuk desenleri ve yüz morfolojileri gibi benzersiz biyometrik özelliklerini kullanarak bireysel kimlik tespiti yapabilen yapay zeka tabanlı bir tanıma sistemi geliştirilmiştir. Sistem, ~400 farklı kaplumbağa kimliğini içeren bir veritabanı üzerinde eğitilmiş; özellik çıkarımı için EfficientNet-B0, eşleştirme algoritması olarak ise ArcFace destekli metrik öğrenme (metric learning) altyapısı kullanılmıştır. Geliştirilen yazılım, kalibre edilmiş Kosinüs Benzerliği (Cosine Similarity) karar mekanizması sayesinde yabancı kaplumbağaları ayırt edebilen ve modern bir web arayüzü (UI) üzerinden hizmet veren tam teşekküllü bir biyometrik platformdur.

## Veri Hazırlığı

- **Veri seti:** Kaggle'dan ~400 sınıflı kaplumbağa (her sınıf bir kimlik)
- **Ön işleme:** 224x224 çözünürlük + ImageNet normalizasyonu (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225])

## Mimari Evrim

### Başarısız: Softmax ile Klasik Sınıflandırma

- EfficientNet-B0 + Softmax: her görseli 400 sınıftan birine zorla atıyor
- Hiç görmediği nesneleri de veri seti sınıflarına itiyor → yanlış pozitif artışı
- **Sebep:** Kapalı dünya (closed-world) varsayımı, açık dünyaya uygun değil

### Başarılı: ArcFace ile Metrik Öğrenme

- Sınıflandırma katmanı çıkarılıp 512-boyutlu darboğaz eklendi: Dropout(30%) → Linear(512) → LayerNorm
- **Kosinüs Benzerliği:** ArcFace, embedding uzayında iki vektör arasındaki açısal mesafeyi ölçer. Normalizasyon nedeniyle benzerlik [-1, 1] aralığında değer alır; modelin çıktısı [0, 1] normalize edilmiş benzerlik skorudur (0=hiç benzer değil, 1=tamamen benzer)
- ArcFace parametreleri: margin=0.30 (sınıflar arası sınırları keskinleştir), scale=64.0 (kararsızlık aralığını daralt)
- Model embedding uzayında Kosinüs Benzerliğine dayalı karar veriyor; sınıf tahmini yerine benzerlik puanı döndürüyor
- **Sonuç:** Bilinmeyen görselleri düşük benzerlikle işaretleyebiliyor

## Performans ve Eşik Kalibrasyonu

- **Test başarısı:** %87.42
- **Kosinüs Benzerliği Analizi:** CSV çıktılarında modelin ürettiği normalized benzerlik puanları (0-1) incelenerek optimal eşik bulunmuştur
- **Eşik stratejisi:** Kosinüs Benzerliği < 0.15 (çok düşük benzerlik) → "Bilinmeyen" etiketleniyor; böylece yanlış pozitif sıfıra yaklaştırılıyor
- **Biyometrik avantaj:** Sistem emin olmadığı durumlarda (benzerlik düşükse) "bilmiyorum" deme becerisi kazandı

## Arayüz ve Sunum

- **İki sekme:** Veri Setinden Seç | Dışarıdan Görsel Yükle
- **Görsel tasarım:** Yeşil/Kırmızı/Sarı kartlar (Doğru/Yanlış/Belirsiz)
- **Bilgiler:** Karar, Kosinüs Benzerliği, düşük benzerlikte güven skoru gizlenir
- **Mimari:** ModelService (tahmin) + Gradio UI (sunum) ayrımı

## Sonuç

Sistem veri hazırlığından arayüze kadar her katmanda dikkate alınmış bir biyometrik platform haline getirilmiştir. Klasik sınıflandırmanın açık dünya problemlerinde yetersiz olduğu anlaşılmış, metrik öğrenme tercih edilmiştir. Modelin yalnızca tahmin üretmekle kalmayıp, kararını kontrollü ve anlaşılır biçimde sunması, projeyi gerçek dünya uygulamalarına yaklaştırmıştır.
