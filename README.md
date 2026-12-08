# Konuşma işleme ve anahtar kelime tanıma

Bilimsel Araştırma Teknikleri · Y2 · Google Speech Commands v0.02

Bu depo, proje için deney kodunu içerir. Yönergeye göre deneyleri araştırma önerisinin öğretim üyesi tarafından onaylanmasının ardından çalıştırın.

## Kurulum ve çalıştırma

Python 3.11 veya 3.12 kullanın. Bağımlılıklar:

```text
python -m pip install -r requirements.txt
```

Onay sonrası ilk teknik kontrolü küçük bir alt kümede yapın. İndirilen arşiv yaklaşık 2,4 GB boyutundadır. Açılan WAV dosyaları ve özellikler için ek disk alanı ve RAM gerekir. Tam koşu için GPU önerilir.

```text
python kws.py --download --smoke
```

Tam deney, aynı klasördeki veriyi kullanır:

```text
python kws.py
```

Tekrar çalıştırırken yeni bir çıktı klasörü seçin, örneğin `python kws.py --output results_run2`. Mevcut veri klasörü için `--data KLASOR` kullanın. Test sonuçlarına bakarak ayar değiştirmeyin.

## Deney protokolü

Araştırma sorusu adayı: Resmî konuşmacı ayrımı altında küçük bir log-Mel CNN, MFCC + lojistik regresyona göre makro-F1'i artırıyor mu? Birincil karşılaştırma, CNN (ortalama havuzlama) eksi lojistik regresyondur. Çoğunluk sınıfı taban çizgisi, rastgele orman ve maksimum havuzlamalı CNN ek karşılaştırmaları oluşturur. Maksimum ve ortalama havuzlama karşılaştırması aynı ağın tek bileşenini değiştirir.

- 10 hedef İngilizce komut ve kalan sözcükler için `unknown` sınıfı kullanılır. Arka plan gürültüsü kayıtları dahil edilmez. Bu, çevrimdışı 11 sınıflı klip deneyidir. Sürekli mikrofon, sessizlik sınıfı ve saat başına yanlış tetikleme bu ölçümün kapsamı dışındadır.
- Veri setinin resmî eğitim, doğrulama ve test bölmeleri kullanılır. Konuşmacı çakışması doğrulanır. Kısa klipler sağdan sıfırla doldurulur, uzun klipler ilk saniyeye kırpılır.
- 25 ms Hann pencere, 10 ms adım, 512 noktalı FFT ve 40 Mel filtresi kullanılır. Klasik modeller için ilk 13 MFCC, dört zaman dilimi boyunca ortalama ve standart sapma ile özetlenir. CNN, log-Mel matrisini kullanır. CNN ortalama ve standart sapması eğitim kümesinden hesaplanır.
- Tohumlar 17, 29, 43, 59 ve 71. Hiperparametreler ve CNN eğitiminin en iyi turu yalnızca doğrulama makro-F1'iyle seçilir. Yöntem karşılaştırması öznitelik ve sınıflandırıcı farkını birlikte ölçer.
- Sonuçlar doğruluk, makro-F1, sınıf bazında F1, bilinmeyen kliplerin yanlış kabul oranı ve satır-normalize karışıklık matrisi içerir. Hız ölçümü test özellikleri hazırlandıktan sonraki toplu tahmin süresidir.
- Birincil analiz konuşmacı kümeleri üzerinden eşleştirilmiş bootstrap ile %95 güven aralığı hesaplar. Aralık test konuşmacılarındaki örnekleme belirsizliğini sabit eğitim tohumları altında özetler. Tohum düzeyinde Wilcoxon ve eşleştirilmiş Cohen d_z destekleyici ölçümlerdir. Tohumlar aynı test kümesini paylaştığından Wilcoxon ikinci bir bağımsız doğrulama sayılmaz. Bazı modeller aynı sonucu verebilir.

## Çıktılar

`results.json` her model ve tohum için ayar, süre ve metrikleri, ayrıca özet ve birincil analizi içerir. `predictions.npz` aynı test sırasındaki tahminleri saklar. Bölme manifestolarından dosya ve konuşmacı bazında inceleme yapılabilir. Grafikler, model dosyaları ve CNN normalizasyon istatistikleri çıktı klasörüne yazılır.

## Veri ve atıf

- [Resmî veri sayfası](https://www.tensorflow.org/datasets/catalog/speech_commands) · [v0.02 arşivi](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
- [Lisans ve veri kartı](https://huggingface.co/datasets/google/speech_commands) · CC BY 4.0
- P. Warden, “Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition,” 2018. [Veri setinin makalesi](https://arxiv.org/abs/1804.03209). Bu ön baskıyı yönergedeki 15 hakemli kaynak kotasına eklemeden kullanın.

## Teslim için çalışma sırası

1. 1–2 sayfalık araştırma önerisini yazıp öğretim üyesi onayını alın. Araştırma sorusunu, hipotezi, yöntemleri, analiz planını, zaman planını ve riskleri kesinleştirin.
2. Yönergedeki en az 15 hakemli kaynağı özgün yayınlarından doğrulayın. Her çalışma için problem, veri, yöntem, sonuç ve sınırlılık notu tutun.
3. Onay sonrası teknik kontrolü ve tam deneyi çalıştırın. İndirme tarihini, donanımı, ayarları ve sapmaları deney günlüğüne kaydedin. Ara raporu ölçülen ilk sonuçlarla hazırlayın.
4. Gerçek sonuçları 6–8 sayfalık IEEE çift sütunlu IMRaD bildirisine yazın. Veri ve kod erişilebilirliği ile yapay zekâ kullanım beyanını ekleyin. Kod yardımı alındığını beyan edin.
5. Kodu GitHub'a yükleyip bildiri PDF'i ile depo bağlantısını teslim edin. 10 dakikalık sunum, 5 dakikalık soru-cevap ve akran değerlendirme formunu planlayın.

