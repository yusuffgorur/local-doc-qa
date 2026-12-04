# local-doc-qa

Bilgisayarındaki PDF, Markdown ve metin dosyalarına terminalden veya yerel web arayüzünden soru sorabileceğin hafif bir RAG asistanı.

## Nasıl Çalışır?

1. `.pdf`, `.md` ve `.txt` dosyalarından metin çıkarır
2. Belgeleri örtüşen (overlapping) parçalara böler
3. NumPy ile TF-IDF vektör indeksi oluşturur ve kosinüs benzerliğiyle en alakalı parçaları bulur
4. `GEMINI_API_KEY` tanımlıysa Gemini API ile kaynak göstererek yanıt üretir; anahtar yoksa çevrimdışı yerel özetleme modunda çalışır

## Kurulum

```bash
pip install -r requirements.txt
```

İsteğe bağlı olarak Gemini API ile yanıt üretmek için ortam değişkenini tanımla:

```bash
export GEMINI_API_KEY="api_anahtarin"
```

## Kullanım

Belge klasörünü indeksle:

```bash
python -m docqa index ./sample_docs
```

Terminalden soru sor:

```bash
python -m docqa ask "RAG nasıl çalışır?"
```

Yerel web arayüzünü başlat:

```bash
python -m docqa serve --port 8080
```

## Testler

```bash
python -m unittest discover -s tests -v
```
