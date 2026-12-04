# Python Sanal Ortamlar ve Paketleme Notları

Sanal ortamlar, farklı projelerin bağımlılıklarını birbirinden ayırarak sürüm çakışmalarını önler.
Yeni bir sanal ortam oluşturmak için `python -m venv .venv` komutu kullanılır ve paket kurulumundan önce etkinleştirilir.

Düzenli projelerde `requirements.txt` veya `pyproject.toml` tutmak, uygulamanın farklı bilgisayarlarda ve CI ortamlarında sorunsuz kurulmasını sağlar.
Dosya yolları için metin birleştirme yerine işletim sisteminden bağımsız çalışan `pathlib.Path` tercih edilir.
