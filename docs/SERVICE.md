# Yerel takip servisi

Windows'ta FastAPI, seçilen dosyayı doğrudan `thermal_tracker.exe` ile işler. Görüntüler HTTP üzerinden taşınmaz. Prometheus Windows'taki servisten ölçüm alır. Grafana, Prometheus'u veri kaynağı olarak kullanır. İkisi de Docker Desktop içinde çalışır. Mevcut Windows TensorRT motoru Linux konteynerine kopyalanmaz.

## Başlatma

Önce [Windows kurulumu](SETUP.md) ile Release uygulamasını derleyin. Hazır projede Docker Desktop açıkken proje kökünde şu komutlar yeterli.

```powershell
.\.venv\Scripts\python.exe -m pip install -r service/requirements.txt
docker compose up -d prometheus grafana
.\.venv\Scripts\python.exe -m uvicorn service.app:app --host 127.0.0.1 --port 8000
```

OpenCV farklı bir dizindeyse önce `$env:OPENCV_BIN` değişkenine DLL klasörünü verin. Bir Uvicorn süreci kullanın. Durum bellekte tutulduğu için `--reload` veya çoklu worker kullanmayın. Bu kurulum kimlik doğrulaması olmayan tek kullanıcılı yerel çalışma içindir. Portları dış ağa açmayın.

[API ve Swagger](http://127.0.0.1:8000/docs) · [Grafana](http://127.0.0.1:3000/d/eo-ir-tracker/eo-ir-tracker) · [Prometheus hedefleri](http://127.0.0.1:9090/targets)

## Bir görevi çalıştırma

İkinci bir PowerShell terminalinde çalıştırın.

```powershell
$api = 'http://127.0.0.1:8000'
Invoke-RestMethod "$api/models"
$body = @{source='DaNang_02'; model='fp16'; video=$true} | ConvertTo-Json
$job = Invoke-RestMethod "$api/tracking/start" -Method Post -ContentType application/json -Body $body
Invoke-RestMethod "$api/tracking/status"
```

Çıktılar her çalıştırmada ayrı `outputs/api/<id>/` klasörüne yazılır. Takip CSV'si, kare süreleri ve `worker.log` burada bulunur. `video=true` ile tam kadrajda MP4 de yazılır. Model varsayılanı FP16'dır. Yeni bir yerel video için MP4 dosyasını `data/videos/` altına koyup `/models` listesindeki dosya adını kullanın. Test sekansları için aynı liste sekans adını verir. Serbest dosya yolu ve uzak URL alınmaz.

| İstek | İşlev |
| --- | --- |
| GET /health | API durumu, çalıştırılabilir dosya, en az bir model ve girdi varlığı, meşguliyet |
| GET /models | Kullanılabilir FP16/FP32 motorları ve yerel kaynaklar |
| POST /tracking/start | Görevi başlatır ve 202 döner. Aynı anda ikinci bir görev için 409 döner. |
| GET /tracking/status | Aktif veya son görevin durumu, kare sayısı, süreler ve çıktı dizini |
| POST /tracking/stop?job_id=… | Eşleşen görevi kare sınırında durdurur. Yanlış veya eski ID için 409 döner. |
| GET /metrics | Prometheus metin biçiminde ölçümler |

Devam eden görevi durdurmak için `Invoke-RestMethod "$api/tracking/stop?job_id=$($job.id)" -Method Post` kullanın. `stopping` sonrasında `stopped` durumunu bekleyin. C++ süreç kodu 3 kontrollü durdurmadır. Olağan bitişte `completed`, hatada `failed` döner. Hazır olma kontrolü GPU üzerinde çıkarım testi yapmaz.

## Grafana ölçümleri

Prometheus saniyede bir örnek alır. Grafana beş saniyede bir yenilenir. Kısa işler tamamlandığında son gecikme ve FPS değerleri yeni göreve kadar korunur. İz sayısı sıfırlanır. Sonuçlar her görev için ayrıdır.

- `eoir_fps`, `eoir_mean_ms` ve `eoir_p95_ms` ilk 10 kareyi atlar ve en fazla son 200 zamanlanmış kareyi kullanır. FPS, 1.000'in ortalama milisaniyeye bölümüdür. Okuma, ön işlem, çıkarım, NMS ve takip dahildir. Çizim, kayıt, API ve model açılışı hariçtir.
- `eoir_gpu_ms` son karenin GPU yürütme süresidir. `eoir_frames_job` ısınma dahil görev karelerini, `eoir_frames_total` servis sürecinin toplamını sayar. `eoir_errors_total` başarısız çalışan görevleri sayar.
- CPU, RAM, GPU kullanımı, GPU sıcaklığı ve VRAM tüm makineyi kapsar. NVML verisi yoksa GPU alanları ölçümsüz kalır. Kayıtlı dosyalar sırayla işlendiğinden canlı kamera kare kaybı ölçümü yapılmaz.
- mAP, HOTA ve IDF1 gerçek etiket gerektirir. Bu sonuçlar [ayrı değerlendirme raporlarında](BENCHMARKS.md) tutulur.

Servisi durdurmak için Uvicorn terminalinde Ctrl+C, izleme için `docker compose stop grafana prometheus` kullanın. MLflow ve MinIO ayrı çalışmayı sürdürür.

## Test ve sürüm

```powershell
.\.venv\Scripts\python.exe -m pip install -r tests/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
docker compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
```

[GitHub Actions](../.github/workflows/ci.yml) pull request ve main dalındaki gönderimlerde Python sözdizimini, FastAPI süreç kontrolünü, C++ çekirdeğini, Compose ve izleme yapılandırmasını kontrol eder. API testleri küçük bir geçici süreçle gerçek alt süreç protokolünü kullanır. GPU, model veya veri seti gerekmez.

`v` ile başlayan bir sürüm etiketi gönderildiğinde testler geçerse Windows x64 Release derlemesi çalışır. İş akışı çalıştırılabilir dosya ile kurulum belgesini içeren ZIP'i GitHub Releases'a ekler. Çalıştırma için Windows'ta uyumlu OpenCV, CUDA runtime, TensorRT DLL'leri ve yerel engine gerekir. Model, DLL ve veriler dağıtılmaz. Bu adım kullanıcı bilgisayarına otomatik dağıtım yapmaz.
