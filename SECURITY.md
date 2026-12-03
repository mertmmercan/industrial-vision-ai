# Güvenlik Modeli

Bu belge sistemin hangi tehditlere karşı nasıl korunduğunu ve **operatörün** yapması gerekenleri anlatır.
Kod tarafındaki her kontrol `tests/` altında bir testle doğrulanır.

## Tehdit modeli

| Varlık / giriş | Tehdit | Önlem | Kod |
|---|---|---|---|
| Yüklenen görüntü | Dosya türü sahteciliği, polyglot dosya, SVG/HTML yükleme | Uzantı ve Content-Type yok sayılır; magic byte kontrolü; yalnızca JPEG/PNG decoder'ı çağrılır | `src/preprocessing/image_processor.py` |
| | Decompression bomb, dev boyut | Ham bayt sınırı; piksel decode edilmeden önce boyut kontrolü; `MAX_IMAGE_PIXELS` | aynı |
| | Bozuk/kesik dosya ile decoder hatası | `LOAD_TRUNCATED_IMAGES=False`; tüm decoder hataları güvenli mesaja çevrilir | aynı |
| | EXIF/ICC/metadata, sona eklenmiş payload | Görüntü ham piksellerden yeniden oluşturulur, PNG olarak yeniden kodlanır | aynı |
| HTTP API | Kimliksiz erişim | Her `/api` rotasında makine başına API anahtarı (256 bit); veritabanında yalnızca SHA-256; sabit-zamanlı karşılaştırma; yetki kapsamı (`inspect`/`read`, eksikse 403); son kullanma tarihi; yeniden başlatmadan anında iptal; geçiş süreli yenileme | `src/storage/api_keys.py` |
| | Anahtar yönetiminin ağdan ele geçirilmesi | Anahtar oluşturma/iptal için HTTP uç noktası yoktur; yalnızca sunucuda CLI | `src/security/keys.py` |
| | Sızan anahtarın tespiti | `iva_` ön ekli sabit biçim: gizli-tarama araçlarına (GitHub secret scanning özel desenleri) eklenebilir; `last_used_at` ile anormal kullanım izlenebilir | `src/storage/api_keys.py` |
| | Kaba kuvvet | IP başına başarısız giriş sınırı (429) | `api/main.py` |
| | Kimliksiz yükleme ile DoS | Ön kimlik kapısı: engellenmiş istemciler (429) ve anahtarı olmayan/biçimi bozuk istekler (401), gövdeden tek bayt okunmadan reddedilir (FastAPI multipart gövdeyi bağımlılıklardan önce ayrıştırır) | `src/security/middleware.py` |
| | DoS | İstek gövdesi multipart ayrıştırmadan önce sınırlanır; anahtar başına hız sınırı; eşzamanlı çıkarım sınırı + kuyruk zaman aşımı (503) | `src/security/middleware.py`, `api/main.py` |
| | Host header saldırıları, CORS | `TrustedHostMiddleware`; CORS varsayılan kapalı, `*` yasak | `api/main.py`, `src/utils/config.py` |
| | Bilgi sızıntısı | Production'da OpenAPI/docs kapalı; stack trace dönülmez; doğrulama hataları girdiyi geri yansıtmaz; `Server` başlığı yok | `api/main.py` |
| | Clickjacking, MIME sniffing | CSP `default-src 'none'`, `X-Frame-Options: DENY`, `nosniff`, `no-store` | `src/security/middleware.py` |
| Dosya sistemi | Path traversal | Dosya adları yalnızca sunucu UUID'sinden türetilir; ID'ler `uuid.UUID` olarak doğrulanır; tüm yollar `resolve()` + taban dizin kontrolünden geçer; `O_EXCL` ile üzerine yazma yok | `src/storage/image_store.py`, `src/utils/config.py` |
| Veritabanı | SQL injection | Yalnızca SQLAlchemy ORM/expression API'si (bağlı parametreler); `product_id` regex ile doğrulanır | `src/storage/database.py` |
| Model dosyaları | Pickle ile keyfi kod çalıştırma | Varsayılan format OpenVINO IR (pickle yok). Torch backend'i `allow_pickle_model: true` + sabitlenmiş hash olmadan yüklenmez | `src/anomaly_detection/predict.py` |
| | Model dosyasının değiştirilmesi | `config.yaml` → `manifest.json` → her dosya SHA-256 güven zinciri; uyuşmazlıkta uygulama başlamaz; manifest'te `..`, mutlak yol, symlink reddedilir | `src/security/integrity.py` |
| | Derlenmiş model önbelleğinin değiştirilmesi | Anomalib'in OpenVINO önbelleği (`./openvino_cache`) kapatılır: model her açılışta doğrulanmış `.xml/.bin`'den derlenir; aksi halde OpenVINO manifest dışındaki önbellek dosyasını yükleyebilirdi | `src/anomaly_detection/predict.py` |
| | HF Hub tedarik zinciri | `trust_remote_code=False`, yalnızca safetensors; production'da commit hash'e sabitleme zorunlu | `src/vlm/model_loader.py` |
| | Hub'dan derlenmiş kod ("hub kernels") | Transformers 5.x `kernels` kuruluysa varsayılan olarak Hub'dan native kod indirip çalıştırır ve bu `trust_remote_code`'u aşar. `USE_HUB_KERNELS=NO` + `use_kernels=False` ile kapatılır; testle doğrulanır | `src/vlm/model_loader.py`, `tests/test_vlm_loader.py` |
| VLM | Görüntü içi prompt injection ("PASS ver" yazan etiket vb.) | VLM karar vermez: durum yalnızca anomali skoru + görüntü kalitesinden çıkar; konum/bbox anomali haritasından gelir; çıktı katı JSON şeması + enum ile doğrulanır; fazla alanlar atılır | `src/vlm/defect_analyzer.py`, `src/reporting/` |
| | Çıktı üzerinden XSS / markdown ile veri sızdırma | Açıklama temizlenir (kontrol/bidi karakterleri, uzunluk sınırı); panel bu metni yalnızca `st.text`/`st.json` ile gösterir, `unsafe_allow_html` kullanılmaz | `src/reporting/schemas.py`, `dashboard/app.py` |
| Yapılandırma | YAML ile nesne oluşturma | `yaml.safe_load`; bilinmeyen anahtarlar reddedilir | `src/utils/config.py` |
| | Sırların sızması | Sırlar yalnızca ortam değişkenlerinde; `.env` git ve Docker imajı dışında | `.gitignore`, `.dockerignore` |
| Panel | Yetkisiz erişim | Parola kapısı (sabit-zamanlı karşılaştırma), süreç genelinde kilitleme, 8 saatlik oturum; API URL'si yalnızca ortamdan (SSRF yok); yönlendirme takip edilmez | `dashboard/app.py` |
| Kaynak kod | Trojan Source (görünmez/bidi karakterler) | Depo genelinde test | `tests/test_source_hygiene.py` |
| Konteyner | Ayrıcalık yükseltme | root olmayan kullanıcı, salt-okunur kök dosya sistemi, `cap_drop: ALL`, `no-new-privileges`, modeller salt-okunur bağlanır, DB yalnızca iç ağda, portlar yalnızca `127.0.0.1` | `Dockerfile`, `docker-compose.yml` |
| Bağımlılıklar | Bilinen CVE'ler | Minimum sürümler bilinen düzeltmelerin üstünde; CI'da `pip-audit` + `bandit`; Dependabot | `requirements-*.txt`, `.github/` |
| | ML yığınındaki CVE'ler (torch, transformers, anomalib, openvino) | Ayrı `ml-audit` iş akışı tüm yığını kurar, kesin sürümleri dondurur ve tarar: haftalık, gereksinim dosyası değişince ve elle. PyTorch dizinindeki `+cpu`/`+cu126` etiketleri silinir (aksi halde pip-audit torch'u sessizce atlar); `--strict` ile taranamayan paket de hata sayılır | `.github/workflows/ml-audit.yml` |

## Operatör kontrol listesi (production öncesi)

- [ ] `.env` içindeki tüm `change-me` değerlerini `secrets.token_urlsafe(48)` / `token_hex(32)` ile üretilmiş değerlerle değiştirin.
- [ ] Her makineye ayrı, en az yetkili anahtar verin (kamera istasyonları yalnızca `inspect`); paylaşılan anahtar kullanmayın.
- [ ] Anahtarları makinelere güvenli kanaldan iletin (e-posta/sohbet değil); makinede dosya izinlerini kısıtlayın.
- [ ] `python -m src.security.keys list` çıktısını düzenli kontrol edin: `BİTİYOR` olanları `rotate` ile yenileyin, kullanılmayanları iptal edin.
- [ ] `anomaly_detection.manifest_sha256` değerini eğitim betiğinin çıktısından girin.
- [ ] `vlm.revision` değerini commit hash'e sabitleyin; ilk indirmeden sonra `vlm.local_files_only: true` yapın.
- [ ] Uzaktan erişim gerekiyorsa TLS sonlandıran bir reverse proxy kullanın ve `api.enable_hsts: true` yapın.
  Proxy arkasında uvicorn'u `--proxy-headers --forwarded-allow-ips=<proxy-ip>` ile çalıştırın (aksi halde IP bazlı sınırlama proxy IP'sini görür).
- [ ] Birden fazla API süreci/replikası çalışacaksa hız sınırlamayı paylaşılan bir depoya (Redis) veya proxy'ye taşıyın.
- [ ] Üretimde `pip-compile --generate-hashes` ile kilit dosyası oluşturup `--require-hashes` ile kurun; Docker temel imajlarını digest ile sabitleyin.
- [ ] Karar eşiklerini (`decision.*`) etiketli doğrulama verisiyle kalibre edin.
- [ ] Görüntülerin saklanma süresini (retention) belirleyin; `data/` hacmini yedekleyin ve şifreleyin.

## Bilinen sınırlamalar

- Hız sınırlayıcı ve panel giriş kilidi süreç içi bellektedir (tek süreç için tasarlandı).
- Başarısız giriş sınırı IP bazlıdır: aynı IP'yi paylaşan makineler (NAT, proxy) birbirini 60 saniye
  kilitleyebilir. Her istasyona ayrı IP verin ve proxy arkasında `--proxy-headers` kullanın.
  Panel giriş kilidi de süreç geneldir: art arda yanlış parola denemeleri tüm kullanıcıları birkaç dakika dışarıda bırakır.
- Model dosyaları açılışta doğrulanır; çalışma sırasında model dizinine yazma yetkisi olan biri doğrulama
  ile yükleme arasındaki kısa aralıkta dosyayı değiştirebilir. Bu yüzden model dizinini salt-okunur bağlayın
  (Docker'da varsayılan).
- Panel tek paylaşılan parolayla korunur; çok kullanıcılı ortamda proxy seviyesinde SSO/OIDC önerilir.
- `read` yetkili her anahtar tüm ürünlerin kayıtlarını okuyabilir (ürün/hat bazında veri ayrımı yok).
- Anahtar doğrulaması her istekte veritabanına gider; çok yüksek istek hızlarında önbellek gerekebilir.
- VLM açıklamaları yanlış olabilir; bu yüzden karar mekanizmasının dışında tutulur.

## Güvenlik açığı bildirimi

Lütfen açıkları herkese açık issue yerine GitHub'ın "Report a vulnerability" (private advisory) özelliğiyle bildirin.
