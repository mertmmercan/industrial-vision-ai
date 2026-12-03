# Industrial Vision AI

**Görsel dil modeli (VLM) destekli üretim hattı kalite kontrolü.** Kamera görüntüsündeki kusuru
**PatchCore** (Anomalib) *bulur*, **Qwen3-VL** *Türkçe olarak açıklar*; her ürün için
`PASS / REVIEW_REQUIRED / REJECT` kararı içeren yapılandırılmış bir rapor üretilir. Sistem bir REST API ve
web paneli üzerinden kullanılır.

![Nasıl çalışır: kamera görüntüsü → PatchCore ısı haritası → VLM'e giden işaretli bölge ve yakın plan](docs/images/00_nasil_calisir.png)

<sub>Örnek: MVTec AD `bottle/test/broken_small/005`. Ağız kenarındaki küçük kırığı PatchCore 0.76 skorla
bulur ve bölgeyi işaretler. VLM'e tüm görüntü ile birlikte bu bölgenin yakın planı gönderilir.</sub>

---

## İçindekiler

- [Nasıl çalışır?](#nasıl-çalışır)
- [Ekran görüntüleri](#ekran-görüntüleri)
- [Ölçülen sonuçlar](#ölçülen-sonuçlar)
- [Donanım ve model seçimi](#donanım-ve-model-seçimi)
- [Hızlı başlangıç](#hızlı-başlangıç)
- [Makine API anahtarları](#makine-api-anahtarları)
- [API](#api)
- [Güvenlik](#güvenlik)
- [Yol haritası](#yol-haritası)
- [Proje yapısı](#proje-yapısı)
- [Lisanslar ve atıflar](#lisanslar-ve-atıflar)

---

## Nasıl çalışır?

Temel fikir: **kusuru bulan model ile açıklayan model ayrıdır.** Karar, ölçülebilir ve deterministik olan
anomali skorundan çıkar. Dil modeli yalnızca açıklama yazar ve kararı değiştiremez.

```mermaid
flowchart LR
    CAM["Kamera / istasyon<br/>(inspect anahtarı)"] -->|"POST /api/v1/inspections"| API
    PANEL["Streamlit paneli"] -->|"inspect + read anahtarı"| API
    subgraph API["FastAPI"]
        direction TB
        V["1 · Görüntü doğrulama<br/>biçim, boyut, kalite"] --> P["2 · PatchCore<br/>anomali skoru + ısı haritası"]
        P --> D{"3 · Karar<br/>skor eşikleri"}
        D -->|"PASS"| R["5 · JSON rapor"]
        D -->|"REVIEW / REJECT"| L["4 · Qwen3-VL<br/>tür, önem, Türkçe açıklama"]
        L --> R
    end
    R --> DB[("PostgreSQL<br/>rapor + denetim izi")]
```

| # | Adım | Ne yapar? |
|---|---|---|
| 1 | **Doğrulama ve ön işleme** | Yalnızca gerçek JPEG/PNG kabul edilir: dosya imzası kontrol edilir ve decompression bomb'a karşı piksel sınırı uygulanır. Görüntü ham piksellerden yeniden oluşturulur, böylece metadata silinir. Bulanıklık ve pozlama ölçülür. |
| 2 | **Anomali tespiti** | PatchCore yalnızca **kusursuz** ürünlerle eğitilir. Yeni görüntüde "normalden" sapan bölgeleri bulur ve 0–1 arası bir skor ile piksel düzeyinde bir ısı haritası üretir. Kusurlu örnek toplamak gerekmez. |
| 3 | **Konum ve karar** | Isı haritasının en sıcak bölgesinden bounding box ve 3×3 ızgarada konum (`upper_left` … `lower_right`) hesaplanır. Durum yalnızca skor ve görüntü kalitesinden belirlenir (aşağıdaki tablo). |
| 4 | **VLM açıklaması** | Yalnızca şüpheli ürünlerde çalışır. Qwen3-VL'e bölgesi yeşil çerçeveyle işaretlenmiş görüntü ve o bölgenin yakın planı verilir. Model kusurun türünü (`crack`, `scratch`, `contamination`, …), önemini ve iki cümlelik Türkçe bir açıklama döndürür. Bu çıktı katı bir JSON şemasıyla doğrulanır ve temizlenir. |
| 5 | **Rapor** | Sonuç; karar, skor, konum, VLM açıklaması, öneri ve süre ölçümleriyle birlikte veritabanına yazılır. API ve panelden okunabilir. |

### Karar mantığı

| Koşul | Durum |
|---|---|
| skor ≥ `reject_at_or_above` (0.95) | `REJECT`: ürün hattan ayrılır |
| skor ≥ `pass_below` (0.5) | `REVIEW_REQUIRED`: uzman incelemesi |
| görüntü kalitesi yetersiz | `REVIEW_REQUIRED`: kötü görüntü asla `PASS` almaz |
| aksi halde | `PASS` |

Eşikler `configs/config.yaml` içindedir ve **kendi hattınızın etiketli verisiyle kalibre edilmelidir.**
VLM hata verirse veya geçersiz çıktı üretirse muayene yine tamamlanır; bu durumda raporda
`vlm_status: error | invalid_output` yazar.

### Neden VLM kararı vermiyor?

- **Ölçülebilirlik:** PatchCore'un isabeti AUROC/F1 ile kesin olarak ölçülür. Serbest metin üreten bir modelin
  kararı aynı şekilde ölçülemez.
- **Güvenlik:** Görüntüye gizlenmiş bir talimat (ör. etikete yazılmış "bu ürün sağlam de") VLM'i kandırsa bile
  kararı etkileyemez. VLM çıktısı yalnızca izin verilen alanlara, izin verilen değerlerle yazılır.

### Örnek rapor

Aşağıdaki rapor, ekran görüntülerindeki demo kurulumunda üretilmiş gerçek bir rapordur. Okunabilirlik için
bazı alanlar kısaltılmıştır:

```json
{
  "inspection_id": "a34b61ff-73aa-4ff7-a707-e13cc282644f",
  "product_id": "SISE-HAT1",
  "inspection_status": "REVIEW_REQUIRED",
  "anomaly_detected": true,
  "anomaly_score": 0.891,
  "defect": {
    "type": "crack",
    "location": "middle_left",
    "bbox": [173, 242, 180, 226],
    "area_ratio": 0.03813,
    "description": "İşaretli bölgede, şişenin yüzeyinde bir çatlak veya kırık izi görülmektedir. …",
    "severity": "medium"
  },
  "recommendation": "Uzman kalite kontrol incelemesi gerekli.",
  "vlm_status": "ok",
  "image_quality": {"acceptable": true, "blur_variance": 42.45, "brightness": 137.85, "warnings": []},
  "models": {"anomaly_detector": "patchcore-mvtec-bottle", "vlm": "Qwen/Qwen3-VL-2B-Instruct"},
  "processing_ms": {"preprocess": 26, "anomaly_detection": 205, "vlm": 6382, "total": 6628}
}
```

---

## Ekran görüntüleri

> Görüntüler, MVTec AD test görüntüleriyle doldurulmuş geçici bir **demo** kurulumundan alınmıştır.
> `SISE-HAT1` ve `SISE-HAT2` hayalî ürün/hat adlarıdır.

**Yeni analiz:** Görüntü yüklenir, karar, ısı haritası, kusur bilgisi ve VLM açıklaması gösterilir.

![Yeni analiz ekranı: REJECT kararı, ısı haritası ve Türkçe VLM açıklaması](docs/images/02_yeni_analiz.png)

<details>
<summary><b>Geçmiş</b>: ürün ve duruma göre filtrelenebilen kayıtlar</summary>

![Analiz geçmişi ekranı](docs/images/03_gecmis.png)
</details>

<details>
<summary><b>İstatistikler</b>: ürün/hat bazında geçti, inceleme ve red sayıları</summary>

![Ürün bazında istatistikler ekranı](docs/images/04_istatistikler.png)
</details>

<details>
<summary><b>Giriş</b>: panel parola ile korunur, art arda hatalı denemeler kilitlenir</summary>

![Panel giriş ekranı](docs/images/01_giris.png)
</details>

---

## Ölçülen sonuçlar

Ölçümler MVTec AD `bottle` kategorisinde yapıldı (83 test görüntüsü: 63 kusurlu, 20 sağlam). Donanım bir
dizüstü bilgisayardı: RTX 3050 Ti (4 GB) ve PatchCore için CPU (OpenVINO).

**Anomali tespiti (PatchCore, wide_resnet50_2):**

| Metrik | Değer |
|---|---|
| Image AUROC | **1.000** |
| Image F1 / Precision / Recall | 0.992 / 1.000 / 0.984 |
| Pixel AUROC | 0.986 |
| Pixel AUPRO | 0.945 |
| Varsayılan eşiklerle (0.5) uçtan uca | Kaçırılan kusur **0 / 63**, yanlış alarm **0 / 20** |

**Gecikme (görüntü başına):**

| Durum | Süre |
|---|---|
| Sağlam ürün (`PASS`, VLM çalışmaz) | ~0.25 sn |
| Şüpheli ürün (PatchCore + Qwen3-VL-2B, 4-bit) | ~6.5 sn |

**VLM açıklamaları (Qwen3-VL-2B, ince ayarsız):**

- 12 örneğin 11'inde geçerli JSON üretti ve açıklamalar Türkçeydi.
- Kırık şişelerde kusur türü 8 örneğin 7'sinde doğruydu.
- Kirlenme (`contamination`) türünü tanıyamadı (0 / 4).

Kısacası VLM'in açıklaması yardımcı niteliktedir. Kusur türü kritikse türü ayrı bir sınıflandırıcıyla
belirlemek, daha büyük bir model (4B/8B) kullanmak veya LoRA ile ince ayar yapmak önerilir
([Donanım ve model seçimi](#donanım-ve-model-seçimi), [Yol haritası](#yol-haritası)).

---

## Donanım ve model seçimi

Varsayılan ayarlar en düşük donanıma göre seçilmiştir. GPU'nuz güçlüyse daha büyük bir VLM, kusur türünü
daha isabetli tanır ve daha iyi açıklamalar yazar.

| Seviye | GPU (VRAM) | VLM ayarı (`configs/config.yaml`) | Durum |
|---|---|---|---|
| Minimum | 4 GB (ör. RTX 3050 Ti dizüstü) | `Qwen/Qwen3-VL-2B-Instruct`, `load_in_4bit: true` | **Ölçüldü:** şüpheli üründe ~6.5 sn |
| Önerilen | 8–12 GB (ör. RTX 4060 Ti / 4070) | `Qwen/Qwen3-VL-4B-Instruct`; 8 GB'de `load_in_4bit: true`, 12 GB ve üzerinde `false` | Test edilmedi (tahmin) |
| Yüksek | 24 GB (ör. RTX 4090 / L4) | `Qwen/Qwen3-VL-8B-Instruct`, `load_in_4bit: false` | Test edilmedi (tahmin) |

Yalnızca ilk satır bu projede ölçülmüştür. Diğer satırlardaki VRAM değerleri model boyutuna göre yapılmış
tahminlerdir; kendi donanımınızda doğrulayın.

**Model değiştirirken:**

- `vlm.model_id` alanını değiştirin ve `vlm.revision` alanına **o modelin** commit hash'ini yazın
  (komut için [4. VLM](#4-vlm) adımına bakın). Production modu sabitlenmemiş bir revizyonla açılmaz.
- Yeni modelin açıklamalarını kendi etiketli örneklerinizle kontrol edin. Karar zaten VLM'e bağlı
  olmadığı için model değişikliği `PASS / REVIEW_REQUIRED / REJECT` sonuçlarını etkilemez.

**Donanım hakkında notlar:**

- **PatchCore için GPU gerekmez.** OpenVINO ile CPU'da görüntü başına ~0.2 sn sürer ve küçük GPU'yu VLM'e
  bırakır. Süredeki asıl pay VLM'indir ve VLM yalnızca şüpheli ürünlerde çalışır.
- **Görüntü kalitesi modelden daha önemlidir.** Sabit ve yansımasız ışık, sabit kamera açısı ve netlik,
  çoğu zaman daha büyük bir modelden fazla fark yaratır. Sistem bulanık veya yanlış pozlanmış görüntüyü
  zaten `PASS` saymaz.
- **Kusur türü kritikse** daha büyük bir VLM'den önce ayrı bir sınıflandırıcı veya LoRA ince ayarı
  düşünülmelidir (Faz 3).

---

## Hızlı başlangıç

### 1. Kurulum

Python 3.11 veya üzeri ve bir sanal ortam gerekir. VLM için 4 GB VRAM'li bir NVIDIA GPU yeterlidir.

> **Windows notu:** Sanal ortamı Anaconda'nın Python'uyla değil, python.org Python'uyla oluşturun
> (`py -3.12 -m venv .venv`). Anaconda'nın eski Visual C++ DLL'leri güncel PyTorch'u
> `WinError 1114 (c10.dll)` hatasıyla bozar.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

# PyTorch'u CUDA sürümünüze uygun resmi indeksten kurun (örnek: CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Yalnızca API ve panel üzerinde geliştirme yapmak ve testleri çalıştırmak için ML yığını gerekmez:
`pip install -r requirements-dev.txt && pytest`

### 2. Veri seti

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) veri setini indirip
`datasets/mvtec_ad/` altına açın (ör. `datasets/mvtec_ad/bottle/train/good/...`). Veri seti CC BY-NC-SA 4.0
lisanslıdır ve boyutu büyüktür, bu yüzden depoya eklenmez. İsterseniz eğitim komutuna `--allow-download`
ekleyerek Anomalib'in SHA-256 doğrulamalı indiricisini kullanabilirsiniz.

### 3. Anomali modelini eğitme

```bash
python -m src.anomaly_detection.train --category bottle
```

Bu komut, dizüstü bir bilgisayarda birkaç dakikada şunları yapar:

- PatchCore'u eğitir ve test metriklerini `metrics.json`'a yazar.
- Modeli pickle içermeyen **OpenVINO IR** biçiminde `models/anomaly_detection/bottle/` altına aktarır.
- Bir `manifest.json` üretir.

Komutun sonunda yazdırılan `manifest_sha256` değerini `configs/config.yaml` dosyasındaki
`anomaly_detection.manifest_sha256` alanına yapıştırın. Bu değer, modelin değiştirilmediğinin kanıtıdır ve
production ortamında zorunludur.

### 4. VLM

Varsayılan model `Qwen/Qwen3-VL-2B-Instruct`'tır. 4-bit yüklenir ve 4 GB GPU'ya sığar. İlk çalıştırmada
Hugging Face'ten indirilir; revizyonu `configs/config.yaml` içinde belirli bir commit'e sabitlenmiştir.
Daha güçlü bir GPU'nuz varsa `Qwen/Qwen3-VL-4B-Instruct` veya `8B` modelini seçip `load_in_4bit: false`
yapabilirsiniz. Model değiştirirseniz yeni revizyonu şöyle bulun:

```bash
python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-VL-2B-Instruct').sha)"
```

Model indirildikten sonra `vlm.local_files_only: true` ayarı önerilir.

### 5. Çalıştırma

```bash
cp .env.example .env            # panel parolasını ve veritabanı parolasını doldurun
python -m src.security.keys create --name panel --scope inspect --scope read
# çıkan iva_... anahtarını .env içindeki IVA_DASHBOARD_API_KEY alanına yapıştırın
```

**Tek görüntü (CLI, hızlı deneme):**
```bash
IVA_ENVIRONMENT=development python -m src.pipeline.inspection_pipeline \
    --image datasets/mvtec_ad/bottle/test/broken_large/000.png --product-id PROD_001 --save-overlay overlay.png
```
`--no-vlm` bayrağı yalnızca anomali tespitini çalıştırır ve sonuç bir saniyenin altında gelir.

**API ve panel, Windows'ta tek komutla:** `.env` dosyasını okur ve iki servisi ayrı pencerelerde başlatır.
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1
```

**API ve panel, elle:**
```bash
IVA_ENVIRONMENT=development uvicorn api.main:create_app --factory --host 127.0.0.1 --port 8000 --no-server-header
streamlit run dashboard/app.py
```
Panel `http://127.0.0.1:8501` adresinde açılır. Geliştirme modunda API dokümantasyonu
`http://127.0.0.1:8000/docs` adresindedir; production'da kapalıdır.

**Docker (production modu):**
```bash
docker compose up --build
```
API `127.0.0.1:8000`, panel `127.0.0.1:8501` adresinde çalışır. Production modunda `manifest_sha256` ve
sabitlenmiş `vlm.revision` zorunludur. Anahtar oluşturma adımları `docker-compose.yml` dosyasının başında
anlatılır.

> **CPU imajı notu:** Varsayılan `Dockerfile` yalnızca CPU içerir, ancak `vlm.load_in_4bit: true` CUDA ister.
> Bu ayarla API başlamaz (bilinçli olarak: güvenli tarafta kalır). CPU'da çalıştırmak için `configs/config.yaml`
> içinde `vlm.load_in_4bit: false` yapın (yavaştır; şüpheli ürün başına dakikalar sürebilir) veya
> `vlm.enabled: false` ile yalnızca anomali tespitini kullanın. GPU için `Dockerfile` başındaki CUDA notuna ve
> `docker-compose.yml` içindeki GPU bölümüne bakın.

---

## Makine API anahtarları

Her makineye veya istasyona kendi anahtarı verilir. Anahtarlar sunucuda komut satırından yönetilir;
bunun için bilinçli olarak bir HTTP uç noktası yoktur.

```bash
# Kamera istasyonu: yalnızca görüntü gönderebilir, sonuçları okuyamaz
python -m src.security.keys create --name hat1-kamera --scope inspect
# Panel: görüntü gönderir ve sonuçları okur
python -m src.security.keys create --name panel --scope inspect --scope read

python -m src.security.keys list                                 # gizli kısımlar asla gösterilmez
python -m src.security.keys rotate hat1-kamera --grace-hours 24  # yeni anahtar; eskisi 24 saat sonra kapanır
python -m src.security.keys revoke hat1-kamera                   # anında iptal, yeniden başlatma gerekmez
```

| Yetki | İzin verdiği işlemler |
|---|---|
| `inspect` | `POST /api/v1/inspections` |
| `read` | geçmiş, rapor, görüntü ve istatistik (`GET`) |

- Anahtar biçimi `iva_<12 karakter id>_<256 bit gizli kısım>`. Anahtar yalnızca oluşturulduğu anda bir kez
  gösterilir; veritabanında yalnızca SHA-256 hash'i saklanır.
- Varsayılan geçerlilik 365 gündür. `list` çıktısında süresinin dolmasına 30 günden az kalan anahtarlar
  `BİTİYOR` olarak işaretlenir.
- Geçersiz, süresi dolmuş veya iptal edilmiş bir anahtar `401` alır; anahtarın yetkisi olmayan bir işlem
  `403` alır.
- Her muayene kaydı, onu gönderen anahtarın id'sini saklar. Böylece her kaydın hangi makineden geldiği
  izlenebilir.

---

## API

```bash
curl -X POST http://127.0.0.1:8000/api/v1/inspections \
  -H "X-API-Key: $IVA_API_KEY" \
  -F "file=@urun.png" -F "product_id=SISE-HAT1"
```

| Metot | Yol | Yetki | Açıklama |
|---|---|---|---|
| POST | `/api/v1/inspections` | `inspect` | Görüntü yükler ve analiz eder (multipart: `file`, `product_id`) |
| GET | `/api/v1/inspections?limit=&offset=&product_id=&status=` | `read` | Geçmiş |
| GET | `/api/v1/inspections/{id}` | `read` | Rapor |
| GET | `/api/v1/inspections/{id}/images/{original\|overlay}` | `read` | Görüntü veya ısı haritası |
| GET | `/api/v1/stats` | `read` | Ürün bazlı istatistik |
| GET | `/health` | yok | Sağlık kontrolü |

---

## Güvenlik

Güvenlik bu projenin temel gereksinimidir. Tehdit modeli ve operatör kontrol listesi için
**[SECURITY.md](SECURITY.md)** dosyasına bakın. Özetle:

- **Model bütünlüğü:** Model dosyaları SHA-256 manifest zinciriyle doğrulanır; değiştirilmiş bir model
  yüklenmez. PatchCore pickle içermeyen OpenVINO biçiminde çalışır.
- **VLM sertleştirmesi:**
  - `trust_remote_code=False`, yalnızca safetensors ve Hub'dan kernel indirme kapalı.
  - Revizyon bir commit'e sabitlenir.
  - Çıktı enum ve uzunluk sınırlarıyla doğrulanır; görünmez ve yön değiştiren karakterler temizlenir.
- **Girdi güvenliği:** Dosya imzası ve decoder allow-list kontrol edilir, decompression bomb ve gövde boyutu
  sınırları uygulanır, metadata silinir.
- **API:**
  - Hash'lenmiş ve kapsamlı anahtarlar kullanılır.
  - Anahtar başına hız sınırı ve IP başına hatalı kimlik doğrulama sınırı vardır.
  - Güvenlik başlıkları (CSP, nosniff, DENY) ve TrustedHost uygulanır; CORS varsayılan olarak kapalıdır.
  - Hata mesajları iç ayrıntı sızdırmaz.
- **Panel:** Panel yalnızca API ile konuşur. Model çıktısı HTML olarak işlenmez, XSRF koruması açıktır ve
  art arda hatalı parola denemeleri kilitlenir.
- **Tedarik zinciri:** CI'da `pytest`, `ruff`, `bandit` ve `pip-audit` çalışır. Ayrı bir `ml-audit` iş akışı
  torch, transformers ve anomalib dahil tüm yığını haftalık olarak bilinen açıklara karşı tarar. Dependabot açıktır.
  Docker imajı root olmayan kullanıcıyla çalışır.

```bash
pytest                                   # 91 test; modeller olmadan çalışır (sahte dedektör ve VLM)
ruff check src api tests dashboard
bandit -r src api dashboard -c pyproject.toml
pip-audit -r requirements-app.txt
```

---

## Yol haritası

### ✅ Faz 1: Çekirdek sistem (tamamlandı)

- [x] Güvenli görüntü işleme, FastAPI, Streamlit paneli, PostgreSQL/SQLite, Docker
- [x] PatchCore eğitimi (`bottle`), metrikler, OpenVINO dışa aktarımı, manifest doğrulaması
- [x] Qwen3-VL ile Türkçe kusur açıklaması (4 GB GPU, katı JSON şeması)
- [x] Makine başına API anahtarları: kapsam, süre, döndürme, iptal, denetim izi
- [x] Uçtan uca değerlendirme (kaçırılan kusur 0/63, yanlış alarm 0/20)

### 🔜 Faz 2: Kameradan anlık çekim (yapılacak)

Şu an görüntüler dosya olarak yükleniyor. Bu fazın hedefi, görüntünün doğrudan makinedeki kameradan alınması.

- [ ] **Kamera çekim ajanı** (`edge/`): her istasyonda çalışan küçük bir servis.
  - USB, IP (RTSP) ve endüstriyel kameralardan (GenICam / GigE Vision) kare alır.
  - Çekimi sensör veya PLC sinyaliyle tetikler (ürün kameranın önüne geldiğinde).
  - Görüntüyü yalnızca `inspect` yetkili kendi anahtarıyla API'ye gönderir.
  - Ağ kesilirse kareleri yerel bir kuyrukta bekletir; varsayılan davranış güvenli taraftadır (sonuç
    alınamayan ürün `PASS` sayılmaz).
  - İsteğe bağlı olarak kararı PLC'ye geri bildirir (red kolu, alarm ışığı).
- [ ] **Panelden kamerayla çekim:** "Yeni analiz" sayfasına, dosya yüklemenin yanında tarayıcı kamerasıyla
  anlık fotoğraf seçeneği (`st.camera_input`). Tarayıcılar kameraya yalnızca HTTPS üzerinden izin verdiği için
  önünde TLS sonlandıran bir reverse proxy gerekir.
- [ ] Sabit ışık ve kamera açısı için kurulum rehberi; görüntü kalitesi eşiklerinin hatta göre kalibrasyonu.

### Faz 3 ve sonrası

- [ ] Kusur türü doğruluğu: ayrı bir sınıflandırıcı veya Qwen3-VL 4B/8B; LoRA/QLoRA ile ince ayar
- [ ] Çoklu kategori (kategori başına model) ve EfficientAD karşılaştırması
- [ ] Performans: GPU'da PatchCore, toplu çıkarım, görüntü/saniye ölçümleri
- [ ] Kendi ürün verisiyle eğitim ve etiketli veriyle eşik kalibrasyonu
- [ ] Ek veri setleri: [VisA](https://github.com/amazon-science/spot-diff),
      [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)

---

## Proje yapısı

```
├── api/main.py                         FastAPI uygulaması
├── dashboard/app.py                    Streamlit paneli
├── configs/config.yaml                 Sır içermeyen yapılandırma (eşikler, model ayarları)
├── src/
│   ├── preprocessing/image_processor.py    Güvenli görüntü yükleme, kalite kontrol
│   ├── anomaly_detection/                  train.py · predict.py · visualization.py
│   ├── vlm/                                model_loader.py · defect_analyzer.py
│   ├── pipeline/inspection_pipeline.py     Uçtan uca akış
│   ├── reporting/                          schemas.py · report_generator.py
│   ├── security/                           keys (CLI) · rate_limit · middleware · integrity
│   ├── storage/                            database.py · api_keys.py · image_store.py
│   └── utils/                              config.py · logging_setup.py
├── tests/                              91 test (modeller olmadan çalışır)
├── docs/images/                        README görselleri
├── scripts/run_local.ps1               Windows için yerel başlatma
├── datasets/  models/  data/           Git'e girmez (lisans, boyut, çalışma verisi)
├── Dockerfile · docker-compose.yml
└── SECURITY.md
```

---

## Lisanslar ve atıflar

- **Kod:** [MIT](LICENSE). MIT yalnızca bu deponun kaynak kodunu kapsar; görseller, veri setleri ve model
  ağırlıkları aşağıdaki kendi lisanslarına tabidir.
- **MVTec AD:** P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger, *"The MVTec Anomaly Detection
  Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*, IJCV 2021.
  Lisans: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  `docs/images/` altındaki görseller bu veri setinin test görüntülerinden türetilmiştir ve aynı lisansa
  tabidir: yalnızca ticari olmayan kullanım içindir. Ticari bir kurulumda modeli kendi ürün görüntülerinizle
  eğitmeniz gerekir.
- **Modeller:** Qwen3-VL ([Apache-2.0](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)) ve
  [Anomalib](https://github.com/open-edge-platform/anomalib) (Apache-2.0) kendi lisans koşullarıyla gelir.

> Bu sistem bir karar destek aracıdır. Kritik kalite kararları, eşikler kendi hattınızın verisiyle kalibre
> edilene kadar uzman onayıyla verilmelidir.
