# SPEC: Yüz Benzerliği ve Kimlik Doğrulama Servisi

> **KODLAYAN AJANA TALİMAT:** Bu doküman eksiksiz bir spesifikasyondur. Hiçbir konuda karar vermen, alternatif araştırman veya soru sorman gerekmez. Yazılanı harfiyen uygula. Bir şey belirsiz görünüyorsa **BÖLÜM 14 (Yapılmayacaklar)** listesini oku; muhtemelen orada yasaklanmıştır. Kod içi yorumlar ve değişken isimleri İngilizce olacaktır.

---

## 1. Proje Amacı

İki modda çalışan bir yüz tanıma HTTP servisi:

- **VERIFY (1:1):** İki fotoğraf verilir, "aynı kişi mi?" sorusu cevaplanır.
- **IDENTIFY (1:N):** Bir fotoğraf verilir, kayıtlı galeride kim olduğu aranır.

Modu son kullanıcı seçer; bunlar iki ayrı HTTP endpoint'idir.

---

## 2. Kesin Teknoloji Seçimleri

Bu tablo bağlayıcıdır. Başka kütüphane ekleme.

| Amaç | Seçim |
|---|---|
| Dil | Python 3.11 |
| Yüz tespiti + hizalama + embedding | `insightface`, model paketi `buffalo_l` |
| Model çalıştırma | `onnxruntime` (CPU) |
| Web framework | FastAPI + Uvicorn |
| Veritabanı | SQLite (tek dosya) |
| Vektör arama | NumPy matris çarpımı (brute-force). **FAISS/hnswlib KULLANMA.** |
| Görüntü işleme | OpenCV (`opencv-python-headless`) |
| Kalibrasyon | scikit-learn `LogisticRegression` |
| Test | pytest |

**Neden brute-force:** 100.000 yüze kadar NumPy matris çarpımı 20 ms'nin altındadır. ANN kütüphanesi eklemek bu ölçekte gereksiz karmaşıklıktır.

---

## 3. Klasör Yapısı

Tam olarak bu yapıyı oluştur. Fazladan dosya ekleme.

```
face-similarity/
├── requirements.txt
├── README.md
├── .gitignore
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── engine.py
│   ├── quality.py
│   ├── database.py
│   ├── gallery.py
│   ├── scoring.py
│   ├── schemas.py
│   └── main.py
├── scripts/
│   ├── build_cohort.py
│   ├── calibrate.py
│   └── evaluate.py
├── tests/
│   ├── __init__.py
│   ├── test_engine.py
│   ├── test_scoring.py
│   └── test_api.py
└── data/
    ├── .gitkeep
    ├── faces.db          (otomatik oluşur)
    ├── cohort.npy        (script ile oluşur)
    └── calibration.json  (script ile oluşur)
```

---

## 4. requirements.txt

Bu dosyayı birebir yaz. Versiyonları değiştirme.

```
fastapi==0.115.6
uvicorn[standard]==0.34.0
python-multipart==0.0.20
pydantic==2.10.4
insightface==0.7.3
onnxruntime==1.20.1
opencv-python-headless==4.10.0.84
numpy==1.26.4
scikit-learn==1.6.0
pytest==8.3.4
httpx==0.28.1
```

Kurulum komutu:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`insightface` ilk çalıştırmada `buffalo_l` modelini `~/.insightface/models/` altına indirir. İnternet gereklidir. Bu normaldir, hata değildir.

---

## 5. app/config.py

Tüm sabitler burada. Kodun başka yerinde sayı yazma (magic number yasak).

```python
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "faces.db"
COHORT_PATH = DATA_DIR / "cohort.npy"
CALIBRATION_PATH = DATA_DIR / "calibration.json"

# --- Model ---
MODEL_NAME = "buffalo_l"
EMBEDDING_DIM = 512
DET_SIZE = (640, 640)
ALIGN_SIZE = 112

# --- Quality gate (bu eşiklerin altındaki yüz REDDEDİLİR) ---
MIN_FACE_PIXELS = 60          # bbox kısa kenarı, piksel
MIN_DET_SCORE = 0.60          # detektör güven skoru
MIN_BLUR_VARIANCE = 40.0      # Laplacian varyansı
MIN_YAW_RATIO = 0.35          # 1.0 = tam cepheden, 0.0 = tam profil
MIN_QUALITY_SCORE = 0.35      # birleşik kalite skoru

# --- Karar eşikleri ---
# BU DEĞERLER BAŞLANGIÇ DEĞERLERİDİR.
# scripts/calibrate.py çalıştırıldıktan sonra calibration.json'daki
# değerler bunların yerine geçer. Kod her ikisini de desteklemelidir.
VERIFY_THRESHOLD = 0.45           # ham cosine
IDENTIFY_RAW_MIN = 0.40           # ham cosine alt sınırı (güvenlik bariyeri)
IDENTIFY_ASNORM_THRESHOLD = 1.50  # AS-norm skoru eşiği
MARGIN_THRESHOLD = 0.05           # top1 - top2 farkı; altındaysa AMBIGUOUS

# --- AS-norm ---
COHORT_TOPK = 300             # cohort skorlarından kaç tanesi kullanılacak
ASNORM_EPS = 1e-6             # sıfıra bölmeyi engeller

# --- API ---
DEFAULT_TOP_K = 5
MAX_TOP_K = 50
MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB
DEFAULT_GALLERY = "default"

# --- Kalibrasyon (Platt scaling) varsayılanları ---
# calibration.json yoksa bu değerler kullanılır (kalibrasyonsuz mod)
FALLBACK_PLATT_A = 12.0
FALLBACK_PLATT_B = -5.4
```

---

## 6. app/quality.py

Tek sorumluluğu: bir yüzün kullanılabilir olup olmadığına karar vermek ve 0..1 arası kalite skoru üretmek.

### 6.1 Fonksiyon: `compute_yaw_ratio(kps)`

Girdi: `kps`, shape `(5, 2)` NumPy dizisi. Sıra: `[sol_göz, sağ_göz, burun, sol_ağız, sağ_ağız]`.

```
left_eye_x  = kps[0][0]
right_eye_x = kps[1][0]
nose_x      = kps[2][0]

d_left  = abs(nose_x - left_eye_x)
d_right = abs(right_eye_x - nose_x)

if max(d_left, d_right) == 0: return 0.0
ratio = min(d_left, d_right) / max(d_left, d_right)
return float(ratio)   # 1.0 = cepheden, 0.0 = profil
```

### 6.2 Fonksiyon: `compute_blur_variance(aligned_bgr)`

```
gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
return float(cv2.Laplacian(gray, cv2.CV_64F).var())
```

### 6.3 Fonksiyon: `compute_quality(det_score, bbox, blur_var, yaw_ratio)`

```
w = bbox[2] - bbox[0]
h = bbox[3] - bbox[1]
short_side = min(w, h)

q_det   = clip(det_score, 0, 1)
q_size  = clip(short_side / 112.0, 0, 1)
q_blur  = clip(blur_var / 200.0, 0, 1)
q_pose  = clip(yaw_ratio / 0.80, 0, 1)

quality = 0.35*q_det + 0.20*q_size + 0.25*q_blur + 0.20*q_pose
return float(clip(quality, 0, 1))
```

`clip(x, a, b)` için `float(np.clip(x, a, b))` kullan.

### 6.4 Fonksiyon: `check_quality_gate(det_score, bbox, blur_var, yaw_ratio, quality) -> (bool, str)`

Sırayla kontrol et, **ilk başarısız olanın** sebebini döndür:

| Kontrol | Başarısızsa `reason` |
|---|---|
| `min(w,h) < MIN_FACE_PIXELS` | `"face_too_small"` |
| `det_score < MIN_DET_SCORE` | `"low_detection_confidence"` |
| `blur_var < MIN_BLUR_VARIANCE` | `"image_too_blurry"` |
| `yaw_ratio < MIN_YAW_RATIO` | `"extreme_head_pose"` |
| `quality < MIN_QUALITY_SCORE` | `"low_overall_quality"` |

Hepsi geçerse `(True, "ok")` döndür.

---

## 7. app/engine.py

Tek sorumluluğu: bayt dizisinden embedding üretmek. Bu modül veritabanı bilmez.

### 7.1 Singleton model yükleyici

Model **process başına bir kez** yüklenir. Her istekte yükleme YAPMA.

```python
import threading
import numpy as np
import cv2
import insightface
from insightface.utils import face_align
from app import config

_lock = threading.Lock()
_app = None
_rec = None

def get_models():
    global _app, _rec
    if _app is None:
        with _lock:
            if _app is None:
                a = insightface.app.FaceAnalysis(
                    name=config.MODEL_NAME,
                    providers=["CPUExecutionProvider"],
                )
                a.prepare(ctx_id=-1, det_size=config.DET_SIZE)
                _app = a
                _rec = a.models["recognition"]
    return _app, _rec
```

### 7.2 Fonksiyon: `decode_image(image_bytes) -> np.ndarray (BGR)`

```
if len(image_bytes) > config.MAX_IMAGE_BYTES: raise ValueError("image_too_large")
arr = np.frombuffer(image_bytes, dtype=np.uint8)
img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
if img is None: raise ValueError("invalid_image")
return img
```

### 7.3 Fonksiyon: `extract_face(image_bytes) -> dict`

Adımlar, sırayla:

1. `img = decode_image(image_bytes)`
2. `app, rec = get_models()`
3. `faces = app.get(img)`
4. `if len(faces) == 0:` → `{"ok": False, "reason": "no_face_detected"}`
5. **En büyük yüzü seç** (bbox alanı en büyük olan). Birden fazla yüz varsa hata verme, en büyüğünü kullan ve `faces_found` alanında sayıyı bildir.
6. Hizalanmış kırpım:
   ```python
   aligned = face_align.norm_crop(img, landmark=face.kps, image_size=config.ALIGN_SIZE)
   ```
7. Kalite ölçümleri:
   ```python
   yaw_ratio = compute_yaw_ratio(face.kps)
   blur_var  = compute_blur_variance(aligned)
   quality   = compute_quality(float(face.det_score), face.bbox, blur_var, yaw_ratio)
   passed, reason = check_quality_gate(...)
   if not passed: return {"ok": False, "reason": reason, "quality": quality}
   ```
8. **Flip TTA ile embedding** (bu adımı atlama, doğruluğu artırır):
   ```python
   flipped = cv2.flip(aligned, 1)
   f1 = rec.get_feat(aligned)[0].astype(np.float32)
   f2 = rec.get_feat(flipped)[0].astype(np.float32)
   f1 = f1 / (np.linalg.norm(f1) + 1e-10)
   f2 = f2 / (np.linalg.norm(f2) + 1e-10)
   emb = f1 + f2
   emb = emb / (np.linalg.norm(emb) + 1e-10)
   ```
9. Dönüş:
   ```python
   {
     "ok": True,
     "embedding": emb,                 # np.float32, shape (512,), L2-normalized
     "quality": quality,
     "det_score": float(face.det_score),
     "bbox": [float(x) for x in face.bbox],
     "yaw_ratio": yaw_ratio,
     "blur_variance": blur_var,
     "faces_found": len(faces),
   }
   ```

**KRİTİK KURAL:** Kayıt (enroll), doğrulama (verify) ve arama (identify) **aynı** `extract_face` fonksiyonunu çağırır. Bu üç yol için farklı işlem yapma. Asimetri doğruluğu bozar.

---

## 8. app/database.py

SQLite şeması. Bu SQL'i birebir kullan.

```sql
CREATE TABLE IF NOT EXISTS identities (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    gallery      TEXT NOT NULL DEFAULT 'default',
    external_id  TEXT NOT NULL,
    display_name TEXT,
    created_at   TEXT NOT NULL,
    UNIQUE (gallery, external_id)
);

CREATE TABLE IF NOT EXISTS faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    identity_id INTEGER NOT NULL,
    embedding   BLOB NOT NULL,
    quality     REAL NOT NULL,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (identity_id) REFERENCES identities(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_faces_identity ON faces(identity_id);
CREATE INDEX IF NOT EXISTS idx_identities_gallery ON identities(gallery);
```

**Embedding saklama formatı:** `emb.astype(np.float32).tobytes()` ile BLOB. Okurken `np.frombuffer(blob, dtype=np.float32)`. Başka format (JSON, base64, pickle) KULLANMA.

Bağlantı için:
```python
conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
conn.execute("PRAGMA foreign_keys = ON")
conn.row_factory = sqlite3.Row
```

Zaman damgası: `datetime.now(timezone.utc).isoformat()`.

---

## 9. app/gallery.py

Bellekte tutulan arama indeksi.

### 9.1 Sınıf: `GalleryIndex`

Alanlar:
```python
self.matrix: np.ndarray          # shape (N, 512), float32, satırlar L2-normalized
self.face_ids: np.ndarray        # shape (N,), int64
self.identity_ids: np.ndarray    # shape (N,), int64
self.identity_meta: dict         # {identity_id: {"external_id":..., "display_name":...}}
self.cohort_mu: np.ndarray       # shape (N,), float32  -- AS-norm için
self.cohort_sd: np.ndarray       # shape (N,), float32
self.gallery: str
self.lock = threading.RLock()
```

### 9.2 Metot: `rebuild()`

1. DB'den ilgili `gallery` için tüm `faces` + `identities` join'ini çek.
2. Embedding BLOB'larını `np.vstack` ile `(N, 512)` matrise doldur.
3. Kayıt yoksa `matrix = np.zeros((0, 512), dtype=np.float32)` ata (boş dizi hatası verme).
4. Cohort yüklüyse `_recompute_cohort_stats()` çağır.

### 9.3 Metot: `_recompute_cohort_stats()`

Cohort matrisi `C` shape `(K, 512)` (L2-normalized). Her galeri vektörü için:

```python
S = self.matrix @ C.T                       # (N, K)
k = min(config.COHORT_TOPK, C.shape[0])
topk = np.sort(S, axis=1)[:, -k:]           # her satırın en yüksek k skoru
self.cohort_mu = topk.mean(axis=1).astype(np.float32)
self.cohort_sd = topk.std(axis=1).astype(np.float32) + config.ASNORM_EPS
```

Cohort dosyası yoksa: `cohort_mu = zeros(N)`, `cohort_sd = ones(N)`. Bu durumda AS-norm ham cosine'a indirgenir ve sistem yine çalışır.

### 9.4 Metotlar

| Metot | Davranış |
|---|---|
| `add_identity(gallery, external_id, display_name)` | Varsa mevcut id'yi döndür, yoksa oluştur |
| `add_face(identity_id, embedding, quality)` | INSERT + `rebuild()` |
| `delete_identity(gallery, external_id)` | CASCADE ile sil + `rebuild()` |
| `size()` | `(identity_sayısı, face_sayısı)` döndür |

Her yazma işleminden sonra `rebuild()` çağırılır. Optimizasyon yapma.

### 9.5 Uygulama başlangıcı

FastAPI `lifespan` içinde:
1. DB şemasını oluştur.
2. `engine.get_models()` çağır (modeli önden yükle).
3. `cohort.npy` varsa yükle.
4. `calibration.json` varsa yükle.
5. `DEFAULT_GALLERY` için `GalleryIndex` oluştur ve `rebuild()` et.

Galeriler bir dict'te tutulur: `GALLERIES: dict[str, GalleryIndex]`. İstenen galeri yoksa o an oluşturulur.

---

## 10. app/scoring.py

### 10.1 `cosine(a, b) -> float`

Her iki vektör de zaten L2-normalized olduğu için:
```python
return float(np.dot(a, b))
```
Tekrar normalize etme.

### 10.2 `platt_probability(score) -> float`

```python
p = 1.0 / (1.0 + np.exp(-(A * score + B)))
```
`A`, `B` değerleri `calibration.json`'dan; yoksa `FALLBACK_PLATT_A` / `FALLBACK_PLATT_B`.

Dönen değer 0..1 arası, kullanıcıya yüzde olarak gösterilecek olasılıktır.

### 10.3 `verify(emb_a, emb_b) -> dict`

```python
score = cosine(emb_a, emb_b)
prob  = platt_probability(score)
match = score >= VERIFY_THRESHOLD
return {"score": score, "probability": prob, "match": match,
        "threshold": VERIFY_THRESHOLD}
```

### 10.4 `identify(query_emb, index, top_k) -> dict`

Adımlar, sırayla:

**Adım 1 — Ham skorlar**
```python
raw = index.matrix @ query_emb        # (N,)
```

**Adım 2 — AS-norm**

Sorgu tarafı istatistikleri:
```python
if cohort is not None:
    cs = cohort @ query_emb
    k = min(COHORT_TOPK, cohort.shape[0])
    top = np.sort(cs)[-k:]
    mu_q, sd_q = float(top.mean()), float(top.std()) + ASNORM_EPS
else:
    mu_q, sd_q = 0.0, 1.0

normed = 0.5 * ((raw - mu_q) / sd_q + (raw - index.cohort_mu) / index.cohort_sd)
```

**Adım 3 — Kimlik bazında toplama**

Her `identity_id` için o kimliğe ait yüzlerin **maksimum** skorunu al (ortalama DEĞİL):
```python
best_by_identity = {}   # identity_id -> (normed_score, raw_score, face_id)
```

**Adım 4 — Sırala ve kes**

`normed_score`'a göre azalan sırala, ilk `top_k` adayı al.

**Adım 5 — Karar**

```python
top1 = candidates[0] if candidates else None
top2 = candidates[1] if len(candidates) > 1 else None
margin = (top1.normed - top2.normed) if top2 else float(top1.normed) if top1 else 0.0

if top1 is None:
    decision = "NO_MATCH"
elif top1.raw < IDENTIFY_RAW_MIN or top1.normed < IDENTIFY_ASNORM_THRESHOLD:
    decision = "NO_MATCH"
elif margin < MARGIN_THRESHOLD:
    decision = "AMBIGUOUS"
else:
    decision = "MATCH"
```

Dönüş: `{"decision": ..., "margin": ..., "candidates": [...]}`

Her aday: `{"external_id", "display_name", "score" (normed), "raw_score", "probability" (platt(raw))}`.

**Neden üç durum:** Sistemin "emin değilim" diyebilmesi, yanlış eşleşmeden daha değerlidir. `AMBIGUOUS` cevabını asla `MATCH`'e çevirme.

---

## 11. API Sözleşmesi

Tüm görüntüler `multipart/form-data` ile yüklenir. Base64 kabul etme.

### 11.1 `GET /health`

```json
{"status": "ok", "model": "buffalo_l", "identities": 128, "faces": 512,
 "cohort_loaded": true, "calibrated": true}
```

### 11.2 `POST /v1/embed`

Form alanları: `image` (dosya).

**200 – başarılı**
```json
{"ok": true, "quality": 0.78, "det_score": 0.94, "yaw_ratio": 0.81,
 "blur_variance": 156.2, "faces_found": 1, "bbox": [104.0, 88.0, 236.0, 268.0]}
```
Embedding vektörünü response'ta DÖNDÜRME.

**422 – kalite reddi**
```json
{"ok": false, "reason": "image_too_blurry", "quality": 0.21}
```

### 11.3 `POST /v1/verify` (1:1 modu)

Form alanları: `image_a` (dosya), `image_b` (dosya).

**200**
```json
{
  "ok": true,
  "match": true,
  "score": 0.6421,
  "probability": 0.9713,
  "threshold": 0.45,
  "quality_a": 0.78,
  "quality_b": 0.71
}
```

**422** – herhangi bir görüntü kalite kapısını geçemezse:
```json
{"ok": false, "reason": "no_face_detected", "failed_image": "image_b"}
```

### 11.4 `POST /v1/identify` (1:N modu)

Form alanları: `image` (dosya), `gallery` (metin, opsiyonel, varsayılan `"default"`), `top_k` (tamsayı, opsiyonel, varsayılan 5, maksimum 50).

**200**
```json
{
  "ok": true,
  "decision": "MATCH",
  "margin": 0.83,
  "query_quality": 0.74,
  "gallery_size": 128,
  "candidates": [
    {"external_id": "u_1042", "display_name": "Ahmet Y.",
     "score": 2.91, "raw_score": 0.6810, "probability": 0.9841},
    {"external_id": "u_0377", "display_name": "Mehmet K.",
     "score": 2.08, "raw_score": 0.4120, "probability": 0.6032}
  ]
}
```

`decision` yalnızca şu üç değeri alır: `"MATCH"`, `"AMBIGUOUS"`, `"NO_MATCH"`.

### 11.5 `POST /v1/enroll`

Form alanları: `image` (dosya), `external_id` (metin, zorunlu), `display_name` (metin, opsiyonel), `gallery` (metin, opsiyonel).

**201**
```json
{"ok": true, "identity_id": 42, "face_id": 199, "external_id": "u_1042",
 "quality": 0.81, "total_faces_for_identity": 3}
```

Aynı `external_id` ile tekrar çağrılırsa yeni kimlik açma, mevcut kimliğe **yeni yüz ekle**. Kişi başına birden fazla yüz doğruluğu belirgin şekilde artırır.

### 11.6 `DELETE /v1/identities/{external_id}`

Query parametresi: `gallery` (opsiyonel).

**200**
```json
{"ok": true, "deleted_faces": 3}
```

**404** – kimlik yoksa.

### 11.7 `GET /v1/identities`

Query: `gallery` (opsiyonel).
```json
{"gallery": "default", "count": 128,
 "identities": [{"external_id": "u_1042", "display_name": "Ahmet Y.", "face_count": 3}]}
```

### 11.8 Hata formatı

Tüm hatalar aynı gövdeyi kullanır:
```json
{"ok": false, "reason": "<makine_okunur_kod>", "detail": "<insan_okunur_mesaj>"}
```

Geçerli `reason` kodları — **yalnızca bunlar**:
`no_face_detected`, `face_too_small`, `low_detection_confidence`, `image_too_blurry`,
`extreme_head_pose`, `low_overall_quality`, `invalid_image`, `image_too_large`,
`identity_not_found`, `empty_gallery`, `invalid_parameter`.

---

## 12. Scriptler

### 12.1 `scripts/build_cohort.py`

**Amaç:** AS-norm için referans vektör kümesi üretmek.

**Kullanım:**
```bash
python scripts/build_cohort.py --input-dir /path/to/cohort_images --output data/cohort.npy
```

**Kurallar:**
- Girdi klasöründeki tüm `.jpg .jpeg .png .webp` dosyaları taranır (alt klasörler dahil).
- Her görüntüden `engine.extract_face` ile bir embedding çıkarılır; kalite kapısını geçemeyen atlanır.
- **Cohort'taki kişiler galeride bulunmamalıdır.** Script bunu doğrulayamaz; README'de büyük harfle uyar.
- Hedef: 2.000–5.000 farklı kişiden birer görüntü. 500'ün altındaysa uyarı bas ama yine de yaz.
- Çıktı: `np.float32`, shape `(K, 512)`, satırlar L2-normalized, `np.save` ile.
- İlerlemeyi her 100 görüntüde bir stdout'a yaz.

### 12.2 `scripts/calibrate.py`

**Amaç:** Eşikleri ve Platt katsayılarını gerçek veriden hesaplamak.

**Girdi klasör yapısı** (zorunlu format):
```
labeled/
├── person_001/  img1.jpg  img2.jpg  img3.jpg
├── person_002/  img1.jpg  img2.jpg
└── ...
```
Klasör adı = kimlik etiketi. En az 2 fotoğrafı olan klasörler kullanılır.

**Kullanım:**
```bash
python scripts/calibrate.py --input-dir labeled/ --output data/calibration.json
```

**Algoritma:**
1. Tüm görüntülerden embedding çıkar, etiketleriyle sakla.
2. **Pozitif çiftler:** aynı klasör içindeki tüm ikili kombinasyonlar (en fazla 50.000, fazlaysa rastgele örnekle, `random.seed(42)`).
3. **Negatif çiftler:** farklı klasörlerden rastgele çiftler. Sayı = pozitif sayısının 20 katı, en fazla 1.000.000.
4. Tüm çiftler için cosine skoru hesapla.
5. **Platt scaling:** `LogisticRegression(solver="lbfgs")` ile `X = scores.reshape(-1,1)`, `y = labels`. `A = clf.coef_[0][0]`, `B = clf.intercept_[0]`.
6. **Eşik seçimi:** negatif skorları azalan sırala. Hedef FAR için eşik = negatiflerin `(1 - FAR)` yüzdelik dilimi.
   - Negatif çift sayısı ≥ 100.000 ise hedef FAR = `1e-4`
   - 10.000–100.000 arası ise `1e-3`
   - 10.000'den az ise `1e-2` ve stdout'a **UYARI: yetersiz negatif çift, eşik güvenilir değil** yaz.
7. Seçilen eşikte TAR hesapla (o eşiği geçen pozitiflerin oranı).
8. `IDENTIFY_ASNORM_THRESHOLD` için: cohort yüklüyse aynı negatif çiftleri AS-norm'layıp aynı FAR seviyesindeki değeri hesapla; cohort yoksa `null` yaz.

**Çıktı `calibration.json`:**
```json
{
  "created_at": "2026-07-28T10:00:00+00:00",
  "platt_a": 12.84,
  "platt_b": -5.61,
  "verify_threshold": 0.4612,
  "identify_asnorm_threshold": 1.62,
  "target_far": 1e-4,
  "achieved_tar": 0.9871,
  "n_positive_pairs": 8421,
  "n_negative_pairs": 168420,
  "n_identities": 190
}
```

Uygulama açılışta bu dosyayı okur ve `config.py`'daki başlangıç değerlerinin yerine koyar.

### 12.3 `scripts/evaluate.py`

**Amaç:** Sistemin gerçek doğruluğunu ölçmek. Accuracy raporlama.

**Kullanım:**
```bash
python scripts/evaluate.py --input-dir labeled_test/ --mode verify
python scripts/evaluate.py --input-dir labeled_test/ --mode identify
```

**`--mode verify` çıktısı:**
```
TAR @ FAR=1e-2 : 0.9954
TAR @ FAR=1e-3 : 0.9891
TAR @ FAR=1e-4 : 0.9712
EER            : 0.0081
```

**`--mode identify` çıktısı (açık küme protokolü):**
- Kimliklerin %50'si galeriye alınır (her birinden 1 foto), kalan fotoları sorgu olur → **genuine sorgular**
- Diğer %50 hiç galeriye alınmaz, tüm fotoları sorgu olur → **impostor sorgular**
```
Rank-1 (kapalı küme)   : 0.9823
FNIR @ FPIR=0.10       : 0.0410
FNIR @ FPIR=0.01       : 0.0932
Gallery size           : 95
```

**Kural:** Bölme her zaman `random.seed(42)` ile yapılır ki sonuçlar tekrarlanabilir olsun.

---

## 13. Testler

Her test dosyası için gereken testler. Fazlasını yazma.

### `tests/test_engine.py`
1. `test_decode_valid_image` — geçerli JPEG baytları için `decode_image` ndarray döndürür.
2. `test_decode_invalid_bytes` — bozuk baytlar için `ValueError("invalid_image")` fırlatır.
3. `test_yaw_ratio_frontal` — simetrik kps için oran > 0.9.
4. `test_yaw_ratio_profile` — burun sol göze bitişik kps için oran < 0.2.
5. `test_embedding_is_normalized` — gerçek bir yüz fotoğrafı için `‖emb‖ ≈ 1.0` (tolerans 1e-5).
6. `test_same_image_scores_one` — aynı görüntünün iki embedding'i arasında cosine > 0.99.

### `tests/test_scoring.py`
1. `test_cosine_identical` — aynı vektör → 1.0.
2. `test_cosine_orthogonal` — dik vektörler → 0.0.
3. `test_platt_monotonic` — skor arttıkça olasılık artar.
4. `test_identify_empty_gallery` — boş indekste `decision == "NO_MATCH"`, `candidates == []`.
5. `test_identify_ambiguous` — top1 ve top2 birbirine çok yakınsa `decision == "AMBIGUOUS"`.
6. `test_asnorm_without_cohort` — cohort yokken AS-norm skoru ham skora eşittir.

### `tests/test_api.py`
FastAPI `TestClient` ile:
1. `test_health` — 200 ve `status == "ok"`.
2. `test_enroll_then_identify` — enroll et, aynı fotoyla identify → `decision == "MATCH"` ve doğru `external_id`.
3. `test_verify_same_person` — aynı kişinin iki fotosu → `match == true`.
4. `test_verify_different_person` — farklı kişiler → `match == false`.
5. `test_identify_unknown_person` — galeride olmayan kişi → `decision == "NO_MATCH"`.
6. `test_delete_identity` — sil, sonra identify → `NO_MATCH`.
7. `test_invalid_image_returns_422` — metin dosyası yükle → 422 ve `reason == "invalid_image"`.

Testler için `tests/fixtures/` altına en az 3 kişiden 2'şer fotoğraf koy. Fotoğraf yoksa testler `pytest.skip` ile atlanır, hata vermez.

---

## 14. YAPILMAYACAKLAR

Bu listedeki her madde yasaktır. İhlal edersen çıktı reddedilir.

1. `face_recognition`, `dlib`, `deepface`, `facenet-pytorch` **kullanma**. Sadece `insightface`.
2. FAISS, hnswlib, Annoy, Milvus, pgvector **ekleme**. NumPy matris çarpımı yeterli.
3. Kimlik doğrulama, JWT, API key, rate limiting **ekleme**. Bu ayrı bir iştir.
4. Docker, Kubernetes, CI/CD dosyası **oluşturma**.
5. Frontend, HTML sayfası, Gradio/Streamlit arayüzü **yazma**. Sadece JSON API.
6. Redis, Celery, RabbitMQ **ekleme**. Tüm işlemler senkron.
7. GPU kodu, `CUDAExecutionProvider`, `torch` **ekleme**.
8. `config.py` dışında **hiçbir yerde sayısal sabit tanımlama**.
9. Embedding'i pickle veya JSON ile saklama; sadece `float32.tobytes()` BLOB.
10. Kendi kafandan **yeni endpoint uydurma**. Bölüm 11'deki 7 endpoint dışı yok.
11. `reason` kodlarına yeni değer **ekleme**. Bölüm 11.8'deki liste kapalıdır.
12. `AMBIGUOUS` kararını `MATCH` veya `NO_MATCH`'e **çevirme**.
13. Enroll ve identify için farklı ön işleme **yapma**. İkisi de `extract_face` çağırır.
14. Flip TTA adımını **atlama**.
15. Doğruluk metriği olarak **accuracy raporlama**. Bölüm 12.3'teki metrikler kullanılır.
16. Bir görüntüde birden fazla yüz varsa hata verme — en büyüğünü seç.
17. `alembic` veya ORM (SQLAlchemy, Django ORM) **ekleme**. Ham `sqlite3` kullan.

---

## 15. Kabul Kriterleri

Proje şu koşulların **hepsi** sağlandığında tamamdır:

- [ ] `pip install -r requirements.txt` hatasız çalışır.
- [ ] `uvicorn app.main:app` çalışır, `GET /health` 200 döner.
- [ ] Bölüm 3'teki dosya yapısı birebir mevcuttur, fazla/eksik dosya yoktur.
- [ ] Bölüm 11'deki 7 endpoint'in tümü belirtilen gövdelerle çalışır.
- [ ] `pytest` çalıştırıldığında tüm testler geçer (fixture yoksa atlanır, başarısız olmaz).
- [ ] `config.py` dışında hiçbir dosyada çıplak sayısal eşik yoktur.
- [ ] Aynı kişinin iki farklı fotoğrafı `/v1/verify` ile `match: true` verir.
- [ ] Farklı iki kişi `match: false` verir.
- [ ] Enroll edilmiş bir kişi `/v1/identify` ile `MATCH` ve doğru `external_id` ile bulunur.
- [ ] Galeride olmayan bir kişi `NO_MATCH` alır.
- [ ] Bulanık/çok küçük/profil bir görüntü 422 ve doğru `reason` kodu ile reddedilir.
- [ ] `scripts/build_cohort.py`, `scripts/calibrate.py`, `scripts/evaluate.py` `--help` ile çalışır.
- [ ] `cohort.npy` ve `calibration.json` **yokken de** sistem tam çalışır (fallback değerlerle).
- [ ] README.md kurulum, çalıştırma, kalibrasyon ve KVKK uyarısını içerir.

---

## 16. Uygulama Sırası

Bu sırayla ilerle. Her adım bitmeden sonrakine geçme.

| # | Görev | Bitince test |
|---|---|---|
| T1 | `requirements.txt`, klasör yapısı, `.gitignore` | `pip install` çalışır |
| T2 | `config.py` — tüm sabitler | import edilir |
| T3 | `quality.py` — 4 fonksiyon | `test_engine.py` 3-4 geçer |
| T4 | `engine.py` — model yükleme + `extract_face` | `test_engine.py` tümü geçer |
| T5 | `database.py` — şema + bağlantı | tablolar oluşur |
| T6 | `gallery.py` — `GalleryIndex` | boş indeks kurulur |
| T7 | `scoring.py` — cosine, platt, verify, identify | `test_scoring.py` geçer |
| T8 | `schemas.py` — Pydantic modelleri | import edilir |
| T9 | `main.py` — 7 endpoint + lifespan | `test_api.py` geçer |
| T10 | `scripts/build_cohort.py` | `--help` çalışır |
| T11 | `scripts/calibrate.py` | `--help` çalışır |
| T12 | `scripts/evaluate.py` | `--help` çalışır |
| T13 | `README.md` | Bölüm 15 kontrolü |

---

## 17. README.md İçeriği

README şu 6 bölümü içermelidir:

1. **Kurulum** — venv, pip install, ilk çalıştırmada model indirme uyarısı.
2. **Çalıştırma** — `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
3. **Kullanım** — her endpoint için bir `curl` örneği.
4. **Kalibrasyon** — cohort oluşturma ve calibrate adımları, **"varsayılan eşikler üretimde kullanılmamalıdır"** uyarısı.
5. **Sınırlamalar** — şu maddeler aynen yazılır:
   - Bu sistem **canlılık (liveness) kontrolü içermez**. Ekrandan gösterilen bir fotoğraf gerçek yüz gibi kabul edilir. Kimlik doğrulama amacıyla tek başına kullanılamaz.
   - Doğruluk, kalibrasyonun yapıldığı veri dağılımına bağlıdır. Farklı kamera/ışık koşullarında yeniden kalibrasyon gerekir.
   - Galeri büyüdükçe 1:N yanlış eşleşme olasılığı artar; eşik galeri boyutuna göre yeniden ayarlanmalıdır.
6. **Yasal uyarı** — Yüz verisi Türkiye'de KVKK kapsamında **özel nitelikli kişisel veridir**. İşlenmesi açık rıza gerektirir; şifreli saklama, erişim kaydı ve saklama süresi politikası zorunludur. Bu depo hukuki uyumluluk sağlamaz.
