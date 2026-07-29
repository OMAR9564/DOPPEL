# Feature Specification: Yuz Benzerligi ve Kimlik Dogrulama Servisi

**Feature Branch**: `001-face-similarity-service`

**Created**: 2026-07-29

**Status**: Draft

**Input**: User description: "FACE-SIMILARITY-SPEC.md"

## User Scenarios & Testing

### User Story 1 - Yuz Karsilastirma (1:1 Dogrulama) (Priority: P1)

Kullanici iki fotograf yukler, sistemin "aynı kisi mi?" sorusunu
cevaplamasini ister. Sistem kalite kontrolunden gecen fotograflar icin
benzerlik skoru, olasilik ve esik bilgisiyle birlikte karar doner.

**Why this priority**: Temel islev — kullaniciya dogrudan deger saglar.
Verify olmadan identify anlamsizdir.

**Independent Test**: Iki farkli kisinin fotografi ile 1:1 test
edilebilir. Beklenen: ayni kisi icin `match: true`, farkli kisiler icin
`match: false`.

**Acceptance Scenarios**:

1. **Given** sistem calisiyor, **When** ayni kisinin iki farkli fotografi
   `/v1/verify` ile gonderilir, **Then** response `match: true` doner,
   `score` ve `probability` degerleri 0-1 arasindadir.

2. **Given** sistem calisiyor, **When** farkli kisilerin fotograflari
   gonderilir, **Then** response `match: false` doner.

3. **Given** fotograf kalite kapisindan gecmez, **When** `/v1/verify`
   cagrilir, **Then** HTTP 422 ve `"ok": false` ile makine-okunur
   `reason` kodu doner.

---

### User Story 2 - Yuz Tanima (1:N Kimlik Bulma) (Priority: P1)

Kullanici bir fotograf yukler, sistemin kayitli galeride kisi aramasini
ister. Sistem esik degerlerine gore MATCH, AMBIGUOUS veya NO_MATCH karari
doner, aday listesiyle birlikte.

**Why this priority**: Identify ikinci temel islevdir. Verify ile birlikte
urunun tam degerini olusturur.

**Independent Test**: Galeriye kaydedilmis bir kisinin fotografi ile 1:N
test edilebilir. Beklenen: galerideki kisi `MATCH` ve dogru
`external_id` ile bulunur; galeride olmayan kisi `NO_MATCH` alir.

**Acceptance Scenarios**:

1. **Given** galeride kayitli bir kisi var, **When** ayni kisinin fotografi
   `/v1/identify` ile gonderilir, **Then** `decision: "MATCH"` ve dogru
   `external_id` doner.

2. **Given** galeri bos, **When** herhangi bir fotograf gonderilir,
   **Then** `decision: "NO_MATCH"` ve bos `candidates` doner.

3. **Given** galeride olmayan bir kisi, **When** fotografi gonderilir,
   **Then** `decision: "NO_MATCH"` doner.

4. **Given** top1 ve top2 skorlari cok yakin, **When** identify cagrilir,
   **Then** `decision: "AMBIGUOUS"` doner (sistem emin degil).

---

### User Story 3 - Yuz Kaydi (Enroll) (Priority: P2)

Kullanici bir kimlik bilgisi ve fotograf yukleyerek kisiyi galeriye
kaydeder. Ayni kullaniciya birden fazla yuz eklenebilir.

**Why this priority**: Kayit olmadan identify calismaz. Bu nedenle P1'den
sonraki en kritik islev.

**Independent Test**: Bir kullaniciyi enroll edip `/v1/identities`
ile listelemek.

**Acceptance Scenarios**:

1. **Given** gecerli bir fotograf, **When** `/v1/enroll` ile
   `external_id` ve fotograf gonderilir, **Then** HTTP 201, `"ok": true`
   ve yeni `identity_id` doner.

2. **Given** ayni `external_id` ile tekrar enroll, **When** ayni veya
   farkli fotograf gonderilir, **Then** yeni kimlik acilmaz, mevcut
   kimlige yeni yuz eklenir, `total_faces_for_identity` artar.

3. **Given** kalite kapisindan gecmeyen fotograf, **When** enroll
   edilmeye calisilir, **Then** HTTP 422 ve uygun `reason` doner.

---

### User Story 4 - Galeri Yonetimi (Priority: P2)

Kullanici galerideki kisileri listeler, siler ve sistem durumunu
goruntuler.

**Why this priority**: CRUD islemleri olmadan galeri kullanilamaz hale
gelir.

**Independent Test**: Bir kimlik enroll edilip silinebilir ve listelenebilir.

**Acceptance Scenarios**:

1. **Given** galeride kayitli kisiler var, **When** `GET /v1/identities`
   cagrilir, **Then** kisi listesi ve sayisi doner.

2. **Given** varolan bir `external_id`, **When** `DELETE /v1/identities/{id}`
   cagrilir, **Then** kimlik ve tum yuzleri silinir, silinen yuz sayisi
   doner.

3. **Given** olmayan bir `external_id`, **When** silinmeye calisilir,
   **Then** HTTP 404 doner.

4. **Given** sistem ayakta, **When** `GET /health` cagrilir, **Then**
   200 ve model adi, kisi/yuz sayisi, cohort/calibrasyon durumu doner.

---

### User Story 5 - Dogruluk Kalibrasyonu (Priority: P3)

Operator kendi verisiyle esik degerlerini kalibre eder ve sistemin
dogrulugunu olcer.

**Why this priority**: Varsayilan esikler yalnizca baslangic icindir.
Uretimde dogru sonuc icin kalibrasyon zorunludur, ancak MVP'den sonra
gelir.

**Independent Test**: Kalibrasyon scripti `--help` ile calisir ve gecerli
veriyle `calibration.json` uretir.

**Acceptance Scenarios**:

1. **Given** etiketli kisi fotograflari, **When** `scripts/calibrate.py`
   calistirilir, **Then** `calibration.json` olusur ve icinde `platt_a`,
   `platt_b`, `verify_threshold`, `target_far`, `achieved_tar` alanlari
   bulunur.

2. **Given** cohort goruntuleri, **When** `scripts/build_cohort.py`
   calistirilir, **Then** `cohort.npy` olusur.

3. **Given** kalibrasyon dosyasi yok, **When** sistem baslatilir, **Then**
   fallback degerlerle calisir.

---

### Edge Cases

- Cozulemeyecek kadar bulanik/kucuk/profil fotograf yuklenirse: 422 ile
  reddedilir, makine-okunur `reason` kodu doner.
- Gecersiz dosya (metin, bozuk JPEG) yuklenirse: `"invalid_image"` hatasi
  doner.
- 10 MB uzeri fotograf reddedilir: `"image_too_large"`.
- Iki ayri galeri ayni `external_id` ile farkli kisiler icerebilir
  (galery adiyla izole).
- Embedding vektoru asla response'ta donmez — yalnizca kalite ve skor
  bilgisi doner.
- Cohort yokken AS-norm otomatik olarak ham cosine'a indirgenir; sistem
  yine calisir.

## Requirements

### Functional Requirements

- **FR-001**: System MUST accept two images and return a 1:1 verification
  decision (match / no match) with cosine score and Platt-calibrated
  probability.
- **FR-002**: System MUST accept one image and return a 1:N identification
  decision (MATCH / AMBIGUOUS / NO_MATCH) with ranked candidates.
- **FR-003**: System MUST accept an image and an identifier to enroll a
  person into a named gallery.
- **FR-004**: System MUST support multiple face enrollments per identity;
  repeated enrollment adds a new face, does not create a duplicate
  identity.
- **FR-005**: System MUST allow deleting an identity and all associated
  face records from a gallery.
- **FR-006**: System MUST list all identities in a gallery with face
  counts.
- **FR-007**: System MUST provide a health endpoint reporting model,
  gallery size, cohort, and calibration status.
- **FR-008**: System MUST apply a quality gate to every uploaded image
  before scoring; failed images return HTTP 422 with a machine-readable
  reason code.
- **FR-009**: System MUST reject images exceeding 10 MB.
- **FR-010**: System MUST reject images that contain no detectable face.
- **FR-011**: System MUST support calibration via scripts that produce
  `calibration.json` and `cohort.npy` files.
- **FR-012**: System MUST operate without calibration files using
  fallback defaults.
- **FR-013**: System MUST provide a `/v1/embed` endpoint that returns
  quality metadata without exposing the embedding vector.

### Key Entities

- **Identity**: A person registered in the system. Has `external_id`
  (client-chosen unique key), `display_name`, gallery membership.
- **Face**: A single face enrollment belonging to an identity. Stores
  a 512-dim float32 embedding as a binary blob, quality score, and
  creation timestamp.
- **Gallery**: A named collection of identities. Isolates different
  recognition contexts (e.g., "employees" vs "guests"). Has a default
  gallery named "default".
- **GalleryIndex**: In-memory index rebuilt from the database on every
  write. Contains the full embedding matrix, identity metadata, and
  AS-norm cohort statistics.

## Success Criteria

- **SC-001**: A user can upload two photos of the same person and receive
  a match decision with score and probability in under 5 seconds.
- **SC-002**: A user can upload a photo of an enrolled person and receive
  the correct identity within 5 seconds.
- **SC-003**: Low-quality images (blurry, too small, extreme profile) are
  rejected with a clear machine-readable reason code — no silent
  degradation.
- **SC-004**: An operator can calibrate decision thresholds for their own
  dataset using the provided scripts, producing a calibration file that
  the service loads at startup.
- **SC-005**: The service runs without calibration files using sensible
  fallback defaults — no crash on first start.
- **SC-006**: The system clearly distinguishes "I am sure this is a match"
  (MATCH), "I am not sure" (AMBIGUOUS), and "this person is not in the
  gallery" (NO_MATCH).

## Assumptions

- Face images are provided as JPEG or PNG files via HTTP multipart upload;
  base64 or URL-based input is not supported.
- The deployment environment has internet access on first run for model
  weight download (~330 MB).
- Test fixture images are NOT committed to the repository; tests skip
  gracefully when fixtures are absent.
- The operator provides their own labeled dataset for calibration and
  evaluation — no training data ships with the system.
- GPU acceleration is not required; CPU-only inference is sufficient for
  the target scale (up to 100K faces).
- The system runs as a single-process HTTP service; no distributed
  or asynchronous processing is required.
- Compliance with biometric data regulations (GDPR, KVKK) is the
  deployer's responsibility — the system provides no built-in consent
  management, encryption, or auditing.
