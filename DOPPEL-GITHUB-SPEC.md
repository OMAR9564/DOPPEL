# SPEC-2: DOPPEL — GitHub Repository Standardı

> **KODLAYAN AJANA TALİMAT:** Bu doküman `FACE-SIMILARITY-SPEC.md`'nin devamıdır ve o dokümandaki **Bölüm 14, madde 4'ü geçersiz kılar**: CI/CD ve Docker dosyaları artık ZORUNLUDUR. Diğer tüm yasaklar geçerlidir. Bu dokümandaki dosyaları birebir oluştur, içeriklerini değiştirme.

---

## 1. Proje Adı

**DOPPEL**

- Repo adı: `doppel`
- Python paketi: `doppel/` (önceki spec'teki `app/` klasörünü `doppel/` olarak yeniden adlandır)
- Import: `from doppel import engine`
- Uvicorn komutu: `uvicorn doppel.main:app`

**Kaynak:** *doppelgänger* — "birebir benzeyen kişi". Proje tam olarak bunu ölçer. Kısa, telaffuzu kolay, teknik olmayan biri bile ne yaptığını tahmin eder.

**GitHub açıklaması** (repo ayarlarına birebir bu yazılır):
```
High-accuracy face similarity engine. ArcFace embeddings, AS-norm scoring, calibrated thresholds. 1:1 verification and 1:N identification over a JSON API.
```

**GitHub topics** (repo ayarları → Topics, birebir bu 12 etiket):
```
face-recognition  face-verification  arcface  insightface  biometrics
computer-vision  fastapi  onnxruntime  python  machine-learning
face-embeddings  identity-verification
```

**Website alanı:** boş bırak (deploy edilmiş demo yoksa).

---

## 2. Nihai Klasör Yapısı

```
doppel/
├── .github/
│   ├── workflows/
│   │   └── ci.yml
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml
│   │   ├── feature_request.yml
│   │   └── config.yml
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── dependabot.yml
├── doppel/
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
│   ├── conftest.py
│   ├── test_engine.py
│   ├── test_scoring.py
│   └── test_api.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EVALUATION.md
│   └── API.md
├── examples/
│   └── curl_examples.sh
├── data/
│   └── .gitkeep
├── .dockerignore
├── .editorconfig
├── .gitignore
├── .pre-commit-config.yaml
├── CHANGELOG.md
├── CONTRIBUTING.md
├── Dockerfile
├── LICENSE
├── Makefile
├── README.md
├── SECURITY.md
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## 3. Dosya İçerikleri

### 3.1 `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
coverage.xml
htmlcov/

# Project data — ASLA COMMIT EDİLMEZ
data/*.db
data/*.npy
data/*.json
!data/.gitkeep
tests/fixtures/
*.onnx
models/

# OS / editor
.DS_Store
.idea/
.vscode/
*.swp
```

> **KRİTİK:** `tests/fixtures/` gitignore'dadır. Gerçek insan yüzü fotoğrafları **hiçbir koşulda** repoya commit edilmez. Bu hem KVKK/GDPR ihlalidir hem de repoyu profesyonellikten uzaklaştırır.

### 3.2 `LICENSE`

**Apache License 2.0** kullan. (MIT değil — Apache-2.0 açık patent lisansı içerir, biyometri gibi patent yoğun bir alanda kullanıcıya net koruma verir ve kurumsal kullanıcılar için tercih edilir.)

Metni `https://www.apache.org/licenses/LICENSE-2.0.txt` adresinden birebir kopyala. Telif satırı:
```
Copyright 2026 <AD SOYAD>
```

### 3.3 `pyproject.toml`

```toml
[project]
name = "doppel"
version = "0.1.0"
description = "High-accuracy face similarity engine with calibrated thresholds"
readme = "README.md"
requires-python = ">=3.11"
license = { text = "Apache-2.0" }

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "UP", "B", "SIM", "RUF"]
ignore = ["E501"]

[tool.ruff.lint.isort]
known-first-party = ["doppel"]

[tool.mypy]
python_version = "3.11"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
ignore_missing_imports = true
exclude = ["tests/"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short"
```

`requirements.txt`'e ekle:
```
ruff==0.8.6
mypy==1.14.1
pre-commit==4.0.1
pytest-cov==6.0.0
```

### 3.4 `.pre-commit-config.yaml`

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.8.6
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format

  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-added-large-files
        args: [--maxkb=500]
      - id: check-merge-conflict
      - id: detect-private-key
```

### 3.5 `.github/workflows/ci.yml`

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install ruff==0.8.6 mypy==1.14.1
      - name: Lint
        run: ruff check .
      - name: Format check
        run: ruff format --check .
      - name: Type check
        run: mypy doppel/

  test:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
          cache: pip
      - name: Cache InsightFace models
        uses: actions/cache@v4
        with:
          path: ~/.insightface
          key: insightface-buffalo_l-v1
      - run: pip install -r requirements.txt
      - name: Run tests
        run: pytest --cov=doppel --cov-report=xml --cov-report=term
```

> Testler fixture fotoğrafı bulamazsa `pytest.skip` ile atlanır. CI bu yüzden **yeşil kalır**. `conftest.py` bunu sağlamalıdır.

### 3.6 `.github/dependabot.yml`

```yaml
version: 2
updates:
  - package-ecosystem: pip
    directory: "/"
    schedule:
      interval: monthly
    open-pull-requests-limit: 5
    commit-message:
      prefix: "chore(deps)"

  - package-ecosystem: github-actions
    directory: "/"
    schedule:
      interval: monthly
    commit-message:
      prefix: "chore(ci)"
```

### 3.7 `.github/PULL_REQUEST_TEMPLATE.md`

```markdown
## What

<!-- One sentence: what does this PR change? -->

## Why

<!-- What problem does it solve? Link issues with "Closes #123" -->

## How

<!-- Key implementation decisions a reviewer should know about -->

## Accuracy impact

<!-- Does this change scoring, thresholds, or preprocessing?
     If yes, paste before/after output of `make eval`. If no, write "None". -->

## Checklist

- [ ] `make check` passes locally
- [ ] Tests added or updated
- [ ] No hard-coded constants outside `doppel/config.py`
- [ ] No face images or model weights committed
- [ ] Docs updated if the API changed
```

### 3.8 `.github/ISSUE_TEMPLATE/bug_report.yml`

```yaml
name: Bug report
description: Something does not work as documented
labels: ["bug"]
body:
  - type: textarea
    id: what-happened
    attributes:
      label: What happened
    validations:
      required: true
  - type: textarea
    id: expected
    attributes:
      label: What you expected
    validations:
      required: true
  - type: textarea
    id: repro
    attributes:
      label: Steps to reproduce
      placeholder: |
        1. Start the server with ...
        2. Send this request ...
        3. See error
    validations:
      required: true
  - type: input
    id: version
    attributes:
      label: Doppel version / commit
    validations:
      required: true
  - type: dropdown
    id: os
    attributes:
      label: OS
      options: [Linux, macOS, Windows]
    validations:
      required: true
  - type: markdown
    attributes:
      value: "**Do not attach photographs of real people.** Use synthetic images or describe the input instead."
```

### 3.9 `.github/ISSUE_TEMPLATE/feature_request.yml`

```yaml
name: Feature request
description: Suggest an improvement
labels: ["enhancement"]
body:
  - type: textarea
    id: problem
    attributes:
      label: Problem
      description: What are you unable to do today?
    validations:
      required: true
  - type: textarea
    id: proposal
    attributes:
      label: Proposed solution
    validations:
      required: true
  - type: textarea
    id: alternatives
    attributes:
      label: Alternatives considered
```

### 3.10 `.github/ISSUE_TEMPLATE/config.yml`

```yaml
blank_issues_enabled: false
```

### 3.11 `Makefile`

```makefile
.PHONY: install dev lint format typecheck test check run cohort calibrate eval clean

install:
	pip install -r requirements.txt

dev: install
	pre-commit install

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy doppel/

test:
	pytest --cov=doppel --cov-report=term

check: lint typecheck test

run:
	uvicorn doppel.main:app --host 0.0.0.0 --port 8000 --reload

cohort:
	python scripts/build_cohort.py --input-dir $(DIR) --output data/cohort.npy

calibrate:
	python scripts/calibrate.py --input-dir $(DIR) --output data/calibration.json

eval:
	python scripts/evaluate.py --input-dir $(DIR) --mode verify
	python scripts/evaluate.py --input-dir $(DIR) --mode identify

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
```

### 3.12 `Dockerfile`

```dockerfile
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    INSIGHTFACE_HOME=/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY doppel/ ./doppel/
COPY scripts/ ./scripts/

RUN useradd -m -u 1000 doppel && mkdir -p /srv/data /models && chown -R doppel /srv /models
USER doppel

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "doppel.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 3.13 `docker-compose.yml`

```yaml
services:
  doppel:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/srv/data
      - models:/models
    restart: unless-stopped

volumes:
  models:
```

`models` volume'ü kritiktir: `buffalo_l` ağırlıkları ~330 MB'tır ve her container yeniden başlatmasında tekrar indirilmemelidir. Ağırlıklar imaja **gömülmez**, repoya **commit edilmez**.

### 3.14 `.dockerignore`

```
.git
.venv
__pycache__
.pytest_cache
.ruff_cache
.mypy_cache
data/*
tests/
docs/
examples/
*.md
```

### 3.15 `.editorconfig`

```ini
root = true

[*]
charset = utf-8
end_of_line = lf
insert_final_newline = true
trim_trailing_whitespace = true
indent_style = space
indent_size = 4

[*.{yml,yaml,json,md}]
indent_size = 2

[Makefile]
indent_style = tab
```

### 3.16 `CHANGELOG.md`

[Keep a Changelog](https://keepachangelog.com) formatı, [Semantic Versioning](https://semver.org).

```markdown
# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-07-29

### Added
- 1:1 face verification endpoint with Platt-calibrated probability output
- 1:N identification endpoint with AS-norm score normalisation
- Quality gate rejecting blurry, small, or extreme-pose faces
- Flip test-time augmentation for embedding extraction
- Threshold calibration script targeting a fixed false match rate
- Open-set evaluation script reporting TAR@FAR and FNIR@FPIR
- Docker image and CI pipeline
```

### 3.17 `SECURITY.md`

```markdown
# Security Policy

## Reporting a vulnerability

Please do not open a public issue for security problems.
Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability)
on this repository. You can expect an initial response within 7 days.

## Scope

In scope: authentication bypass in the API layer, injection flaws,
denial of service through crafted images, and leakage of stored embeddings.

Out of scope: presentation attacks (printed photos, replayed video).
Doppel ships **no liveness detection** and is documented as unsuitable for
unsupervised identity verification. See the Limitations section of the README.

## Handling biometric data

Face embeddings are personal data under GDPR Article 9 and Turkish KVKK Article 6.
Deployments must encrypt the database at rest, restrict access, log every read,
and define a retention period. This repository provides none of these by default.
```

### 3.18 `CONTRIBUTING.md`

Şu bölümleri içerir:

1. **Development setup** — `make dev`
2. **Before you push** — `make check` geçmeli
3. **Branch naming** — `feat/<konu>`, `fix/<konu>`, `docs/<konu>`, `chore/<konu>`
4. **Commit format** — Bölüm 4
5. **Pull requests** — `main`'e doğrudan push yasak, en az 1 onay, CI yeşil olmalı
6. **Accuracy-affecting changes** — skorlama, eşik veya ön işlemeyi değiştiren her PR, `make eval` çıktısını öncesi/sonrası olarak PR açıklamasına eklemek zorundadır. **Ölçüm olmadan doğruluk iddiası kabul edilmez.**
7. **Never commit** — yüz fotoğrafı, model ağırlığı, `.db` dosyası, `calibration.json`

---

## 4. Commit Kuralları

**Conventional Commits** zorunludur. Format:

```
<type>(<scope>): <özet>
```

- `<type>`: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`
- `<scope>` (opsiyonel): `engine`, `scoring`, `gallery`, `api`, `quality`, `scripts`, `deps`
- Özet: İngilizce, küçük harfle başlar, emir kipi, sonda nokta yok, en fazla 72 karakter

**Doğru:**
```
feat(scoring): add AS-norm score normalisation for 1:N search
fix(quality): reject faces with yaw ratio below threshold
perf(gallery): rebuild index with a single matrix allocation
docs(readme): add calibration walkthrough
```

**Yanlış** (bunları asla yazma):
```
update
fixed bug
WIP
changes
asdasd
Update main.py
```

Gövde gerekiyorsa boş satırdan sonra, satır başına 72 karakter. Breaking change varsa `feat!:` ve gövdede `BREAKING CHANGE:` satırı.

**Tek satırlık kural:** Bir commit mesajı, koda bakmadan neyin neden değiştiğini anlatmalıdır.

---

## 5. Branch ve Release Kuralları

- Varsayılan branch: `main`. Her zaman çalışır durumda.
- `main`'e doğrudan push **kapalı** (Settings → Branches → Branch protection rule):
  - Require a pull request before merging
  - Require status checks to pass: `lint`, `test (3.11)`, `test (3.12)`
  - Require branches to be up to date before merging
  - Require conversation resolution before merging
- Merge stratejisi: **Squash and merge**. Merge commit ve rebase merge kapatılır.
- Feature branch ömrü en fazla birkaç gün. Uzun süren branch yok.
- Release: `v0.1.0` gibi git tag + GitHub Release. Release notu `CHANGELOG.md`'nin ilgili bölümüdür.
- Versiyon artırma: davranış değişmeden düzeltme → patch, yeni endpoint/özellik → minor, API sözleşmesi kırılırsa → major.

---

## 6. README.md — Zorunlu Yapı

README bu repoda **en önemli dosyadır**. Aşağıdaki sırayı ve içeriği birebir uygula.

### Bölüm sırası

```
1.  Başlık + tek cümlelik tanım
2.  Badge satırı
3.  Ne yapar / ne yapmaz (2 paragraf, en fazla)
4.  Demo — terminal çıktısı bloğu
5.  Quickstart (60 saniye)
6.  Nasıl çalışır — pipeline diyagramı
7.  Neden bu tasarım (3 teknik karar)
8.  API referansı (tablo + 2 örnek)
9.  Kalibrasyon (ZORUNLU adım vurgusu)
10. Doğruluk / değerlendirme
11. Limitations & Responsible Use
12. Development
13. License
```

### Yazım kuralları

- Tamamı **İngilizce**.
- Birinci tekil şahıs yok ("I built this" yerine "Doppel does X").
- Emoji yok. Aşırı badge yok (en fazla 5).
- İlk ekran (scroll etmeden görünen kısım) şu soruyu cevaplamalı: *bu ne, doğru mu çalışıyor, nasıl denerim.*
- Abartılı iddia yok. Ölçülmemiş hiçbir sayı yazılmaz. "State of the art" yazma.

### 6.1 Başlık ve badge bloğu

```markdown
# Doppel

High-accuracy face similarity engine. ArcFace embeddings, AS-norm scoring,
calibrated decision thresholds. 1:1 verification and 1:N identification over a JSON API.

[![CI](https://github.com/<USER>/doppel/actions/workflows/ci.yml/badge.svg)](https://github.com/<USER>/doppel/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
```

### 6.2 Ne yapar / ne yapmaz

```markdown
Doppel answers two questions:

- **Are these two faces the same person?** (1:1 verification)
- **Who is this face, among the people I know?** (1:N identification)

It is a scoring engine, not an identity platform. It ships no user management,
no liveness detection, and no web interface — it exposes embeddings, calibrated
scores, and explicit decisions, and leaves policy to the caller.
```

### 6.3 Demo bloğu

Gerçek bir terminal çıktısı yapıştır (uydurma sayı yazma):

```markdown
## Demo

```console
$ curl -s -F image_a=@a.jpg -F image_b=@b.jpg localhost:8000/v1/verify | jq
{
  "ok": true,
  "match": true,
  "score": 0.6421,
  "probability": 0.9713,
  "threshold": 0.4612,
  "quality_a": 0.78,
  "quality_b": 0.71
}
```
```

Ekran görüntüsü eklenecekse `docs/assets/` altına konur, gerçek insan yüzü **kullanılmaz** — sentetik yüz veya bulanıklaştırılmış görsel kullanılır.

### 6.4 Quickstart

```markdown
## Quickstart

```bash
git clone https://github.com/<USER>/doppel && cd doppel
make install
make run
```

The InsightFace `buffalo_l` weights (~330 MB) download automatically on first run.

Or with Docker:

```bash
docker compose up --build
```
```

### 6.5 Pipeline diyagramı

Mermaid kullan (GitHub yerel olarak render eder, resim dosyası gerekmez):

````markdown
## How it works

```mermaid
flowchart LR
    A[Image] --> B[SCRFD detection]
    B --> C[5-point alignment<br/>112x112]
    C --> D[Quality gate]
    D -->|reject| R[422 + reason]
    D -->|pass| E[ArcFace R100<br/>+ flip TTA]
    E --> F[512-d unit vector]
    F --> G{Mode}
    G -->|1:1| H[Cosine + Platt calibration]
    G -->|1:N| I[AS-norm + margin check]
    H --> J[match / no match]
    I --> K[MATCH / AMBIGUOUS / NO_MATCH]
```
````

### 6.6 "Neden bu tasarım" bölümü

Bu bölüm repoyu sıradan bir wrapper'dan ayıran şeydir. Üç maddeyi şu içerikle yaz:

```markdown
## Design notes

**Alignment is not optional.** Embeddings are extracted from a canonical
112x112 crop produced by a similarity transform onto five facial landmarks.
Skipping this step costs several accuracy points regardless of the backbone.
Enrollment and query images go through the exact same path — asymmetric
preprocessing is a common and silent source of degradation.

**A 1:1 threshold does not transfer to 1:N.** At a false match rate of 1e-4,
a single query against a 10,000-person gallery has roughly a 63% chance of
producing at least one false match. Doppel therefore applies adaptive score
normalisation (AS-norm) against a held-out cohort, which flattens the
score distribution differences between "generic" and "distinctive" faces and
makes the operating threshold far less sensitive to gallery size.

**The system is allowed to say "I don't know."** Low-quality inputs are
rejected before scoring rather than silently producing an unreliable
embedding, and 1:N results whose top-1 and top-2 scores are too close are
returned as `AMBIGUOUS` instead of being forced into a decision.
```

### 6.7 Kalibrasyon bölümü — uyarı zorunlu

```markdown
## Calibration

> **The shipped thresholds are placeholders.** They exist so the service starts.
> Running Doppel in production without calibrating on your own data is misuse.

```bash
python scripts/build_cohort.py --input-dir cohort_images/ --output data/cohort.npy
python scripts/calibrate.py --input-dir labeled/ --output data/calibration.json
```

Calibration fits a Platt scaling model to convert cosine scores into
probabilities, and selects the decision threshold at a target false match
rate measured on your own score distribution.
```

### 6.8 Doğruluk bölümü

**Kural:** Ölçmediğin hiçbir sayıyı yazma. Henüz ölçüm yoksa şunu yaz:

```markdown
## Evaluation

Doppel reports the metrics that matter for each mode, not accuracy:

| Mode | Metric |
|---|---|
| 1:1 verification | TAR @ FAR = 1e-4, EER |
| 1:N closed set | Rank-1 |
| 1:N open set | FNIR @ FPIR = 0.01 |

Open-set FNIR is the honest metric for identification, because in practice
the queried person is often not in the gallery at all. Rank-1 alone hides
exactly that failure mode.

Reproduce on your own labelled data:

```bash
make eval DIR=labeled_test/
```

No benchmark numbers are published here yet. Numbers measured on a dataset
that is not yours do not predict your deployment, and this repository will
not print figures it has not measured.
```

Kendi ölçümün olduğunda buraya bir tablo ekle; **veri seti adı, boyutu, protokolü ve tarihi** ile birlikte. Kaynağı belirtilmemiş sayı yazma.

### 6.9 Limitations & Responsible Use

Bu bölüm **atlanamaz**. Halka açık bir yüz tanıma reposunda bu bölümün varlığı ciddiyet göstergesidir.

```markdown
## Limitations and responsible use

- **No liveness detection.** A photograph held up to a camera passes. Doppel
  must not be used as a standalone authentication factor.
- **Accuracy is dataset-dependent.** Thresholds calibrated on one camera,
  lighting condition, or population do not transfer to another.
- **Demographic performance varies.** Face recognition error rates are known
  to differ across demographic groups. Measure this on your own data before
  deployment; Doppel does not correct for it.
- **False matches scale with gallery size.** Re-calibrate as the gallery grows.
- **Face embeddings are biometric personal data** under GDPR Article 9 and
  Turkish KVKK Article 6. Lawful processing generally requires explicit
  consent, encryption at rest, access logging, and a defined retention period.
  This repository implements none of those controls.

Doppel is published for research and for supervised, consent-based
applications. It is not intended for covert surveillance, and contributions
targeting that use case will be declined.
```

### 6.10 Kapanış

```markdown
## Development

```bash
make dev      # install + pre-commit hooks
make check    # lint + typecheck + tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
```

---

## 7. docs/ İçeriği

| Dosya | İçerik |
|---|---|
| `ARCHITECTURE.md` | Her modülün sorumluluğu, veri akışı, `GalleryIndex` bellek modeli, `rebuild()` maliyeti ve neden kabul edilebilir olduğu |
| `EVALUATION.md` | TAR@FAR, EER, Rank-1, FNIR@FPIR tanımları; açık küme protokolünün nasıl kurulduğu; `evaluate.py` çıktısının nasıl okunacağı |
| `API.md` | 7 endpoint'in tam referansı: form alanları, tüm başarı ve hata gövdeleri, `reason` kodları tablosu |

`examples/curl_examples.sh` — 7 endpoint için çalışır `curl` komutları, açıklama yorumlarıyla.

---

## 8. Repo Ayarları Kontrol Listesi

GitHub arayüzünden yapılacaklar:

- [ ] Description ve Topics (Bölüm 1) girildi
- [ ] Settings → General → Features: Wikis **kapalı**, Projects **kapalı**, Issues **açık**, Discussions **kapalı**
- [ ] Settings → General → Pull Requests: yalnızca **Allow squash merging** açık; "Automatically delete head branches" açık
- [ ] Settings → Branches → `main` için branch protection (Bölüm 5)
- [ ] Settings → Code security: Dependabot alerts + Dependency graph + Secret scanning **açık**
- [ ] Settings → General → Social preview: 1280×640 basit bir kapak görseli yüklendi (siyah zemin, "DOPPEL" ve tek satırlık tanım — yüz fotoğrafı kullanma)
- [ ] İlk release `v0.1.0` tag'i ve release notu ile yayınlandı
- [ ] README'deki tüm `<USER>` yer tutucuları gerçek kullanıcı adıyla değiştirildi

---

## 9. Kabul Kriterleri

- [ ] Bölüm 2'deki dosya yapısı eksiksiz mevcut
- [ ] `make check` yerelde hatasız geçiyor
- [ ] CI, `main` üzerinde yeşil (lint + test 3.11 + test 3.12)
- [ ] `docker compose up --build` çalışıyor, `/health` 200 dönüyor
- [ ] README Bölüm 6'daki 13 bölümü sırasıyla içeriyor
- [ ] Mermaid diyagramı GitHub'da render oluyor
- [ ] Repoda hiçbir yüz fotoğrafı, `.onnx` dosyası, `.db` dosyası veya `calibration.json` yok
- [ ] `git log --oneline` çıktısındaki her commit Conventional Commits formatında
- [ ] Ölçülmemiş hiçbir doğruluk sayısı README'de yer almıyor
- [ ] Limitations bölümü 5 maddesiyle birlikte mevcut
