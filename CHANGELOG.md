# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-07-29

### Added

- 1:1 face verification endpoint (`/v1/verify`)
- 1:N face identification endpoint (`/v1/identify`)
- Face enrollment endpoint (`/v1/enroll`)
- Identity listing and deletion endpoints
- Health check endpoint (`/health`)
- Face quality check endpoint (`/v1/embed`)
- Quality gate with 5 criteria (blur, pose, size, confidence, composite)
- Insightface ArcFace embedding with flip TTA
- AS-norm score normalisation with cohort support
- Platt scaling calibration scripts
- Evaluation scripts (TAR@FAR, Rank-1, FNIR@FPIR)
- Docker support with docker-compose
- SQLite storage with GalleryIndex in-memory index
