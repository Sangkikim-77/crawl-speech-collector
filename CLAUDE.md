# CLAUDE.md — crawl-speech-collector (한국어 구어체 음성 수집·가공 파이프라인)

## 프로젝트 개요

한국어 구어체 음성 데이터 15,800시간을 자체 크롤링으로 확보하는 파이프라인.
팟캐스트/라디오/1인 인터뷰 소스를 크롤링하여 화자 분리, 정제, 전사, 메타데이터 생성까지 수행한다.

- **팀**: S2S
- **인프라**: gpu-node02 (CPU/다운로드), gpu-node-b (H100/처리)
- **스토리지**: `/data/shared/crawled_speech/` (NAS), MySQL 8.0 (상태 관리)

## 필수 참조 문서

코드 작성 및 Unit Test 작성 전 반드시 읽을 것:

- `docs/LLD_korean_speech_crawler.md` — 모듈별 인터페이스, 입출력, 예외처리 정의
- `docs/evaluation_plan_korean_speech_crawler.md` — 모듈별 KPI 목표치 및 검증 방법
- `docs/HLD_korean_speech_crawler.md` — 시스템 아키텍처 및 처리 모델
- `docs/SRS_korean_speech_crawler.md` — 요구사항 및 전체 KPI 기준

## 패키지 구조

```
crawl-speech-collector/
├── src/
│   └── crawl_speech_collector/
│       ├── __init__.py
│       ├── cli.py              ← click CLI (crawl/process/admin)
│       ├── config.py           ← YAML + dataclasses + ${ENV} 치환
│       ├── models.py           ← 공용 dataclass (ChannelMeta, RawAudioRecord 등)
│       ├── exceptions.py       ← 예외 계층 (CrawlSpeechError 기반)
│       ├── crawler/
│       │   ├── __init__.py
│       │   ├── channel_discovery.py
│       │   └── crawler.py
│       ├── processor/
│       │   ├── __init__.py
│       │   ├── pipeline.py            ← ProcessPoolExecutor 오케스트레이터
│       │   ├── diarization_engine.py
│       │   ├── vad_slicer.py
│       │   ├── snr_filter_denoiser.py
│       │   ├── normalizer.py
│       │   ├── transcriber.py
│       │   ├── emotion_labeler.py
│       │   ├── instruction_selector.py
│       │   └── manifest_writer.py
│       └── state_manager/
│           ├── __init__.py
│           └── state_manager.py       ← MySQL jobs/checkpoints/workers (aihub LLD-04 기반)
├── tests/
│   ├── conftest.py                    ← mono_wav_16k, stereo_wav_44k, noisy_wav fixtures
│   ├── processor/                     ← 처리 모듈 단위 테스트
│   │   ├── __init__.py
│   │   ├── test_diarization_engine.py
│   │   ├── test_vad_slicer.py
│   │   ├── test_snr_filter_denoiser.py
│   │   ├── test_normalizer.py
│   │   ├── test_transcriber.py
│   │   ├── test_emotion_labeler.py
│   │   ├── test_instruction_selector.py
│   │   └── test_metadata_writer.py    ← ManifestWriter 테스트
│   ├── crawler/                       ← (TODO)
│   │   └── __init__.py
│   └── state_manager/                 ← (TODO)
│       └── __init__.py
├── schema/
│   └── add_crawl_speech_db.sql        ← aihub MySQL에 crawl_speech DB 추가 (최초 1회)
├── Dockerfile.download                ← multi-stage (python:3.11-slim + ffmpeg + yt-dlp)
├── Dockerfile.process                 ← pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
├── docker-compose.yml                 ← profile: cpu / gpu / test (MySQL 서비스 없음)
├── config.yaml                        ← 실행 설정 (${ENV_VAR} 치환 지원)
├── pyproject.toml                     ← entry_point: crawl-collector, opt-deps: download/process/dev
├── Makefile                           ← build-cpu/gpu, up-cpu/gpu, test, apply-schema
└── .env.example                       ← DB_HOST, DB_PASSWORD, HF_TOKEN
```

## 재사용 모듈 (`aihub-speech-collector`)

아래 모듈은 **신규 구현 금지** — 기존 `aihub-speech-collector` 코드를 참조:

| 모듈 | 변경 사항 |
|------|-----------|
| Speaker ID & Dedup (Chromaprint+Redis) | Speaker ID 포맷을 `SPK_POD/RAD/INT_{3자리}`로 확장 |
| State Manager (MySQL) | aihub LLD-04 기반, `dataset_id` → `job_id(AUTO_INCREMENT)` + `episode_url` UNIQUE |
| NAS Monitor (`threading.Event` 기반) | 변경 없음 |
| Reporter 대시보드 | Copyright 검토 대기 건수 지표 추가 권장 |

## 개발 원칙

### 서버 역할 분리 (엄격히 준수)

| 서버 | 역할 | 실행 모듈 |
|------|------|-----------|
| gpu-node02 (CPU) | 다운로드 전용 | ChannelDiscovery, Crawler |
| gpu-node-b (H100) | 처리 전용 | Diarization, VAD, SNR/Denoiser, Normalizer, Transcriber, EmotionLabeler, ManifestWriter |

- Crawler가 내려받은 원본은 NAS(`/data/shared/crawled_speech/raw_source/`)를 통해 GPU 서버로 전달
- GPU 서버에서 다운로드 작업 실행 금지, CPU 서버에서 torch 모델 실행 금지

### 도커 기반 서비스

- 모든 서비스는 Docker 컨테이너로 실행 — 호스트에 직접 의존성 설치 금지
- `Dockerfile.download`: CPU 서버용, `python:3.11-slim` 베이스, CUDA 없음
- `Dockerfile.process`: GPU 서버용, **`pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`** 베이스 (`nvidia/cuda` 이미지 사용 금지)
- 단일 `docker-compose.yml`, `--profile cpu/gpu/test`로 서버별 분리
- MySQL 서비스 없음 — gpu-node02의 `aihub-speech-collector` MySQL 재사용, `schema/add_crawl_speech_db.sql`로 `crawl_speech` DB 추가

### 아키텍처 제약 (HLD에서 확정, 재검토 금지)

- ProcessPoolExecutor + lazy-loading: torch 모델(Diarization, STT, Denoiser)은 워커별 지연 로딩 (메인 프로세스에서 인스턴스화 금지)
- DedupEngine, ManifestWriter는 메인 프로세스 단일 인스턴스 유지 (경쟁 조건 방지)
- NAS Hard Limit은 `threading.Event` 시그널로 처리 (예외 발생 아님)
- Sub-loop 단위 처리: 채널/에피소드 단위로 순차 처리 (디스크 피크 방지)

### 저작권 처리

- 저작권 분류/게이트 로직 구현 금지 (PoC 단계)
- `ManifestWriter`에서 `license_status`(기본 `"unknown"`)와 `source_url` 필드만 기록

## 핵심 KPI 요약 (Unit Test에서 반드시 검증)

| 모듈 | KPI | 기준 |
|------|-----|------|
| Crawler | 다운로드 성공률 | ≥ 95% (3회 재시도 후) |
| DiarizationEngine | confidence 임계값 | `< 0.85` 세그먼트 100% 폐기 |
| VADSlicer | 발화 길이 | 1~20초 범위 100% |
| SNRFilterDenoiser | SNR 합격 | 35dB 미만 0건 납품 |
| Normalizer | 포맷 정합성 | Mono/16kHz/16bit/WAV 100% |
| Transcriber | CER | 1차 ≤ 3%, 2차 목표 ≤ 1% |
| InstructionSelector | 데이터 비중 | ≥ 10% (전체 대비) |
| InstructionSelector | 지시문 다양성 | 동일 감정 내 고유 문장 비율 ≥ 70% |
| ManifestWriter | 스키마 정합성 | `duration == end_time - start_time` 위반 0건 |
| Speaker ID & Dedup | 화자 다양성 | 1,000명 이상, 단일 화자 ≤ 1% |

## 테스트 워크플로우 (필수 준수)

**테스트는 H100 서버(gpu-node-b)에서만 실행한다.**

```
# 1. 로컬에서 커밋 후 push
git push

# 2. H100 서버에서
git pull
make test   # Docker 이미지 빌드 → 테스트 컨테이너에서 pytest 실행
```

- `make test` = `docker compose --profile test build` + `run --rm collector-test`
- 테스트는 `Dockerfile.download`의 `test` 스테이지로 실행 (soundfile/numpy 필요, GPU 불필요)
- 로컬 머신에서 직접 `pytest`를 실행하지 않는다

## 테스트 설계 원칙

- 모델 추론(`_run_model`, `_measure_snr`, `_apply_denoiser` 등)은 테스트에서 override/mock 처리
- 필터링/검증 로직(confidence threshold, duration bounds, SNR gate, 스키마 검증)은 실제 구현 → 테스트에서 커버
- 미구현 stub은 `NotImplementedError` raise — 구현 완료 시 테스트 정상 통과로 전환
- 코드 커버리지 80% 이상 유지 (`pyproject.toml` `fail_under=80`)

## 데이터 스토리지 레이아웃

```
/data/shared/crawled_speech/
├── raw_source/        ← 원본 (44.1kHz+, 정제 전)
│   ├── podcast/
│   ├── radio/
│   └── interview/
├── dataset/           ← 학습용 변환본 (16kHz, Mono WAV)
│   ├── podcast/SPK_POD_xxx/
│   ├── radio/SPK_RAD_xxx/
│   └── interview/SPK_INT_xxx/
└── manifest.jsonl
```

## Metadata JSON 스키마 (RFP 준수, 변경 금지)

```json
{
  "audio_path": "dataset/podcast/SPK_POD_042/POD_SPK_POD_042_000001.wav",
  "transcript": "[breath] 그니까 [filler] 진짜 마음에 든다니까",
  "speaker_id": "SPK_POD_042",
  "source_type": "podcast",
  "duration": 4.25,
  "start_time": 12.50,
  "end_time": 16.75,
  "snr_before": 36.2,
  "snr_after": 38.5,
  "emotion_label": "joy",
  "text_emotion_label": "joy",
  "instruction_text": "상대방의 말에 크게 공감하며 밝고 들뜬 어조로 말함",
  "verbatim_flag": true,
  "license_status": "unknown",
  "source_url": "https://..."
}
```
