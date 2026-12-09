# HLD — 한국어 구어체 음성 데이터 자체 수집·가공 파이프라인

| 항목 | 값 |
|---|---|
| 문서 버전 | v0.3 |
| 작성일 | 2026-08-20 |
| 상위 문서 | `docs/SRS.md` |
| 하위 문서 | `docs/LLD.md` |
| 인프라 참조 | cpu-node (CPU/다운로드), gpu-node-b (H100/처리), `/data/shared` (Weka), MySQL 8.0 |

---

## 1. 전체 시스템 구성

```
[cpu-node: CPU 서버]                    [gpu-node-b: H100 서버]

+--------------------------------------+        +------------------------------------------+
|  crawler 컨테이너 (상시)              |        |  processor 컨테이너 (상시)                |
|                                      |        |                                          |
|  Crawler + ChannelDiscovery 데몬     |        |  process 명령 (항상 데몬)                 |
|   - crawl_interval_sec: 3600 (1h)   |        |   - poll jobs(download=done, 60s)        |
|   - discover_interval_sec: 3600 (1h)|        |   - Pipeline.run(local_path)             |
|   * 두 interval이 같으므로 데몬 시작 |        |       - DiarizationEngine (ECAPA-TDNN)   |
|     직후 1회만 crawl-only 실행, 이후 |        |       - VADSlicer                        |
|     매 반복마다 탐색+크롤 항상 함께   |        |       - SNRFilterDenoiser (SNR Guard)    |
|     실행 (crawl-only 반복 없음)      |        |       - Normalizer (24kHz Mono)          |
|                                      |        |       - Transcriber (Verbatim)           |
|  /data/shared/raw_source/           |        |       - EmotionLabeler (교차검증)        |
|  (원본 오디오 저장)                   |        |       - MetadataWriter                   |
+---------------+----------------------+        +------------------+-----------------------+
                |                                                  |
                | jobs.local_path + duration_sec 기록             |
                | (stage=download, done)                           | jobs 상태 업데이트
                +------------------+-------------------------------+
                                   |
                     +-------------+-------------+
                     |  MySQL 8.0 (Docker)       |
                     |  jobs / channels /        |
                     |  workers 테이블           |
                     |  + Reporter 대시보드       |
                     |  + NAS Monitor            |
                     +-------------+-------------+
                                   |
                                   v
                     /data/shared/dataset/
                     (최종, 24kHz Mono WAV + manifest.jsonl)
```

> **통신 원칙 (NFR-A01)**: Crawler와 Processor는 MySQL jobs 테이블만으로 통신. 직접 호출 없음.
> **interval 동일 시 emergent 동작**: crawl_interval_sec == discover_interval_sec == 3600이면
> 데몬 시작 직후 첫 반복만 crawl-only로 실행되고, 이후 매 반복마다 탐색(ChannelDiscovery)+
> 크롤(Crawler)이 항상 함께 실행됨 — 순수 crawl-only 반복은 사실상 발생하지 않음.

## 2. 서브시스템 정의 (11개)

| # | 서브시스템 | 역할 | 기존 자산 재사용 여부 |
|---|---|---|---|
| 1 | Channel Discovery | RSS/iTunes/YouTube 채널 발굴 (KBS/MBC/SBS 방송사 iTunes Lookup 포함), 에피소드 목록 수집. platform 자동 판단(URL 패턴 기반). Listen Notes 제거됨 | 신규 |
| 2 | Crawler | 채널별 오디오 다운로드, `jobs.local_path` + `jobs.duration_sec` 기록. 소스별 할당량 배율 적용. ThreadPoolExecutor 병렬 처리 | 신규 |
| 3 | Sommelier Pipeline | Diarization(NeMo Sortformer) + BGM 제거(Demucs+PANNs) + ASR MoE(Whisper+Parakeet+Canary ROVER) + WhisperX 타임스탬프 + 변환 레이어(manifest WAV) | 외부 라이브러리 |
| 4 | Processor Daemon | download=done 잡 폴링 → Pipeline 오케스트레이션 → process=done | 신규 |
| 5 | State Manager / Reporter / NAS Monitor | MySQL jobs/channels 테이블 기반 상태 관리 | 재사용 |

## 3. 처리 모델

- **독립 컨테이너**: Crawler(cpu-node)와 Processor(gpu-node-b)는 각각 독립 컨테이너로 상시 실행
- **큐 기반 통신**: MySQL jobs 테이블만 공유 — `jobs.local_path`와 `jobs.duration_sec`으로 파일 경로 및 길이 전달
- **Sub-loop 단위 처리**: 채널/에피소드 단위로 서브루프 처리하여 디스크 피크 사용량 방지
- **ProcessPoolExecutor + lazy-loading**: torch 모델은 워커별 지연 로딩
- **ThreadPoolExecutor (Crawler)**: 신규 채널 discover 처리는 `max_parallel` 설정값으로 병렬화
- **Graceful Shutdown**: SIGTERM/SIGINT → shutdown_event → 현재 배치 완료 후 종료

## 4. 저작권 처리

저작권 여부와 무관하게 가용 채널 전체를 다운로드·처리한다. Metadata Writer가 발화 단위 메타데이터에 `license_status`(기본값 `unknown`)와 `source_url`을 기록하고, ChannelDiscovery가 채널 발굴 시점에 `detect_youtube_license()` / `detect_rss_license()`로 자동 감지해 `channels.license_status` DB 컬럼에 저장한다 (LLD §1 참조).

## 5. 데이터 흐름 — 디렉토리 구조

```
/data/shared/
├── raw_source/              ← 원본 보관 (44.1kHz+, 정제 전)
│   ├── podcast/
│   ├── radio/
│   └── interview/
├── dataset/                 ← 학습용 변환본 (24kHz, Mono WAV)
│   ├── podcast/SPK_POD_xxx/
│   ├── radio/SPK_RAD_xxx/
│   └── interview/SPK_INT_xxx/
└── manifest.jsonl
```

## 6. 외부 인터페이스

| 인터페이스 | 설명 |
|---|---|
| Baseline STT 엔진 | 버전/파라미터 고정 명시 (재현성 확보, LLD §7 참조) |
| PyAnnote 3.x (Diarization) | Confidence 직접 노출 없음 — ECAPA-TDNN cosine similarity proxy로 대체 (LLD §3.3, 구현 완료) |
| WADA-SNR | SNR 측정 (디노이저 전후 모두 측정, SNR 가드용) |
| hun3359/klue-bert-base-sentiment | 텍스트 감정 교차검증 (LLD §8.2) |
| speechbrain/spkrec-ecapa-voxceleb | 화자 임베딩 (confidence proxy, make download-models 사전 다운로드) |
| iTunes Lookup API | KBS/MBC/SBS 방송사 퍼블리셔 계정 전수조회 (할당량 없음) |
| Reporter 대시보드 | 기존 `aihub-speech-collector` Reporter 모듈 확장 사용 |

## 7. 다음 단계
- 실제 크롤링 진행 중 (cpu-node, 데몬 가동 중)
- H100 처리 배치 실행 (gpu-node-b)
- 1,000시간 누적 시 L3 샘플 청취 검수 (evaluation_plan.md §3)
