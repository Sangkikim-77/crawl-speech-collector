# LLD — 한국어 구어체 음성 데이터 자체 수집·가공 파이프라인

| 항목 | 값 |
|---|---|
| 문서 버전 | v0.1 |
| 작성일 | 2026-06-30 |
| 상위 문서 | `docs/HLD.md` |
| 대상 독자 | Agent 2 (Claude Code) — 본 문서 기준으로 모듈 구현 및 Unit Test 작성 |
| 재사용 모듈 | Speaker ID & Dedup, Metadata Writer, Reporter, NAS Monitor는 `aihub-speech-collector`의 기존 LLD를 그대로 참조 (본 문서에서는 신규/변경 모듈만 상세 기술) |

---

## 1. Channel Discovery

### 1.1 책임
크롤링 대상 채널 후보를 수집한다. (본 PoC 단계는 저작권 필터링 없이 가용 채널 전체를 대상으로 한다.)

### 1.2 인터페이스 (실구현 기준)

```python
class ChannelDiscovery:
    def load_seeds(self, yaml_path: str) -> list[dict]:
        """seed_channels.yaml을 파싱해 시드 채널 목록 반환"""

    def fetch_episodes(
        self,
        channel_url: str,
        limit: int
        # platform 파라미터 제거됨 — channel_url 패턴으로 자동 판단
        # youtube.com/youtu.be → youtube, 그 외 → RSS/iTunes 경로
    ) -> list[str]:  # URL 문자열 목록만 반환
        """채널 URL에서 에피소드 URL 목록 반환.
        RSS <itunes:duration> 태그가 있으면 episode_duration_hints에 캐싱
        (Crawler의 duration_sec 계산에 활용).
        """

    def load_discovery_keywords(self, yaml_path: str) -> dict[str, list[str]]:
        """신규 채널 탐색용 카테고리별 키워드 로드 (카테고리명 → 키워드 목록)"""

    def discover_new(
        self,
        category_keywords: dict[str, list[str]],
        known_urls: set[str],
        discover_youtube_limit_per_category: int,   # 소스별 독립 할당량
        discover_podcast_limit_per_category: int
    ) -> list[dict]:
        """
        키워드 기반 신규 채널 탐색 (YouTube + Apple Podcasts).
        Listen Notes 완전 제거 — 무료 티어 rate limit 429 및 rss 필드 누락으로
        잘못된 데이터가 등록되는 버그 확인 후 제거.
        각 채널 dict에 license_status 포함.
        """

    def _discover_broadcaster_shows(self) -> list[dict]:
        """
        KBS/MBC/SBS 공식 퍼블리셔 계정을 iTunes Lookup API로 전수조회
        (검색 아님 → 할당량 없음). 방송사 자체 도메인 RSS 채널을 수집.
        """

    def _detect_platform(self, channel_url: str) -> str:
        """
        URL 도메인 기준 상호배타적 3분류:
        - "youtube": youtube.com / youtu.be
        - "radio": KBS/MBC/SBS 등 방송사 자체 도메인 RSS
        - "podcast": 그 외 RSS/iTunes
        """

    def _infer_source_type(self, channel_name: str, categories: list[str]) -> str:
        """채널명/카테고리 키워드로 source_type(podcast/radio/interview) 자동 추정"""
```

> **이전 버전과의 차이**:
> - `fetch_episodes()`의 `platform` 파라미터 제거 → `_detect_platform()`으로 URL 자동 판단
> - Listen Notes API 완전 제거
> - `_discover_broadcaster_shows()`, `_detect_platform()`, `_infer_source_type()` 신규 추가
> - discover 할당량을 YouTube/Podcast 소스별로 분리 (`discover_youtube_limit_per_category` / `discover_podcast_limit_per_category`)
> - RSS `<itunes:duration>` 캐싱 → `episode_duration_hints`로 Crawler에 전달

> **이전 버전 LLD와의 차이**: 단일 `discover(seed_keywords)` 메서드에서 4개 메서드로 분리됨. 반환 타입도 `list[ChannelMeta]`에서 `list[dict]`로 변경됨.
>
> **실행 주기**: Crawler 데몬 루프(§2.5) 안에서 `discover_interval_sec`(기본 24h) 카운터로 자동 실행. 수동 `--mode discover` 호출도 여전히 지원.

### 1.3 KPI
- 도메인 요건(시사/생활/과학/건강/기타) 비중 충족을 위한 키워드 다양성 확보

---

## 2. Crawler

### 2.1 책임
승인된 채널에서 오디오 원본과 메타데이터(에피소드 제목, 게시일, 길이)를 다운로드한다.

### 2.2 인터페이스

```python
class Crawler:
    def fetch_episode(
        self,
        channel_id: str,          # 저장 폴더명용 문자열 (§2.3 주의사항 참조)
        episode_url: str,
        source_type: str = "podcast",
        duration_hint_sec: float | None = None  # ChannelDiscovery의 episode_duration_hints 캐시값
    ) -> RawAudioRecord:
        """
        Output:
            RawAudioRecord:
                local_path: str          # /data/shared/raw_source/{source_type}/{channel_id}/...
                sample_rate: int         # 원본 그대로 보존, 44.1kHz 미만 시 경고 로그
                duration_sec: float      # 다운로드 완료 직후 로컬 파일을 ffprobe로
                                         # 직접 실측(2026-08-28 변경). 실측 실패
                                         # (ffprobe 없음/타임아웃/디코드 실패) 시에만
                                         # RSS itunes:duration 힌트 → yt-dlp 메타데이터
                                         # 순으로 fallback. 실측(2026-08-28): 라디오
                                         # 소스에서 메타데이터 우선 방식이 38.3% NULL,
                                         # 일부는 실제 파일과 수 초 오차를 냄 — 메타데이터는
                                         # 피드/플랫폼이 "주장"하는 값일 뿐이라 신뢰 불가.
                                         # ffprobe는 Dockerfile.download에 이미 설치된
                                         # ffmpeg 패키지에 포함(추가 설치 불필요).
                                         # jobs.duration_sec 컬럼에 저장됨
                                         # (transient 아님 — 모니터링 대시보드 집계용)
                format: Literal["flac", "wav", "mp3_transcoded"]
                source_url: str
        Exception:
            DownloadFailedError
            RateLimitError(message: str = "", retry_after: int = 60)
            # 이전: RateLimitError(retry_after: int) — 위치인자 충돌로 TypeError 크래시 버그 수정
        """
```

### 2.3 channel_id 이중 의미 주의사항

본 파이프라인에서 `channel_id`는 문맥에 따라 두 가지 다른 타입으로 사용된다. 함수 시그니처만 보면 동일 개념처럼 보이지만 실제로는 완전히 다른 값이며, 이 혼재가 과거 수집시간 집계 버그의 근본 원인이었다.

| 컨텍스트 | 타입 | 의미 | 주요 사용처 |
|---|---|---|---|
| `Crawler.fetch_episode(channel_id: str, ...)` | `str` | 저장 폴더명 (채널명 문자열, `channel_name[:32]` 등) | `raw_root / source_type / channel_id` 경로 생성 |
| `_download_until(..., channel_id: int | None)` | `int` | DB의 `channels.channel_id` (AUTO_INCREMENT PK) | `sm.add_channel_hours(channel_id, ...)` 집계 |
| `state_manager.*` 메서드들 | `int` | DB PK | `add_channel_hours`, `upsert_job` 등 모든 DB 연산 |

> 두 함수는 서로 다른 `channel_id`를 각자 파라미터로 받으므로, 호출 시 혼용 금지. 정수 PK 없이 문자열 채널명만 있는 job은 `add_channel_hours` 집계에서 누락된다.

### 2.4 처리 모델
- Sub-loop 단위: 채널당 에피소드 목록을 페이지네이션하여 순차 처리 (디스크 피크 방지, 기존 결정 재사용)
- MP3 등 손실 압축 소스만 존재하는 경우 `mp3_transcoded`로 플래그하고 후속 SNR 필터에서 더 엄격한 기준(≥40dB) 적용 권장

### 2.5 실제 구현 세부사항 (실구현 기준)
- **지원 플랫폼**: YouTube / Apple Podcasts / KBS·MBC·SBS 방송사 RSS. Listen Notes 제거됨 (§1.2 참조)
- **중복 다운로드 방지**: `nooverwrites=True`로 기존 파일 재다운로드 스킵
- **실행 모드**: CLI 내부 while 루프 + SIGTERM/SIGINT graceful shutdown (shell sleep loop 제거됨)
- **자동 크롤 주기**: `crawl_interval_sec` (config.yaml, 현재 3600초)
- **Channel Discovery 자동 주기**: `discover_interval_sec` (config.yaml, 현재 3600초). 두 값이 같으면 HLD §1의 emergent 동작 발생 (데몬 시작 직후 1회만 crawl-only, 이후 매 반복마다 탐색+크롤 함께 실행)
- **데몬 재시작 시 즉시 탐색**: `last_discover_at`을 0으로 초기화해 첫 반복부터 discover 바로 실행 (interval 대기 없음)
- **병렬 discover 처리**: 신규 채널 발굴은 `ThreadPoolExecutor(max_workers=cfg.crawler.max_parallel)`로 병렬화
- **플랫폼별 다운로드 배율**: `_effective_limit()` — 채널당 `--limit`에 `platform_limit_multiplier` 적용 (youtube 1.0 / podcast 3.0 / radio 5.0). podcast/radio를 더 깊이 수집하도록 보정
- **SoundCloud 파일명 길이 제한**: SoundCloud CDN 서명 URL이 `%(id)s`에 포함되어 OS 경로 255바이트 초과 버그 → yt-dlp `outtmpl`을 `%(id).100s`로 100자 제한
- **에피소드 중복 필터**: `filter_new_episodes()` — DB 조회로 이미 처리된 에피소드 제외
- **수집시간 누적**: 다운로드 성공 시 `sm.add_channel_hours(channel_id: int, record.duration_sec / 3600)` 호출 → `channels.collected_hours`에 누적
- **max_hours 기반 saturated 자동 부여 로직 폐지**: 원본 다운로드 시점에는 처리 후 살아남는 오디오량을 알 수 없으므로, max_hours 초과 시 자동 크롤링 중단 로직을 제거함. `channels.status`의 `saturated` 값은 컬럼/enum으로 남아있으나 다운로더가 자동으로 부여하지 않음. 화자 다양성 캡은 처리(Diarization/VAD/SNR) 이후 단계에서 평가해야 함
- **mark_channel_crawled() 성공 시 fail_count/last_error 리셋**: 과거 일시적 실패가 누적된 채 정상화된 채널이 "주의 채널"로 남는 문제 해결

### 2.6 KPI
- 다운로드 실패율 ≤ 5% (재시도 3회 후 jobs 테이블에 `failed` 기록)

---

## 3. Sommelier Pipeline (§3~9 통합, 구 Diarization~MetadataWriter 전면 교체)

### 3.1 교체 배경

구 LLD §3~9(Diarization Engine / VAD Slicer / SNR Filter+Denoiser / Normalizer /
Transcriber / Emotion Labeler / Metadata Writer)는 **NAVER AI Lab의 Sommelier**
(`naver-ai/sommelier`, MIT License)로 전면 교체한다.

교체 이유:
- Diarization: PyAnnote → **NeMo Sortformer** (VAD 내장, confidence proxy 별도 구현 불필요)
- Denoiser: 스펙트럴 서브트랙션 → **Demucs htdemucs** (PANNs 음악 감지 + 보컬 분리)
- Transcriber: 단일 STT → **ASR MoE** (Whisper large-v3 + Parakeet-TDT-0.6B + Canary-Qwen-2.5B ROVER 앙상블)
- VAD: 직접 구현 → Sortformer 내장 VAD로 대체

### 3.2 Sommelier 파이프라인 구성

```
[raw audio]
     │
     ▼
PANNs 음악 감지 (threshold: 0.3)
     │ music detected?
     ├─ Yes → Demucs htdemucs 보컬 분리
     └─ No  → 원본 유지
     │
     ▼
NeMo Sortformer VAD + Diarization
(seg_th, min_cluster_size, clust_th, merge_gap 파라미터)
     │
     ▼
ASR MoE (--ASRMoE 플래그)
  Whisper large-v3
  + Parakeet-TDT-0.6B
  + Canary-Qwen-2.5B
  → ROVER 앙상블
  → WhisperX word-level 타임스탬프
     │
     ▼
JSON 출력 + MP3 세그먼트
(Sommelier 원본 출력)
     │
     ▼
[변환 레이어 — §3.5]
(Sommelier JSON → manifest.jsonl WAV 변환)
     │
     ▼
manifest.jsonl + 24kHz Mono WAV
```

### 3.3 인터페이스

```python
def run_sommelier(
    input_folder_path: str,
    output_root: str,
    config: SommelierConfig
) -> list[SommelierResult]:
    """
    Sommelier main_original_ASR_MoE.py를 subprocess 또는 직접 import로 실행.

    SommelierConfig:
        vad: bool = True
        dia3: bool = True              # Pyannote 3.1 대신 NeMo Sortformer 사용
        ASRMoE: bool = True
        demucs: bool = True
        whisperx_word_timestamps: bool = True
        korean: bool = True
        seg_th: float = 0.11
        min_cluster_size: int = 11
        clust_th: float = 0.5
        merge_gap: float = 2.0
        batch_size: int = 64
        compute_type: str = "float16"

    Output:
        SommelierResult:
            json_path: str             # Sommelier JSON 출력 경로
            segments: list[Segment]    # 화자/텍스트/타임스탬프 목록
            audio_duration_sec: float
    """
```

### 3.4 파라미터 (config.yaml 고정값 — 재현성 확보)

| 파라미터 | 값 | 설명 |
|---|---|---|
| `seg_th` | 0.11 | Sortformer segmentation threshold |
| `min_cluster_size` | 11 | 화자 클러스터링 최소 크기 |
| `clust_th` | 0.5 | 화자 클러스터링 threshold |
| `merge_gap` | 2.0 | 세그먼트 병합 간격(초) |
| `batch_size` | 64 | ASR 배치 크기 |
| `compute_type` | float16 | GPU 연산 타입 |

### 3.5 변환 레이어 — Sommelier 출력 → manifest 스키마

Sommelier 원본 출력(JSON + MP3 세그먼트)을 현재 manifest 스키마(§9)로 변환한다.

```python
def convert_sommelier_to_manifest(
    sommelier_json_path: str,
    raw_audio_path: str,
    output_dir: str,
    source_meta: dict
) -> list[dict]:
    """
    Sommelier JSON의 각 segment를 manifest 레코드로 변환.

    변환 규칙:
    - audio_path: MP3 세그먼트를 24kHz Mono WAV로 재인코딩 (ffmpeg aresample)
    - transcript: segment["text_ensemble"] 사용 (ROVER 앙상블 결과)
    - speaker_id: segment["speaker"] → SPK_{source_type}_{3자리} 포맷으로 변환
    - source_type: source_meta에서 상속
    - duration: segment["end"] - segment["start"]
    - start_time / end_time: Sommelier 타임스탬프 그대로
    - snr_before / snr_after: WADA-SNR로 재측정 (demucs 처리 전/후)
    - emotion_label: "neutral" 기본값 (TODO: 추후 모델 기반 분류로 교체)
    - instruction_text: null (TODO: human-in-the-loop 추후 적용)
    - verbatim_flag: false
    - [filler], [breath] 등 준언어 태그: 미적용
      TODO: 1차 수집 완료 후 후처리로 추가 예정
    - text_emotion_label: null (TODO)
    - license_status: source_meta["license_status"]
    - source_url: source_meta["source_url"]
    - source_sample_rate: source_meta["source_sample_rate"]
    """
```

### 3.6 SNR 처리

Sommelier가 Demucs로 배경음악을 제거한 결과물에 대해 WADA-SNR을 측정한다.
SNR 가드(§5.2의 기존 로직)는 demucs 적용 전/후 SNR 비교로 유지한다.

```python
snr_before = measure_snr(original_segment)
demucs_applied = sommelier_used_demucs(segment)  # Sommelier JSON "demucs" 필드
snr_after = measure_snr(demucs_segment if demucs_applied else original_segment)
if snr_after < snr_before - 2.0:
    use_original_segment()  # Demucs가 오히려 음질 악화 시 원본 사용
if snr_after < 35.0:
    discard()               # 35dB 미만은 폐기
```

### 3.7 KPI

| 항목 | 기준 |
|---|---|
| Diarization 중첩 발화 잔존율 | 0% (Sortformer 출력 기준, L3 샘플 검수) |
| SNR (정제본) | ≥ 35dB (snr_after 기준) |
| ASR MoE CER | ≤ 3% (1차), ≤ 1% (목표) |
| 발화 길이 | 1~20초 (Sommelier merge_gap 파라미터로 제어) |
| Mono/24kHz/16bit 포맷 | 100% (변환 레이어 자동 검증) |

### 3.8 환경 요구사항

| 항목 | 값 |
|---|---|
| GPU | H100 (gpu-node-b) — A100 기준 검증됨, H100 호환 확인 필요 |
| Python | 3.10 |
| PyTorch | 2.7.1 |
| NeMo Toolkit | 2.5.3 |
| Pyannote.audio | 3.3.2 |
| WhisperX | 3.4.2 |
| Demucs | 4.0.1 |
| HuggingFace token | config.json `huggingface_token` 필드 |

> **설치 주의**: PyTorch를 먼저 설치 후 nemo-toolkit[all] 설치, 이후 PyTorch 버전 재설치
> (nemo-toolkit이 torch 버전을 덮어쓸 수 있음 — Sommelier README §3 참조)

## 10. 기존 모듈 재사용 (참조만, 상세는 `aihub-speech-collector` LLD 참조)

| 모듈 | 재사용 출처 | 변경 사항 |
|---|---|---|
| Speaker ID & Dedup | `aihub-speech-collector` LLD_dedup.md | Speaker ID 포맷을 `SPK_POD/RAD/INT_{3자리}`로 확장. `NullDedupEngine` 스텁 추가 (중복제거 비활성 경로용) |
| State Manager (MySQL) | 동일 LLD | **jobs 테이블 스키마 변경**: `local_path VARCHAR(1024)`, `duration_sec FLOAT` 추가 (transient 아님, 모니터링 대시보드 집계용). `VALID_STAGES`에 `'process'` 추가. `get_unprocessed_downloads(limit)` 신규. **channels 테이블 스키마**: `channel_id INT AUTO_INCREMENT PK`, `collected_hours FLOAT`, `license_status VARCHAR(64) DEFAULT 'unknown'`, `status ENUM('active','saturated','blocked')` — `saturated` enum 값은 컬럼으로 존재하나 **다운로더가 자동 부여하지 않음** (max_hours 초과 시 자동 중단 로직 폐지, §2.5 참조). 신규 메서드: `add_channel_hours()`, `set_channel_hours()`, `upsert_channel()` (license_status unknown 역전 방지), `mark_channel_crawled()` (성공 시 fail_count/last_error 리셋) |
| NAS Monitor | 동일 LLD | 변경 없음 |
| Reporter | 동일 LLD | `license_status` `unknown` 비율 등 모니터링 지표 추가 권장 (게이트 아님, 모니터링용) |

---

## 11. Processor 데몬 (신규)

### 11.1 책임
`download=done` 상태의 jobs를 폴링해 Pipeline(§3~9)을 자동 실행하고 완료 상태를 기록한다.

### 11.2 인터페이스 (실구현 기준 — 함수 기반, 클래스 없음)

```python
# cli.py — process 명령 자체가 항상 데몬으로 동작 (별도 --daemon 플래그 없음)
@main.command()
def process(ctx, ...):
    """오디오 후처리 데몬 (H100 서버). 실행 즉시 폴링 루프 진입."""
    shutdown_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: shutdown_event.set())
    signal.signal(signal.SIGINT, lambda *_: shutdown_event.set())

    while not shutdown_event.is_set():
        jobs = state_manager.get_unprocessed_downloads(limit=batch_size)
        for job in jobs:
            _process_one_job(job, ...)  # 모듈 레벨 함수
        shutdown_event.wait(timeout=poll_interval_sec)


def _process_one_job(job: dict, pipeline: Pipeline, state_manager: StateManager):
    """
    1. job['local_path'] 존재 여부 검증
    2. jobs 상태를 stage='process', status='running'으로 마킹
    3. heartbeat 갱신 (처리 중 타임아웃 방지)
    4. pipeline.run(job['local_path']) 실행 (§3~9 전체 파이프라인)
    5. 성공 → status='done' upsert
       실패 → status='failed', error_message 기록
    """
```

> **이전 버전 LLD와의 차이**: `ProcessorDaemon` 클래스 및 `--daemon` 플래그 기술은 실제 구현과 다름 — `process` 명령이 직접 데몬 루프를 실행하고, `_process_one_job()`은 모듈 레벨 함수로 구현됨.

### 11.3 파라미터
- `poll_interval_sec`: 기본 60초 (설정 가능)
- `batch_size`: 기본 4 (설정 가능, H100 병렬 처리 단위)
- graceful shutdown: SIGTERM/SIGINT → `shutdown_event.set()` → 현재 배치 완료 후 종료

### 11.4 docker-compose 연결
- GPU 서비스(`gpu-node-b`)에서 `process` 명령으로 상시 실행 (명령 자체가 데몬)
- Crawler(`cpu-node`)와 DB(MySQL)만을 통해 통신 — 직접 호출 없음 (NFR-A01)

---

## 12. 품질 보강 작업 우선순위 (현재 상태)

| 순서 | 항목 | 위치 | 상태 |
|---|---|---|---|
| 1 | Sommelier 파이프라인 통합 및 변환 레이어 구현 | §3 | **진행 예정** — 구 §3~9 전면 교체 |
| 2 | H100 호환성 확인 (A100 기준 검증된 Sommelier) | §3.8 | 미확인 |
| 3 | Verbatim 준언어 태그 후처리 | §3.5 | TODO — 1차 수집 완료 후 |
| 4 | 감정 레이블 모델 기반 분류 | §3.5 | TODO — 텍스트 교차검증(hun3359/klue-bert-base-sentiment)은 변환 레이어에서 바로 적용 가능 |
| (완료) | SNR 가드 | §3.6 | Sommelier Demucs 전/후 SNR 비교로 유지 |
| (완료) | Diarization confidence proxy | §3 | Sortformer로 교체되면서 별도 proxy 불필요 |
| (해결됨) | 채널 다운믹스 위상 상쇄 | — | Sommelier가 자체 처리 |

## 13. Unit Test 커버리지 요구사항 (조직 지침 §5 준수)
- 모든 신규 모듈(1~9절, 11절)은 KPI 검증용 Unit Test 필수 작성
- 코드 커버리지 80% 이상 유지
- 코드 변경 시 본 LLD와의 동기화 여부 확인 (CLAUDE.md에 `docs/LLD.md`, `docs/evaluation_plan.md` 참조 명시)
