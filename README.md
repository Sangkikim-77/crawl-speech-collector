# crawl-speech-collector

한국어 구어체 음성 데이터 자체 수집·가공 파이프라인 (S2S팀)

팟캐스트·라디오·인터뷰 소스를 크롤링하여 화자 분리, 정제, 전사, 메타데이터 생성까지 수행한다.  
목표: CosyVoice2 기반 한국어 대화체 TTS 학습용 데이터 확보 — 1차 3만 → 2차 13만 → 3차 100만 → 4차 500만 시간(단계별).

---

## 인프라

| 서버 | 역할 | 실행 모듈 |
|------|------|-----------|
| cpu-node (CPU) | 다운로드 + 모니터링 | ChannelDiscovery, Crawler, 모니터 대시보드 |
| gpu-node-a (H100) | Sommelier 처리 — **기본 상시** | Sommelier(화자분리+음악/overlap 제거+한국어 3모델 ASR 앙상블) |
| gpu-node-b (H100) | Sommelier 처리 — **요청 시만**, 테스트 | 위와 동일, GPU당 데몬 수 등 운영 파라미터는 동일 |

- 스토리지: `/data/shared/crawled_speech/` (NAS) — **MinIO 아카이브 활성 시 raw_source/dataset은 상시 보관 안 함** (아래 "MinIO 아카이브" 참고)
- DB: cpu-node의 MySQL 8.0 (`crawl_speech` DB, `aihub-speech-collector` MySQL 재사용)
- 서버 역할 분리는 엄격히 준수 — GPU 서버에서 다운로드 실행 금지, CPU 서버에서 torch 모델 실행 금지
- node-a/19 GPU 작업은 항상 Slurm(`sbatch`/`srun`) 경유 — 공유 클러스터 노드라 bare `docker run`은 다른 유저 job과 충돌 위험(Slurm 장부에 안 잡힘)

---

## 빠른 시작

### 1. 환경 설정

```bash
cp .env.example .env
# .env에 DB_HOST, DB_PASSWORD, HF_TOKEN, CONTAINER_UID/GID 설정
```

### 2. DB 스키마 적용 (최초 1회)

```bash
make apply-schema DB_ROOT_PASSWORD=<비밀번호>
```

### 3. CPU 서버 (cpu-node) — 다운로더 실행

```bash
# 이미지 빌드
make build-cpu

# 처음 한 번만: seed 채널 DB 등록 + 초기 다운로드
docker compose --profile cpu run --rm collector-download crawl --mode seed --limit 2

# 백그라운드 상시 실행 (1시간마다 자동 크롤+탐색, restart: unless-stopped)
make up-cpu

# 로그 확인
docker compose --profile cpu logs -f collector-download

# 그레이스풀 종료 — docker stop/compose stop은 쓰지 않는다(stop_grace_period
# 미설정이라 10초 뒤 SIGKILL, 사이클 하나가 최대 1시간 가까이 걸려 다운로드가
# 중간에 끊김). 현재 사이클 끝날 때까지 기다렸다가 종료.
bash scripts/graceful_stop_crawler.sh            # 기본 최대 3600초 대기
```

### 4. CPU 서버 — 처리 모델 사전 다운로드 (최초 1회, 인터넷 연결 필요)

H100은 인터넷이 차단되어 있어, 모델은 인터넷이 되는 CPU 서버에서 미리 받아 NAS에 저장한 뒤 H100이 오프라인으로 로드한다.

```bash
# .env의 HF_TOKEN 필요 (pyannote 라이선스 동의 필수)
make download-models
```

### 5. H100 서버 (gpu-node-a/19) — Sommelier 처리기 실행

`make build-gpu`/`up-gpu`는 레거시 Pipeline(`collector-process`)용 — **실제 처리는 Sommelier**(아래)를 쓴다. 상세는 "Sommelier(GPU 처리)" 섹션 참고.

```bash
git pull
docker compose --profile sommelier build

sbatch --export=NUM_DAEMONS=5 slurm/sommelier_daemon.sbatch   # node-a(기본)
```

### 6. H100 서버 — 테스트

**테스트는 반드시 H100에서만 실행한다 (로컬/CPU 서버에서 직접 pytest 실행 금지).**

```bash
git pull
make test
```

### 7. CPU 서버 — 모니터링 대시보드

```bash
make monitor
```

브라우저에서 `http://<cpu-node IP>:${MONITOR_PORT:-9101}` 접속.

표시 정보:

| 항목 | 설명 |
|------|------|
| 전체 채널 / 완료 / 실패 / 진행중 | 채널·에피소드 다운로드 현황 |
| 성공률 | 완료 / (완료+실패) — KPI 기준 ≥95% |
| 주의 채널 | 차단(blocked)·오류 3회 초과 채널 수(포화/saturated 자동 전환은 폐지됨 — 아래 "채널 중복 및 주기 관리" 참고) |
| 오늘 수집 | KST 자정 이후 완료된 에피소드 수와 총 재생시간 — 마우스오버 시 플랫폼(유튜브/라디오/팟캐스트)별 내역 표시 |
| Raw 총 시간 | `jobs.duration_sec` SUM 집계(다운로드 시점에 Crawler가 저장한 값) — 컨테이너 재기동에도 유지됨 |
| 플랫폼별 채널 수/에피소드 수/시간 | 플랫폼별 등록 채널·완료 에피소드·재생시간 비율 |
| NAS 사용량(크롤러 탭) | `du -sb` 기반 실측, 60초 주기 백그라운드 갱신 — 파일 지우면 바로 줄어듦 |
| NAS 사용량(전체 현황 탭) | `jobs`/`segments.file_size_bytes` DB SUM — **역대 누적 수집량**(MinIO 아카이브로 로컬 파일 지워도 안 줄어듦, 의도된 동작) |

채널 테이블은 플랫폼/티어/카테고리/상태로 필터링 가능하고 컬럼 헤더 클릭으로 정렬된다. 채널명 클릭 시 해당 채널의 에피소드 목록(상태/파일명/시작·완료 시각/오류)과 오디오 재생 플레이어가 펼쳐진다. 오디오는 항상 하나만 재생되도록 동시 재생을 자동으로 막는다. 새로고침은 수동 버튼(↻)으로만 동작한다(자동 폴링 없음).

---

## CLI 명령 레퍼런스

엔트리포인트: `crawl-collector` (컨테이너 내부에서는 `docker compose run --rm collector-download <명령>` 형태로 실행)

### crawl — 다운로드 (CPU 서버)

```bash
crawl-collector crawl --mode seed      # YAML 시드 채널 → DB 등록 → 다운로드
crawl-collector crawl --mode run       # DB active 채널 전체 크롤 (자동 실행 기본값)
crawl-collector crawl --mode discover  # 키워드 검색으로 새 채널 발굴 → DB Tier2 등록
crawl-collector crawl --mode url --url <URL>  # 단건 직접 다운로드
```

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--limit` | 3 (실배포는 docker-compose에서 20으로 오버라이드) | 채널당 최신 에피소드 수 기준값 — 실제 목표치는 여기에 플랫폼별 배율(`config.yaml`의 `platform_limit_multiplier`, youtube 1.0/podcast 3.0/radio 5.0)을 곱한 값 |
| `--tier` | 0 | run 모드 대상 tier (0=전체, 1=seed만, 2=discovered만) |
| `--daemon` | off | run 모드를 `crawl_interval_sec`(`config.yaml` 기본 1h) 주기로 반복 실행. 도래 시점에 `discover_interval_sec`(기본 1h)도 같이 실행되어 신규 채널 탐색까지 수행 |

### process — 처리 (레거시, 미사용)

```bash
crawl-collector process
```

`jobs(stage='download', status='done')`를 폴링해 Pipeline(Diarization → VAD → SNR → Normalize → Transcribe → Emotion → Manifest)을 실행하던 예전 처리기 — **현재 운영에서는 안 씀**. 실제 처리는 아래 "Sommelier(GPU 처리)" 섹션의 `sommelier_process.py` 데몬이 담당한다(SNR/감정/지시문 등 이 Pipeline이 채우던 필드는 Sommelier가 안 주므로 null/placeholder로 둠).

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--poll-interval` | `config.processing.poll_interval_sec`(60초) | DB 폴링 간격 |
| `--batch-size` | `config.processing.batch_size`(4) | 폴링당 최대 처리 잡 수 |

### admin — 운영/점검

```bash
crawl-collector admin --db-ping                    # MySQL 연결 확인
crawl-collector admin --backfill-hours              # 채널별 collected_hours 재계산
crawl-collector admin --reset --job-ids 12,15       # 잡 상태 초기화 (TODO)
```

`--backfill-hours`는 완료된 다운로드 job의 실제 파일을 ffprobe로 읽어 채널별 `collected_hours`를 다시 계산해 덮어쓴다. 신규 다운로드는 완료 시점에 자동으로 누적되므로, 과거에 이미 받아둔 raw 파일이 있어 수치가 맞지 않을 때만 1회 실행하면 된다.

---

## Sommelier (GPU 처리)

실제 운영 중인 처리기. `src/crawl_speech_processor/podcast-pipeline/sommelier_process.py` — VAD(Sortformer) + 화자분리(pyannote 3.1) → 배경음악 감지·Demucs 제거 → SepReformer overlap 분리 → 한국어 3모델(Whisper/Nemotron/Qwen3-ASR) 앙상블 ASR(ROVER 다수결)까지 수행하고 결과를 `segments` 테이블 + job 폴더별 `manifest.jsonl`로 기록한다.

### 기동 (Slurm, gpu-node-a/19)

```bash
# node-a(기본) — GPU 1장 = Slurm job 1개, NUM_DAEMONS만큼 그 위에 데몬 여러 개
sbatch --export=NUM_DAEMONS=5 slurm/sommelier_daemon.sbatch   # GPU당 1개 → 8개 제출 시 GPU 8장 전부

# node-b(요청 시만) — --nodelist로 오버라이드
sbatch --nodelist=gpu-node-b --export=NUM_DAEMONS=5 slurm/sommelier_daemon.sbatch

# 그레이스풀 종료 — scancel은 쓰지 않음(컨테이너까지 신호 전달 안 됨)
bash slurm/graceful_stop_sommelier.sh <job_id>   # 특정 job만
bash slurm/graceful_stop_sommelier.sh --all      # 해당 노드 전부
```

- GPU당 데몬 수는 **5개 고정**(`NUM_DAEMONS=5`) — 6개로 올렸다가 운영 중 OOM 발생한 전례 있음(벤치마크에선 문제없어 보였으나 실운영에서 재현).
- `CUDA_VISIBLE_DEVICES`/`DAEMON_IDX`/`NODE_NAME`을 컨테이너에 주입해 `server_id`(`h100-sommelier-{노드태그}-gpu{N}-{데몬idx}`)를 유일하게 구성 — node-a/19가 동시에 떠도 같은 GPU 번호끼리 충돌하지 않음.
- 처리 대상 선정은 `claim_unprocessed_downloads()`(`SELECT ... FOR UPDATE SKIP LOCKED`)로 원자적 선점 — GPU 16장 × 데몬 5개(총 80개) 동시 폴링에도 같은 job을 중복으로 집어가지 않음.

---

## MinIO 아카이브

NAS 용량 문제로 `raw_source`/`dataset`을 로컬에 상시 보관하지 않고 MinIO(S3 호환)로 옮기는 기능. **크롤러**는 다운로드 완료 직후 업로드 후 로컬 삭제, **Sommelier**는 처리 시점에 MinIO에서 받아와 처리하고 결과(세그먼트 FLAC+JSON)를 job 단위 tar로 묶어 올린 뒤 로컬 삭제한다. DB(`jobs`/`segments`)는 그대로 유지 — 메타데이터/중복방지/전사는 로컬 파일 유무와 무관하게 항상 보존됨.

```yaml
# config.yaml
minio:
  enabled: ${MINIO_ENABLED:-true}
  remote: ${MINIO_REMOTE:-miniocs:crawled-speech}
  rclone_bin: ${MINIO_RCLONE_BIN:-...}
  rclone_config: ${MINIO_RCLONE_CONFIG:-...}
```

- on/off는 `.env`의 `MINIO_ENABLED=true|false`로 제어 — **컨테이너 재시작만으로 적용**(이미지 리빌드 불필요, `config.yaml`이 bind mount). `enabled: false`면 rclone이 실제로 깔려 있어도 무시하고 예전처럼 로컬 보관.
- access_key/secret_key는 `config.yaml`/`.env`에 두지 않고, `rclone_config`가 가리키는 별도 `rclone.conf` 파일에 보관(git에 비밀값 안 남게).
- Sommelier는 MinIO가 켜져 있으면 **로컬에 파일이 남아있어도 무시하고 항상 MinIO에서 새로 받아옴** — "로컬에 있으면 쓰고 없으면 받는" 조건부 동작은 실제로 어느 사본을 처리했는지 알 수 없게 만들어 위험하다는 판단(받기 실패 시 로컬 잔여 파일을 대신 쓰지 않고 바로 `failed` 처리, 다음 폴링에서 재시도).
- MinIO 업로드 후 로컬 파일이 삭제되므로, 모니터 페이지의 오디오 미리듣기(`/audio/<path>`)는 **로컬 디스크를 직접 읽는 구조라 MinIO 아카이브된 에피소드는 재생이 안 됨**(알려진 제약, 미해결).

---

## Makefile 타깃

| 타깃 | 실행 서버 | 설명 |
|------|-----------|------|
| `build-cpu` / `up-cpu` / `down-cpu` | CPU | 다운로더 빌드/기동/정지 |
| `build-gpu` / `up-gpu` / `down-gpu` | H100 | 처리기 빌드/기동/정지 |
| `test` | H100 | 테스트 이미지 빌드 + pytest 실행 (커버리지 80% 미달 시 실패) |
| `monitor` | CPU | 모니터링 대시보드 빌드/기동 (포트 9101) |
| `download-models` | CPU | HuggingFace 모델 사전 다운로드 → NAS 저장 |
| `apply-schema` | CPU (DB 호스트) | `crawl_speech` DB 최초 1회 생성 |

---

## 시드 채널 구성 (`seed_channels.yaml`)

Tier 1(사람이 직접 검증해 등록한) 채널 총 15개 — 실제 채널 전체 수는 이보다 훨씬 많으며(Tier 2 자동발견 포함 1,000개 이상), 이 15개는 그중 수동 큐레이션된 핵심 채널만 나열한다.

| 카테고리 | 채널 | 플랫폼 |
|----------|------|--------|
| 경제 | 슈카월드, 삼프로TV, 손에잡히는경제 | youtube |
| 라디오 | MBC라디오, KBS1라디오 | youtube |
| 경제/라디오 | 손에잡히는경제 팟캐스트(피드: minicast.imbc.com) | radio |
| 시사/인터뷰 | CBS 김현정의뉴스쇼(피드: omnycontent.com) | podcast |
| 경제 | KBS 경제쇼(피드: api.kbs.co.kr) | radio |
| 교양/인터뷰 | 사피엔스스튜디오, 비온뒤 | youtube |
| 교양/강연 | 세바시강연, 김미경TV, 안될과학 | youtube |
| 상담/인문 | 법륜스님의즉문즉설(피드: rss.libsyn.com) | podcast |
| 문학/교양 | 책읽아웃(피드: anchor.fm) | podcast |

`platform`은 아래 "지원 플랫폼" 기준(실제 피드 도메인)으로 지정한다 — Apple Podcasts 링크라도 방송사 자체 도메인이면 `radio`, 일반 팟캐스트 호스팅이면 `podcast`.

새 채널 추가: `seed_channels.yaml`의 `seed_channels` 섹션에 항목 추가 후 `crawl --mode seed` 재실행.

---

## 채널 중복 및 주기 관리

- **에피소드 중복**: `jobs` 테이블 `episode_url` 기준. 이미 `done`인 에피소드는 건너뜀 — `failed`는 다음 크롤 때 재시도됨.
- **파일 중복**: yt-dlp `nooverwrites=True` — 파일이 이미 있으면 재다운로드 생략, DB에 `done` 등록.
- **크롤 주기**: 채널별 `crawl_interval_hours` 설정(Tier 1은 `seed_channels.yaml`에 실제 업로드 빈도 기준으로 개별 지정, Tier 2는 플랫폼 무관 168h 고정값).
- **자동 실행**: `make up-cpu`로 올린 컨테이너가 1시간마다 `crawl --mode run` + (도래 시) discover를 병렬 실행.
- **채널별 수집 한도**: 다운로드 완료 시 실제 재생시간이 `channels.collected_hours`에 누적된다. `max_hours` 도달에 따른 자동 `saturated` 전환은 폐지됨 — 이 한도는 처리(diarization/VAD/SNR) 후 기준으로 평가해야 하는 화자 다양성 캡이라, 원본 다운로드 시점엔 얼마나 남을지 알 수 없으므로 다운로드는 계속 진행한다.
- **신규 채널 발견 할당량**: `config.yaml`의 `discover_youtube_limit_per_category`/`discover_podcast_limit_per_category`로 카테고리(10개)당 신규 채널 수를 소스별 독립 조절. 라디오(KBS/MBC/SBS 공식 계정)는 할당량 없이 매번 전수조회.

---

## 지원 플랫폼

`platform`(youtube/podcast/radio)은 콘텐츠 출처/품질에 대한 라벨이고, 실제 에피소드 목록 조회 방식은 `fetch_episodes()`가 channel_url의 URL 패턴만으로 별도 판단한다(플랫폼 라벨과 수집 방식은 독립적 — 예: radio로 분류된 채널도 실제로는 대부분 YouTube URL로 받아옴).

| platform 값 | 의미 | 실제 수집 방식(URL 패턴 기준) |
|-------------|------|-------------------------------|
| `youtube` | 라디오/팟캐스트 성격이 아닌 유튜브 콘텐츠 | yt-dlp로 채널 `/videos` 목록 크롤 |
| `radio` | KBS/MBC/SBS 등 지상파 방송사가 **자체 도메인으로 직접 운영**하는 공식 RSS 피드 | RSS 피드 직접 파싱, 또는 Apple Podcasts 링크면 iTunes API로 실제 피드 URL 조회 후 파싱 |
| `podcast` | 그 외 일반 스튜디오급 팟캐스트(방송사 자체 도메인 아님) | 위와 동일 |

**신규 채널 발견 소스** (`discover_new()`):
- 라디오: KBS/MBC/SBS 공식 퍼블리셔 계정을 iTunes Lookup API로 전수조회(검색 아님)
- 유튜브: 카테고리별 키워드로 `ytsearch` 검색
- 팟캐스트: 카테고리명 자체로 iTunes Search API 검색

Listen Notes API는 제거됨(무료 티어 rate limit 및 데이터 신뢰성 문제로 Apple Podcasts 검색으로 대체).

---

## 데이터 저장 구조

```
/data/shared/crawled_speech/
├── raw_source/          ← 원본 (Crawler 출력)
│   ├── podcast/
│   ├── radio/
│   ├── youtube/
│   └── interview/
├── dataset/             ← Sommelier 출력(세그먼트 FLAC + job별 JSON/manifest.jsonl)
│   └── {source_type}/{channel_id}/{job_id}/
└── manifest.jsonl       ← (레거시 Pipeline 전역 출력, 현재 미사용 — Sommelier는 job 폴더별 manifest.jsonl)
```

MinIO 아카이브(위 섹션)가 켜져 있으면 위 `raw_source`/`dataset`은 **처리 직전/직후에만 잠깐 존재**하고, 평상시엔 MinIO 버킷(`crawled-speech`)에 다음 키로 보관된다:

```
crawled-speech/
├── raw_source/{source_type}/.../{원본 파일명}       ← 크롤러가 올린 원본 그대로
└── dataset/{source_type}/{channel_id}/{job_id}.tar  ← Sommelier 출력(job 폴더 전체를 tar 1개로)
```

---

## Manifest 스키마 (RFP 준수, 변경 금지)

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

---

## 핵심 KPI

| 모듈 | KPI | 기준 |
|------|-----|------|
| Crawler | 다운로드 성공률 | ≥ 95% (3회 재시도 후) |
| DiarizationEngine | confidence 임계값 | `< 0.85` 세그먼트 100% 폐기 |
| VADSlicer | 발화 길이 | 1~20초 범위 100% |
| SNRFilterDenoiser | SNR 합격 | 35dB 미만 0건 납품 |
| Normalizer | 포맷 정합성 | Mono/16kHz/16bit/WAV 100% |
| Transcriber | CER | 1차 ≤ 3%, 2차 목표 ≤ 1% |
| InstructionSelector | 데이터 비중 | ≥ 10% (전체 대비) |
| ManifestWriter | 스키마 정합성 | `duration == end_time - start_time` 위반 0건 |
| Speaker ID & Dedup | 화자 다양성 | 1,000명 이상, 단일 화자 ≤ 1% |

상세 검증 방법은 `docs/evaluation_plan_korean_speech_crawler.md` 참조.

---

## 개발 참조

- `docs/SRS_korean_speech_crawler.md` — 요구사항 및 전체 KPI 기준
- `docs/HLD_korean_speech_crawler.md` — 시스템 아키텍처
- `docs/LLD_korean_speech_crawler.md` — 모듈 인터페이스 상세
- `docs/evaluation_plan_korean_speech_crawler.md` — KPI 검증 방법
- `CLAUDE.md` — Claude Code 컨텍스트 설정
