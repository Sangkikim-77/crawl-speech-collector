# CTranslate2 H100 재빌드 — 배경/방법/벤치마크

작성일: 2026-08-22
대상: `podcast-pipeline` Whisper ASR 백엔드 (`models/whisper_asr.py`)

## 1. 배경 (왜 재빌드했나)

**증상 (확인)**: Sommelier 파이프라인에서 `faster_whisper.WhisperModel`(ctranslate2 백엔드) 호출 시 GPU index 에러(`cudaErrorInvalidDevice`)가 100% 재현.

**원인 (확인)**: PyPI에 배포된 ctranslate2(4.8.1까지, 2026-08-22 기준 최신)는 H100(Hopper, sm_90) 커널을 컴파일에 포함하지 않음. `cuobjdump`로 확인한 결과 컴파일된 아키텍처는 sm_86까지, PTX(JIT용 중간코드)도 sm_86에서 끊겨 런타임 JIT 컴파일로도 sm_90에서 복구 불가.

**임시 우회 (2026-08-21, 확인)**: `HFWhisperPipeline`(순정 PyTorch + transformers `pipeline()`)으로 백엔드 전환. 크래시는 사라졌으나 처리 속도가 크게 저하(§3 참고).

**근본 수정 (2026-08-22)**: ctranslate2를 소스에서 H100(`sm_90`) 타깃 포함해 직접 재빌드.

## 2. 재빌드 방법 (확인)

### 2.1 빌드 커맨드 핵심 플래그

```
cmake .. \
  -DCUDA_ARCH_LIST="8.0;9.0" \
  -DWITH_CUDA=ON -DWITH_CUDNN=ON -DWITH_MKL=OFF \
  -DOPENMP_RUNTIME=COMP \
  -DCUDA_DYNAMIC_LOADING=ON \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCUDNN_INCLUDE_DIR=/opt/conda/.../nvidia/cudnn/include \
  -DCUDNN_LIBRARIES=/opt/conda/.../nvidia/cudnn/lib/libcudnn.so
```

빌드 중 만난 이슈와 조치:

| 이슈 | 조치 |
|---|---|
| CMake 4.0.2가 오래된 `cpu_features` 서브모듈(`cmake_minimum_required < 3.5`) 거부 | `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` |
| Intel OpenMP(`libiomp5`) 미탐지 | `WITH_MKL=OFF`이므로 `-DOPENMP_RUNTIME=COMP`(GNU libgomp) |
| pip 설치 cudnn(`nvidia-cudnn-cu12`)이 비표준 경로에 위치 + 버전 없는 심볼릭 링크(`libcudnn.so`) 미제공 | `-DCUDNN_INCLUDE_DIR`/`-DCUDNN_LIBRARIES` 명시 + `ln -sf libcudnn.so.9 libcudnn.so` 수동 생성 |
| 기본 `bdist_wheel`이 비표준 설치경로(`/opt/ctranslate2/lib`)에 동적 링크 — 이식 불가 | `auditwheel repair --exclude libcudnn.so.9 --exclude libcublas.so.12 --exclude libcublasLt.so.12 --exclude libcudart.so.12 --exclude libnvrtc.so.12`로 `libctranslate2.so.4`를 wheel에 번들(cudnn/cublas류는 torch가 대상 환경에 이미 설치하므로 제외) |
| wheel 파일명을 임의로 변경(`ctranslate2-4.8.1-h100-sm90.whl`) → pip 설치 시 "Invalid wheel filename (wrong number of parts)" | auditwheel이 생성한 정식 5-part 파일명(`ctranslate2-4.8.1-cp311-cp311-manylinux_2_35_x86_64.whl`)으로 롤백 |

빌드 소요시간: 64코어 환경에서 1분 32초.

### 2.2 배포 방식

- 재빌드한 wheel을 `podcast-pipeline/vendor/`에 저장소 커밋 (5,185,306 bytes, self-contained)
- `Dockerfile.sommelier`에서 일반 `pip install ctranslate2==4.8.1` 대신 `pip install --force-reinstall --no-deps ./vendor/ctranslate2-...whl`로 최종 강제 교체
- `models/whisper_asr.py`의 `load_asr_model()`은 `_resolve_model_name()`(HF `openai/whisper-*` 포맷 매핑)을 **거치지 않고** `whisper_arch`를 그대로 `CT2WhisperPipeline`에 전달 — ctranslate2는 별도 포맷 리포(`Systran/faster-whisper-large-v3`)가 필요하며 축약형 이름 해석은 faster-whisper가 자체 처리

## 3. 벤치마크

전 구간 동일한 테스트 오디오 하나로 통일했다 — 실제 수집된 라디오 프로그램("잠깐만", 어린이 교육 코너, 410.46초/6.84분). §3.1(Whisper 단독)/§3.2(전체 파이프라인)/§3.3(품질 비교) 모두 이 파일 기준.

### 3.1 Whisper 단독 (연속 1회 호출)

세그먼트 분할 없이 전체 오디오(410초)를 한 번에 `transcribe()` 호출. H100 1개, `compute_type=float16`.

| 백엔드 | 모델 로드 | 추론 |
|---|---|---|
| ctranslate2(재빌드) | 2.3초 | 14.9초 |
| torch/transformers | 2.5초 | 50.6초 |

추론 속도 **3.4배** 차이. 로드 시간은 거의 동일(백엔드와 무관, 디스크 I/O 지배적).

**품질(확인)**: 두 백엔드의 전사 텍스트가 완전히 동일 — "잠깐만 안녕하세요. 어린이를 탐구하는 작가 이다희입니다. 어른들은 초보라서 도움이 필요하다는 뜻으로 헬리니, 주리니, 요리니 이런 말들을 쉽게 씁니다..." 문장 단위로 정확히 일치.

### 3.2 전체 파이프라인 (같은 오디오, ctranslate2 vs torch)

Sommelier 파이프라인은 diarization/VAD로 나눈 세그먼트를 하나씩 Whisper에 넣는 구조(원본 넣어서 diarization/VAD로 세그먼트 생성 → 세그먼트별 Whisper 전사 → SepReformer 겹침분리/Export까지 전체 처리시간). 실행 커맨드:

```
python3 main_original_ASR_MoE.py --input_folder_path <test_dir> \
  --sepreformer --demucs --vad --dia3 --no-initprompt \
  --merge_gap 2.0 --seg_th 0.11 --min_cluster_size 11 --clust_th 0.5 \
  --LLM case_0 --korean
```

원본 오디오 길이: 410.46초(6.84분). Whisper 백엔드만 바꾸고 나머지 옵션은 동일하게 두 번 실행:

| 단계 | ctranslate2 | torch/transformers |
|---|---|---|
| Demucs 전처리 (93~101개 세그먼트 중 배경음악 감지분에 적용) | 33.14초 | 35.06초 |
| VAD+Sortformer | 2.04초 | 2.47초 |
| SepReformer 겹침분리(이 오디오는 겹치는 구간 없음) | 0.01초 | 0.01초 |
| **Whisper large-v3** (101개 세그먼트) | **20.00초** | **173.04초** |
| Export(MP3+JSON) | 6.56초 | 6.68초 |
| **총 처리시간(스크립트 보고)** | **65.83초** | **221.29초** |
| 실제 wall time(모델 로드 포함, 1회성) | 103.4초 | 258.5초 |

Demucs/VAD/SepReformer/Export는 두 실행 간 오차범위 내로 동일 — **예상대로 Whisper 백엔드와 무관함을 확인**. Whisper 스텝만 보면 **8.65배** 차이로 §3.1의 단독 비교(3.4배)보다 격차가 훨씬 큼 — 파이프라인은 세그먼트(101개)를 개별 호출하는데 torch/transformers `pipeline()`은 짧은 호출을 반복할 때 오버헤드가 크기 때문(실행 로그 자체가 "You seem to be using the pipelines sequentially on GPU. In order to maximize efficiency please use a dataset" 경고를 출력). ctranslate2/faster-whisper는 C++ 구현으로 호출당 오버헤드가 훨씬 작아 세그먼트 다건 처리에 유리.

**전체 파이프라인 소요시간(확인)**: 410.46초 오디오를 ctranslate2는 65.8초, torch는 221.3초에 처리 — 전체 기준 **3.36배** 차이.

### 3.3 품질 비교 — 실제 파이프라인이 생성한 세그먼트로

§3.2의 ctranslate2 실행이 diarization+VAD+SepReformer로 실제로 잘라 내보낸 세그먼트 오디오 파일(가공하지 않은 진짜 산출물) 중 길이가 다른 5개를 그대로 가져와 Whisper 단독으로 재전사했다. 인위적으로 자른 구간이 아니라 실제 서비스가 만드는 경계 그대로다.

| 파일 (길이) | ctranslate2 | torch/transformers |
|---|---|---|
| 00052_SPEAKER_01 (1.20초) | 우리 이제 | 우리 이제 |
| 00077_SPEAKER_04 (1.76초) | 새롭게 알아가야 할 세계입니다. | 새롭게 알아가야 할 세계입니다. |
| 00033_SPEAKER_03 (2.32초) | 댄서도 안아가도 될 수 있었죠. | 댄서도 안아가도 될 수 있었죠. |
| 00058_SPEAKER_04 (3.12초) | 아이들이 울거나 떠들면 소란으로 여기는 점이 그렇죠. | 아이들이 울거나 떠들면 소란으로 여기는 점이 그렇죠. |
| 00041_SPEAKER_02 (4.08초) | 이 캠페인은 금융으로 힘이 되는 이웃, MG새마을금고와 함께합니다. | 이 캠페인은 금융으로 힘이 되는 이웃, MG새마을금고와 함께합니다. |

**결과(확인)**: 5개 전부 완전히 동일. 실제 diarization/VAD가 무음 지점을 기준으로 자른 세그먼트에서는 두 백엔드가 사실상 구분 안 되는 수준으로 같은 결과를 낸다 — §3.2에서 확인한 처리 속도 차이(3.4~8.65배)만 있을 뿐, 품질 저하는 관찰되지 않았다.

## 4. 30,000시간 처리 소요시간 추정 (2026-08-28 개정 — 한국어 3모델 앙상블 반영)

§3의 ctranslate2 vs torch 비교는 Whisper 단독 백엔드 비교로서 여전히 유효하지만, **§4의 ETA 추정치는 폐기하고 재작성한다** — 그 계산은 앙상블 없는 8GPU×10데몬(80개) 가정이었는데, 실제 프로덕션은 §5.3에서 확정된 대로 앙상블 켠 상태로 **5GPU×6데몬(30개)**만 운영 중이라 전제 자체가 바뀌었다.

**가정 (미확인/미검증 — 아래 조건이 달라지면 결과도 달라짐)**:
1. §5.2 벤치마크(에피소드 1개, 48.59분/2,915.43초, 앙상블 전체 옵션 포함 실측)의 RT factor(0.4472, 전체 파이프라인 1,303.93초)를 그대로 비례 확장 — 이 오디오(라디오, 배경음악 있는 세그먼트 비중 높음)가 실제 수집 데이터 평균과 유사하다는 가정 유지
2. 다중 GPU/다중 데몬 병렬 처리 시 처리시간이 데몬 개수에 선형 비례 — 실측 안 됨(NAS I/O, CPU 전처리 병목이 있으면 선형보다 낮게 나올 수 있음)
3. 30,000시간을 "처리할 원본 오디오 총량"으로 해석(수집 완료된 최종 dataset 시간이 아님) — 원본 대비 최종 수집 시간 비율(수율)은 별도 미측정 변수로, 여기 반영 안 됨(과거 앙상블 없는 시기 실측으로는 대략 21배속/day 수준이었으나 앙상블 도입 후 재측정 필요)

**성공률(확인, 2026-08-27일 밤 실제 배포 실측)**: 30개 데몬 배포 후 정상 처리(5초 초과, 즉 실제 GPU 작업이 있었던 것만) 기준 **완료 17건 / 실패 10건 = 63%**. 실패는 전부 CUDA illegal memory access 크래시(§5.4 이후 발견, 원인 미확정 — 진단 마커 추가해 다음 크래시부터 정밀 추적 중)이며, 시스템 자체는 크래시 나도 해당 job만 재클레임 대상으로 남고 다른 데몬엔 영향 없음.

30,000시간 = 108,000,000초. §5.2의 RT factor(0.4472)를 30개 데몬에 선형 확장:

| 시나리오 | 유효 배속(데몬 30개 합산) | 30,000시간 처리 소요시간 |
|---|---|---|
| 이상적(성공률 100% 가정) | 30 × (1/0.4472) = **67.1배속** | 447.2시간 ≈ **18.6일** |
| 실측 성공률(63%) 반영 | 67.1 × 0.63 = **42.3배속** | 709.7시간 ≈ **29.6일** |

**앙상블 도입에 따른 배율 변화(§5.2 근거, 확인)**: 전체 파이프라인 기준 Whisper 단독 대비 약 2.2배 느려짐, 데몬 수는 앙상블 없던 시기 가정치(80개) 대비 37.5%(30개)로 줄어서, 산술적으로 fleet 처리량은 예전 대비 대략 17% 수준(= (1/2.2) × 0.375)으로 감소 — 이 추정 ETA(18.6~29.6일)는 그 감소를 이미 반영한 수치다.

이 추정치는 샘플 오디오 1개 기준이라 실제 30,000시간 분량의 콘텐츠 구성(배경음악 비중, 화자 수, 세그먼트당 길이)에 따라 달라질 수 있고, CUDA 크래시 원인이 확정되어 고쳐지면 실측 성공률(현재 63%)이 올라가 ETA가 단축될 여지가 있다.

## 5. 한국어 3모델 ASR 앙상블 도입 (2026-08-27)

### 5.1 구성

Whisper large-v3(기존) + Nemotron 3.5 ASR Streaming 0.6B + Qwen3-ASR-0.6B, ROVER 방식 다수결
(`RoverEnsembler.align_and_vote()`, `main_original_ASR_MoE.py` 내부 클래스). Whisper를 먼저 돌리고,
언어 게이트(`detect_language()`)가 `language != "ko"`로 판정한 세그먼트는 앙상블 자체를 스킵(비한국어
구간은 추가 비용 없음). `--korean-ensemble` CLI 플래그로 on/off, 세 모델 텍스트 각각(`text_whisper`/
`text_nemotron`/`text_qwen3_asr`)과 최종 다수결(`text`)을 함께 기록.

### 5.2 실측 벤치마크 (job 130432, GPU3, 실제 라디오 에피소드 1개, 프로덕션 옵션 그대로)

원본 오디오 48.59분(2,915.43초), 650개 세그먼트 — 언어 게이트가 190개를 비한국어로 판정해 스킵,
457개만 앙상블 적용.

| 모델 | n | 총 시간 | 평균 |
|---|---|---|---|
| Whisper large-v3 | 460 | 181.8초 | 395ms |
| Nemotron 3.5 ASR | 457 | 380.4초 | 832ms |
| Qwen3-ASR-0.6B | 457 | 247.1초 | 541ms |
| **ASR 단계 합계** | | **901.05초** | |

| 구간 | 소요시간 |
|---|---|
| VAD+Sortformer | 8.14초 (RT factor 0.0028) |
| ASR(3모델 앙상블) | 901.05초 (RT factor 0.309, Whisper만 기준) |
| **전체 파이프라인**(Demucs+diarization+ASR+저장) | **1,303.93초(21.7분)** |

**속도 배율(역산, 확인)**: ASR 단계만 보면 Whisper 단독(181.8초) 대비 3모델 앙상블(901.05초)은
**약 5배**. 전체 파이프라인 기준으로는 Whisper만 썼을 경우를 `1303.93 - 901.05 + 181.8 = 584.68초`로
역산해 **약 2.2배**(1303.93 / 584.68) — Demucs/diarization/저장 등 앙상블과 무관한 고정비용이 섞여
ASR 단계 배율보다 낮아짐(§3.2의 ctranslate2 vs torch 비교와 같은 패턴).

**GPU 메모리(격리 측정, 확인)**: 프로세스 하나(Sortformer+SepReformer+Demucs+PANNs+pyannote 임베딩+
Whisper+Nemotron+Qwen3-ASR 전부 로드)가 Demucs 단계에서 **11,025MiB(11GB) 피크**, ASR 앙상블 단계
자체는 오히려 5.68GB로 더 낮았음(Demucs가 병목).

### 5.3 프로덕션 배포 — GPU당 데몬 수

기존 데몬 배치는 GPU 1장당 10개(8GPU×10=80개, 앙상블 없음) 기준이었음. 앙상블 도입 후 §5.2의
격리 측정(11GB/프로세스)으로 계산하면 `80GB / 11GB ≈ 7.27` → 6개/GPU가 안전 마진(14GB 여유,
66GB/80GB=82.5%) 확보되는 선.

**실측(2026-08-27, 5개 GPU 동시 배포, 각 6개 데몬 = 총 30개 데몬)**: GPU3=65,947MiB, GPU4=66,981MiB
(10회 연속 안정), GPU5=66,869MiB, GPU6=67,123MiB — 격리 측정치(11GB×6=66GB)와 거의 일치, 여러
데몬이 동시에 Demucs 피크에 몰리는 최악의 경우도 66~67GB 선에서 안정적으로 수렴함을 확인. 80GB
한도 대비 13~15GB 여유. OOM 미발생(실시간 로그 감시 중).

**처리량 트레이드오프(미확인 — 추정)**: 데몬 수 80→30(37.5%)로 줄고 처리시간도 §5.2 기준 약 2.2배
느려지므로, fleet 전체 처리량은 산술적으로 기존 대비 약 17%(0.375 × 1/2.2) 수준까지 떨어질 수 있음
— §4의 30,000시간 ETA 추정치도 이 비율만큼 늘어날 가능성. 실측 처리량 확보되면 갱신 필요.

### 5.4 배포 중 발견/수정한 버그

1. **`dia_pipeline` 로딩이 전체 기동을 막던 문제(확인, 수정 완료)**: `speaker_diarization()`(pyannote
   Pipeline 기반, `dia_pipeline` 전역변수 사용)이 실제 처리 경로(Sortformer 기반 `main_process()`)에서
   전혀 호출되지 않는 죽은 코드였는데도, `__main__`에서 무조건 로드하고 있었음. Qwen3-ASR가 요구하는
   `transformers>=5.13`이 `huggingface_hub>=1.0`을 강제(실측: `pip install transformers==5.16.1` 시
   huggingface_hub 0.33.4→1.29.0 자동 승격)하는데, huggingface_hub 1.0에서 `hf_hub_download()`의
   `use_auth_token` 파라미터가 완전히 제거되어 pyannote.audio 3.3.2(여전히 내부적으로 `use_auth_token=`
   호출)의 로드가 전부 `TypeError`로 실패 — Sortformer 경로만 쓰는데도 기동 자체가 막힘.
2. **`embedding_model`/`speaker_embedder`도 동일 증상(확인, 수정 완료)**: 이 둘은 죽은 코드가 아니라
   실제 화자 식별/청크간 화자연결에 쓰이는 기능이라 단순 스킵이 아니라 근본 수정 필요. huggingface_hub를
   `use_auth_token`이 남아있는 구버전(0.36.x 이하)으로 내리면 `transformers==5.16.1`과 의존성 충돌
   (`ResolutionImpossible`, 실측 확인)이라 다운그레이드 불가.
   **수정**: pyannote import 전에 `huggingface_hub.hf_hub_download`를 감싸 `use_auth_token`→`token`으로
   변환하는 호환 shim을 `main_original_ASR_MoE.py` 최상단에 추가. 셋 다(`dia_pipeline`/`embedding_model`/
   `speaker_embedder`) 로드 성공 확인(격리 테스트, 2026-08-27).
3. **첫 배포 시도(job 130449) 바인드마운트 누락(확인, 정리 완료)**: `slurm/sommelier_daemon.sbatch`가
   `main_original_ASR_MoE.py`/`models/whisper_asr.py`만 바인드마운트하고 `sommelier_process.py`(--korean-
   ensemble 플래그, 데몬별 server_id/로그 태그 정의 위치) 자체를 안 걸어서, 6개 데몬이 이미지에 구워진
   구버전 코드로 기동 — 앙상블 미적용 + server_id 데몬 구분 안 됨 + embedding_model/speaker_embedder
   로드 실패 상태로 에피소드 6개(job_id 19471/19472/19474/19476/19479/19480, 채널 6808/6748) 처리 완료.
   바인드마운트 수정 후 해당 6개의 `jobs`(stage=process)/`segments`(2,122행) DB 행 삭제, dataset/ 산출물
   삭제, `manifest.jsonl`에서 2,122줄 제거(flock으로 안전하게, segments 삭제 건수와 정확히 일치 확인)
   — `claim_unprocessed_downloads()` 후보로 재편입됨.
