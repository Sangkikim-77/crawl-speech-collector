"""
segments.language 백필 + 소믈리에 원본 JSON 백필 (2026-08-27).

args.korean 강제(language="ko")로 인해 실제 비한국어 오디오(무음/노이즈/영어 등)
도 "한국어인 척" 전사되며 헛소리를 냈던 문제(운영 DB 실측 확인 — 0.8초짜리
비음성 구간이 "1, 2, 3, 4, 5..." 숫자 나열로 전사됨)를 걸러내기 위해, 언어
게이트(asr()) 적용 이전에 이미 처리된 기존 세그먼트들에 대해 Whisper 자동감지
언어를 다시 계산해서:
  1) segments.language 컬럼(DB)
  2) 소믈리에 원본 JSON(dataset/.../job....json)의 세그먼트별 "language" 필드
둘 다 채운다. transcript는 지우지 않음 — 필터링은 이 값을 보고 나중에 판단.

원본(raw_source)이 아니라 이미 export된 최종 세그먼트 FLAC(segments.audio_path)
으로 감지한다 — 언어 감지는 "이 오디오가 실제로 어떤 언어로 들리는가"를 보는
것이므로, ASR이 실제로 먹었던 최종 오디오(=export된 FLAC과 동일 소스)를 그대로
쓰는 게 맞다(demucs_removed 백필과 달리 원본으로 되돌아갈 필요 없음).

속도(2026-08-27 실측, H100, large-v3, WhisperModel.detect_language() 배치화):
  - 전용 detect_language() API가 transcribe(language=None) 경유보다 약 5배 빠름
    (57.6ms vs ~300ms/클립)
  - 배치 32로 묶으면 거기서 추가로 약 2배(29ms/클립) — 배치 128 이상에서는
    동일 클립인데 감지 언어가 바뀌는 이상 현상 관측(원인 미확인, fp16 수치
    오차로 추정) — 32로 고정, 그 이상 처리량 이득도 없음.
  - 143만 세그먼트 기준 GPU 1장 예상 약 11.6시간.

재시작 가능(idempotent) — PROGRESS_FILE에 완료된 job_id를 한 줄씩 append.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymysql
import soundfile as sf

PROGRESS_FILE = "/data/shared/crawled_speech/_backfill_progress/language_backfill.log"
DATASET_ROOT = "/data/shared/crawled_speech/dataset"
BATCH_SIZE = 32


def _db_conn():
    return pymysql.connect(
        host=os.environ["DB_HOST"], port=int(os.environ.get("DB_PORT", 3306)),
        user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"], cursorclass=pymysql.cursors.DictCursor,
    )


def _load_progress() -> set[int]:
    if not os.path.exists(PROGRESS_FILE):
        return set()
    with open(PROGRESS_FILE, encoding="utf-8") as f:
        return {int(line.strip()) for line in f if line.strip()}


def _mark_done(job_id: int) -> None:
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
        f.write(f"{job_id}\n")


def _find_json_path(source_type: str, channel_id: int, job_id: int) -> str | None:
    d = os.path.join(DATASET_ROOT, source_type, str(channel_id), str(job_id))
    if not os.path.isdir(d):
        return None
    for fn in os.listdir(d):
        if fn.endswith(".json"):
            return os.path.join(d, fn)
    return None


def _load_clip_16k(path: str) -> np.ndarray | None:
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        return None
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return audio


def main() -> None:
    import torch  # noqa: F401  (faster_whisper/ctranslate2보다 먼저 import — libcudnn 순서 문제)
    from models.whisper_asr import load_asr_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[lang-backfill] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
          flush=True)
    asr_model = load_asr_model("large-v3", device, compute_type="float16", threads=4, language="ko")

    done = _load_progress()
    print(f"[lang-backfill] already done: {len(done)} episodes", flush=True)

    conn = _db_conn()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT s.job_id, c.source_type, j.channel_id
            FROM segments s
            JOIN jobs j ON j.job_id = s.job_id AND j.stage = 'download'
            JOIN channels c ON c.channel_id = j.channel_id
            ORDER BY s.job_id
        """)
        episodes = cur.fetchall()
    conn.close()

    todo = [e for e in episodes if e["job_id"] not in done]

    # 샤딩(2026-08-27) — GPU 여러 개로 나눠 돌릴 때 같은 job_id를 중복
    # 처리하지 않도록 job_id % num_shards로 나눔. progress 파일은 공유해도
    # 되지만(서로 다른 job_id를 기록하니 append 경합만 있고 내용 충돌은 없음),
    # 확실히 하려고 SHARD 환경변수로 조회 시점부터 분리한다.
    shard = int(os.environ.get("LANG_BACKFILL_SHARD", "0"))
    num_shards = int(os.environ.get("LANG_BACKFILL_NUM_SHARDS", "1"))
    if num_shards > 1:
        todo = [e for e in todo if e["job_id"] % num_shards == shard]
        print(f"[lang-backfill] shard {shard}/{num_shards}", flush=True)

    print(f"[lang-backfill] total episodes: {len(episodes)}, remaining: {len(todo)}", flush=True)

    t_start_all = time.time()
    for i, ep in enumerate(todo, 1):
        job_id = ep["job_id"]
        t0 = time.time()
        try:
            conn = _db_conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT seg_index, audio_path FROM segments WHERE job_id=%s ORDER BY seg_index",
                    (job_id,),
                )
                segs = cur.fetchall()
            conn.close()

            # 오디오 로드(실패한 것은 건너뜀 — 파일 유실 등 드문 엣지케이스)
            # NFS 개별 파일 open 지연이 병목이라(파일럿 실측: 93ms/세그먼트,
            # 배치 추론 자체는 29ms/세그먼트였음, 2026-08-27) 스레드풀로
            # 병렬 로드 — I/O 바운드라 GIL 걸려도 효과 있음.
            loaded = []
            with ThreadPoolExecutor(max_workers=16) as pool:
                clips_by_idx = list(pool.map(
                    lambda seg: (seg["seg_index"], seg["audio_path"], _load_clip_16k(seg["audio_path"])),
                    segs,
                ))
            for seg_index, audio_path, clip in clips_by_idx:
                if clip is not None and len(clip) > 0:
                    loaded.append((seg_index, audio_path, clip))
            loaded.sort(key=lambda x: x[0])  # ThreadPoolExecutor.map은 순서 보장하지만 명시적으로 재확인

            # 배치 단위로 언어 감지
            results: dict[int, str] = {}  # seg_index -> language
            for b0 in range(0, len(loaded), BATCH_SIZE):
                batch = loaded[b0:b0 + BATCH_SIZE]
                clips = [c for _, _, c in batch]
                detected = asr_model.detect_language_batch(clips)
                for (seg_index, _path, _clip), (lang, _prob) in zip(batch, detected):
                    results[seg_index] = lang

            # DB 반영
            if results:
                conn = _db_conn()
                with conn.cursor() as cur:
                    cur.executemany(
                        "UPDATE segments SET language=%s WHERE job_id=%s AND seg_index=%s",
                        [(lang, job_id, seg_index) for seg_index, lang in results.items()],
                    )
                conn.commit()
                conn.close()

            # 소믈리에 원본 JSON 반영(2026-08-27, 사용자 요청 — DB뿐 아니라
            # 원본 JSON에도 반영) — 원자적 쓰기(임시파일 후 rename)
            json_path = _find_json_path(ep["source_type"], ep["channel_id"], job_id)
            if json_path:
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
                json_segments = data.get("segments", [])
                for idx, jseg in enumerate(json_segments):
                    if idx in results:
                        jseg["language"] = results[idx]
                tmp_path = json_path + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, json_path)

            _mark_done(job_id)
            elapsed = time.time() - t0
            total_elapsed = time.time() - t_start_all
            eta_min = total_elapsed / i * (len(todo) - i) / 60
            n_nonko = sum(1 for lang in results.values() if lang != "ko")
            print(f"[lang-backfill] {i}/{len(todo)} job={job_id} segs={len(segs)} "
                  f"detected={len(results)} nonko={n_nonko} "
                  f"({elapsed:.1f}s, ETA {eta_min:.1f}min)", flush=True)
        except Exception as exc:
            print(f"[lang-backfill] job {job_id} FAILED (건너뜀, 재실행 시 재시도됨): {exc}", flush=True)
            continue

    print(f"[lang-backfill] DONE. total time: {(time.time() - t_start_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
