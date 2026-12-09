"""
segments.demucs_removed / sepreformer_applied 백필 (2026-08-27).

기존에 처리된 에피소드(코드 패치 이전, asr()가 segment_demucs_flags를 못 받던
버그가 있던 시점에 처리된 것들)는 아래 두 필드가 전부 기본값(0)으로 남아있다:

- sepreformer_applied: 소믈리에 원본 JSON(dataset/.../job....json)에 이미
  정확한 값이 들어있음(sepreformer 필드) — 그대로 읽어오기만 하면 됨, GPU 불필요.
- demucs_removed: 원본 JSON에도 값 자체가 없음(asr() 버그로 애초에 기록이 안 됨,
  2026-08-27 확인) — PANNs 음악 감지를 원본(raw_source, 정제 전) 오디오에 대해
  다시 돌려서 재계산해야 함. Demucs 분리 자체를 다시 돌릴 필요는 없음 —
  segment_demucs_flags는 "PANNs가 음악을 감지했다"는 사실만 반영하지 실제
  분리 성공 여부와는 무관하기 때문(main_original_ASR_MoE.py의
  preprocess_segments_with_demucs() 참고).

파일럿 실측(2026-08-27, job_id=1101, 세그먼트 620개, H100 1장):
  모델 로딩 11.21s(1회성) + 에피소드당 평균 11.06s(오디오로딩+감지)
  → 전체 1,435,905 세그먼트 기준 GPU 1장 순차 처리 시 약 7시간 예상.

재시작 가능(idempotent) — PROGRESS_FILE에 완료된 job_id를 한 줄씩 append,
시작 시 이미 있는 job_id는 건너뜀. demucs_removed/sepreformer_applied 값
자체가 정상적으로 False일 수 있어("확인했는데 없음" vs "아직 미확인"을
구분 못 함) 컬럼값으로 진행 상황을 판단하지 않고 별도 파일로 추적한다.
"""
from __future__ import annotations

import json
import os
import time

import pymysql

PROGRESS_FILE = "/data/shared/crawled_speech/_backfill_progress/demucs_sepreformer_backfill.log"
DATASET_ROOT = "/data/shared/crawled_speech/dataset"
TARGET_SR = 24000   # main_original_ASR_MoE.py standardization()의 SAMPLE_RATE와 동일
PANNS_SR = 32000
PADDING = 0.5       # preprocess_segments_with_demucs()의 padding과 동일
MUSIC_THRESHOLD = 0.3  # detect_segment_background_music()의 threshold와 동일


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


def main() -> None:
    import librosa
    import torch
    from panns_inference import AudioTagging

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[backfill] device={device} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
          flush=True)
    checkpoint_path = os.path.join(os.environ["PANNS_DATA"], "Cnn14_mAP=0.431.pth")
    panns_model = AudioTagging(checkpoint_path=checkpoint_path, device=device)
    labels = panns_model.labels
    music_idx = labels.index("Music") if "Music" in labels else None

    done = _load_progress()
    print(f"[backfill] already done: {len(done)} episodes", flush=True)

    conn = _db_conn()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT DISTINCT s.job_id, j.local_path, c.source_type, j.channel_id
            FROM segments s
            JOIN jobs j ON j.job_id = s.job_id AND j.stage = 'download'
            JOIN channels c ON c.channel_id = j.channel_id
            ORDER BY s.job_id
        """)
        episodes = cur.fetchall()
    conn.close()

    todo = [e for e in episodes if e["job_id"] not in done]
    print(f"[backfill] total episodes: {len(episodes)}, remaining: {len(todo)}", flush=True)

    t_start_all = time.time()
    for i, ep in enumerate(todo, 1):
        job_id = ep["job_id"]
        t0 = time.time()
        try:
            json_path = _find_json_path(ep["source_type"], ep["channel_id"], job_id)
            seg_sepreformer: dict[int, bool] = {}
            if json_path:
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
                for idx, seg in enumerate(data.get("segments", [])):
                    seg_sepreformer[idx] = bool(seg.get("sepreformer", False))

            conn = _db_conn()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT seg_index, start_time, end_time, audio_path "
                    "FROM segments WHERE job_id=%s ORDER BY seg_index",
                    (job_id,),
                )
                segs = cur.fetchall()
            conn.close()

            waveform = None
            if ep["local_path"] and os.path.exists(ep["local_path"]):
                waveform, _sr = librosa.load(ep["local_path"], sr=TARGET_SR, mono=True)
            else:
                print(f"[backfill] job {job_id}: 원본 오디오 없음 — demucs_removed는 "
                      f"기본값(False)으로 남김, sepreformer만 반영", flush=True)

            total_samples = len(waveform) if waveform is not None else 0
            updates = []
            for seg in segs:
                sepreformer_val = seg_sepreformer.get(seg["seg_index"], False)
                demucs_val = False

                if waveform is not None:
                    start_time = max(0, seg["start_time"] - PADDING)
                    end_time = seg["end_time"] + PADDING
                    start_frame = int(start_time * TARGET_SR)
                    end_frame = min(int(end_time * TARGET_SR), total_samples)
                    seg_audio = waveform[start_frame:end_frame]

                    if len(seg_audio) >= int(0.5 * TARGET_SR):
                        seg_32k = (
                            librosa.resample(seg_audio, orig_sr=TARGET_SR, target_sr=PANNS_SR)
                            if TARGET_SR != PANNS_SR else seg_audio
                        )
                        if len(seg_32k) >= PANNS_SR and music_idx is not None:
                            clipwise_output, _ = panns_model.inference(seg_32k[None, :])
                            music_prob = float(clipwise_output[0, music_idx])
                            demucs_val = music_prob > MUSIC_THRESHOLD

                updates.append((demucs_val, sepreformer_val, seg["audio_path"]))

            conn = _db_conn()
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE segments SET demucs_removed=%s, sepreformer_applied=%s "
                    "WHERE audio_path=%s",
                    updates,
                )
            conn.commit()
            conn.close()

            _mark_done(job_id)
            elapsed = time.time() - t0
            total_elapsed = time.time() - t_start_all
            eta_min = total_elapsed / i * (len(todo) - i) / 60
            n_demucs = sum(1 for u in updates if u[0])
            n_sep = sum(1 for u in updates if u[1])
            print(f"[backfill] {i}/{len(todo)} job={job_id} segs={len(segs)} "
                  f"demucs_true={n_demucs} sep_true={n_sep} "
                  f"({elapsed:.1f}s, ETA {eta_min:.1f}min)", flush=True)
        except Exception as exc:
            print(f"[backfill] job {job_id} FAILED (건너뜀, 재실행 시 재시도됨): {exc}", flush=True)
            continue

    print(f"[backfill] DONE. total time: {(time.time() - t_start_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
