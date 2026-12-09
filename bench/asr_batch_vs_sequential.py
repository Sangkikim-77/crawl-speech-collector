#!/usr/bin/env python3
"""Whisper ASR 순차 처리 vs 배치 처리 속도 비교 (읽기 전용 벤치마크).

목적: sommelier 파이프라인의 asr()(main_original_ASR_MoE.py:1460)이 세그먼트를
하나씩 transcribe()에 넣는 구조인데, 이를 배치로 묶으면 실제로 얼마나 빨라지는지
측정한다.

측정 조건:
  A) production   — models/whisper_asr.py의 CT2WhisperPipeline.transcribe()를
                    세그먼트마다 1회 호출. 현재 운영 코드 경로 그대로
                    (faster-whisper 기본값: beam_size=5, temperature fallback,
                    word_timestamps=True). mel 추출이 내부에 포함된 시간.
  B/C) lowlevel   — ctranslate2 encode()+generate()를 batch=N으로 직접 호출.
                    beam_size를 A와 동일하게 맞춘다.

공정성 주의(v1에서 잘못됐던 부분):
  - v1은 mel 추출 시간을 배치 쪽 타이밍에서 제외해놓고 A와 비교했다. A는 mel
    추출이 내부에 포함되므로 그건 불공정 — v2는 mel 추출 시간을 반드시 합산한
    end-to-end 값을 함께 보고한다.
  - v1은 저수준 경로만 beam_size=1로 돌려 A(기본 5)보다 유리했다. v2는 동일하게
    맞춘다.
  - mel 추출은 CPU STFT라 순차 루프로 재면 과대평가된다 — GPU STFT와
    멀티스레드 CPU를 함께 재서 가장 빠른 방법을 end-to-end에 쓴다.

읽기 전용 보장:
  - DB는 SELECT만 실행 (INSERT/UPDATE/DELETE 없음)
  - 오디오 파일은 읽기만 함
  - 결과는 --out 으로 지정한 경로에만 기록 (crawled_speech/ 데이터 미변경)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "/app")

SAMPLE_RATE = 16000
WHISPER_WINDOW_SAMPLES = SAMPLE_RATE * 30
N_FRAMES = 3000  # 30초 / hop 160


# ──────────────────────────────────────────────────────────────────────────
# 1. DB에서 세그먼트 읽기 (SELECT 전용)
# ──────────────────────────────────────────────────────────────────────────
def fetch_segments(limit: int) -> tuple[int, list[dict]]:
    import pymysql
    import pymysql.cursors

    from crawl_speech_collector.config import load_config

    db = load_config().database
    conn = pymysql.connect(
        host=db.host, port=db.port, user=db.user, password=db.password,
        database=db.database, cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=30,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, COUNT(*) AS c FROM segments "
                "GROUP BY job_id HAVING c >= %s ORDER BY job_id DESC LIMIT 1",
                (limit,),
            )
            row = cur.fetchone()
            if not row:
                raise SystemExit(f"세그먼트 {limit}개 이상인 job이 DB에 없음")
            job_id = row["job_id"]

            cur.execute(
                "SELECT segment_id, job_id, channel_id, seg_index, audio_path, "
                "       transcript, start_time, end_time "
                "FROM segments WHERE job_id = %s ORDER BY seg_index LIMIT %s",
                (job_id, limit),
            )
            rows = list(cur.fetchall())
    finally:
        conn.close()
    return job_id, rows


def load_audio(path: str) -> np.ndarray | None:
    import librosa
    import soundfile as sf

    if not os.path.exists(path):
        return None
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(wav, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────
# 2. mel 추출
#
# v2에서 잘못했던 부분: 오디오를 30초(480,000 샘플)로 미리 패딩한 뒤
# feature_extractor에 넣었다. faster-whisper 1.1.1의 FeatureExtractor는
# padding=160(10ms)만 붙이고 **실제 오디오 길이**로 STFT를 돌리는 순수 numpy
# 구현이라, 평균 3.31초 세그먼트를 30초로 늘리면 STFT와 mel 행렬곱이 9배
# 더 돈다(실측 744 ms/seg → 이론상 ~82 ms/seg).
#
# 올바른 순서: 실제 길이로 mel 추출 → mel(128×N)을 3000 프레임으로 패딩.
# 인코더는 3000 프레임을 요구하지만, 그 패딩은 배열에 열을 붙이는 거라 거의
# 무료다. faster-whisper 내부도 같은 순서로 동작한다.
# ──────────────────────────────────────────────────────────────────────────
def pad_features(feat: np.ndarray) -> np.ndarray:
    """[n_mels, N] → [n_mels, 3000]. N > 3000이면 잘라낸다."""
    feat = np.asarray(feat, dtype=np.float32)
    if feat.ndim == 3:
        feat = feat[0]
    n = feat.shape[1]
    if n >= N_FRAMES:
        return np.ascontiguousarray(feat[:, :N_FRAMES])
    # 무음 구간의 log-mel 값으로 채운다 — 0으로 채우면 정규화 규약
    # ((log_spec + 4) / 4)상 "무음"이 아닌 값이 되어 전사 품질이 흔들릴 수 있다.
    # feat.min()이 이 클립의 무음 레벨에 해당한다.
    pad_val = float(feat.min())
    out = np.full((feat.shape[0], N_FRAMES), pad_val, dtype=np.float32)
    out[:, :n] = feat
    return np.ascontiguousarray(out)


def mel_serial(wm, audios: list[np.ndarray]) -> list[np.ndarray]:
    return [pad_features(wm.feature_extractor(a)) for a in audios]


def mel_threaded(wm, audios: list[np.ndarray], workers: int) -> list[np.ndarray]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda a: pad_features(wm.feature_extractor(a)), audios))


def time_mel_methods(wm, audios: list[np.ndarray], cpus: int) -> dict:
    """각 방법을 1회 워밍업 후 측정. (이름 → {sec, feats})"""
    methods = {
        "serial": lambda: mel_serial(wm, audios),
        f"threaded_x{cpus}": lambda: mel_threaded(wm, audios, cpus),
    }
    out = {}
    for name, fn in methods.items():
        try:
            fn()  # 워밍업 (mel filterbank 구성 등)
            t0 = time.perf_counter()
            feats = fn()
            out[name] = {"sec": time.perf_counter() - t0, "feats": feats}
        except Exception as exc:
            out[name] = {"sec": None, "feats": None, "error": repr(exc)}
    return out


# ──────────────────────────────────────────────────────────────────────────
# 3. 저수준 ctranslate2 배치 경로
# ──────────────────────────────────────────────────────────────────────────
def run_lowlevel(wm, feats: list[np.ndarray], batch_size: int,
                 language: str, beam_size: int,
                 timestamps: bool = False) -> tuple[list[str], float]:
    """timestamps=True면 <|notimestamps|>를 빼서 운영 경로와 조건을 맞춘다.

    CT2WhisperPipeline은 self.model.transcribe(..., word_timestamps=True)를
    호출하는데 faster-whisper의 without_timestamps 기본값이 False라 운영
    경로는 타임스탬프 토큰을 사용한다 — <|notimestamps|>를 넣으면 디코딩
    조건 자체가 달라져 텍스트가 어긋난다(v3 실측 일치율 66%).
    """
    import ctranslate2

    ct2 = wm.model
    prompt = ["<|startoftranscript|>", f"<|{language}|>", "<|transcribe|>"]
    if not timestamps:
        prompt.append("<|notimestamps|>")
    texts: list[str] = []

    t0 = time.perf_counter()
    for i in range(0, len(feats), batch_size):
        chunk = feats[i:i + batch_size]
        arr = np.ascontiguousarray(np.stack(chunk))       # [B, n_mels, 3000]
        storage = ctranslate2.StorageView.from_array(arr)
        enc = ct2.encode(storage, to_cpu=False)
        results = ct2.generate(enc, [prompt] * len(chunk),
                              beam_size=beam_size, max_length=448)
        for r in results:
            texts.append(
                wm.hf_tokenizer.decode(r.sequences_ids[0],
                                       skip_special_tokens=True).strip()
            )
    return texts, time.perf_counter() - t0


# ──────────────────────────────────────────────────────────────────────────
# 4. 운영 경로 (models/whisper_asr.py)
# ──────────────────────────────────────────────────────────────────────────
def run_production(pipeline, audios: list[np.ndarray],
                   language: str) -> tuple[list[str], float]:
    texts: list[str] = []
    t0 = time.perf_counter()
    for wav in audios:
        dummy_vad = [{"start": 0.0, "end": len(wav) / SAMPLE_RATE}]
        res = pipeline.transcribe(wav, dummy_vad, batch_size=1,
                                  language=language, print_progress=False)
        segs = res.get("segments") or []
        texts.append(" ".join(s["text"] for s in segs).strip())
    return texts, time.perf_counter() - t0


# ──────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--batch-sizes", default="1,4,8,16,32,50")
    ap.add_argument("--language", default="ko")
    ap.add_argument("--beam-size", type=int, default=5,
                    help="faster-whisper 기본값과 동일하게 맞춤")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=3,
                    help="배치 크기별 반복 측정 횟수 (중앙값 사용)")
    ap.add_argument("--cpus", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("=" * 72, flush=True)
    print("Whisper ASR: 순차 vs 배치 벤치마크 v2 (읽기 전용)", flush=True)
    print("=" * 72, flush=True)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')} "
          f"cpus={args.cpus} beam_size={args.beam_size}", flush=True)

    job_id, rows = fetch_segments(args.limit)
    print(f"\n[DB] job_id={job_id} 세그먼트 {len(rows)}개 조회 (SELECT only)", flush=True)

    audios, metas = [], []
    for r in rows:
        wav = load_audio(r["audio_path"])
        if wav is None or len(wav) < 160:
            print(f"  skip seg {r['seg_index']}: 없음/너무짧음 {r['audio_path']}", flush=True)
            continue
        audios.append(wav)
        metas.append(r)
    if not audios:
        raise SystemExit("사용 가능한 오디오 없음")

    durs = np.array([len(w) / SAMPLE_RATE for w in audios])
    total_audio_sec = float(durs.sum())
    n = len(audios)
    print(f"[오디오] {n}개 / 총 {total_audio_sec:.1f}초 / 평균 {durs.mean():.2f}초 "
          f"(min {durs.min():.2f}, max {durs.max():.2f})", flush=True)
    print(f"[세그먼트 길이 분포] <1초 {int((durs < 1).sum())}개, 1~20초 "
          f"{int(((durs >= 1) & (durs <= 20)).sum())}개, >20초 {int((durs > 20).sum())}개",
          flush=True)
    print(f"[패딩] 30초 윈도우 대비 유효 비율 {durs.mean() / 30 * 100:.1f}%", flush=True)

    from models import whisper_asr

    t0 = time.perf_counter()
    pipeline = whisper_asr.load_asr_model(
        "large-v3", "cuda", compute_type="float16", language=args.language)
    wm = pipeline.model
    print(f"\n[모델] large-v3 로드 {time.perf_counter() - t0:.1f}초", flush=True)

    results: dict = {
        "job_id": job_id, "n_segments": n, "total_audio_sec": total_audio_sec,
        "mean_segment_sec": float(durs.mean()), "beam_size": args.beam_size,
        "runs": {}, "mel": {},
    }

    run_production(pipeline, audios[:max(1, args.warmup)], args.language)
    print(f"[워밍업] {args.warmup}개", flush=True)

    # ── A) 운영 경로 순차 (mel 포함) ─────────────────────────────────────
    prod_texts, prod_sec = run_production(pipeline, audios, args.language)
    print(f"\n[A] production 순차 (mel 포함): {prod_sec:7.2f}초  "
          f"({prod_sec / n * 1000:6.1f} ms/seg, RTF {prod_sec / total_audio_sec:.4f})",
          flush=True)
    results["runs"]["production_sequential"] = {
        "sec": prod_sec, "ms_per_seg": prod_sec / n * 1000,
        "rtf": prod_sec / total_audio_sec,
    }

    try:
        # ── mel 추출 방법별 비교 (실제 오디오 길이로 추출) ───────────────
        mel_timed = time_mel_methods(wm, audios, args.cpus)
        print("\n[mel 추출] 방법별 (50개 전체)", flush=True)
        best_name, best_sec, feats = None, None, None
        for name, d in mel_timed.items():
            if d["sec"] is None:
                print(f"  {name:16s} 실패: {d['error']}", flush=True)
                continue
            print(f"  {name:16s} {d['sec']:6.2f}초 ({d['sec'] / n * 1000:6.1f} ms/seg)",
                  flush=True)
            results["mel"][name] = d["sec"]
            if best_sec is None or d["sec"] < best_sec:
                best_name, best_sec, feats = name, d["sec"], d["feats"]
        print(f"  → end-to-end에 사용: {best_name} ({best_sec:.2f}초)", flush=True)
        results["mel"]["best"] = {"method": best_name, "sec": best_sec}

        # ── B/C) 배치 스윕 ───────────────────────────────────────────────
        run_lowlevel(wm, feats[:max(1, args.warmup)], 1, args.language, args.beam_size)
        print(f"\n[B/C] lowlevel (beam_size={args.beam_size}) — GPU 시간 / "
              f"end-to-end(=GPU+mel {best_sec:.2f}초)", flush=True)

        # 배치 크기별 시간이 실행마다 흔들려서(v1~v3 서로 다른 최적점) reps회
        # 반복 후 중앙값을 쓴다. 타임스탬프 토큰 사용 여부도 함께 비교 —
        # 운영 경로가 타임스탬프를 쓰므로 그 조건이 공정한 비교다.
        batch_sizes = [min(int(x), len(feats)) for x in args.batch_sizes.split(",")]
        base_texts = None

        for ts_mode in (False, True):
            label = "타임스탬프O" if ts_mode else "타임스탬프X"
            print(f"\n  ── {label} (운영 경로는 타임스탬프O) ──", flush=True)
            run_lowlevel(wm, feats[:args.warmup], 1, args.language,
                         args.beam_size, ts_mode)
            for bs in batch_sizes:
                secs, texts = [], None
                for _ in range(args.reps):
                    texts, sec = run_lowlevel(wm, feats, bs, args.language,
                                              args.beam_size, ts_mode)
                    secs.append(sec)
                med = float(np.median(secs))
                if ts_mode and base_texts is None:
                    base_texts = texts
                e2e = med + best_sec
                agree = sum(a == b for a, b in zip(prod_texts, texts)) / n * 100
                key = f"lowlevel_batch{bs}_ts{int(ts_mode)}"
                print(f"    batch={bs:<3d} GPU {med:6.2f}초 "
                      f"({med / n * 1000:6.1f} ms/seg, {min(secs):.2f}~{max(secs):.2f})  "
                      f"| e2e {e2e:6.2f}초 | A대비 {prod_sec / e2e:5.2f}x "
                      f"| A와 텍스트일치 {agree:3.0f}%", flush=True)
                results["runs"][key] = {
                    "gpu_sec_median": med, "gpu_sec_min": min(secs),
                    "gpu_sec_max": max(secs), "e2e_sec": e2e,
                    "ms_per_seg_gpu": med / n * 1000,
                    "speedup_e2e_vs_production": prod_sec / e2e,
                    "agreement_vs_production_pct": agree,
                    "timestamps": ts_mode,
                }

        print("\n── 요약 ──", flush=True)
        for ts_mode in (False, True):
            lows = {k: v for k, v in results["runs"].items()
                    if k.endswith(f"_ts{int(ts_mode)}")}
            if not lows:
                continue
            b1 = lows.get(f"lowlevel_batch1_ts{int(ts_mode)}", {}).get("gpu_sec_median")
            best = min(lows.values(), key=lambda v: v["gpu_sec_median"])
            label = "타임스탬프O" if ts_mode else "타임스탬프X"
            print(f"  [{label}] 배칭 순수 이득(GPU) {b1 / best['gpu_sec_median']:.2f}x, "
                  f"end-to-end 대 운영 {best['speedup_e2e_vs_production']:.2f}x, "
                  f"운영과 텍스트 일치 {best['agreement_vs_production_pct']:.0f}%", flush=True)
            results[f"summary_ts{int(ts_mode)}"] = {
                "batching_gpu_speedup": b1 / best["gpu_sec_median"],
                "e2e_speedup_vs_production": best["speedup_e2e_vs_production"],
                "agreement_vs_production_pct": best["agreement_vs_production_pct"],
            }
        # ── 부수 확인: DB transcript vs 재전사 일치율 ────────────────────
        # (세그먼트 오디오와 DB 텍스트가 실제로 짝이 맞는지 점검)
        db_texts = [(m["transcript"] or "").strip() for m in metas]
        match = sum(a == b for a, b in zip(db_texts, prod_texts))
        print(f"\n[부수 확인] DB transcript == 재전사 결과: {match}/{n} "
              f"({match / n * 100:.0f}%)", flush=True)
        results["db_transcript_match_pct"] = match / n * 100
        mismatches = [
            {"seg_index": metas[i]["seg_index"], "dur": float(durs[i]),
             "db": db_texts[i], "retranscribed": prod_texts[i]}
            for i in range(n) if db_texts[i] != prod_texts[i]
        ]
        results["db_transcript_mismatches"] = mismatches
        for m in mismatches[:10]:
            print(f"  seg {m['seg_index']:<4d} ({m['dur']:5.2f}s)", flush=True)
            print(f"    db : {m['db'][:90]}", flush=True)
            print(f"    new: {m['retranscribed'][:90]}", flush=True)

    except Exception:
        print("\n[저수준 배치 경로 실패] — A 결과만 유효", flush=True)
        traceback.print_exc()
        results["lowlevel_error"] = traceback.format_exc()

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n[결과] {args.out}", flush=True)


if __name__ == "__main__":
    main()
