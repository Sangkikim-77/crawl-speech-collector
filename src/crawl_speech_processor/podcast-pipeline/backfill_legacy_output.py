"""2026-08-28 한정 1회성 백필 — main_original_ASR_MoE.py의 audio_name 재파싱
버그(export_segments_with_enhanced_audio 참고)로 인해 legacy 방식
(서브폴더 + {idx:05d}_{speaker}.mp3)으로 저장된 채 "실패"/"running(멈춤)"으로
남은 잡들을 GPU 재실행 없이 DB(segments/jobs)와 manifest.jsonl에 채워넣는다.

대상은 이 스크립트를 만들면서 사람과 함께 실측으로 하나씩 확인한 job_id
목록(JOB_IDS, process stage job_id 기준)뿐 — 범용 스캐너가 아니다. 각 job의
JSON에 있는 세그먼트 전부가 실제 mp3 파일로 존재하는지 이미 확인됨(0건
누락, 대화 중 실측).

사용법(collector-sommelier 컨테이너 안, GPU 불필요):
    docker compose --profile sommelier run --rm collector-sommelier \
        python3 backfill_legacy_output.py
"""
from __future__ import annotations

import json
import os

from crawl_speech_collector.config import load_config
from crawl_speech_collector.state_manager.state_manager import StateManager
from crawl_speech_collector.processor.manifest_writer import ManifestWriter
from crawl_speech_collector.models import ProcessedUtterance

DATASET_ROOT = "/data/shared/crawled_speech/dataset"

# process stage job_id 목록 — "세그먼트 0개 기록됨(json은 존재)" 95건(대화
# 중 확인한 81건 이후로도 옛날 코드로 계속 돌다 늘어남, 2026-08-28 최종
# 집계) + "Sommelier 실행 실패"였지만 실제로는 JSON/오디오 완전했던 8건.
JOB_IDS_FAILED = [
    295159, 295224, 295225, 295227, 295231, 295234, 295237, 295479, 295482,
    295485, 295501, 295524, 295533, 295537, 295540, 297248, 297667, 298518,
    298589, 298683, 298719, 298756, 298770, 298778, 298850, 298877, 298879,
    298881, 298883, 298885, 298889, 298891, 298896, 298899, 298902, 298925,
    298954, 298956, 298958, 298964, 298967, 298970, 298972, 298980, 298985,
    298987, 298989, 298995, 298998, 299001, 299003, 299005, 299009, 299011,
    299013, 299016, 299018, 299020, 299023, 299025, 299053, 299061, 299098,
    299122, 299149, 299152, 299186, 299190, 299196, 299200, 299202, 299207,
    299215, 299237, 299243, 299252, 299257, 299847, 299909, 299931, 299987,
    300038, 300048, 300060, 300062, 300067, 300072, 300077, 300081, 300099,
    301091, 301496, 302044, 302128, 302188,
    295491, 295498, 295504, 295510, 295522, 295541, 295543, 295550,
]

# stage='running'으로 멈춰있던 것 중 유일하게 완전했던 1건.
JOB_IDS_RUNNING = [298976]


def _find_json(source_type: str, channel_id: int, job_id: int) -> str | None:
    p = os.path.join(DATASET_ROOT, source_type, str(channel_id), str(job_id),
                      f"{channel_id}_{job_id}.json")
    return p if os.path.exists(p) else None


def backfill_one(sm: StateManager, writer: ManifestWriter, job_id: int, episode_url: str,
                  channel_id: int, source_type: str, license_status: str) -> tuple[bool, str]:
    json_path = None
    for st in (source_type, "radio", "podcast", "interview"):
        json_path = _find_json(st, channel_id, job_id)
        if json_path:
            source_type = st
            break
    if not json_path:
        return False, f"json 없음(job_id={job_id})"

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    segs = data.get("segments", [])
    if not segs:
        return False, f"세그먼트 0개(job_id={job_id})"

    audio_duration_sec = data.get("metadata", {}).get("audio_duration_seconds")
    out_dir = os.path.join(DATASET_ROOT, source_type, str(channel_id), str(job_id))
    audio_dir = os.path.join(out_dir, f"{channel_id}_{job_id}")

    written = 0
    missing = []
    for i, seg in enumerate(segs):
        speaker_label = seg.get("speaker", "UNKNOWN")
        speaker_id = f"ch{channel_id}_{speaker_label}"
        idx_str = seg.get("index", f"{i:05d}")
        audio_path = os.path.join(audio_dir, f"{idx_str}_{speaker_label}.mp3")
        if not os.path.exists(audio_path):
            missing.append(audio_path)
            continue

        demucs_removed = bool(seg.get("demucs", False))
        sepreformer_applied = bool(seg.get("sepreformer", False))
        language = seg.get("language")
        text_whisper = seg.get("text_whisper") or None
        text_nemotron = seg.get("text_nemotron") or None
        text_qwen3_asr = seg.get("text_qwen3_asr") or None

        utterance = ProcessedUtterance(
            audio_path=audio_path,
            snr_before=0.0,
            snr_after=None,
            start_time=float(seg["start"]),
            end_time=float(seg["end"]),
            speaker_id=speaker_id,
            source_type=source_type,
            source_url=episode_url,
            license_status=license_status,
            transcript=seg.get("text"),
            verbatim_flag=False,
            demucs_removed=demucs_removed,
            sepreformer_applied=sepreformer_applied,
            language=language,
            text_whisper=text_whisper,
            text_nemotron=text_nemotron,
            text_qwen3_asr=text_qwen3_asr,
        )
        writer.write(utterance, out_dir)

        try:
            sm.insert_segment(
                job_id=job_id, channel_id=channel_id, seg_index=i,
                speaker_id=speaker_id, source_type=source_type,
                audio_path=audio_path, transcript=seg.get("text"),
                start_time=float(seg["start"]), end_time=float(seg["end"]),
                source_url=episode_url,
                file_size_bytes=os.path.getsize(audio_path),
                license_status=license_status,
                verbatim_flag=False,
                demucs_removed=demucs_removed,
                sepreformer_applied=sepreformer_applied,
                language=language,
                text_whisper=text_whisper,
                text_nemotron=text_nemotron,
                text_qwen3_asr=text_qwen3_asr,
            )
        except Exception as exc:
            print(f"  [{job_id}] segments 테이블 기록 실패(무시, manifest.jsonl은 정상): {exc}")

        written += 1

    if missing:
        return False, f"오디오 파일 {len(missing)}개 누락(job_id={job_id}): {missing[:3]}"
    if written == 0:
        return False, f"기록된 세그먼트 0개(job_id={job_id})"

    sm.upsert_job(episode_url, "process", "done", audio_duration_sec=audio_duration_sec)
    sm.increment_channel_processed_count(channel_id)
    return True, f"완료 job_id={job_id} 세그먼트={written}개"


def main() -> None:
    cfg = load_config()
    sm = StateManager(cfg, server_id="backfill-legacy-output")
    writer = ManifestWriter()

    conn = sm._conn()
    try:
        with conn.cursor() as cur:
            all_ids = tuple(JOB_IDS_FAILED + JOB_IDS_RUNNING)
            cur.execute(
                """
                SELECT dj.job_id, pj.episode_url, dj.channel_id,
                       COALESCE(c.source_type, 'podcast') AS source_type,
                       COALESCE(c.license_status, 'unknown') AS license_status
                FROM jobs pj
                JOIN jobs dj ON dj.episode_url = pj.episode_url AND dj.stage = 'download'
                LEFT JOIN channels c ON c.channel_id = dj.channel_id
                WHERE pj.stage = 'process' AND pj.job_id IN %s
                """,
                (all_ids,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    print(f"대상 {len(all_ids)}건 중 조회됨 {len(rows)}건")

    ok, fail = 0, 0
    for row in rows:
        success, msg = backfill_one(
            sm, writer, row["job_id"], row["episode_url"],
            row["channel_id"], row["source_type"], row["license_status"],
        )
        print(("OK  " if success else "FAIL") + " " + msg)
        if success:
            ok += 1
        else:
            fail += 1

    print(f"\n총 {len(rows)}건 중 성공 {ok}건, 실패 {fail}건")


if __name__ == "__main__":
    main()
