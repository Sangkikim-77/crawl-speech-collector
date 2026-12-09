"""
다운로드는 됐지만 DB 연결 장애로 jobs 테이블에 기록 안 된 파일 백필.

배경: aihub-db(구 MySQL 컨테이너)가 NFS I/O 에러(errno 105)로 반복 크래시하던 기간
(2026-08-12 ~ 08-19) 동안, cli.py._download_until()의 sm.upsert_job() 호출이
bare try/except로 감싸여 있어 DB write가 실패해도 조용히 무시되고 다운로드 자체는
그대로 성공 처리됐다. 그 결과 raw_source엔 파일이 있지만 jobs 테이블엔 기록이
없거나(신규 미등록) 상태가 어긋난(failed인데 파일은 존재) 항목들이 남아있다.

전략:
  1. jobs 테이블(stage=download) 전체를 episode_url 기준으로 로드
  2. /data/shared/crawled_speech/raw_source/{source_type}/{channel_name}/* 순회
  3. 파일명(확장자 제외)이 yt-dlp outtmpl `%(id)s.%(ext)s` 규칙을 따르므로
     episode_url = https://www.youtube.com/watch?v={파일명} 으로 역산
  4. channel_id는 channels.channel_name과 폴더명 정확 매칭 (jobs_done_with_channel과 동일 규칙)
  5. 미등록/상태 불일치 건만 INSERT ... ON DUPLICATE KEY UPDATE (StateManager.upsert_job과 동일 SQL)
     completed_at은 실제 완료 시각을 알 수 없으므로 파일 mtime으로 채움
  6. 백필 후 `crawl-collector admin --backfill-hours`로 channels.collected_hours 재계산 필요

사용법:
  python scripts/backfill_missing_download_jobs.py --dry-run
  python scripts/backfill_missing_download_jobs.py
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

RAW_ROOT = Path("/data/shared/crawled_speech/raw_source")
SOURCE_TYPES = ("podcast", "radio", "interview")


def _db_conn():
    import pymysql
    return pymysql.connect(
        host=os.environ.get("DB_HOST", "localhost"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "crawl_speech"),
        password=os.environ.get("DB_PASSWORD", ""),
        database=os.environ.get("DB_NAME", "crawl_speech"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=10,
    )


def _load_existing_jobs(conn) -> dict[str, dict]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT episode_url, status, local_path, channel_id "
            "FROM jobs WHERE stage='download'"
        )
        return {row["episode_url"]: row for row in cur.fetchall()}


def _load_channel_name_to_info(conn) -> dict[str, dict]:
    with conn.cursor() as cur:
        cur.execute("SELECT channel_id, channel_name, platform FROM channels")
        return {row["channel_name"]: row for row in cur.fetchall()
                if row["channel_name"]}


def _is_youtube_id(video_id: str) -> bool:
    """yt-dlp youtube extractor의 %(id)s는 11자 [A-Za-z0-9_-] 고정 길이."""
    import re
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id))


def _scan_storage() -> list[dict]:
    """raw_source를 순회해 (source_type, channel_name, video_id, local_path, mtime) 목록 반환."""
    found = []
    for source_type in SOURCE_TYPES:
        base = RAW_ROOT / source_type
        if not base.is_dir():
            continue
        for channel_dir in base.iterdir():
            if not channel_dir.is_dir():
                continue
            for f in channel_dir.iterdir():
                if not f.is_file():
                    continue
                found.append({
                    "source_type": source_type,
                    "channel_name": channel_dir.name,
                    "video_id": f.stem,
                    "local_path": str(f),
                    "mtime": datetime.datetime.fromtimestamp(f.stat().st_mtime),
                })
    return found


def main():
    parser = argparse.ArgumentParser(description="누락된 download job 백필")
    parser.add_argument("--dry-run", action="store_true", help="변경 내용만 출력, DB write 없음")
    args = parser.parse_args()

    conn = _db_conn()
    try:
        existing = _load_existing_jobs(conn)
        channel_map = _load_channel_name_to_info(conn)
        print(f"[DB] 기존 download job {len(existing)}개, channel {len(channel_map)}개 로드")

        files = _scan_storage()
        print(f"[STORAGE] raw_source 파일 {len(files)}개 스캔 완료")

        to_upsert = []
        unresolvable = []  # episode_url을 역산할 수 없는 파일 (수동 확인 필요)
        unmatched_channel = 0
        for f in files:
            info = channel_map.get(f["channel_name"])
            channel_id = info["channel_id"] if info else None
            platform = info["platform"] if info else None
            if channel_id is None:
                unmatched_channel += 1

            # episode_url 역산은 youtube + 11자 video id 패턴일 때만 신뢰 가능.
            # RSS/Apple Podcasts는 파일명이 "published-<epoch>" 등 임의 값이라
            # 실제 오디오 원본 URL(omny.fm 등)을 로컬 정보만으로 복원 불가능 —
            # 잘못된 URL을 지어내 DB에 넣으면 source_url 필드가 오염되므로 스킵.
            if platform == "youtube" and _is_youtube_id(f["video_id"]):
                url = f"https://www.youtube.com/watch?v={f['video_id']}"
            elif platform is None and _is_youtube_id(f["video_id"]):
                # 채널 매칭은 안 되지만 유튜브 ID 형태는 맞음 — url은 신뢰 가능, channel_id만 NULL
                url = f"https://www.youtube.com/watch?v={f['video_id']}"
            else:
                unresolvable.append(f)
                continue

            cur_job = existing.get(url)
            if cur_job is None:
                to_upsert.append((url, f, channel_id, "신규(미등록)"))
            elif cur_job["status"] != "done" or not cur_job["local_path"]:
                to_upsert.append((url, f, channel_id, f"상태 불일치(기존={cur_job['status']})"))
            # 이미 done + local_path 있음 → 정합 상태, 스킵

        print(f"[결과] 백필 대상 {len(to_upsert)}건 (channel 미매칭 {unmatched_channel}건 포함)")
        for url, f, channel_id, reason in to_upsert[:20]:
            print(f"  [{reason}] {f['channel_name']} / {f['video_id']}  channel_id={channel_id}")
        if len(to_upsert) > 20:
            print(f"  ... 외 {len(to_upsert) - 20}건")

        print(f"[미해결] episode_url 역산 불가 {len(unresolvable)}건 (RSS/Apple Podcasts 등 — 스킵, DB에 안 씀)")
        by_channel = {}
        for f in unresolvable:
            by_channel.setdefault(f["channel_name"], 0)
            by_channel[f["channel_name"]] += 1
        for name, cnt in sorted(by_channel.items(), key=lambda x: -x[1])[:10]:
            print(f"  {name}: {cnt}건")

        if args.dry_run:
            print("[dry-run] DB write 없음")
            return

        if not to_upsert:
            print("[완료] 백필할 항목 없음")
            return

        sql = """
            INSERT INTO jobs
                (episode_url, channel_id, stage, status, server, local_path,
                 started_at, completed_at, error)
            VALUES (%s, %s, 'download', 'done', 'backfill', %s, NULL, %s, NULL)
            ON DUPLICATE KEY UPDATE
                status='done',
                channel_id=COALESCE(VALUES(channel_id), channel_id),
                local_path=VALUES(local_path),
                completed_at=VALUES(completed_at),
                error=NULL
        """
        with conn.cursor() as cur:
            for url, f, channel_id, _ in to_upsert:
                cur.execute(sql, (url, channel_id, f["local_path"], f["mtime"]))
        conn.commit()
        print(f"[완료] {len(to_upsert)}건 upsert — "
              f"channels.collected_hours 갱신을 위해 "
              f"`crawl-collector admin --backfill-hours` 실행 필요")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
