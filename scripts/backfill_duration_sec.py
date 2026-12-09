"""
jobs.duration_sec 일회성 백필 — duration_sec 컬럼 추가 이전에 완료된
download job들의 실제 재생시간을 ffprobe로 측정해 채운다.

이후로는 Crawler.fetch_episode()가 다운로드 시점에 duration_sec을 직접
계산해 upsert_job()에 저장하므로, 이 스크립트는 컬럼 추가 시 1회만 필요.

사용법:
  python scripts/backfill_duration_sec.py
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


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


def _probe_duration_sec(path: str) -> float:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=15,
        )
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def main():
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, local_path FROM jobs "
                "WHERE stage='download' AND status='done' "
                "AND local_path IS NOT NULL AND duration_sec IS NULL"
            )
            rows = cur.fetchall()
        print(f"[대상] duration_sec 미채움 job {len(rows)}개")

        updated, missing_file, probe_fail = 0, 0, 0
        with conn.cursor() as cur:
            for i, r in enumerate(rows, 1):
                path = r["local_path"]
                if not Path(path).is_file():
                    missing_file += 1
                    continue
                dur = _probe_duration_sec(path)
                if dur <= 0:
                    probe_fail += 1
                    continue
                cur.execute(
                    "UPDATE jobs SET duration_sec=%s WHERE job_id=%s",
                    (dur, r["job_id"]),
                )
                updated += 1
                if i % 500 == 0:
                    conn.commit()
                    print(f"  진행 {i}/{len(rows)}")
        conn.commit()
        print(f"[완료] 업데이트 {updated}건, 파일 없음 {missing_file}건, "
              f"ffprobe 실패 {probe_fail}건")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
