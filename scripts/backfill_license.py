"""
기존 manifest.jsonl 엔트리에 license_status 소급 적용.

전략:
  1. channels 테이블에서 license_status 로드
  2. manifest 각 라인의 source_url → jobs.episode_url → channel_id → license_status
  3. 매칭 안 되면 source_url 도메인 휴리스틱 적용:
       youtube.com / youtu.be → youtube_standard
       그 외 → unknown (변경 없음)

사용법:
  python scripts/backfill_license.py [--manifest /path/to/manifest.jsonl] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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


def _load_url_to_license(conn) -> dict[str, str]:
    """episode_url → license_status 매핑 (jobs JOIN channels)."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT j.episode_url, COALESCE(c.license_status, 'unknown') AS lic
            FROM jobs j
            LEFT JOIN channels c ON j.channel_id = c.channel_id
            WHERE j.stage = 'download'
        """)
        return {row["episode_url"]: row["lic"] for row in cur.fetchall()}


def _heuristic(source_url: str) -> str | None:
    if "youtube.com" in source_url or "youtu.be" in source_url:
        return "youtube_standard"
    return None


def main():
    parser = argparse.ArgumentParser(description="manifest.jsonl license_status 소급 적용")
    parser.add_argument("--manifest", default="/data/shared/crawled_speech/manifest.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="변경 내용만 출력, 파일 수정 없음")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"[SKIP] manifest 없음: {manifest_path}", file=sys.stderr)
        return

    try:
        conn = _db_conn()
        url_to_lic = _load_url_to_license(conn)
        conn.close()
        print(f"[DB] {len(url_to_lic)}개 에피소드 라이선스 로드 완료")
    except Exception as exc:
        print(f"[경고] DB 접속 실패, 휴리스틱만 적용: {exc}", file=sys.stderr)
        url_to_lic = {}

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    updated = 0
    out_lines = []

    for line in lines:
        if not line.strip():
            out_lines.append(line)
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue

        src = record.get("source_url", "")
        current = record.get("license_status", "unknown")

        new_lic = url_to_lic.get(src) or _heuristic(src) or current

        if new_lic != current:
            record["license_status"] = new_lic
            updated += 1
            if args.dry_run:
                print(f"  {src[:80]}  {current} → {new_lic}")

        out_lines.append(json.dumps(record, ensure_ascii=False))

    print(f"총 {len(lines)}개 중 {updated}개 업데이트")

    if not args.dry_run and updated > 0:
        tmp = manifest_path.with_suffix(".jsonl.bak")
        manifest_path.rename(tmp)
        manifest_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"[완료] {manifest_path} (백업: {tmp})")
    elif args.dry_run:
        print("[dry-run] 파일 변경 없음")
    else:
        print("[완료] 변경 없음")


if __name__ == "__main__":
    main()
