"""
RSS/Apple Podcasts 채널의 미등록 다운로드 파일 재매칭 백필.

배경: backfill_missing_download_jobs.py로는 파일명이 yt-dlp의 youtube id
패턴이 아닌 파일(RSS 제너릭 추출기가 붙인 `published-<epoch>` 등)의
episode_url을 역산할 수 없어 스킵했다.

시도 1 (폐기): RSS <enclosure length="바이트수">와 로컬 파일 크기 매칭
  → 피드의 length 속성이 실제 서빙 바이트수와 자주 어긋나 379건 중 1건만 매칭.

시도 2 (채택): 파일명의 `published-<epoch>`를 RSS 항목의 pubDate(epoch)와
  비교. 실측 결과 yt-dlp가 기록한 epoch와 pubDate epoch는 완전히 같지 않고
  최대 ±300초 정도 어긋난다 (yt-dlp 내부 타임스탬프 기준 차이로 추정,
  근본 원인까지는 미확인). 다만 같은 방송사가 여러 회차를 몇 분 간격으로
  올리는 경우가 있어 단순 최근접 매칭은 오매칭 위험이 있다 — 그래서
  "최근접 후보가 2등 후보보다 충분히(마진 이상) 가까울 때"만 채택하고,
  애매하면 채택하지 않고 미해결로 남긴다 (틀린 URL을 넣느니 안 넣는 게 낫다).

사용법:
  python scripts/rematch_rss_episodes.py --dry-run
  python scripts/rematch_rss_episodes.py
"""
from __future__ import annotations

import argparse
import calendar
import datetime
import os
import re
import sys
from pathlib import Path

RAW_ROOT = Path("/data/shared/crawled_speech/raw_source")
MAX_DIFF_SEC = 300      # 최근접 후보까지 허용 오차
MIN_MARGIN_SEC = 120    # 최근접 vs 2등 후보 최소 격차 (모호하면 버림)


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


def _is_youtube_id(video_id: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id))


def _load_rss_channels(conn) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT channel_id, channel_name, channel_url, platform, source_type "
            "FROM channels WHERE platform IN ('rss','apple_podcasts')"
        )
        return list(cur.fetchall())


def _load_existing_urls(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT episode_url FROM jobs WHERE stage='download'")
        return {r["episode_url"] for r in cur.fetchall()}


def _unresolved_files_by_channel(channel_names: set[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for source_type_dir in RAW_ROOT.iterdir():
        if not source_type_dir.is_dir():
            continue
        for ch_dir in source_type_dir.iterdir():
            if ch_dir.name not in channel_names or not ch_dir.is_dir():
                continue
            for f in ch_dir.iterdir():
                if f.is_file() and not _is_youtube_id(f.stem):
                    out.setdefault(ch_dir.name, []).append(f)
    return out


def _file_epoch(f: Path) -> int | None:
    m = re.fullmatch(r"published-(\d+)", f.stem)
    return int(m.group(1)) if m else None


def _fetch_feed_entries(channel_url: str, platform: str) -> list[dict]:
    """(href, epoch, length) 목록. pubDate 없는 항목은 제외."""
    import feedparser

    from crawl_speech_collector.crawler.channel_discovery import ChannelDiscovery

    rss_url = channel_url
    if platform == "apple_podcasts":
        rss_url = ChannelDiscovery()._apple_podcasts_to_rss(channel_url)

    feed = feedparser.parse(rss_url)
    if feed.get("bozo") and not feed.entries:
        raise RuntimeError(f"피드 파싱 실패: {feed.get('bozo_exception', 'unknown')}")

    entries = []
    for entry in feed.entries:
        if not entry.get("enclosures") or not entry.get("published_parsed"):
            continue
        enc = entry.enclosures[0]
        href = enc.get("href")
        if not href:
            continue
        epoch = calendar.timegm(entry.published_parsed)
        length = None
        try:
            length = int(enc.get("length")) if enc.get("length") else None
        except (TypeError, ValueError):
            pass
        entries.append({"href": href, "epoch": epoch, "length": length})
    return entries


def _best_match(file_epoch: int, entries: list[dict]) -> tuple[dict | None, int, int]:
    """(최근접 entry, 최근접 diff, 2등과의 격차) 반환. 후보 1개뿐이면 격차=무한대 취급."""
    ranked = sorted(entries, key=lambda e: abs(e["epoch"] - file_epoch))
    if not ranked:
        return None, -1, -1
    best_diff = abs(ranked[0]["epoch"] - file_epoch)
    if len(ranked) == 1:
        return ranked[0], best_diff, 10**9
    second_diff = abs(ranked[1]["epoch"] - file_epoch)
    return ranked[0], best_diff, second_diff - best_diff


def main():
    parser = argparse.ArgumentParser(description="RSS/Apple Podcasts 미등록 파일 재매칭")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, "/app/src")

    conn = _db_conn()
    try:
        channels = _load_rss_channels(conn)
        existing_urls = _load_existing_urls(conn)
        by_name = {c["channel_name"]: c for c in channels}

        unresolved = _unresolved_files_by_channel(set(by_name.keys()))
        total_files = sum(len(v) for v in unresolved.values())
        print(f"[대상] RSS/Apple 채널 {len(channels)}개, 미등록 파일 {total_files}개")

        matched, no_feed, no_epoch, ambiguous, no_candidate = [], [], [], [], []
        used_hrefs: set[str] = set()

        for name, files in unresolved.items():
            ch = by_name[name]
            try:
                entries = _fetch_feed_entries(ch["channel_url"], ch["platform"])
            except Exception as exc:
                print(f"  [피드 실패] {name}: {exc}")
                no_feed.extend(files)
                continue

            hit = 0
            for f in files:
                fe = _file_epoch(f)
                if fe is None:
                    no_epoch.append(f)
                    continue
                best, diff, margin = _best_match(fe, entries)
                if best is None or diff > MAX_DIFF_SEC:
                    no_candidate.append(f)
                    continue
                if margin < MIN_MARGIN_SEC:
                    ambiguous.append(f)
                    continue
                if best["href"] in existing_urls or best["href"] in used_hrefs:
                    ambiguous.append(f)
                    continue
                used_hrefs.add(best["href"])
                matched.append((best["href"], ch, f, diff))
                hit += 1
            print(f"  [{name}] 피드 {len(entries)}개 항목 중 {hit}/{len(files)}건 매칭")

        print(f"\n[결과] 매칭 성공 {len(matched)}건 / 피드 접근 실패 {len(no_feed)}건 / "
              f"epoch 패턴 아님 {len(no_epoch)}건 / 오차 300초 초과(피드 이탈 추정) {len(no_candidate)}건 / "
              f"모호(2등 후보와 격차 부족) {len(ambiguous)}건")

        if matched:
            diffs = [d for _, _, _, d in matched]
            print(f"[신뢰도] 매칭 시간 오차 평균 {sum(diffs)/len(diffs):.0f}초, 최대 {max(diffs)}초")

        if args.dry_run:
            for href, ch, f, diff in matched[:15]:
                print(f"  {ch['channel_name']} / {f.name} (오차{diff}s) → {href[:90]}")
            print("[dry-run] DB write 없음")
            return

        if not matched:
            print("[완료] 백필할 항목 없음")
            return

        sql = """
            INSERT INTO jobs
                (episode_url, channel_id, stage, status, server, local_path,
                 started_at, completed_at, error)
            VALUES (%s, %s, 'download', 'done', 'backfill-rss', %s, NULL, %s, NULL)
            ON DUPLICATE KEY UPDATE
                status='done',
                channel_id=COALESCE(VALUES(channel_id), channel_id),
                local_path=VALUES(local_path),
                completed_at=VALUES(completed_at),
                error=NULL
        """
        with conn.cursor() as cur:
            for href, ch, f, _ in matched:
                mtime = datetime.datetime.fromtimestamp(f.stat().st_mtime)
                cur.execute(sql, (href, ch["channel_id"], str(f), mtime))
        conn.commit()
        print(f"[완료] {len(matched)}건 upsert")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
