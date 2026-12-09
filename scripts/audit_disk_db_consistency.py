"""
raw_source 실제 파일과 DB(jobs/channels) 상태를 전방위로 대조하는 감사 스크립트.
읽기 전용 — DB/파일 변경 없음. 3개월간 반복된 DB 크래시로 발생했을 법한
모든 종류의 불일치를 찾아 분류만 한다.

점검 항목:
  A. 디스크엔 있는데 jobs.local_path에 전혀 없는 파일 (진짜 orphan)
  B. jobs가 done인데 실제 파일이 디스크에 없는 경우 (dangling record)
  C. 같은 local_path를 가리키는 job_id가 여러 개인 경우 (중복 insert)
  D. channel_id가 NULL인 job — 폴더명이 channels.channel_name과
     정확히/공백-대소문자 무시하고 거의 일치하는데 못 찾은 경우
  E. 어떤 channels row와도 이름이 안 맞는, 완전히 미등록인 폴더

사용법:
  python scripts/audit_disk_db_consistency.py
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

RAW_ROOT = Path("/data/shared/crawled_speech/raw_source")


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


def _norm(name: str) -> str:
    return re.sub(r"\s+", "", name).lower()


def main():
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, local_path, channel_id, status "
                "FROM jobs WHERE stage='download' AND local_path IS NOT NULL"
            )
            jobs = cur.fetchall()
            cur.execute("SELECT channel_id, channel_name FROM channels")
            channels = cur.fetchall()
    finally:
        conn.close()

    channel_by_exact = {c["channel_name"]: c["channel_id"] for c in channels if c["channel_name"]}
    channel_by_norm = defaultdict(list)
    for c in channels:
        if c["channel_name"]:
            channel_by_norm[_norm(c["channel_name"])].append(c)

    job_by_path = {}
    dup_paths = defaultdict(list)
    for j in jobs:
        dup_paths[j["local_path"]].append(j["job_id"])
        job_by_path[j["local_path"]] = j

    # ── C: 중복 local_path ─────────────────────────────────────
    dups = {p: ids for p, ids in dup_paths.items() if len(ids) > 1}
    print(f"[C] local_path 중복 job: {len(dups)}건")
    for p, ids in list(dups.items())[:10]:
        print(f"  {p}  job_ids={ids}")

    # ── B: done인데 파일이 실제로 없음 ──────────────────────────
    dangling = [j for j in jobs if j["status"] == "done" and not Path(j["local_path"]).is_file()]
    print(f"\n[B] status=done인데 파일 없음: {len(dangling)}건")
    for j in dangling[:10]:
        print(f"  job_id={j['job_id']}  {j['local_path']}")

    # ── A/D/E: 디스크 파일 스캔 ──────────────────────────────────
    all_files = []
    for source_type_dir in RAW_ROOT.iterdir():
        if not source_type_dir.is_dir():
            continue
        for ch_dir in source_type_dir.iterdir():
            if not ch_dir.is_dir():
                continue
            for f in ch_dir.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    all_files.append((source_type_dir.name, ch_dir.name, f))

    unresolved_folder_names = defaultdict(list)
    true_orphans = []
    fixable_mismatch = []

    for source_type, folder_name, f in all_files:
        # .decoded.wav / _utterances 는 다운로드 산출물이 아니라 처리 파이프라인
        # 중간 산출물이므로 jobs.local_path 매칭 대상에서 제외
        if f.name.endswith(".decoded.wav") or "_utterances" in str(f):
            continue
        path_str = str(f)
        if path_str in job_by_path:
            continue
        # 등록 안 된 파일 — 채널명이라도 맞는지 확인
        if folder_name in channel_by_exact:
            unresolved_folder_names[folder_name].append(f)
            continue
        norm = _norm(folder_name)
        if norm in channel_by_norm:
            fixable_mismatch.append((folder_name, channel_by_norm[norm][0], f))
        else:
            true_orphans.append((source_type, folder_name, f))

    print(f"\n[D] 폴더명 정규화(공백/대소문자 무시)하면 채널과 매칭되는데 "
          f"안 되고 있는 파일: {len(fixable_mismatch)}건")
    seen_pairs = set()
    for folder_name, ch, f in fixable_mismatch:
        key = (folder_name, ch["channel_name"])
        if key not in seen_pairs:
            seen_pairs.add(key)
            print(f"  폴더 '{folder_name}'  vs  DB '{ch['channel_name']}' (channel_id={ch['channel_id']})")
    print(f"  → 영향받는 파일 수: {len(fixable_mismatch)}")

    print(f"\n[A/E] 어떤 channels row와도 이름이 안 맞는 미등록 폴더: "
          f"{len(set((s,f) for s,f,_ in true_orphans))}개 폴더, 파일 {len(true_orphans)}개")
    by_folder = defaultdict(int)
    for source_type, folder_name, f in true_orphans:
        by_folder[(source_type, folder_name)] += 1
    for (source_type, folder_name), cnt in sorted(by_folder.items(), key=lambda x: -x[1]):
        print(f"  raw_source/{source_type}/{folder_name}: {cnt}개 파일")

    total_disk_download_files = sum(
        1 for st, fn, f in all_files
        if not f.name.endswith(".decoded.wav") and "_utterances" not in str(f)
    )
    print(f"\n[요약] 다운로드 파일(디코딩 산출물 제외) 총 {total_disk_download_files}개, "
          f"jobs.local_path 총 {len(job_by_path)}개(고유 경로 기준), "
          f"jobs row 총 {len(jobs)}개")


if __name__ == "__main__":
    main()
