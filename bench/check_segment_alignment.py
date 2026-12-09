#!/usr/bin/env python3
"""segments 테이블 transcript가 디스크 JSON/FLAC과 정렬돼 있는지 점검 (SELECT 전용).

배경: asr_bench 결과에서 job 94192의 DB transcript[i]가 디스크 JSON의
segments[i+1] 텍스트와 일치하는 off-by-one이 관찰됨. 원인 후보는 "같은 job이
두 번 처리됐고, 두 번째 실행이 FLAC/JSON을 덮어썼지만 insert_segment는
uq_audio_path UNIQUE 충돌로 조용히 무시돼 DB엔 1차 실행 텍스트가 남았다".
이 스크립트는 그 가설을 DB/디스크 대조로 확인한다. 쓰기 작업 없음.
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, "/app")


def main() -> None:
    import pymysql
    import pymysql.cursors

    from crawl_speech_collector.config import load_config

    db = load_config().database
    conn = pymysql.connect(
        host=db.host, port=db.port, user=db.user, password=db.password,
        database=db.database, cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=30,
    )

    with conn.cursor() as cur:
        # 1) 최근 완료된 job 몇 개를 뽑아 각각 정렬 상태 확인
        cur.execute(
            "SELECT job_id, channel_id, source_type, COUNT(*) AS n_db, "
            "       MIN(created_at) AS first_ins, MAX(created_at) AS last_ins "
            "FROM segments GROUP BY job_id, channel_id, source_type "
            "ORDER BY job_id DESC LIMIT 20"
        )
        jobs = list(cur.fetchall())

        print(f"{'job_id':>8} {'ch':>6} {'DB':>5} {'JSON':>5} {'FLAC':>5} "
              f"{'shift':>6} {'일치율':>7}  DB삽입 vs JSON수정")
        print("-" * 100)

        summary = {"aligned": 0, "shifted": 0, "no_disk": 0, "other": 0}

        for j in jobs:
            job_id, ch, st = j["job_id"], j["channel_id"], j["source_type"]
            out_dir = f"/data/shared/crawled_speech/dataset/{st}/{ch}/{job_id}"
            jsons = glob.glob(os.path.join(out_dir, "*.json"))
            if not jsons:
                print(f"{job_id:>8} {ch:>6} {j['n_db']:>5} {'-':>5} {'-':>5} "
                      f"{'-':>6} {'-':>7}  (디스크 산출물 없음)")
                summary["no_disk"] += 1
                continue

            with open(jsons[0], encoding="utf-8") as f:
                disk_segs = json.load(f).get("segments", [])
            n_flac = len(glob.glob(os.path.join(out_dir, "*.flac")))

            cur.execute(
                "SELECT seg_index, transcript FROM segments "
                "WHERE job_id = %s ORDER BY seg_index", (job_id,))
            db_rows = list(cur.fetchall())
            db_text = {r["seg_index"]: (r["transcript"] or "").strip()
                       for r in db_rows}
            disk_text = [(s.get("text") or "").strip() for s in disk_segs]

            # shift 후보 -3..+3 중 일치율이 가장 높은 값을 찾는다
            best_shift, best_rate = None, -1.0
            for shift in range(-3, 4):
                hit = tot = 0
                for i, t in db_text.items():
                    k = i + shift
                    if 0 <= k < len(disk_text):
                        tot += 1
                        hit += (t == disk_text[k])
                if tot:
                    rate = hit / tot
                    if rate > best_rate:
                        best_shift, best_rate = shift, rate

            mtime = os.path.getmtime(jsons[0])
            stale = j["last_ins"].timestamp() < mtime - 60
            flag = "DB가 더 오래됨(재처리 의심)" if stale else "동일 실행"

            print(f"{job_id:>8} {ch:>6} {len(db_rows):>5} {len(disk_segs):>5} "
                  f"{n_flac:>5} {best_shift:>+6d} {best_rate * 100:>6.0f}%  {flag}")

            if best_shift == 0 and best_rate > 0.95:
                summary["aligned"] += 1
            elif best_shift != 0 and best_rate > 0.8:
                summary["shifted"] += 1
            else:
                summary["other"] += 1

        print("-" * 100)
        print(f"정렬 정상 {summary['aligned']}개 / shift 발생 {summary['shifted']}개 / "
              f"판정불가 {summary['other']}개 / 디스크없음 {summary['no_disk']}개")

        # 2) 전체 규모: job별 DB 행 수 vs 디스크 JSON 세그먼트 수 불일치 건수
        cur.execute("SELECT COUNT(*) AS n FROM segments")
        print(f"\nsegments 테이블 전체 행 수: {cur.fetchone()['n']:,}")
        cur.execute("SELECT COUNT(DISTINCT job_id) AS n FROM segments")
        print(f"segments 테이블 job 수:    {cur.fetchone()['n']:,}")

    conn.close()


if __name__ == "__main__":
    main()
