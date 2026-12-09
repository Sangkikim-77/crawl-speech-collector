"""크롤링 모니터링 대시보드 (Flask)."""
import json
import mimetypes
import os
import re
import subprocess
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pymysql
import pymysql.cursors
from flask import Flask, abort, jsonify, render_template_string, request, send_file

from crawl_speech_collector.error_map import (
    DOWNLOAD_ERROR_CATEGORIES, UNKNOWN_CATEGORY, classify_download_error,
)

app = Flask(__name__)

NAS_ROOT = Path(os.environ.get("NAS_ROOT", "/data/shared/crawled_speech"))

# 소믈리에 manifest.jsonl 위치 — 프로덕션(NAS_ROOT 루트) + --test 격리 실행분
# 둘 다 뒤져서 에피소드별 세그먼트를 찾는다(2026-08-22, GPU1/6/7 검증 중이라
# 아직 test 쪽에만 데이터가 있음). 파일 크기가 커지면 인덱싱 필요 — PoC
# 단계라 지금은 매 요청마다 순차 스캔.
SOMMELIER_MANIFEST_PATHS = [
    NAS_ROOT / "manifest.jsonl",
    NAS_ROOT / "_sommelier_test" / "eval_output" / "manifest.jsonl",
]
NAS_HARD_LIMIT_GB = float(os.environ.get("NAS_HARD_LIMIT_GB", "20000"))

# 크롤러 헬스체크(/monitoring) 기준 — 마지막 다운로드 완료(성공/실패 불문) 시각이
# 이보다 오래되면 "응답없음"으로 표시한다. crawl_interval_sec(기본 600초=10분)의
# 3배 정도를 기본값으로 잡음 — 신규 에피소드가 없어 몇 사이클 연속 다운로드가
# 없는 경우도 있어 너무 짧게 잡으면 오탐이 날 수 있다(2026-08-24, 미확인 —
# 실측하며 조정 필요).
CRAWLER_HEALTH_STALE_SEC = int(os.environ.get("CRAWLER_HEALTH_STALE_SEC", "1800"))

# NAS 용량은 du -sb가 느리므로 60초마다 백그라운드에서 갱신
_nas_cache: dict = {"gb": 0.0}
_nas_lock = threading.Lock()


def _nas_updater():
    while True:
        try:
            r = subprocess.run(
                ["du", "-sb", str(NAS_ROOT)],
                capture_output=True, text=True, timeout=60,
            )
            if r.returncode == 0:
                gb = round(int(r.stdout.split()[0]) / 1024 ** 3, 1)
                with _nas_lock:
                    _nas_cache["gb"] = gb
        except Exception:
            pass
        threading.Event().wait(60)


threading.Thread(target=_nas_updater, daemon=True).start()


def _nas_gb() -> float:
    with _nas_lock:
        return _nas_cache["gb"]


# raw 원본 오디오 총 재생시간은 jobs.duration_sec(다운로드 시점에 Crawler가
# 저장)을 그대로 SUM — 예전엔 매번 ffprobe로 전체 파일을 다시 스캔해서 느리고
# 컨테이너 재기동 때마다 0으로 리셋됐는데, 이제 SQL 집계라 즉시 계산된다.


def _db():
    return pymysql.connect(
        host=os.environ.get("DB_HOST", "localhost"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "speech_collector"),
        password=os.environ.get("DB_PASSWORD", ""),
        database=os.environ.get("DB_NAME", "crawl_speech"),
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=5,
        charset="utf8mb4",
    )


# ── 소믈리에 상태 캐시 ──────────────────────────────────────────────────────
# 필터(한국어/음악제거/오버랩) 8가지 조합 × 확보/수율 계산이 조합당 0.7~1.6초
# 걸려(2026-08-28 실측, segments 1.4M행 — language/demucs_removed/sepreformer_applied
# 조합 인덱스를 걸어봤지만 오히려 조인 순서가 나빠져 더 느려짐, 인덱스 제거하고
# 캐싱으로 우회) 요청마다 계산하면 안 됨. NAS 용량과 같은 패턴으로 60초마다
# 백그라운드에서 전부 미리 계산해 캐시에 넣어두고, API는 캐시만 읽는다.
# _db()보다 반드시 아래에 위치해야 함 — 백그라운드 스레드가 모듈 로드 즉시
# 시작되는데, 이 코드가 _db() 정의보다 위에 있으면 스레드가 먼저 실행돼
# "name '_db' is not defined"로 죽는 경쟁 조건이 실측 확인됨(2026-08-28).
_SOM_PLATFORMS = ["radio", "podcast", "youtube"]
_SOM_BIN_EDGES = list(range(0, 201, 10))
_SOM_TREND_DAYS = 14
_sommelier_cache: dict = {}
_sommelier_lock = threading.Lock()


def _som_bucket(pct: float) -> int:
    return min(int(pct // 10), len(_SOM_BIN_EDGES) - 2) if pct >= 0 else 0


def _compute_sommelier_status() -> dict:
    conn = _db()
    try:
        with conn.cursor() as cur:
            # 전체 다운로드 완료(필터 무관 분모) — 시간/개수, 플랫폼별
            cur.execute("""
                SELECT c.platform, COUNT(*) cnt, SUM(j.duration_sec)/3600 hours
                FROM jobs j JOIN channels c ON j.channel_id = c.channel_id
                WHERE j.stage='download' AND j.status='done'
                GROUP BY c.platform
            """)
            denom_by_plat = {r["platform"]: r for r in cur.fetchall()}
            denom_overall = {
                "cnt": sum(r["cnt"] for r in denom_by_plat.values()),
                "hours": sum(float(r["hours"] or 0) for r in denom_by_plat.values()),
            }

            # 처리 완료(필터 무관) — audio_duration_sec 캐시 사용, 빠름
            cur.execute("""
                SELECT c.platform, COUNT(*) cnt, SUM(pj.audio_duration_sec)/3600 hours
                FROM jobs pj
                JOIN jobs dj ON pj.episode_url = dj.episode_url AND dj.stage='download' AND dj.status='done'
                JOIN channels c ON dj.channel_id = c.channel_id
                WHERE pj.stage='process' AND pj.status='done'
                GROUP BY c.platform
            """)
            processed_by_plat = {r["platform"]: r for r in cur.fetchall()}
            processed_overall = {
                "cnt": sum(r["cnt"] for r in processed_by_plat.values()),
                "hours": sum(float(r["hours"] or 0) for r in processed_by_plat.values()),
            }

            # 추세(확보시간 일별) 기준 KST 날짜 — 크롤러 '상태 > 추세'(api_monitoring_daily)와
            # 동일한 방식. 콤보마다 필터가 달라 쿼리 자체를 콤보별로 따로 돌려야 한다.
            today_kst = (datetime.now() + timedelta(hours=9)).date()

            combo = {}
            for ko in (0, 1):
                for dem in (0, 1):
                    for sep in (0, 1):
                        clauses = []
                        if ko: clauses.append("s.language='ko'")
                        if dem: clauses.append("s.demucs_removed=0")
                        # sepreformer_applied=0이 아니라 overlap_detected=0을 써야 함(2026-08-28) —
                        # sepreformer_applied는 "SepReformer가 실제로 분리했는지"만 보는 필드라 1.0초
                        # 미만의 짧은 겹침(맞장구 등)은 감지 자체가 안 돼 sepreformer_applied=0으로
                        # 남으면서도 그대로 필터를 통과해버림(job 19515/19022 실측 확인). overlap_detected는
                        # 크기 무관하게 "겹침이 조금이라도 있었는지"를 보는 필드라 이걸 써야 진짜로
                        # 겹침 없는 세그먼트만 걸러진다.
                        if sep: clauses.append("s.overlap_detected=0")
                        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
                        key = f"{ko}_{dem}_{sep}"

                        # 확보(세그먼트 수/시간), 플랫폼별
                        cur.execute(f"""
                            SELECT c.platform, COUNT(*) seg_cnt, SUM(s.duration)/3600 hours
                            FROM segments s JOIN channels c ON s.channel_id = c.channel_id
                            {where}
                            GROUP BY c.platform
                        """)
                        by_plat = {r["platform"]: r for r in cur.fetchall()}
                        overall = {
                            "seg_cnt": sum(r["seg_cnt"] for r in by_plat.values()),
                            "hours": sum(float(r["hours"] or 0) for r in by_plat.values()),
                        }

                        # 확보시간 일별 추세(최근 _SOM_TREND_DAYS일, KST) — 위 확보 쿼리와
                        # 같은 필터(where)를 재사용하고 기간 조건만 덧붙인다. KST 날짜 경계가
                        # UTC와 최대 9시간 어긋나므로 하루 더 넓게 잡아 경계 행 누락을 막는다
                        # (api_monitoring_daily와 동일한 이유).
                        daily_clauses = clauses + [
                            f"s.created_at >= NOW() - INTERVAL {_SOM_TREND_DAYS + 1} DAY"
                        ]
                        cur.execute(f"""
                            SELECT DATE(CONVERT_TZ(s.created_at,'+00:00','+09:00')) AS day,
                                   c.platform, SUM(s.duration)/3600 hours
                            FROM segments s JOIN channels c ON s.channel_id = c.channel_id
                            WHERE {" AND ".join(daily_clauses)}
                            GROUP BY day, platform
                        """)
                        by_day = {}
                        for i in range(_SOM_TREND_DAYS):
                            d = today_kst - timedelta(days=_SOM_TREND_DAYS - 1 - i)
                            by_day[d] = {"date": d.strftime("%m/%d"), "today": d == today_kst,
                                         "youtube": 0.0, "podcast": 0.0, "radio": 0.0}
                        for r in cur.fetchall():
                            d, plat = r["day"], r["platform"]
                            if d not in by_day or plat not in _SOM_PLATFORMS:
                                continue
                            by_day[d][plat] = round(by_day[d][plat] + float(r["hours"] or 0), 1)
                        daily = [by_day[d] for d in sorted(by_day)]

                        # 수율(에피소드별 세그먼트합/원본 비율의 평균) — job별 집계 후 파이썬에서 비율 계산
                        cur.execute(f"""
                            SELECT s.job_id, c.platform, SUM(s.duration) seg_sum, pj.audio_duration_sec
                            FROM segments s
                            JOIN channels c ON s.channel_id = c.channel_id
                            JOIN jobs dj ON s.job_id = dj.job_id AND dj.stage='download'
                            JOIN jobs pj ON dj.episode_url = pj.episode_url AND pj.stage='process'
                            {where}
                            GROUP BY s.job_id, c.platform
                        """)
                        ratios_overall = []
                        bins_overall = [0] * (len(_SOM_BIN_EDGES) - 1)
                        ratios_by_plat = {p: [] for p in _SOM_PLATFORMS}
                        bins_by_plat = {p: [0] * (len(_SOM_BIN_EDGES) - 1) for p in _SOM_PLATFORMS}
                        for row in cur.fetchall():
                            adur = row["audio_duration_sec"]
                            if not adur or adur <= 0:
                                continue
                            pct = float(row["seg_sum"]) / adur * 100
                            ratios_overall.append(pct)
                            bins_overall[_som_bucket(pct)] += 1
                            plat = row["platform"]
                            if plat in ratios_by_plat:
                                ratios_by_plat[plat].append(pct)
                                bins_by_plat[plat][_som_bucket(pct)] += 1

                        yield_overall = {
                            "mean": round(sum(ratios_overall) / len(ratios_overall), 2) if ratios_overall else 0.0,
                            "n": len(ratios_overall),
                            "bins10": bins_overall,
                        }
                        yield_by_plat = {
                            p: {
                                "mean": round(sum(v) / len(v), 2) if v else 0.0,
                                "n": len(v),
                                "bins10": bins_by_plat[p],
                            }
                            for p, v in ratios_by_plat.items()
                        }

                        combo[key] = {
                            "overall": overall,
                            "by_plat": {p: by_plat.get(p, {"seg_cnt": 0, "hours": 0.0}) for p in _SOM_PLATFORMS},
                            "daily": daily,
                            "yield_overall": yield_overall,
                            "yield_by_plat": yield_by_plat,
                        }

            return {
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "denom_overall": denom_overall,
                "denom_by_plat": {p: denom_by_plat.get(p, {"cnt": 0, "hours": 0.0}) for p in _SOM_PLATFORMS},
                "processed_overall": processed_overall,
                "processed_by_plat": {p: processed_by_plat.get(p, {"cnt": 0, "hours": 0.0}) for p in _SOM_PLATFORMS},
                "combo": combo,
            }
    finally:
        conn.close()


def _sommelier_updater():
    while True:
        try:
            result = _compute_sommelier_status()
            with _sommelier_lock:
                _sommelier_cache["data"] = result
        except Exception as exc:
            with _sommelier_lock:
                _sommelier_cache["error"] = str(exc)
        threading.Event().wait(60)


threading.Thread(target=_sommelier_updater, daemon=True).start()


# ── API ───────────────────────────────────────────────────────────────────────

@app.route("/api/stats")
def api_stats():
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) n FROM channels")
            total_ch = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) n FROM channels WHERE status='active'")
            active_ch = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) n FROM jobs WHERE stage='download' AND status='done'")
            ep_done = cur.fetchone()["n"]
            # failed_permanent도 실패의 일종이라 합산 — 에러 모니터링 탭
            # 합계(2026-08-22 도입)와 이 숫자가 어긋나 헷갈린다는 피드백 반영.
            cur.execute(
                "SELECT COUNT(*) n FROM jobs WHERE stage='download' AND status IN ('failed','failed_permanent')"
            )
            ep_failed = cur.fetchone()["n"]
            # "진행중"(status='running') 통계는 제거됨 — 크롤러가 다운로드
            # 시도 전에 running으로 기록하는 단계가 없어(성공/실패 시점에만
            # upsert_job 호출) 실측상 항상 0건이라 의미 없는 지표였다.
            # saturated는 더 이상 자동 부여되지 않음(raw 다운로드량만으로
            # 화자캡 saturated 처리하던 로직 제거) — 진짜 조치가 필요한
            # blocked(과거 방식)/반복 실패/격리(tier=9 다운로드 호스트 장애,
            # tier=10 채널 접근 자체 실패) 채널만 집계
            cur.execute(
                "SELECT COUNT(*) n FROM channels WHERE status='blocked' OR fail_count>3 OR tier IN (9,10)"
            )
            attention_ch = cur.fetchone()["n"]
            # DB 서버 time_zone이 SYSTEM(=UTC)이라 CURDATE()는 UTC 자정 기준 —
            # KST(UTC+9)로는 오전 9시까지 "어제"로 잘못 집계된다. KST 자정
            # 기준으로 명시적으로 변환해서 비교한다.
            cur.execute(
                "SELECT COUNT(*) n FROM jobs WHERE stage='download' AND status='done' "
                "AND DATE(CONVERT_TZ(completed_at,'+00:00','+09:00')) "
                "    = DATE(CONVERT_TZ(NOW(),'+00:00','+09:00'))"
            )
            ep_done_today = cur.fetchone()["n"]
            cur.execute(
                "SELECT COALESCE(SUM(duration_sec),0) AS sec FROM jobs "
                "WHERE stage='download' AND status='done' "
                "AND DATE(CONVERT_TZ(completed_at,'+00:00','+09:00')) "
                "    = DATE(CONVERT_TZ(NOW(),'+00:00','+09:00'))"
            )
            today_hours = round(cur.fetchone()["sec"] / 3600, 1)
            # 실측(2026-08-22): 아래 플랫폼별 집계 쿼리들이 원래 legacy job
            # (channel_id가 없어 local_path의 채널명 폴더로 매칭하던 경우)을
            # 위해 `OR (j.channel_id IS NULL AND j.local_path LIKE ...)`
            # 폴백을 갖고 있었는데, 현재 DB엔 channel_id NULL인 done job이
            # 0건이다 — 그런데도 OR/LIKE가 섞여 있으면 MySQL이 idx_channel_id
            # 인덱스를 못 쓰고 사실상 풀스캔에 가깝게 돌아 쿼리 1개당 ~9초씩
            # 걸렸다(/api/stats 전체 19초 중 대부분). 순수 등호 조인으로 바꿔서
            # 인덱스를 타게 하고, 전체기간 건수+시간 집계는 같은 조건이라
            # 쿼리 하나로 합쳤다(예전엔 2번 따로 JOIN했음). 향후 다시
            # channel_id NULL인 job이 생기면 platform이 'unknown'으로만
            # 잡히고 개수 자체는 total에서 빠지지 않는다(COALESCE로 안전).
            cur.execute(
                """SELECT COALESCE(c.platform, 'unknown') AS platform,
                          COUNT(*) AS n, COALESCE(SUM(j.duration_sec),0) AS sec
                   FROM jobs j
                   LEFT JOIN channels c ON j.channel_id = c.channel_id
                   WHERE j.stage='download' AND j.status='done'
                     AND DATE(CONVERT_TZ(j.completed_at,'+00:00','+09:00'))
                         = DATE(CONVERT_TZ(NOW(),'+00:00','+09:00'))
                   GROUP BY platform ORDER BY n DESC"""
            )
            platform_today_rows = cur.fetchall()
            cur.execute(
                "SELECT platform, COUNT(*) n FROM channels GROUP BY platform ORDER BY n DESC"
            )
            platform_ch_rows = cur.fetchall()
            cur.execute(
                "SELECT COALESCE(SUM(duration_sec),0) AS sec FROM jobs "
                "WHERE stage='download' AND status='done'"
            )
            total_hours = round(cur.fetchone()["sec"] / 3600, 1)
            cur.execute(
                """SELECT COALESCE(c.platform, 'unknown') AS platform,
                          COUNT(*) AS n, COALESCE(SUM(j.duration_sec),0) AS sec
                   FROM jobs j
                   LEFT JOIN channels c ON j.channel_id = c.channel_id
                   WHERE j.stage='download' AND j.status='done'
                   GROUP BY platform ORDER BY n DESC"""
            )
            platform_all_rows = cur.fetchall()
    finally:
        conn.close()
    total_attempted = ep_done + ep_failed
    success_rate = round(ep_done / total_attempted * 100, 1) if total_attempted else None
    return jsonify({
        "channels_total": total_ch,
        "channels_active": active_ch,
        "channels_attention": attention_ch,
        "episodes_done": ep_done,
        "episodes_failed": ep_failed,
        "episodes_done_today": ep_done_today,
        "hours_done_today": today_hours,
        "platform_today": [
            {"platform": r["platform"], "count": r["n"],
             "hours": round(r["sec"] / 3600, 1)}
            for r in platform_today_rows
        ],
        "download_success_rate": success_rate,
        "raw_hours": total_hours,
        "nas_used_gb": _nas_gb(),
        "nas_limit_gb": NAS_HARD_LIMIT_GB,
        "platform_channels": [
            {"platform": r["platform"], "count": r["n"],
             "pct": round(r["n"] / total_ch * 100, 1) if total_ch else 0}
            for r in platform_ch_rows
        ],
        "platform_episodes": [
            {"platform": r["platform"], "count": r["n"],
             "pct": round(r["n"] / ep_done * 100, 1) if ep_done else 0}
            for r in platform_all_rows
        ],
        "platform_hours": [
            {"platform": r["platform"], "hours": round(r["sec"] / 3600, 1),
             "pct": round(r["sec"] / 3600 / total_hours * 100, 1) if total_hours else 0}
            for r in sorted(platform_all_rows, key=lambda r: r["sec"], reverse=True)
        ],
    })


@app.route("/api/channels")
def api_channels():
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT channel_id, channel_name, channel_url, category,
                       tier, source_type, platform, status,
                       max_hours,
                       crawl_interval_hours, last_crawled_at,
                       fail_count, last_error
                FROM channels
                ORDER BY tier ASC, channel_name ASC
            """)
            channels = list(cur.fetchall())

            # 실측(2026-08-22): channel_id NULL인 legacy job 폴백 매칭(LIKE)이
            # 현재 DB엔 대상이 0건인데도 OR/LIKE 때문에 idx_channel_id를 못 타
            # 쿼리가 크게 느려짐(/api/stats에서 확인, 쿼리당 ~9초) — 순수 등호
            # 조인으로 단순화(app.py 상단 /api/stats 주석 참고).
            # collected_hours는 channels 컬럼 증분 갱신 대신 jobs.duration_sec을
            # 매번 SUM — 에피소드가 나중에 삭제/재처리돼도 항상 실제 상태와
            # 일치한다(증분 카운터는 삭제 시 감소 안 돼 정합성이 깨지는 문제가
            # 있었음). ep_done/ep_failed/ep_total과 같은 쿼리에서 같이 뽑아서
            # 별도 비용이 들지 않는다.
            cur.execute("""
                SELECT c.channel_id,
                       COUNT(j.job_id) AS total,
                       COALESCE(SUM(j.status='done'), 0) AS done,
                       COALESCE(SUM(j.status IN ('failed','failed_permanent')), 0) AS failed,
                       COALESCE(SUM(CASE WHEN j.status='done' THEN j.duration_sec ELSE 0 END), 0) AS done_seconds
                FROM channels c
                LEFT JOIN jobs j ON j.stage='download' AND j.channel_id = c.channel_id
                GROUP BY c.channel_id
            """)
            ep_counts = {r["channel_id"]: r for r in cur.fetchall()}

            # 소믈리에 처리(stage='process') 채널별 요약 — running/done/failed
            # (2026-08-22, GPU1/6/7 동시 데몬 도입에 맞춰 모니터에도 노출).
            cur.execute("""
                SELECT c.channel_id,
                       COALESCE(SUM(j.status='running'), 0) AS proc_running,
                       COALESCE(SUM(j.status='done'), 0) AS proc_done,
                       COALESCE(SUM(j.status IN ('failed','failed_permanent')), 0) AS proc_failed
                FROM channels c
                LEFT JOIN jobs j ON j.stage='process' AND j.channel_id = c.channel_id
                GROUP BY c.channel_id
            """)
            proc_counts = {r["channel_id"]: r for r in cur.fetchall()}
    finally:
        conn.close()

    now = datetime.now()
    for ch in channels:
        cnt = ep_counts.get(ch["channel_id"])
        ch["ep_done"] = int(cnt["done"]) if cnt else 0
        ch["ep_failed"] = int(cnt["failed"]) if cnt else 0
        ch["ep_total"] = int(cnt["total"]) if cnt else 0
        ch["collected_hours"] = round(float(cnt["done_seconds"]) / 3600, 2) if cnt else 0.0
        pcnt = proc_counts.get(ch["channel_id"])
        ch["proc_running"] = int(pcnt["proc_running"]) if pcnt else 0
        ch["proc_done"] = int(pcnt["proc_done"]) if pcnt else 0
        ch["proc_failed"] = int(pcnt["proc_failed"]) if pcnt else 0
        lc = ch["last_crawled_at"]
        if lc:
            next_at = lc + timedelta(hours=ch["crawl_interval_hours"])
            # next_crawl_sec은 UTC 기준 두 값의 차이라 그대로 두고(delta라
            # 시간대 영향 없음), 화면에 보여줄 절대시각만 KST(+9h)로 변환한다 —
            # DB 서버 time_zone이 UTC라 저장된 값도 UTC 기준이다.
            ch["next_crawl_sec"] = max(0, int((next_at - now).total_seconds()))
            ch["next_crawl_at"] = (next_at + timedelta(hours=9)).strftime("%m/%d %H:%M")
            ch["last_crawled_at"] = (lc + timedelta(hours=9)).strftime("%m/%d %H:%M")
        else:
            ch["next_crawl_sec"] = 0
            ch["next_crawl_at"] = None
            ch["last_crawled_at"] = None
    return jsonify(channels)


@app.route("/api/channels/<int:channel_id>/episodes")
def api_episodes(channel_id):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT channel_id FROM channels WHERE channel_id=%s",
                (channel_id,),
            )
            if not cur.fetchone():
                abort(404)
            cur.execute(
                """SELECT job_id, episode_url, status, local_path, error,
                          started_at, completed_at
                   FROM jobs
                   WHERE stage='download' AND channel_id = %s
                   ORDER BY completed_at DESC
                   LIMIT 200""",
                (channel_id,),
            )
            jobs = list(cur.fetchall())

            # 소믈리에 처리(stage='process') 상태 — 같은 episode_url로 매칭
            # (2026-08-22). 다운로드 상태 옆에 처리 상태도 같이 보여줌.
            cur.execute(
                """SELECT episode_url, status, server, error, started_at, completed_at
                   FROM jobs
                   WHERE stage='process' AND channel_id = %s""",
                (channel_id,),
            )
            proc_by_url = {r["episode_url"]: r for r in cur.fetchall()}
    finally:
        conn.close()

    for j in jobs:
        for k in ("started_at", "completed_at"):
            if j[k]:
                # DB 서버 time_zone=UTC라 저장된 값도 UTC — 화면 표시는 KST(+9h)
                j[k] = (j[k] + timedelta(hours=9)).strftime("%m/%d %H:%M")
        if j["local_path"] and j["status"] == "done":
            try:
                rel = Path(j["local_path"]).relative_to(NAS_ROOT)
                j["audio_url"] = f"/audio/{rel}"
            except ValueError:
                j["audio_url"] = None
        else:
            j["audio_url"] = None
        # 실패 탭에서 원문 에러 대신 깔끔한 카테고리 라벨을 보여주기 위함
        # (원문은 title 툴팁으로 계속 제공) — error_map.py 기준 통일.
        if j["status"] != "done":
            cat = classify_download_error(j.get("error"))
            j["error_category"] = cat.code
            j["error_label"] = cat.label

        # 소믈리에 처리 상태 — 다운로드가 아직 안 끝났거나(process 잡 자체가
        # 없음) 다운로드 실패라 처리 대상이 아니면 null.
        proc = proc_by_url.get(j["episode_url"])
        if proc:
            j["process_status"] = proc["status"]
            j["process_server"] = proc["server"]
            j["process_error"] = proc["error"]
            for k in ("started_at", "completed_at"):
                if proc[k]:
                    j[f"process_{k}"] = (proc[k] + timedelta(hours=9)).strftime("%m/%d %H:%M")
                else:
                    j[f"process_{k}"] = None
        else:
            j["process_status"] = None
            j["process_server"] = None
            j["process_error"] = None
            j["process_started_at"] = None
            j["process_completed_at"] = None
    return jsonify(jobs)


@app.route("/api/episodes/<int:job_id>/segments")
def api_episode_segments(job_id):
    """episode(다운로드 job_id)에 대응하는 소믈리에 처리 세그먼트 목록.

    manifest.jsonl에서 source_url이 일치하는 레코드를 순서대로 반환 —
    프론트에서 에피소드 행 클릭 시 펼쳐서 세그먼트별로 듣고 전사를
    바로 확인할 수 있게 함(2026-08-22)."""
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT episode_url FROM jobs WHERE job_id=%s", (job_id,))
            row = cur.fetchone()
            if not row:
                abort(404)
            episode_url = row["episode_url"]
            # 원본(다운로드 원본) 오디오 경로 — 세그먼트 재생 중 "원본에서 이
            # 구간이 실제로 어떻게 들리는지" 바로 대조해볼 수 있게 함(2026-08-23).
            cur.execute(
                "SELECT local_path FROM jobs WHERE episode_url=%s AND stage='download' "
                "AND local_path IS NOT NULL ORDER BY completed_at DESC LIMIT 1",
                (episode_url,),
            )
            dl_row = cur.fetchone()
    finally:
        conn.close()

    original_audio_url = None
    if dl_row and dl_row.get("local_path"):
        try:
            rel = Path(dl_row["local_path"]).relative_to(NAS_ROOT)
            original_audio_url = f"/audio/{rel}"
        except ValueError:
            pass

    segments = []
    for manifest_path in SOMMELIER_MANIFEST_PATHS:
        if not manifest_path.is_file():
            continue
        try:
            with open(manifest_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("source_url") != episode_url:
                        continue
                    audio_url = None
                    try:
                        rel = Path(rec["audio_path"]).relative_to(NAS_ROOT)
                        audio_url = f"/audio/{rel}"
                    except (ValueError, KeyError):
                        pass
                    segments.append({
                        "start_time": rec.get("start_time"),
                        "end_time": rec.get("end_time"),
                        "duration": rec.get("duration"),
                        "transcript": rec.get("transcript"),
                        "speaker_id": rec.get("speaker_id"),
                        "audio_url": audio_url,
                    })
        except OSError:
            continue

    segments.sort(key=lambda s: s["start_time"] or 0)
    return jsonify({"original_audio_url": original_audio_url, "segments": segments})


@app.route("/api/error_stats")
def api_error_stats():
    """다운로드 실패(failed/failed_permanent) job들을 error_map.py 기준
    카테고리 × 플랫폼으로 집계 — '에러 모니터링' 탭에서 사용. 상단 통계의
    '실패' 카드(status=failed만 집계)와 직접 비교할 수 있도록 failed/
    failed_permanent 건수를 따로도 내려준다."""
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COALESCE(c.platform,'unknown') AS platform, j.status, j.error
                FROM jobs j
                LEFT JOIN channels c ON j.channel_id = c.channel_id
                WHERE j.stage='download' AND j.status IN ('failed','failed_permanent')
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    platforms = sorted({r["platform"] or "unknown" for r in rows} | {"youtube", "podcast", "radio"})
    all_cats = list(DOWNLOAD_ERROR_CATEGORIES) + [UNKNOWN_CATEGORY]
    counts = {cat.code: {p: 0 for p in platforms} for cat in all_cats}
    failed_vs_perm = {cat.code: {"failed": 0, "failed_permanent": 0} for cat in all_cats}

    for r in rows:
        cat = classify_download_error(r["error"])
        p = r["platform"] or "unknown"
        counts.setdefault(cat.code, {pp: 0 for pp in platforms})
        counts[cat.code][p] = counts[cat.code].get(p, 0) + 1
        failed_vs_perm.setdefault(cat.code, {"failed": 0, "failed_permanent": 0})
        failed_vs_perm[cat.code][r["status"]] += 1

    categories = []
    for cat in all_cats:
        row_counts = counts.get(cat.code, {p: 0 for p in platforms})
        total = sum(row_counts.values())
        categories.append({
            "code": cat.code, "label": cat.label, "description": cat.description,
            "permanent": cat.permanent, "counts": row_counts, "total": total,
            "failed": failed_vs_perm.get(cat.code, {}).get("failed", 0),
            "failed_permanent": failed_vs_perm.get(cat.code, {}).get("failed_permanent", 0),
        })
    categories.sort(key=lambda c: c["total"], reverse=True)

    platform_totals = {p: sum(c["counts"].get(p, 0) for c in categories) for p in platforms}
    grand_total = sum(platform_totals.values())
    grand_failed = sum(c["failed"] for c in categories)
    grand_failed_permanent = sum(c["failed_permanent"] for c in categories)
    return jsonify({
        "platforms": platforms, "categories": categories,
        "platform_totals": platform_totals, "grand_total": grand_total,
        "grand_failed": grand_failed, "grand_failed_permanent": grand_failed_permanent,
    })


@app.route("/api/error_stats/<code>/retry", methods=["POST"])
def api_error_retry(code):
    """영구실패(failed_permanent)로 분류된 특정 에러 카테고리를 일괄
    failed(재시도 가능)로 되돌린다 — 예: 쿠키 인증 도입 후 연령제한
    에피소드들에 다시 기회를 줄 때 사용. permanent=False인 카테고리는
    애초에 failed_permanent가 될 수 없으므로 대상에서 제외."""
    cat = next((c for c in DOWNLOAD_ERROR_CATEGORIES if c.code == code), None)
    if not cat or not cat.permanent or not cat.patterns:
        abort(400)
    conn = _db()
    try:
        with conn.cursor() as cur:
            where = " OR ".join(["error LIKE %s"] * len(cat.patterns))
            params = [f"%{p}%" for p in cat.patterns]
            cur.execute(
                f"""UPDATE jobs SET status='failed'
                    WHERE stage='download' AND status='failed_permanent' AND ({where})""",
                params,
            )
            updated = cur.rowcount
        conn.commit()
    finally:
        conn.close()
    return jsonify({"code": code, "updated": updated})


@app.route("/api/keywords")
def api_keywords():
    """탐색 키워드 관리 탭용 — 키워드별 최근 3일 raw_hits/new_reg 합계.
    새로 등록해서 아직 한 번도 안 돈 키워드도 0으로 보여야 하므로 LEFT JOIN
    (2026-08-24, state_manager.list_discovery_keywords_with_recent_stats와
    동일 쿼리 — 모니터 컨테이너는 StateManager 클래스를 안 쓰고 직접 쿼리한다)."""
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT k.keyword_id, k.category, k.keyword, k.active,
                          COALESCE(SUM(s.raw_hits), 0) AS raw_hits_sum,
                          COALESCE(SUM(s.new_reg), 0) AS new_reg_sum,
                          MAX(s.checked_at) AS last_checked_at
                   FROM discovery_keywords k
                   LEFT JOIN keyword_stats s
                     ON s.category = k.category AND s.keyword = k.keyword
                     AND s.checked_at >= NOW() - INTERVAL 3 DAY
                   GROUP BY k.keyword_id, k.category, k.keyword, k.active
                   ORDER BY k.category, k.keyword_id"""
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    for r in rows:
        if r["last_checked_at"]:
            r["last_checked_at"] = r["last_checked_at"].isoformat()
    return jsonify({"keywords": rows})


@app.route("/api/keywords", methods=["POST"])
def api_keywords_add():
    data = request.get_json(silent=True) or {}
    category, keyword = (data.get("category") or "").strip(), (data.get("keyword") or "").strip()
    if not category or not keyword:
        abort(400)
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO discovery_keywords (category, keyword) VALUES (%s, %s) "
                "ON DUPLICATE KEY UPDATE active=1",
                (category, keyword),
            )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/keywords/<int:keyword_id>", methods=["PUT"])
def api_keywords_update(keyword_id):
    """고갈된 키워드를 새 문구로 교체 — 다음 사이클부터 바로 반영(재배포 불필요)."""
    data = request.get_json(silent=True) or {}
    new_keyword = (data.get("keyword") or "").strip()
    if not new_keyword:
        abort(400)
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE discovery_keywords SET keyword=%s WHERE keyword_id=%s",
                (new_keyword, keyword_id),
            )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/keywords/<int:keyword_id>/toggle", methods=["POST"])
def api_keywords_toggle(keyword_id):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE discovery_keywords SET active = 1-active WHERE keyword_id=%s",
                (keyword_id,),
            )
        conn.commit()
    finally:
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/monitoring/sommelier")
def api_monitoring_sommelier():
    """/monitoring 페이지 '소믈리에 > 상태' 구역 — 60초 주기 백그라운드 캐시를 그대로 반환.
    요청 시점 계산 없음(조합당 0.7~1.6초라 요청마다 하면 필터 버튼이 느려짐)."""
    with _sommelier_lock:
        data = _sommelier_cache.get("data")
        error = _sommelier_cache.get("error")
    if data is None:
        return jsonify({"ready": False, "error": error}), 503
    return jsonify({"ready": True, **data})


@app.route("/api/monitoring/sommelier/channels")
def api_monitoring_sommelier_channels():
    """소믈리에 '들어보기' 1단계 — platform으로 좁혀서 처리 완료 에피소드가
    1개 이상 있는 채널만 반환(전체 채널 3900+개를 한꺼번에 안 불러오도록,
    2026-08-28 "스크롤박스로 단계별 선택" 요청 반영)."""
    platform = request.args.get("platform")
    if platform not in ("radio", "podcast", "youtube"):
        abort(400)
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT c.channel_id, c.channel_name, COUNT(*) processed_cnt
                FROM channels c
                JOIN jobs dj ON dj.channel_id = c.channel_id AND dj.stage='download' AND dj.status='done'
                JOIN jobs pj ON pj.episode_url = dj.episode_url AND pj.stage='process' AND pj.status='done'
                WHERE c.platform=%s
                GROUP BY c.channel_id, c.channel_name
                ORDER BY processed_cnt DESC
            """, (platform,))
            return jsonify(cur.fetchall())
    finally:
        conn.close()


@app.route("/api/monitoring/sommelier/episodes")
def api_monitoring_sommelier_episodes():
    """소믈리에 '들어보기' 2단계 — 채널 하나를 골랐을 때 그 채널의 처리
    완료 에피소드만 반환."""
    channel_id = request.args.get("channel_id", type=int)
    if not channel_id:
        abort(400)
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT dj.job_id, dj.episode_url, pj.completed_at, pj.audio_duration_sec,
                       (SELECT COUNT(*) FROM segments s WHERE s.job_id=dj.job_id) seg_cnt
                FROM jobs dj
                JOIN jobs pj ON pj.episode_url = dj.episode_url AND pj.stage='process' AND pj.status='done'
                WHERE dj.channel_id=%s AND dj.stage='download'
                ORDER BY pj.completed_at DESC
            """, (channel_id,))
            rows = cur.fetchall()
            for r in rows:
                if r["completed_at"]:
                    r["completed_at"] = (r["completed_at"] + timedelta(hours=9)).strftime("%m/%d %H:%M")
                # 표시용 제목 — URL 마지막 경로 조각만 잘라 보여줌(전체 URL은 너무 김)
                r["title"] = r["episode_url"].rstrip("/").split("/")[-1].split("?")[0]
            return jsonify(rows)
    finally:
        conn.close()


@app.route("/api/monitoring/sommelier/segments/<int:job_id>")
def api_monitoring_sommelier_segments(job_id):
    """소믈리에 '들어보기' 3단계 — job_id(다운로드 기준) 하나의 세그먼트 전체를
    segments 테이블에서 직접 반환(기존 /api/episodes/<id>/segments는 manifest.jsonl을
    매 요청마다 순차 스캔해서 느림 — 여기는 DB 인덱스 조회라 수 ms 수준)."""
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT local_path FROM jobs WHERE job_id=%s AND stage='download'", (job_id,))
            dl_row = cur.fetchone()
            if not dl_row:
                abort(404)

            original_audio_url = None
            if dl_row.get("local_path"):
                try:
                    rel = Path(dl_row["local_path"]).relative_to(NAS_ROOT)
                    original_audio_url = f"/audio/{rel}"
                except ValueError:
                    pass

            cur.execute("""
                SELECT segment_id, seg_index, speaker_id, start_time, end_time, transcript,
                       audio_path, demucs_removed, sepreformer_applied, overlap_detected, language
                FROM segments WHERE job_id=%s ORDER BY start_time
            """, (job_id,))
            segments = []
            for s in cur.fetchall():
                audio_url = None
                try:
                    rel = Path(s["audio_path"]).relative_to(NAS_ROOT)
                    audio_url = f"/audio/{rel}"
                except (ValueError, KeyError):
                    pass
                segments.append({**s, "audio_url": audio_url})

            return jsonify({"original_audio_url": original_audio_url, "segments": segments})
    finally:
        conn.close()


# server_id 포맷: "h100-sommelier-{노드태그}-gpu{GPU인덱스}-{DAEMON_IDX}"
# (sommelier_process.py main()의 server_id 조립부 참고, 2026-08-27, 노드태그는
# 2026-09-30 추가 — node-a을 상시 기본/node-b를 요청 시로 나눠 쓰면서 두 노드가
# 동시에 뜰 수 있게 되어, GPU 인덱스만으로는 서로 다른 물리 노드의 데몬을
# 구분 못 하게 됨). 노드태그는 옵션 그룹으로 둬서 과거(2026-09-30 이전, 노드
# 구분 없던 시절) 기록된 구형 server 값도 계속 파싱되게 한다.
_DAEMON_SERVER_RE = re.compile(r"^(h\d+)-sommelier-(?:([a-zA-Z0-9]+)-)?gpu(\d+)-(\d+)$")


def _node_label(node_tag: str | None) -> str:
    """"w18" → "gpu-node-a" 등, 노드태그를 화면용 실제 노드명으로 펼친다.
    노드태그가 없으면(2026-09-30 이전 구형 server 값) "노드 미상"으로 표시 —
    당시엔 node-a/19 동시 운영이 없었으니 실질적으로는 node-b였다."""
    if not node_tag:
        return "노드 미상"
    m = re.match(r"^w(\d+)$", node_tag)
    if m:
        return f"gpu-node{m.group(1)}"
    return node_tag

# 하드 종료(30분, sommelier_process.py의 STALL_TIMEOUT_SEC)보다 훨씬 일찍
# 화면에 경고를 띄우기 위한 임계값 — 5분간 heartbeat 없으면 빨강.
_DAEMON_STALE_SEC = 300

# 유휴(현재 처리 중인 job 없음) 유예시간(2026-09-02) — sommelier_daemon.sbatch
# 기본 POLL_INTERVAL=30초의 3배. 이 안이면 "배치 하나 끝내고 다음 폴링
# 기다리는 정상적인 찰나"로 보고 초록 유지, 넘으면(폴링을 몇 번 놓쳤다는
# 뜻) 그때부터 빨강 — 사용자 피드백: 처음엔 유휴=바로 빨강으로 했다가
# "너무 자주 빨간색"이라 유예시간을 두는 걸로 변경.
_DAEMON_IDLE_GRACE_SEC = 90


def _fmt_duration_kr(sec) -> str:
    """정수 초 → "1h23m" / "8m" 같은 짧은 한글 카드용 표기. sec이 없으면 '—'."""
    if sec is None:
        return "—"
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m = rem // 60
    if h:
        return f"{h}h{m}m"
    if m:
        return f"{m}m"
    return f"{sec}초"


@app.route("/api/monitoring/sommelier/daemons")
def api_monitoring_sommelier_daemons():
    """소믈리에 '데몬 상태' 탭 — 서버(노드) > GPU > 데몬 계층. status는
    green(정상 처리 중)/stall(정지 의심)/idle(유휴) 중 하나 — 색 매핑은
    프론트(CSS)에서 결정(2026-09-02 기준 stall=노랑, idle=빨강, green=초록;
    "유휴가 더 눈에 띄어야 한다"는 사용자 피드백 반영. 화면에 실제 표시되는
    색과 이 status 이름이 다를 수 있음에 주의 — status는 의미로만 짓는다).

    workers.last_heartbeat는 2026-09-02부터 _run_sommelier()가 자식 프로세스의
    실제 출력 활동이 있을 때만 갱신하므로(맹목적 타이머 아님), "프로세스는
    살아있는데 멈춤" 상태를 정확히 반영한다 — sommelier_process.py의
    STALL_TIMEOUT_SEC(30분) 자동복구가 실제로 걸리기 전에 여기서 먼저 stall로
    보인다.

    idle(현재 처리 중인 job 없음)인 데몬은 "최근에 heartbeat가 있었는지"만
    보고 유휴로 표시 — stall과 구분되는 별개 상태(그냥 할 일이 없어 쉬는 중일
    수도, 데몬 자체가 죽었을 수도 있어 사용자 요청으로 stall보다 더 눈에
    띄는 색을 씀).
    """
    conn = _db()
    try:
        with conn.cursor() as cur:
            # 최근 1일 내 heartbeat가 있었던 서버 전체 — NUM_DAEMONS 등을
            # 하드코딩하지 않고 실제 배포 상태 그대로 그리드를 구성한다.
            cur.execute("""
                SELECT server, MAX(last_heartbeat) AS last_heartbeat,
                       TIMESTAMPDIFF(SECOND, MAX(last_heartbeat), NOW()) AS age_sec
                FROM workers
                WHERE server LIKE 'h%%-sommelier-%%'
                  AND last_heartbeat > NOW() - INTERVAL 1 DAY
                GROUP BY server
            """)
            all_servers = {r["server"]: r for r in cur.fetchall()}

            # 지금 실제로 '처리 중'(jobs.status=running)인 job과 그 heartbeat 나이,
            # 그리고 이 job을 얼마나 오래 처리 중인지(processing_sec, 카드에
            # "처리중 Xm" 표시용, 2026-09-02 추가).
            #
            # 버그 수정(2026-09-02, 실측 확인): claim_unprocessed_downloads()가
            # 새로 만드는 stage='process' 행은 **새로운 job_id**를 받는데,
            # sommelier_process.py 전체가 "job_id"로 부르며 돌려쓰는 값은
            # download 단계의 job_id다(_run_sommelier()의 heartbeat도 이 값으로
            # 기록됨) — 그래서 `j.job_id = w.job_id`로 바로 조인하면 process
            # 단계 job_id와 워커가 기록한 download job_id가 서로 달라 영원히
            # 안 맞았다(실측: active 쿼리가 늘 0건 반환 → 모든 데몬이 빨강으로
            # 잘못 표시됨). 두 단계 row가 공유하는 episode_url로 다리를 놓아서
            # 고쳤다. ORDER BY로 같은 server에 오래된 고아 'running' 행(그레이스풀
            # 실패 등으로 갇힌 것, 실측상 최대 5일 전 것도 있었음)이 섞여 있어도
            # 가장 최신 heartbeat가 우선하게 함.
            cur.execute("""
                SELECT pj.server, pj.job_id, pj.episode_url, pj.started_at,
                       TIMESTAMPDIFF(SECOND, w.last_heartbeat, NOW()) AS age_sec,
                       TIMESTAMPDIFF(SECOND, pj.started_at, NOW()) AS processing_sec
                FROM jobs pj
                JOIN jobs dj ON dj.episode_url = pj.episode_url AND dj.stage = 'download'
                JOIN workers w ON w.job_id = dj.job_id AND w.stage = 'process'
                WHERE pj.stage='process' AND pj.status='running'
                ORDER BY w.last_heartbeat ASC
            """)
            active = {r["server"]: r for r in cur.fetchall()}

            # 서버별 마지막 완료 시각(jobs.status='done', 2026-09-02 추가) —
            # 카드에 "마지막 완료 HH:MM" 표시용. KST(+9h) 변환은 아래 Python
            # 쪽에서 다른 엔드포인트(api_monitoring_sommelier_episodes 등)와
            # 동일한 방식으로 처리.
            #
            # 버그 수정(2026-09-02, 실측 확인): 기간 제한이 없어서 예전에(과거
            # 6개/GPU 운영 시절, 혹은 오늘 밤 테스트가 남긴 gpu7-0 등) 단 한
            # 번이라도 완료된 적 있는 서버 값이 전부 영구히 카드로 남아있었다
            # ("GPU0/6에 6개, GPU7에 데몬0" 증상, "초록인데 마지막완료가 몇
            # 시간 전"인 증상 둘 다 이게 원인). 1일 제한을 걸고, 아래
            # daemons 조립 루프에서도 last_completed만으로는 새 서버를
            # 추가하지 않도록(all_servers/active에 이미 있는 서버의 "참고
            # 정보"로만 쓰도록) 고쳤다.
            cur.execute("""
                SELECT server, MAX(completed_at) AS last_completed
                FROM jobs
                WHERE stage='process' AND status='done'
                  AND server LIKE 'h%%-sommelier-%%'
                  AND completed_at > NOW() - INTERVAL 1 DAY
                GROUP BY server
            """)
            last_completed = {r["server"]: r["last_completed"] for r in cur.fetchall()}

        daemons = []
        for server in set(all_servers) | set(active):
            m = _DAEMON_SERVER_RE.match(server)
            if not m:
                continue
            host, node_tag, gpu, idx = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
            node_label = _node_label(node_tag)
            a = active.get(server)
            lc = last_completed.get(server)
            last_completed_str = (lc + timedelta(hours=9)).strftime("%H:%M") if lc else None
            if a:
                age = a["age_sec"]
                # status 값은 색상 이름이 아니라 의미로 짓는다("stall") — 실제
                # 표시 색(노랑/빨강 등)은 프론트 CSS에서만 결정, 2026-09-02
                # 사용자 피드백으로 유휴=빨강/정지의심=노랑으로 바뀌면서 상태값을
                # 색이름(red)으로 두면 코드가 헷갈리게 됨.
                if age is None or age > _DAEMON_STALE_SEC:
                    status = "stall"
                    # "처리중"이라고 하면 계속 진행 중인 것처럼 오해할 수 있어
                    # "마지막 처리"로 — 숫자는 여전히 마지막 로그 활동 경과시간.
                    status_line = f"마지막 처리 {_fmt_duration_kr(age)}"
                else:
                    status = "green"
                    # "처리중" 옆 숫자는 총 처리시간이 아니라 마지막 로그 활동
                    # (heartbeat)으로부터 경과 시간 — 워치독이 실제로 보는 신호와
                    # 동일하게 맞춤(2026-09-02). "얼마나 오래 걸렸나"보다 "최근에
                    # 살아있다는 신호가 있었나"가 더 유용한 정보.
                    status_line = f"처리중 {_fmt_duration_kr(age)}"
                info = {"job_id": a["job_id"], "episode_url": a["episode_url"], "age_sec": age,
                        "processing_sec": a["processing_sec"]}
            else:
                idle_age = all_servers.get(server, {}).get("age_sec")
                if idle_age is not None and idle_age <= _DAEMON_IDLE_GRACE_SEC:
                    # 유예시간 이내 — 배치 하나 끝내고 다음 폴링 기다리는
                    # 정상적인 찰나로 보고 초록 유지(2026-09-02, 유휴=바로
                    # 빨강이면 너무 자주 빨갛다는 피드백으로 변경).
                    status = "green"
                    status_line = f"대기 중 {_fmt_duration_kr(idle_age)}"
                else:
                    status = "idle"
                    status_line = f"{_fmt_duration_kr(idle_age)} 무소식" if idle_age is not None else "무소식"
                info = {"age_sec": idle_age}
            daemons.append({"server": server, "host": host, "node": node_label, "gpu": gpu,
                             "daemon_idx": idx, "status": status, "status_line": status_line,
                             "last_completed": last_completed_str, **info})

        daemons.sort(key=lambda d: (d["node"], d["gpu"], d["daemon_idx"]))
        return jsonify({"daemons": daemons})
    finally:
        conn.close()


@app.route("/api/monitoring/snapshot")
def api_monitoring_snapshot():
    """/monitoring 페이지의 '상태 > 스냅샷' 구역 — 수집시간/채널수/에피소드수를
    전체 누적·당일·플랫폼별로 한 번에 내려준다."""
    conn = _db()
    try:
        with conn.cursor() as cur:
            # channels 조인이 안 되는(주로 j.channel_id가 NULL인) job은 어느
            # 채널인지 알 수 없지만, episode_url로 플랫폼(유튜브 여부)만은
            # 확정할 수 있다(실측 2026-08-24 — 80건 전부 channel_id NULL +
            # youtube.com/youtu.be URL). channels/jobs 테이블은 건드리지 않고
            # 조회 시점에만 폴백으로 채워준다.
            cur.execute(
                """SELECT COALESCE(c.platform,
                              CASE WHEN j.episode_url LIKE %s OR j.episode_url LIKE %s
                                   THEN 'youtube' ELSE 'unknown' END) AS platform,
                          COUNT(*) AS n, COALESCE(SUM(j.duration_sec), 0) AS sec
                   FROM jobs j
                   LEFT JOIN channels c ON j.channel_id = c.channel_id
                   WHERE j.stage='download' AND j.status='done'
                   GROUP BY 1""",
                ("%youtube.com%", "%youtu.be%"),
            )
            done_total_rows = cur.fetchall()
            cur.execute(
                """SELECT COALESCE(c.platform,
                              CASE WHEN j.episode_url LIKE %s OR j.episode_url LIKE %s
                                   THEN 'youtube' ELSE 'unknown' END) AS platform,
                          COUNT(*) AS n, COALESCE(SUM(j.duration_sec), 0) AS sec
                   FROM jobs j
                   LEFT JOIN channels c ON j.channel_id = c.channel_id
                   WHERE j.stage='download' AND j.status='done'
                     AND DATE(CONVERT_TZ(j.completed_at,'+00:00','+09:00'))
                         = DATE(CONVERT_TZ(NOW(),'+00:00','+09:00'))
                   GROUP BY 1""",
                ("%youtube.com%", "%youtu.be%"),
            )
            done_today_rows = cur.fetchall()

            cur.execute(
                "SELECT COALESCE(platform,'unknown') AS platform, COUNT(*) AS n "
                "FROM channels GROUP BY platform"
            )
            channels_total_rows = cur.fetchall()
            cur.execute(
                """SELECT COALESCE(platform,'unknown') AS platform, COUNT(*) AS n
                   FROM channels
                   WHERE DATE(CONVERT_TZ(created_at,'+00:00','+09:00'))
                       = DATE(CONVERT_TZ(NOW(),'+00:00','+09:00'))
                   GROUP BY platform"""
            )
            channels_new_today_rows = cur.fetchall()
            cur.execute("SELECT COUNT(*) n FROM channels WHERE status='blocked'")
            channels_blocked = cur.fetchone()["n"]

            cur.execute(
                "SELECT COUNT(*) n FROM jobs WHERE stage='download' "
                "AND status IN ('failed','failed_permanent')"
            )
            episodes_failed = cur.fetchone()["n"]
            cur.execute(
                "SELECT COUNT(*) n FROM jobs WHERE stage='download' "
                "AND status IN ('failed','failed_permanent') "
                "AND DATE(CONVERT_TZ(completed_at,'+00:00','+09:00')) "
                "    = DATE(CONVERT_TZ(NOW(),'+00:00','+09:00'))"
            )
            episodes_failed_today = cur.fetchone()["n"]

            # 헬스체크 — 마지막 다운로드 완료(성공/실패 불문) 시각
            cur.execute(
                "SELECT MAX(completed_at) AS last_at FROM jobs "
                "WHERE stage='download' AND status IN ('done','failed','failed_permanent')"
            )
            last_activity_at = cur.fetchone()["last_at"]

            # NAS 용량 — du -sb로 NAS_ROOT를 직접 스캔하지 않고, Crawler/소믈리에가
            # 다운로드·처리 시점에 이미 기록해둔 file_size_bytes를 DB에서 SUM한다
            # (jobs.file_size_bytes: raw_source, segments.file_size_bytes: dataset).
            cur.execute(
                "SELECT COALESCE(SUM(file_size_bytes), 0) AS b FROM jobs "
                "WHERE stage='download' AND status='done'"
            )
            raw_bytes = cur.fetchone()["b"]
            cur.execute("SELECT COALESCE(SUM(file_size_bytes), 0) AS b FROM segments")
            processed_bytes = cur.fetchone()["b"]
    finally:
        conn.close()

    def platform_counts(rows):
        return {r["platform"]: int(r["n"]) for r in rows}

    def platform_hours(rows):
        return {r["platform"]: round(float(r["sec"]) / 3600, 1) for r in rows}

    def success_rate(done, failed):
        total = done + failed
        return round(done / total * 100, 1) if total else None

    episodes_done = sum(int(r["n"]) for r in done_total_rows)
    episodes_done_today = sum(int(r["n"]) for r in done_today_rows)

    if last_activity_at is None:
        seconds_since = None
        crawler_ok = False
    else:
        seconds_since = int((datetime.now() - last_activity_at).total_seconds())
        crawler_ok = seconds_since <= CRAWLER_HEALTH_STALE_SEC

    return jsonify({
        "hours": {
            "total": round(sum(float(r["sec"]) for r in done_total_rows) / 3600, 1),
            "today": round(sum(float(r["sec"]) for r in done_today_rows) / 3600, 1),
            "platform_total": platform_hours(done_total_rows),
            "platform_today": platform_hours(done_today_rows),
        },
        "channels": {
            "total": sum(int(r["n"]) for r in channels_total_rows),
            "blocked": channels_blocked,
            "new_today": sum(int(r["n"]) for r in channels_new_today_rows),
            "platform_total": platform_counts(channels_total_rows),
            "platform_new_today": platform_counts(channels_new_today_rows),
        },
        "episodes": {
            "done": episodes_done,
            "failed": episodes_failed,
            "success_rate": success_rate(episodes_done, episodes_failed),
            "done_today": episodes_done_today,
            "failed_today": episodes_failed_today,
            "success_rate_today": success_rate(episodes_done_today, episodes_failed_today),
            "platform_total": platform_counts(done_total_rows),
            "platform_today": platform_counts(done_today_rows),
        },
        "nas": {
            "used_gb": round((float(raw_bytes) + float(processed_bytes)) / 1024 ** 3, 1),
            "limit_gb": NAS_HARD_LIMIT_GB,
        },
        "health": {
            "crawler": {
                "ok": crawler_ok,
                "last_activity_at": last_activity_at.isoformat() if last_activity_at else None,
                "seconds_since": seconds_since,
                "stale_threshold_sec": CRAWLER_HEALTH_STALE_SEC,
            },
        },
    })


@app.route("/api/monitoring/daily")
def api_monitoring_daily():
    """/monitoring 페이지의 '상태 > 추세' 구역 — 최근 N일(KST 기준, 기본 14일)
    일별·플랫폼별 완료 수집시간."""
    days = min(max(request.args.get("days", 14, type=int), 1), 90)
    conn = _db()
    try:
        with conn.cursor() as cur:
            # KST 날짜 경계가 UTC와 최대 9시간 어긋나므로, 대상 일수보다 하루
            # 더 넓게 UTC 구간을 잡아 경계에 걸친 행이 누락되지 않게 한다.
            cur.execute(
                """SELECT DATE(CONVERT_TZ(j.completed_at,'+00:00','+09:00')) AS day,
                          COALESCE(c.platform, 'unknown') AS platform,
                          COALESCE(SUM(j.duration_sec), 0) AS sec
                   FROM jobs j
                   LEFT JOIN channels c ON j.channel_id = c.channel_id
                   WHERE j.stage='download' AND j.status='done'
                     AND j.completed_at >= NOW() - INTERVAL %s DAY
                   GROUP BY day, platform""",
                (days + 1,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    today_kst = (datetime.now() + timedelta(hours=9)).date()
    by_day = {}
    for i in range(days):
        d = today_kst - timedelta(days=days - 1 - i)
        by_day[d] = {"date": d.strftime("%m/%d"), "today": d == today_kst,
                     "youtube": 0.0, "podcast": 0.0, "radio": 0.0}
    for r in rows:
        d = r["day"]
        plat = r["platform"]
        if d not in by_day or plat not in ("youtube", "podcast", "radio"):
            continue
        by_day[d][plat] = round(by_day[d][plat] + float(r["sec"]) / 3600, 1)

    return jsonify({"days": [by_day[d] for d in sorted(by_day)]})


# 키워드별 stat 기준 사이클 수 — 날짜가 아니라 "사이클 수"로 잡는다. 사이클 주기가
# 일정하지 않아(하루에 몇 번 도는지 들쭉날쭉) 날짜 기준으로 자르면 키워드마다
# 표본 크기가 달라져 신규율 비교가 불공정해진다(2026-08-24 논의).
KEYWORD_STAT_CYCLES = 20
# "최근 급감" 판정용 — 마지막 N사이클을 그 이전과 갈라서 비교한다.
KEYWORD_STAT_RECENT_CYCLES = 5


@app.route("/api/monitoring/keywords")
def api_monitoring_keywords():
    """/monitoring '키워드별 stat' 탭 — 최근 N사이클의 키워드별 검색/신규 추이.

    youtube는 discovery_keywords의 (카테고리, 키워드) 하나가 검색 1회지만,
    apple_podcast/apple_chart는 키워드가 아니라 **카테고리**로 검색하고 카테고리에
    '/'가 있으면 쪼개서 각각 검색한다(예: '과학/기술' → '과학', '기술'). 그래서
    podcast 쪽은 카테고리 단위로 apple_podcast 전 파트 + apple_chart를 합산해서
    내려준다 — 파트별로 내려주면서 카테고리 단위인 chart를 파트마다 더하면
    차트 실적이 중복 계산된다.
    """
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT cycle_id FROM keyword_stats WHERE cycle_id IS NOT NULL "
                "ORDER BY cycle_id DESC LIMIT %s",
                (KEYWORD_STAT_CYCLES,),
            )
            cycle_ids = [r["cycle_id"] for r in cur.fetchall()][::-1]

            cur.execute(
                "SELECT keyword_id, category, keyword, active FROM discovery_keywords "
                "ORDER BY category, keyword_id"
            )
            keyword_rows = list(cur.fetchall())

            stat_rows = []
            if cycle_ids:
                placeholders = ",".join(["%s"] * len(cycle_ids))
                cur.execute(
                    f"""SELECT cycle_id, source, category, keyword,
                               raw_hits, new_reg
                        FROM keyword_stats
                        WHERE cycle_id IN ({placeholders})""",
                    cycle_ids,
                )
                stat_rows = list(cur.fetchall())
    finally:
        conn.close()

    n = len(cycle_ids)
    idx_of = {cid: i for i, cid in enumerate(cycle_ids)}

    # (source, category, keyword) → 사이클별 배열
    series: dict[tuple, dict[str, list]] = {}
    for r in stat_rows:
        key = (r["source"], r["category"], r["keyword"])
        s = series.setdefault(key, {"raw": [0] * n, "new": [0] * n})
        i = idx_of[r["cycle_id"]]
        s["raw"][i] += int(r["raw_hits"] or 0)
        s["new"][i] += int(r["new_reg"] or 0)

    youtube = []
    for k in keyword_rows:
        s = series.get(("youtube", k["category"], k["keyword"]))
        youtube.append({
            "keyword_id": k["keyword_id"],
            "category": k["category"],
            "keyword": k["keyword"],
            "active": bool(k["active"]),
            "raw": s["raw"] if s else [0] * n,
            "new": s["new"] if s else [0] * n,
        })

    # podcast — 활성 키워드가 있는 카테고리 기준(크롤러의 apple 탐색 대상과 동일)
    categories = sorted({k["category"] for k in keyword_rows if k["active"]})
    podcast = []
    for cat in categories:
        raw = [0] * n
        new = [0] * n
        parts = cat.split("/")
        for part in parts:
            s = series.get(("apple_podcast", cat, part))
            if not s:
                continue
            for i in range(n):
                raw[i] += s["raw"][i]
                new[i] += s["new"][i]
        chart_ids = sorted({
            key[2] for key in series if key[0] == "apple_chart" and key[1] == cat
        })
        for chart_id in chart_ids:
            s = series[("apple_chart", cat, chart_id)]
            for i in range(n):
                raw[i] += s["raw"][i]
                new[i] += s["new"][i]
        podcast.append({
            "category": cat,
            "parts": parts,
            "chart_ids": chart_ids,
            "raw": raw,
            "new": new,
        })

    return jsonify({
        "cycle_ids": cycle_ids,
        "cycles": n,
        "recent_cycles": KEYWORD_STAT_RECENT_CYCLES,
        "youtube": youtube,
        "podcast": podcast,
    })


# .flac가 파이썬 mimetypes 내장 표에 없어(컨테이너에 /etc/mime.types도 없음,
# 실측 2026-08-28) send_file이 Content-Type을 application/octet-stream으로
# 잘못 잡음 — 브라우저 <audio>가 그 타입은 재생 가능한 소리로 인식을 안 해서
# 컨트롤이 눌러도 반응 없는(재생 비활성화된) 것처럼 보였음. 세그먼트 산출물이
# 전부 flac이라(LLD 스토리지 레이아웃) 등록해두면 send_file이 알아서 맞게 씀.
mimetypes.add_type("audio/flac", ".flac")


@app.route("/audio/<path:filepath>")
def serve_audio(filepath):
    target = (NAS_ROOT / filepath).resolve()
    try:
        target.relative_to(NAS_ROOT.resolve())
    except ValueError:
        abort(403)
    if not target.is_file():
        abort(404)
    return send_file(target)


# ── HTML ──────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/monitoring")
def monitoring():
    return render_template_string(MONITORING_HTML)


HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Crawl Speech Monitor</title>
  <style>
    :root {
      --bg:#0f1117; --surface:#1a1d27; --border:#2d3148;
      --text:#e2e8f0; --muted:#718096;
      --green:#48bb78; --yellow:#ecc94b; --red:#fc8181; --blue:#63b3ed;
      --tier1:#68d391; --tier2:#f6ad55; --tier9:#fc8181; --tier10:#a78bfa; --tier99:#718096;
    }
    *{box-sizing:border-box;margin:0;padding:0}
    body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px}

    /* ── header ── */
    header{background:var(--surface);border-bottom:1px solid var(--border);
           padding:12px 24px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
    header h1{font-size:15px;font-weight:700;white-space:nowrap}
    .stat{background:var(--bg);border:1px solid var(--border);border-radius:8px;
          padding:8px 14px;min-width:110px;cursor:help}
    .stat .lbl{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;
               border-bottom:1px dotted var(--muted);display:inline-block}
    .stat .val{font-size:20px;font-weight:700;margin-top:2px}
    .nas-wrap{width:220px;flex:0 0 auto}
    .platform-row{display:flex;gap:16px;padding:0 24px 12px;background:var(--surface);
                  border-bottom:1px solid var(--border)}
    .platform-row .stat{flex:1}
    .nas-lbl{font-size:11px;color:var(--muted);margin-bottom:4px}
    .nas-track{height:8px;background:var(--border);border-radius:4px;overflow:hidden}
    .nas-fill{height:100%;background:var(--green);border-radius:4px;transition:width .5s}
    .nas-fill.warn{background:var(--yellow)} .nas-fill.danger{background:var(--red)}
    .ts{font-size:11px;color:var(--muted);white-space:nowrap}
    .refresh-btn{background:none;border:1px solid var(--border);border-radius:6px;
                 color:var(--text);font-size:18px;width:32px;height:32px;cursor:pointer;
                 display:flex;align-items:center;justify-content:center;
                 transition:background .15s;margin-left:auto;flex-shrink:0}
    .refresh-btn:hover{background:var(--surface)}
    @keyframes spin{to{transform:rotate(360deg)}}
    .spinning{animation:spin .7s linear infinite;display:inline-block}

    /* ── filters ── */
    .ch-tabs{display:flex;gap:4px;border-bottom:1px solid var(--border);margin-bottom:14px}
    .filters{display:flex;align-items:center;gap:10px;margin-bottom:14px;flex-wrap:wrap}
    .filters label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}
    .filters select{background:var(--surface);color:var(--text);border:1px solid var(--border);
                     border-radius:6px;padding:6px 10px;font-size:13px;cursor:pointer}
    .filters select:hover{background:var(--bg)}
    .filter-count{font-size:12px;color:var(--muted);margin-left:auto}

    /* ── table ── */
    main{padding:16px 24px}
    table{width:100%;border-collapse:collapse}
    th{text-align:left;padding:8px 12px;font-size:11px;text-transform:uppercase;
       letter-spacing:.5px;color:var(--muted);border-bottom:1px solid var(--border);
       position:sticky;top:0;background:var(--bg)}
    table>thead th[data-sort]{cursor:pointer;user-select:none}
    table>thead th[data-sort]:hover{color:var(--text)}
    table>thead th[data-sort].sort-asc::after{content:" ▲"}
    table>thead th[data-sort].sort-desc::after{content:" ▼"}
    tr.ch{cursor:pointer;border-bottom:1px solid var(--border);transition:background .1s}
    tr.ch:hover{background:var(--surface)}
    td{padding:10px 12px;vertical-align:middle}
    .badge{display:inline-block;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:700}
    .t1{background:rgba(104,211,145,.15);color:var(--tier1)}
    .t2{background:rgba(246,173,85,.15);color:var(--tier2)}
    .t9{background:rgba(252,129,129,.15);color:var(--tier9)}
    .t10{background:rgba(167,139,250,.15);color:var(--tier10)}
    .t99{background:rgba(113,128,150,.2);color:var(--tier99)}
    .platform-youtube{background:rgba(252,129,129,.15);color:#fc8181}
    .platform-podcast{background:rgba(214,158,252,.15);color:#d69efc}
    .platform-radio{background:rgba(104,211,145,.15);color:#68d391}
    .dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:5px}
    .d-active{background:var(--green)} .d-wait{background:var(--yellow)}
    .d-sat{background:var(--muted)} .d-err{background:var(--red)}
    .d-quar{background:var(--tier10)}
    .cd{font-size:12px;color:var(--muted)} .ready{color:var(--green);font-weight:600}

    /* ── episode panel ── */
    tr.ep-row td{padding:0}
    .ep-inner{background:var(--surface);border-top:1px solid var(--border);padding:12px 20px}
    .ep-tabs{display:flex;gap:4px;align-items:center;border-bottom:1px solid var(--border)}
    .proc-filter{margin-left:auto;font-size:12px;color:var(--muted);display:flex;
                 align-items:center;gap:5px;cursor:pointer;padding-right:4px}
    .ep-tab{background:none;border:none;padding:6px 14px;font-size:12px;color:var(--muted);
            cursor:pointer;border-bottom:2px solid transparent}
    .ep-tab.active{color:var(--text);border-bottom-color:var(--blue);font-weight:600}
    .ep-tab-content.hidden{display:none}
    .ep-tbl{width:100%;border-collapse:collapse;margin-top:6px}
    .ep-tbl th{font-size:11px;color:var(--muted);text-transform:uppercase;
               padding:4px 8px;background:transparent;position:static}
    .ep-tbl td{padding:6px 8px;border-bottom:1px solid var(--border);font-size:12px}
    .s-done{color:var(--green)} .s-fail{color:var(--red)} .s-run{color:var(--blue)}
    /* 처리(소믈리에) 상태 — 다운로드 상태(초록/빨강/파랑)와 구분하려고
       보라 계열(purple) 사용, tier10 배지랑 같은 톤 재사용. */
    .proc-done{color:#a78bfa;font-size:11px} .proc-run{color:var(--blue);font-size:11px}
    .proc-fail{color:var(--red);font-size:11px} .proc-none{color:var(--muted);font-size:11px}
    .ep-row-clickable{cursor:pointer} .ep-row-clickable:hover{background:var(--surface)}
    .seg-row.hidden{display:none}
    .seg-tbl{width:100%;border-collapse:collapse;margin:6px 0 10px;background:var(--bg);
             border-radius:6px;overflow:hidden}
    .seg-tbl th{font-size:10px;color:var(--muted);text-transform:uppercase;padding:4px 8px}
    .seg-tbl td{padding:5px 8px;border-bottom:1px solid var(--border);font-size:12px}
    .seg-tbl audio{width:220px;height:28px}
    .seg-seek{color:var(--blue);text-decoration:underline;cursor:pointer}
    audio{width:360px;height:32px}
    .err-tip{font-size:11px;color:var(--red);max-width:280px;
             overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:help}
    .hidden{display:none}
    .spin{color:var(--muted);padding:8px}
    .perm-yes{color:var(--red);font-weight:600} .perm-no{color:var(--green);font-weight:600}
    .retry-btn{background:none;border:1px solid var(--border);border-radius:6px;color:var(--text);
               font-size:12px;padding:4px 10px;cursor:pointer}
    .retry-btn:hover{background:var(--surface);border-color:var(--blue)}
    .retry-btn:disabled{opacity:.5;cursor:default}
    #error-table td,#error-table th{white-space:nowrap}
    #error-table td:nth-child(2){white-space:normal;max-width:360px;color:var(--muted);font-size:12px}
    tr.total-row{font-weight:700;border-top:2px solid var(--border)}
  </style>
</head>
<body>
<header>
  <h1>🎙 Crawl Speech Monitor</h1>
  <div class="stat" title="DB에 등록된 전체 채널 수 (활성+차단 모두 포함)"><div class="lbl">전체 채널</div><div class="val" id="v-ch">—</div></div>
  <div class="stat" title="다운로드가 성공적으로 완료된 에피소드 총 개수"><div class="lbl">완료 에피소드</div><div class="val" id="v-done" style="color:var(--green)">—</div></div>
  <div class="stat" title="다운로드 실패 에피소드 수 — failed(재시도 대상) + failed_permanent(영구실패) 합산. 에러 유형별 상세는 '에러 모니터링' 탭 참고"><div class="lbl">실패</div><div class="val" id="v-fail" style="color:var(--red)">—</div></div>
  <div class="stat" title="완료 / (완료+실패) 비율"><div class="lbl">성공률</div><div class="val" id="v-rate">—</div></div>
  <div class="stat" title="사람이 확인해야 할 채널 수 — status=blocked(과거 방식으로 자동 차단, 수동 해제 필요) 또는 tier=9(다운로드 호스트 장애로 격리, 월간 자동 재시도) 또는 tier=10(채널 접근 자체 실패로 격리, 3개월 자동 재시도) 또는 fail_count>3인 채널만 집계. 수집목표 도달(saturated)은 정상 종료라 더 이상 포함 안 됨"><div class="lbl">주의 채널</div><div class="val" id="v-attn" style="color:var(--yellow)">—</div></div>
  <div class="stat" id="stat-today" title="오늘 00:00(KST) 이후 완료된 에피소드 수와 그 총 재생시간"><div class="lbl">오늘 수집</div><div class="val" id="v-today" style="font-size:16px">—</div></div>
  <div class="stat" title="다운로드된 원본 오디오의 실제 재생시간 합 (jobs.duration_sec SUM, 다운로드 시점에 측정해 저장한 값)"><div class="lbl">Raw 총 시간</div><div class="val" id="v-raw">—</div></div>
  <div class="nas-wrap">
    <div class="nas-lbl" id="nas-lbl">NAS —</div>
    <div class="nas-track"><div class="nas-fill" id="nas-fill" style="width:0%"></div></div>
  </div>
  <div class="ts" id="ts">—</div>
  <button class="refresh-btn" id="refresh-btn" onclick="manualRefresh()" title="새로고침">↻</button>
</header>
<div class="platform-row">
  <div class="stat" title="플랫폼(youtube/podcast/radio)별 등록 채널 수와 비율"><div class="lbl">플랫폼별 채널 수</div>
    <div id="v-platform-ch" style="font-size:12px;font-weight:600;margin-top:4px;line-height:1.7">—</div></div>
  <div class="stat" title="플랫폼별 완료된 에피소드 개수와 비율"><div class="lbl">플랫폼별 에피소드 수</div>
    <div id="v-platform-ep" style="font-size:12px;font-weight:600;margin-top:4px;line-height:1.7">—</div></div>
  <div class="stat" title="플랫폼별 원본 재생시간 합과 비율"><div class="lbl">플랫폼별 에피소드 시간</div>
    <div id="v-platform-hr" style="font-size:12px;font-weight:600;margin-top:4px;line-height:1.7">—</div></div>
</div>
<main>
  <div class="ch-tabs">
    <button class="ep-tab active" id="ct-active" data-ch-tab="active">수집됨 (—)</button>
    <button class="ep-tab" id="ct-tier9" data-ch-tab="tier9" title="tier=9 — 다운로드 호스트 장애로 추정되는 연속 영구실패로 자동 격리됨. active 상태를 유지한 채 1개월 주기로만 자동 재시도하고, 성공하면 자동으로 정상 tier/주기로 복구됩니다">티어9 (—)</button>
    <button class="ep-tab" id="ct-tier10" data-ch-tab="tier10" title="tier=10 — 채널 접근(에피소드 목록 조회) 자체가 연속 실패해 자동 격리됨. active 상태를 유지한 채 3개월 주기로만 자동 재시도하고, 성공하면 자동으로 정상 tier/주기로 복구됩니다">티어10 (—)</button>
    <button class="ep-tab" id="ct-blocked" data-ch-tab="blocked" title="status=blocked — tier=99(플랫폼이 확정적으로 알려준 사유로 영구 삭제 확인됨, 자동 재시도 없음) 또는 과거 방식(2026-08-22 이전 자동 차단, 이후로는 새로 발생하지 않음). 둘 다 사람이 수동으로 확인/해제해야 재개">차단 (—)</button>
    <button class="ep-tab" id="ct-errors" data-ch-tab="errors">에러 모니터링</button>
    <button class="ep-tab" id="ct-keywords" data-ch-tab="keywords">키워드 관리</button>
  </div>
  <div class="filters" id="filters-bar">
    <label>플랫폼</label>
    <select id="f-platform"><option value="">전체</option></select>
    <label>티어</label>
    <select id="f-tier"><option value="">전체</option></select>
    <label>카테고리</label>
    <select id="f-category"><option value="">전체</option></select>
    <label>상태</label>
    <select id="f-status"><option value="">전체</option></select>
    <label class="proc-filter"><input type="checkbox" id="f-proc"> 소믈리에 처리 있는 채널만</label>
    <span class="filter-count" id="filter-count"></span>
  </div>
  <table id="channels-table"><thead><tr>
    <th data-sort="tier">티어</th><th data-sort="channel_name">채널명</th>
    <th data-sort="category">카테고리</th><th data-sort="platform">플랫폼</th>
    <th data-sort="status">상태</th><th data-sort="collected_hours">수집량</th>
    <th data-sort="ep_done">완료</th><th data-sort="ep_failed">실패</th>
    <th data-sort="proc_total" title="소믈리에 처리 — 완료/실행중/실패 (클릭하면 처리량 순 정렬)">처리</th>
    <th data-sort="last_crawled_at">마지막 크롤</th><th data-sort="next_crawl_sec">다음 크롤</th>
  </tr></thead><tbody id="tbody"></tbody></table>
  <div id="error-panel" class="hidden">
    <div class="filter-count" id="error-summary" style="margin:0 0 10px"></div>
    <div style="overflow-x:auto">
      <table id="error-table"><thead><tr id="error-thead-row">
        <th>에러 종류</th><th>설명</th><th>영구여부</th><th>조치</th>
      </tr></thead><tbody id="error-tbody"></tbody></table>
    </div>
  </div>
  <div id="keyword-panel" class="hidden">
    <div class="filter-count" id="keyword-summary" style="margin:0 0 10px">
      최근 3일 raw_hits/new_reg 합계 — 신규가 계속 0에 가까우면 고갈된 키워드일 수 있습니다. 문구를 바꾸면 다음 사이클부터 바로 반영됩니다(재배포 불필요).
    </div>
    <div style="margin:0 0 10px">
      <input id="kw-new-category" placeholder="카테고리" style="width:120px">
      <input id="kw-new-keyword" placeholder="새 키워드 문구" style="width:220px">
      <button id="kw-add-btn">추가</button>
    </div>
    <div style="overflow-x:auto">
      <table id="keyword-table"><thead><tr>
        <th>카테고리</th><th>키워드</th><th>최근3일 검색결과</th><th>최근3일 신규등록</th>
        <th>마지막 확인</th><th>상태</th><th>조치</th>
      </tr></thead><tbody id="keyword-tbody"></tbody></table>
    </div>
  </div>
</main>

<script>
async function loadStats(){
  const d=await(await fetch('/api/stats')).json();
  document.getElementById('v-ch').textContent=d.channels_total;
  document.getElementById('v-done').textContent=d.episodes_done;
  document.getElementById('v-fail').textContent=d.episodes_failed;
  document.getElementById('v-rate').textContent=
    d.download_success_rate==null?'—':d.download_success_rate+'%';
  document.getElementById('v-attn').textContent=d.channels_attention;
  document.getElementById('v-today').textContent=`${d.episodes_done_today}개 (${d.hours_done_today}h)`;
  const platLines=(d.platform_today||[]).map(p=>`${p.platform}: ${p.count}개 (${p.hours}h)`).join('\n');
  document.getElementById('stat-today').title=
    '오늘 00:00(KST) 이후 완료된 에피소드 수와 그 총 재생시간'+(platLines?`\n\n[플랫폼별]\n${platLines}`:'');
  document.getElementById('v-raw').textContent=d.raw_hours+'h';
  const platBadge=(name,label)=>(d[name]||[]).map(p=>
    `<span class="badge platform-${p.platform||'unknown'}">${p.platform||'—'} ${label(p)} (${p.pct}%)</span>`
  ).join(' ');
  document.getElementById('v-platform-ch').innerHTML=platBadge('platform_channels', p=>p.count);
  document.getElementById('v-platform-ep').innerHTML=platBadge('platform_episodes', p=>p.count);
  document.getElementById('v-platform-hr').innerHTML=platBadge('platform_hours', p=>p.hours+'h');
  const pct=d.nas_limit_gb>0?(d.nas_used_gb/d.nas_limit_gb*100).toFixed(1):0;
  document.getElementById('nas-lbl').textContent=
    `NAS ${d.nas_used_gb} GB / ${d.nas_limit_gb} GB (${pct}%)`;
  const f=document.getElementById('nas-fill');
  f.style.width=pct+'%';
  f.className='nas-fill'+(pct>90?' danger':pct>75?' warn':'');
  document.getElementById('ts').textContent='갱신: '+new Date().toLocaleTimeString('ko-KR');
}

function cd(sec,status){
  // get_channels_to_crawl()이 status='active'만 조회하므로, active가 아니면
  // 타이머가 0이어도 실제로는 절대 다시 크롤되지 않는다 — "지금 가능"이라고
  // 표시하면 모순이라 상태별로 명확히 구분해서 보여준다.
  if(status!=='active') return '<span class="cd">해당없음</span>';
  if(sec<=0) return '<span class="ready">지금 가능</span>';
  // tier=9/10 격리는 주기가 30일/90일이라 시:분으로 표시하면 "2160h 0m"처럼
  // 안 읽힌다 — 24시간 이상은 일(d), 30일 초과는 개월(m) 단위로 표시.
  const days=sec/86400;
  if(days>30){
    const months=Math.floor(days/30), restDays=Math.floor(days%30);
    return `<span class="cd">${months}M${restDays>0?' '+restDays+'d':''} 후</span>`;
  }
  if(sec>=86400){
    const d=Math.floor(sec/86400), restH=Math.floor((sec%86400)/3600);
    return `<span class="cd">${d}d${restH>0?' '+restH+'h':''} 후</span>`;
  }
  const h=Math.floor(sec/3600),m=Math.floor((sec%3600)/60);
  return `<span class="cd">${h>0?h+'h ':''  }${m}m 후</span>`;
}

let allChannels=[];

function populateFilterOptions(){
  const mk=(sel,vals)=>{
    const cur=sel.value;
    const opts=[...vals].sort((a,b)=>String(a).localeCompare(String(b)));
    sel.innerHTML='<option value="">전체</option>'+
      opts.map(v=>`<option value="${v}">${v}</option>`).join('');
    sel.value=cur;
  };
  mk(document.getElementById('f-platform'), new Set(allChannels.map(c=>c.platform).filter(Boolean)));
  mk(document.getElementById('f-tier'), new Set(allChannels.map(c=>c.tier).filter(v=>v!=null)));
  mk(document.getElementById('f-category'), new Set(allChannels.map(c=>c.category).filter(Boolean)));
  mk(document.getElementById('f-status'), new Set(allChannels.map(c=>c.status).filter(Boolean)));
}

let currentSort={field:null,dir:1};
let channelTab='active'; // 'active'=정상 채널(ep_done 무관), 'tier9'/'tier10'=격리, 'blocked'=차단

// status=blocked(차단, 자동 재시도 없음)와 tier=9/10(격리, 자동 재시도)은
// 발생 원인과 재시도 여부가 다르므로 탭을 분리해서 보여준다. tier=9와
// tier=10도 원인이 다르므로(전자는 다운로드만 실패, 후자는 에피소드 목록
// 조회 자체가 실패) 별도 탭으로 더 세분화한다(실측 피드백, 2026-08-22).
function classifyTab(c){
  if(c.status==='blocked') return 'blocked';
  if(c.tier===9) return 'tier9';
  if(c.tier===10) return 'tier10';
  return 'active';
}

function applyFilters(){
  const fp=document.getElementById('f-platform').value;
  const ft=document.getElementById('f-tier').value;
  const fc=document.getElementById('f-category').value;
  const fs=document.getElementById('f-status').value;
  const fproc=document.getElementById('f-proc').checked;
  // 성공/실패 에피소드 탭과 동일한 이유로 분리 — 서로 다른 성격의 채널이
  // 같은 테이블에서 정렬되면 컬럼 정렬 시 중간중간 끼어들어 보기 불편했다
  // (실측 피드백).
  const tabFiltered=allChannels.filter(c=>classifyTab(c)===channelTab);
  document.getElementById('ct-active').textContent=
    `수집됨 (${allChannels.filter(c=>classifyTab(c)==='active').length})`;
  document.getElementById('ct-tier9').textContent=
    `티어9 (${allChannels.filter(c=>classifyTab(c)==='tier9').length})`;
  document.getElementById('ct-tier10').textContent=
    `티어10 (${allChannels.filter(c=>classifyTab(c)==='tier10').length})`;
  document.getElementById('ct-blocked').textContent=
    `차단 (${allChannels.filter(c=>classifyTab(c)==='blocked').length})`;
  const filtered=tabFiltered.filter(c=>
    (!fp || c.platform===fp) &&
    (!ft || String(c.tier)===ft) &&
    (!fc || c.category===fc) &&
    (!fs || c.status===fs) &&
    (!fproc || c.proc_total>0)
  );
  if(currentSort.field){
    const f=currentSort.field,dir=currentSort.dir;
    filtered.sort((a,b)=>{
      let av=a[f],bv=b[f];
      if(av==null) av='';
      if(bv==null) bv='';
      if(typeof av==='string') return av.localeCompare(bv)*dir;
      return (av-bv)*dir;
    });
  }
  document.getElementById('filter-count').textContent=`${filtered.length} / ${tabFiltered.length}개 채널`;
  renderChannels(filtered);
}

function initSortHeaders(){
  document.querySelectorAll('th[data-sort]').forEach(th=>{
    th.addEventListener('click',()=>{
      const field=th.dataset.sort;
      if(currentSort.field===field){ currentSort.dir*=-1; }
      else{ currentSort={field,dir:1}; }
      document.querySelectorAll('th[data-sort]').forEach(t=>t.classList.remove('sort-asc','sort-desc'));
      th.classList.add(currentSort.dir===1?'sort-asc':'sort-desc');
      applyFilters();
    });
  });
}

async function loadChannels(){
  allChannels=await(await fetch('/api/channels')).json();
  // 처리 컬럼 정렬/필터용 — 완료/실행중/실패 합계(2026-08-23, "어떤 채널이
  // 처리됐는지 확인이 안 된다" 피드백 대응: 3900여개 채널 중 소믈리에가
  // 손댄 소수만 찾아내려면 정렬/필터가 필수).
  allChannels.forEach(c=>{ c.proc_total=(c.proc_done||0)+(c.proc_running||0)+(c.proc_failed||0); });
  populateFilterOptions();
  applyFilters();
}

function renderChannels(chs){
  const tb=document.getElementById('tbody');
  const prev=document.querySelector('.ep-row:not(.hidden)');
  const prevId=prev?prev.id.replace('ep-',''):null;
  tb.innerHTML='';
  for(const c of chs){
    let dc='d-active',st='활성',stTitle='정상 크롤링 대상 — 다음 주기가 되면 계속 다운로드됩니다';
    if(c.status==='blocked' && c.tier===99){dc='d-err';st='차단';
      stTitle='플랫폼이 명시적으로 알려준 사유로 채널이 확정적으로 사라진 것으로 확인되어 차단됨(예: 채널 삭제/계정 해지/커뮤니티 가이드라인 위반) — 자동 재시도는 의미가 없어 격리 없이 곧장 차단되었습니다. 사람이 직접 확인 후 상태를 active로 되돌려야 재개됩니다'}
    else if(c.status==='blocked'){dc='d-err';st='차단';
      stTitle='과거 방식(2026-08-22 이전)으로 채널 접근 실패가 누적돼 자동 차단됨 — 소스(RSS 피드/유튜브 채널)에 문제가 있어 더 이상 자동으로 재시도하지 않습니다. 사람이 직접 상태를 active로 되돌려야 재개됩니다. 이후로는 새로 발생하지 않고 격리(tier=9/10)로 대체됨'}
    else if(c.tier===9){dc='d-quar';st='격리';
      stTitle='다운로드 호스트 장애로 추정되는 연속 영구실패로 격리됨(tier=9) — active 상태를 유지한 채 1개월 주기로만 자동 재시도합니다. 재시도가 성공하면 자동으로 정상 tier/주기로 복구됩니다'}
    else if(c.tier===10){dc='d-quar';st='격리';
      stTitle='채널 접근(에피소드 목록 조회) 자체가 연속 실패해 격리됨(tier=10) — active 상태를 유지한 채 3개월 주기로만 자동 재시도합니다. 재시도가 성공하면 자동으로 정상 tier/주기로 복구됩니다'}
    else if(c.status==='saturated'){dc='d-sat';st='포화';stTitle='(더 이상 쓰이지 않는 상태값)'}
    else if(c.fail_count>3){dc='d-err';st='오류('+c.fail_count+')';
      stTitle='최근 반복적으로 실패한 기록이 있습니다 — 아직 격리(3회)까지는 아니지만 확인이 필요할 수 있습니다'}
    else if(c.next_crawl_sec<=0){dc='d-active';st='크롤 가능';stTitle='크롤 주기가 지나서 다음 사이클에 바로 다운로드를 시도합니다'}
    const tierTitle=c.tier===9?'격리 tier — 다운로드 호스트 장애 추정으로 자동 격리, 월간 재시도':
      c.tier===10?'격리 tier — 채널 접근 자체 실패로 자동 격리, 3개월 주기 재시도':
      c.tier===99?'영구차단 tier — 플랫폼이 확정적으로 알려준 사유로 채널이 사라짐, 자동 재시도 없음':
      c.tier===1?'1티어 — seed_channels.yaml에 사람이 직접 등록한 채널':'2티어 — 자동 탐색(discover)이 키워드 검색으로 찾아낸 채널';
    const platTitle=c.platform==='youtube'?'유튜브에서 받는 콘텐츠':c.platform==='radio'?'KBS/MBC/SBS 등 방송사 자체 공식 RSS 피드':c.platform==='podcast'?'그 외 일반 팟캐스트(RSS/Apple Podcasts 경유)':'미분류';
    const r=document.createElement('tr');
    r.className='ch'; r.dataset.id=c.channel_id;
    r.innerHTML=`
      <td><span class="badge t${c.tier}" title="${tierTitle}">${c.tier}티어</span></td>
      <td><strong>${c.channel_name||'—'}</strong></td>
      <td style="color:var(--muted)">${c.category||'—'}</td>
      <td><span class="badge platform-${c.platform||'unknown'}" title="${platTitle}">${c.platform||'—'}</span></td>
      <td title="${stTitle}"><span class="dot ${dc}"></span>${st}</td>
      <td>${c.collected_hours.toFixed(1)}h</td>
      <td id="ep-done-${c.channel_id}" style="color:var(--green)">${c.ep_done}</td>
      <td id="ep-fail-${c.channel_id}" style="color:var(--red)">${c.ep_failed}</td>
      <td style="font-size:11px;white-space:nowrap" title="완료/실행중/실패">
        <span style="color:#a78bfa">${c.proc_done}</span>/<span style="color:var(--blue)">${c.proc_running}</span>/<span style="color:var(--red)">${c.proc_failed}</span>
      </td>
      <td style="color:var(--muted);font-size:12px">${c.last_crawled_at||'없음'}</td>
      <td>${cd(c.next_crawl_sec,c.status)}</td>`;
    r.addEventListener('click',()=>toggle(c.channel_id,r));
    tb.appendChild(r);
    const p=document.createElement('tr');
    p.className='ep-row hidden'; p.id=`ep-${c.channel_id}`;
    p.innerHTML=`<td colspan="10"><div class="ep-inner" id="ei-${c.channel_id}"><div class="spin">로딩중...</div></div></td>`;
    tb.appendChild(p);
  }
  if(prevId) document.getElementById(`ep-${prevId}`)?.classList.remove('hidden');
}

async function toggle(id,row){
  const panel=document.getElementById(`ep-${id}`);
  document.querySelectorAll('audio').forEach(a=>a.pause());
  if(!panel.classList.contains('hidden')){panel.classList.add('hidden');return}
  document.querySelectorAll('.ep-row').forEach(p=>p.classList.add('hidden'));
  panel.classList.remove('hidden');
  const inner=document.getElementById(`ei-${id}`);
  inner.innerHTML='<div class="spin">로딩중...</div>';
  try{
    const ctrl=new AbortController();
    const tid=setTimeout(()=>ctrl.abort(),10000);
    const eps=await(await fetch(`/api/channels/${id}/episodes`,{signal:ctrl.signal})).json();
    clearTimeout(tid);
    const doneEps=eps.filter(e=>e.status==='done');
    const failedEps=eps.filter(e=>e.status!=='done');
    document.getElementById(`ep-done-${id}`).textContent=doneEps.length;
    document.getElementById(`ep-fail-${id}`).textContent=failedEps.length;
    if(!eps.length){inner.innerHTML='<div class="spin">에피소드 없음</div>';return}
    inner.innerHTML=`
      <div class="ep-tabs">
        <button class="ep-tab active" data-tab="done">성공 (${doneEps.length})</button>
        <button class="ep-tab" data-tab="failed">실패 (${failedEps.length})</button>
        <label class="proc-filter"><input type="checkbox" class="proc-filter-cb"> 처리중/완료만 보기</label>
      </div>
      <div class="ep-tab-content" data-tab-content="done">${renderEpTable(doneEps,'done')}</div>
      <div class="ep-tab-content hidden" data-tab-content="failed">${renderEpTable(failedEps,'failed')}</div>`;
    inner.querySelectorAll('.proc-filter-cb').forEach(cb=>{
      cb.addEventListener('change',()=>{
        const on=cb.checked;
        inner.querySelectorAll('tr[data-proc]').forEach(row=>{
          const show=!on || row.dataset.proc==='running' || row.dataset.proc==='done';
          row.classList.toggle('hidden',!show);
          // 세그먼트 펼침 행은 필터로 숨겨질 땐 접어놓는다(안 그러면 숨긴
          // 상태로 펼쳐진 채 남아 다음에 볼 때 혼란스러움).
          const seg=document.getElementById(`seg-${row.dataset.jobId}`);
          if(seg && !show) seg.classList.add('hidden');
        });
      });
    });
    inner.querySelectorAll('.ep-tab').forEach(btn=>{
      btn.addEventListener('click',()=>{
        inner.querySelectorAll('.ep-tab').forEach(b=>b.classList.remove('active'));
        btn.classList.add('active');
        inner.querySelectorAll('[data-tab-content]').forEach(c=>c.classList.add('hidden'));
        inner.querySelector(`[data-tab-content="${btn.dataset.tab}"]`).classList.remove('hidden');
      });
    });
    inner.querySelectorAll('.ep-row-clickable').forEach(row=>{
      row.addEventListener('click',()=>toggleSegments(row.dataset.jobId));
    });
  }catch(err){inner.innerHTML=`<div class="spin" style="color:var(--red)">오류: ${err}</div>`}
}

// 처리(소믈리에) 상태 아이콘/색상 — 다운로드 상태(✔/✘/⟳)와 구분하려고
// 다른 색 클래스(proc-*)를 씀. null이면 아직 처리 대기(다운로드만 끝남).
function procBadge(status){
  if(status==='done') return '<span class="proc-done" title="처리 완료(클릭해서 세그먼트 보기)">✔ 처리완료</span>';
  if(status==='running') return '<span class="proc-run" title="처리 중">⟳ 처리중</span>';
  if(status==='failed'||status==='failed_permanent') return '<span class="proc-fail" title="처리 실패">✘ 처리실패</span>';
  return '<span class="proc-none">—</span>';
}

function renderEpTable(eps,mode){
  if(!eps.length) return '<div class="spin">없음</div>';
  const lastCol = mode==='done' ? '재생' : '오류';
  return `<table class="ep-tbl">
    <thead><tr><th>상태</th><th>Job ID</th><th>처리</th><th>${lastCol}</th></tr></thead>
    <tbody>${eps.map(e=>{
      // failed_permanent(영구실패, 재시도 안 됨)만 최종 실패 ✘로 표시하고,
      // failed(일시적 실패, 다음 사이클에 자동 재시도됨)는 아직 끝난 게
      // 아니라는 의미로 ⟳(진행중 아이콘 재사용)로 구분한다.
      const icon = mode==='done' ? '✔' : (e.status==='failed_permanent' ? '✘' : '⟳');
      const cls = mode==='done' ? 's-done' : (e.status==='failed_permanent' ? 's-fail' : 's-run');
      // 처리(process) 결과가 있는(즉, 소믈리에가 최소 한 번이라도 시도한)
      // 행만 클릭해서 세그먼트를 펼쳐볼 수 있게 함.
      const clickable = e.process_status ? 'ep-row-clickable' : '';
      return `<tr class="${clickable}" data-job-id="${e.job_id}" data-proc="${e.process_status||''}">
      <td class="${cls}">${icon}</td>
      <td style="font-family:monospace;font-size:11px">${e.job_id}</td>
      <td>${procBadge(e.process_status)}</td>
      ${mode==='done'
        ? `<td>${e.audio_url?`<audio controls src="${e.audio_url}"></audio>`:'—'}</td>`
        : `<td>${e.error?`<span class="err-tip" title="${e.error}">${e.error_label||'기타/미분류'}</span>`:''}</td>`}
    </tr>
    <tr class="seg-row hidden" id="seg-${e.job_id}"><td colspan="4"><div id="segi-${e.job_id}"></div></td></tr>`;
    }).join('')}</tbody></table>`;
}

async function toggleSegments(jobId){
  const row=document.getElementById(`seg-${jobId}`);
  document.querySelectorAll('audio').forEach(a=>a.pause());
  if(!row.classList.contains('hidden')){row.classList.add('hidden');return}
  document.querySelectorAll('.seg-row').forEach(r=>r.classList.add('hidden'));
  row.classList.remove('hidden');
  const box=document.getElementById(`segi-${jobId}`);
  box.innerHTML='<div class="spin">세그먼트 로딩중...</div>';
  try{
    const data=await(await fetch(`/api/episodes/${jobId}/segments`)).json();
    const segs=data.segments||[];
    if(!segs.length){box.innerHTML='<div class="spin">세그먼트 없음(아직 처리 중이거나 실패)</div>';return}
    // 원본(다운로드 원본) 오디오 — 구간 클릭 시 이 플레이어를 그 시작 시간으로
    // 이동시켜 재생(2026-08-23) — 세그먼트가 원본에서 실제로 어떻게 들리는지
    // 바로 대조 확인할 수 있게 함.
    const origHtml=data.original_audio_url
      ? `<div style="margin-bottom:8px">원본: <audio id="orig-${jobId}" controls src="${data.original_audio_url}"></audio></div>`
      : '';
    box.innerHTML=origHtml+`<table class="seg-tbl"><thead><tr>
        <th>구간</th><th>화자</th><th>전사</th><th>재생</th>
      </tr></thead><tbody>${segs.map(s=>`<tr>
        <td style="font-family:monospace;font-size:11px;white-space:nowrap">${
          data.original_audio_url
            ? `<a href="#" class="seg-seek" onclick="seekOriginal('${jobId}',${s.start_time||0});return false" title="원본 오디오를 이 시간으로 이동해 재생">${s.start_time?.toFixed(2)}~${s.end_time?.toFixed(2)}s</a>`
            : `${s.start_time?.toFixed(2)}~${s.end_time?.toFixed(2)}s`
        }</td>
        <td style="font-family:monospace;font-size:11px">${s.speaker_id||''}</td>
        <td>${s.transcript||''}</td>
        <td>${s.audio_url?`<audio controls src="${s.audio_url}"></audio>`:'—'}</td>
      </tr>`).join('')}</tbody></table>`;
  }catch(err){box.innerHTML=`<div class="spin" style="color:var(--red)">오류: ${err}</div>`}
}

function seekOriginal(jobId,startTime){
  const audio=document.getElementById(`orig-${jobId}`);
  if(!audio)return;
  audio.currentTime=startTime;
  audio.play();
}

document.addEventListener('play',e=>{
  document.querySelectorAll('audio').forEach(a=>{ if(a!==e.target) a.pause(); });
},true);

async function refresh(){
  await Promise.all([loadStats(),loadChannels()]);
}

async function manualRefresh(){
  const btn=document.getElementById('refresh-btn');
  btn.disabled=true;
  btn.innerHTML='<span class="spinning">↻</span>';
  try{ await refresh(); }finally{
    btn.disabled=false;
    btn.innerHTML='↻';
  }
}

['f-platform','f-tier','f-category','f-status','f-proc'].forEach(id=>
  document.getElementById(id).addEventListener('change',applyFilters)
);
document.querySelectorAll('[data-ch-tab]').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('[data-ch-tab]').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    const tab=btn.dataset.chTab;
    document.getElementById('filters-bar').classList.add('hidden');
    document.getElementById('channels-table').classList.add('hidden');
    document.getElementById('error-panel').classList.add('hidden');
    document.getElementById('keyword-panel').classList.add('hidden');
    document.getElementById('filter-count').textContent='';
    if(tab==='errors'){
      document.getElementById('error-panel').classList.remove('hidden');
      loadErrorStats();
    }else if(tab==='keywords'){
      document.getElementById('keyword-panel').classList.remove('hidden');
      loadKeywords();
    }else{
      channelTab=tab;
      document.getElementById('filters-bar').classList.remove('hidden');
      document.getElementById('channels-table').classList.remove('hidden');
      applyFilters();
    }
  });
});

async function loadErrorStats(){
  const panel=document.getElementById('error-tbody');
  panel.innerHTML='<tr><td colspan="4" class="spin">로딩중...</td></tr>';
  const d=await(await fetch('/api/error_stats')).json();
  renderErrorTable(d);
}

function renderErrorTable(d){
  const thead=document.getElementById('error-thead-row');
  thead.innerHTML='<th>에러 종류</th><th>설명</th>'+
    d.platforms.map(p=>`<th>${p}</th>`).join('')+
    '<th>합계</th><th>영구여부</th><th>조치</th>';

  document.getElementById('error-summary').textContent=
    `전체 실패 ${d.grand_total}건 (재시도 대상 failed ${d.grand_failed} / 영구실패 failed_permanent ${d.grand_failed_permanent}) `+
    `— 상단 '실패' 카드와 합계가 일치합니다(둘 다 failed+failed_permanent 기준).`;

  const tbody=document.getElementById('error-tbody');
  tbody.innerHTML=d.categories.map(c=>{
    const cells=d.platforms.map(p=>`<td>${c.counts[p]||0}</td>`).join('');
    const permBadge=c.permanent?'<span class="perm-yes">영구</span>':'<span class="perm-no">재시도됨</span>';
    const canRetry=c.permanent && c.failed_permanent>0;
    const btn=!c.permanent ? '<span class="cd">해당없음</span>'
      : canRetry ? `<button class="retry-btn" data-retry-code="${c.code}">재시도 허용</button>`
      : '<span class="cd">재시도 허용됨</span>';
    return `<tr>
      <td><strong>${c.label}</strong></td>
      <td>${c.description}</td>
      ${cells}
      <td><strong>${c.total}</strong></td>
      <td>${permBadge}</td>
      <td>${btn}</td>
    </tr>`;
  }).join('') + `<tr class="total-row">
      <td>전체 합계</td><td></td>
      ${d.platforms.map(p=>`<td>${d.platform_totals[p]||0}</td>`).join('')}
      <td>${d.grand_total}</td><td></td><td></td>
    </tr>`;

  tbody.querySelectorAll('[data-retry-code]').forEach(btn=>{
    btn.addEventListener('click', async ()=>{
      const code=btn.dataset.retryCode;
      const label=btn.closest('tr').querySelector('strong').textContent;
      if(!confirm(`"${label}" 카테고리의 영구실패 건을 전부 재시도 가능(failed) 상태로 되돌립니다. 계속할까요?`)) return;
      btn.disabled=true; btn.textContent='처리중...';
      try{
        const res=await(await fetch(`/api/error_stats/${code}/retry`,{method:'POST'})).json();
        alert(`${res.updated}건을 재시도 대상으로 되돌렸습니다.`);
        loadErrorStats();
        refresh();
      }catch(err){
        alert('실패: '+err);
        btn.disabled=false;
      }
    });
  });
}
async function loadKeywords(){
  const tbody=document.getElementById('keyword-tbody');
  tbody.innerHTML='<tr><td colspan="7" class="spin">로딩중...</td></tr>';
  const d=await(await fetch('/api/keywords')).json();
  renderKeywordTable(d.keywords);
}

function renderKeywordTable(rows){
  const tbody=document.getElementById('keyword-tbody');
  tbody.innerHTML=rows.map(r=>{
    const lastChecked=r.last_checked_at ? new Date(r.last_checked_at).toLocaleString('ko-KR') : '아직 없음';
    const stale=r.active && r.last_checked_at && r.new_reg_sum===0;
    return `<tr${stale?' style="background:rgba(220,50,50,.08)"':''}>
      <td>${r.category}</td>
      <td><input data-kw-id="${r.keyword_id}" class="kw-edit" value="${r.keyword}" style="width:220px"></td>
      <td>${r.raw_hits_sum}</td>
      <td>${r.new_reg_sum}${stale?' <span title="최근 3일간 신규 0건 — 고갈 의심">⚠</span>':''}</td>
      <td>${lastChecked}</td>
      <td>${r.active?'<span class="perm-no">활성</span>':'<span class="cd">비활성</span>'}</td>
      <td>
        <button data-kw-save="${r.keyword_id}">저장</button>
        <button data-kw-toggle="${r.keyword_id}">${r.active?'비활성화':'재활성화'}</button>
      </td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('[data-kw-save]').forEach(btn=>{
    btn.addEventListener('click', async ()=>{
      const id=btn.dataset.kwSave;
      const input=tbody.querySelector(`input[data-kw-id="${id}"]`);
      const newKeyword=input.value.trim();
      if(!newKeyword) return;
      btn.disabled=true;
      try{
        await fetch(`/api/keywords/${id}`, {method:'PUT', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({keyword:newKeyword})});
        loadKeywords();
      }finally{ btn.disabled=false; }
    });
  });
  tbody.querySelectorAll('[data-kw-toggle]').forEach(btn=>{
    btn.addEventListener('click', async ()=>{
      const id=btn.dataset.kwToggle;
      btn.disabled=true;
      try{
        await fetch(`/api/keywords/${id}/toggle`, {method:'POST'});
        loadKeywords();
      }finally{ btn.disabled=false; }
    });
  });
}

document.getElementById('kw-add-btn').addEventListener('click', async ()=>{
  const category=document.getElementById('kw-new-category').value.trim();
  const keyword=document.getElementById('kw-new-keyword').value.trim();
  if(!category||!keyword){ alert('카테고리와 키워드를 모두 입력하세요.'); return; }
  await fetch('/api/keywords', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({category, keyword})});
  document.getElementById('kw-new-category').value='';
  document.getElementById('kw-new-keyword').value='';
  loadKeywords();
});

initSortHeaders();

refresh();
</script>
</body>
</html>"""


# 크롤러/소믈리에 두 파이프라인을 한 화면에서 볼 수 있게 나중에 탭으로
# 합칠 계획(2026-08-24) — 지금은 크롤러 쪽 '상태' 서브탭만 구현, 나머지
# 서브탭(에러 모니터링/사이클별 stat/키워드별 stat/티어별)은 자리만 비활성
# 상태로 표시해둔다. 기존 대시보드(HTML)와는 별개 화면 — 그건 그대로 둔다.
MONITORING_HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>크롤러 모니터링</title>
  <style>
    :root {
      --bg:#0f1117; --surface:#1a1d27; --surface-2:#20242f; --border:#2d3148;
      --text:#e2e8f0; --muted:#8b93a7; --muted-dim:#5b6478;
      --green:#48bb78; --yellow:#ecc94b; --red:#fc8181; --blue:#63b3ed;
      --plat-youtube:#fc8181; --plat-podcast:#d69efc; --plat-radio:#68d391;
      --accent:#63b3ed;
    }
    *{box-sizing:border-box;margin:0;padding:0}
    body{
      background:var(--bg); color:var(--text);
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
      font-size:14px; line-height:1.5;
      font-variant-numeric:tabular-nums;
    }
    .page{max-width:1180px;margin:0 auto;padding:20px 24px 60px}

    .topbar{display:flex;align-items:center;gap:14px;margin-bottom:16px;flex-wrap:wrap}
    .topbar h1{font-size:16px;font-weight:700;white-space:nowrap;letter-spacing:.2px}
    .seg{display:flex;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:3px;gap:2px}
    .seg button{background:none;border:none;color:var(--muted);font-size:12.5px;font-weight:600;
      padding:6px 14px;border-radius:6px;cursor:pointer;font-family:inherit}
    .seg button.on{background:var(--surface-2);color:var(--text)}
    .seg button:disabled{color:var(--muted-dim);cursor:not-allowed}
    .hc-dot{width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:7px;cursor:help}
    .hc-dot.ok{background:var(--green);box-shadow:0 0 5px rgba(72,187,120,.7)}
    .hc-dot.down{background:var(--red);box-shadow:0 0 5px rgba(252,129,129,.7)}
    .hc-dot.warn{background:var(--yellow);box-shadow:0 0 5px rgba(236,201,75,.7)}
    .hc-dot.unknown{background:var(--muted-dim)}
    .ts{margin-left:auto;font-size:11.5px;color:var(--muted-dim)}

    .subtabs{display:flex;gap:4px;border-bottom:1px solid var(--border);margin-bottom:22px}
    .subtabs button{background:none;border:none;padding:9px 4px;margin-right:22px;font-size:13px;
      color:var(--muted);cursor:pointer;border-bottom:2px solid transparent;font-family:inherit}
    .subtabs button.on{color:var(--text);font-weight:700;border-bottom-color:var(--accent)}
    .subtabs button:disabled{color:var(--muted-dim);cursor:not-allowed}
    .subtabs .soon{font-size:10px;color:var(--muted-dim);margin-left:5px;font-weight:400}

    h2.section-title{font-size:12px;font-weight:700;color:var(--muted);
      text-transform:uppercase;letter-spacing:.6px;margin-bottom:12px}

    .matrix{display:grid;grid-template-columns:180px 1fr 1fr;gap:1px;
      background:var(--border);border:1px solid var(--border);border-radius:10px;overflow:hidden;margin-bottom:28px}
    .matrix > div{background:var(--surface);padding:16px 18px}
    .matrix .hd{background:var(--surface-2);font-size:11px;font-weight:700;color:var(--muted);
      text-transform:uppercase;letter-spacing:.5px;display:flex;align-items:center}
    .matrix .rowlabel{display:flex;flex-direction:column;justify-content:center;gap:2px}
    .matrix .rowlabel .name{font-size:13px;font-weight:700;color:var(--text)}
    .matrix .rowlabel .hint{font-size:10.5px;color:var(--muted-dim)}
    .cell .big{font-size:26px;font-weight:800;letter-spacing:-.2px}
    .cell .big .note{font-size:13px;font-weight:700;margin-left:8px;cursor:help;
      border-bottom:1px dotted currentColor}
    .chips{display:flex;gap:6px;margin-top:11px;flex-wrap:wrap}
    .chip{display:flex;align-items:center;gap:5px;font-size:11px;font-weight:600;
      background:var(--surface-2);border:1px solid var(--border);border-radius:6px;padding:3px 8px 3px 6px}
    .dot{width:6px;height:6px;border-radius:50%;flex:none}
    .dot.yt{background:var(--plat-youtube)} .dot.pod{background:var(--plat-podcast)} .dot.rad{background:var(--plat-radio)}
    .chip .v{color:var(--text)} .chip .pct{color:var(--muted-dim);font-weight:400}

    .nas-card{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:16px 18px;display:flex;align-items:center;gap:18px;margin-bottom:28px}
    .nas-card .label{font-size:12px;font-weight:700;color:var(--muted);text-transform:uppercase;
      letter-spacing:.5px;white-space:nowrap}
    .nas-track{flex:1;height:10px;background:var(--surface-2);border:1px solid var(--border);
      border-radius:5px;overflow:hidden}
    .nas-fill{height:100%;background:var(--green);border-radius:5px;transition:width .3s}
    .nas-fill.warn{background:var(--yellow)} .nas-fill.danger{background:var(--red)}
    .nas-val{font-size:13px;font-weight:700;white-space:nowrap;color:var(--text)}
    .nas-pct{font-size:11.5px;color:var(--muted);white-space:nowrap}

    .trend-card{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:18px 20px 14px}
    .trend-legend{display:flex;align-items:center;gap:16px;margin-bottom:16px;font-size:11.5px;color:var(--muted)}
    .trend-legend .note{margin-left:auto;color:var(--muted-dim);font-size:11px}
    .legend-btn{display:flex;align-items:center;gap:5px;background:none;border:1px solid transparent;
      border-radius:6px;padding:3px 8px;font-size:11.5px;color:var(--muted);cursor:pointer;
      font-family:inherit}
    .legend-btn:hover{background:var(--surface-2)}
    .legend-btn.is-active{background:var(--surface-2);border-color:var(--border);color:var(--text);font-weight:700}
    .chart-wrap{position:relative;height:190px;margin-left:34px}
    .gridline{position:absolute;left:0;right:0;border-top:1px dashed var(--border)}
    .gridline .glabel{position:absolute;left:-34px;top:-7px;width:28px;text-align:right;
      font-size:10px;color:var(--muted-dim)}
    .bars{position:absolute;inset:0;display:flex;align-items:flex-end;gap:6px}
    .bar-col{flex:1;height:100%;display:flex;flex-direction:column;align-items:center;
      justify-content:flex-end;gap:4px}
    .bar-total{font-size:10px;font-weight:700;color:var(--muted);white-space:nowrap;
      transition:opacity .15s}
    .bar-col.today .bar-total{color:var(--muted-dim);font-weight:600}
    .bar-stack{width:100%;max-width:28px;display:flex;flex-direction:column;
      border-radius:3px 3px 0 0;overflow:hidden}
    .bar-seg{width:100%;transition:opacity .15s}
    .bar-col.today .bar-stack{opacity:.5;outline:1px dashed var(--muted-dim);outline-offset:1px}
    .trend-line-svg{position:absolute;inset:0;pointer-events:none;overflow:visible}
    .chart-labels{display:flex;gap:6px;margin-left:34px;margin-top:8px}
    .chart-labels .lbl{flex:1;text-align:center;font-size:10px;color:var(--muted-dim)}
    .chart-labels .lbl.today{color:var(--accent);font-weight:700}
    .spin{color:var(--muted-dim);padding:8px;font-size:12.5px}

    /* ── 키워드별 stat 탭 ── */
    .kw-panels{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:22px}
    @media (max-width:900px){.kw-panels{grid-template-columns:1fr}}
    .kw-panel{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px 16px 14px}
    .kw-panel h3{font-size:13px;font-weight:700;margin-bottom:2px}
    .kw-panel .sub{font-size:11px;color:var(--muted-dim);margin-bottom:12px;line-height:1.5}
    .kw-legend{display:flex;gap:12px;font-size:10.5px;color:var(--muted);margin-bottom:10px;flex-wrap:wrap}
    .kw-legend .sw{width:9px;height:9px;border-radius:2px;display:inline-block;margin-right:4px;vertical-align:-1px}
    .kw-chart-wrap{position:relative}
    .kw-chart{display:flex;align-items:flex-end;gap:10px;height:140px;overflow-x:auto;padding:4px 0 2px}
    .combo-line-svg{position:absolute;inset:0;pointer-events:none;overflow:visible}
    .barcol{flex:0 0 auto;width:16px;height:100%;display:flex;flex-direction:column;
      align-items:center;justify-content:flex-end;gap:3px;cursor:pointer;position:relative}
    .barcol .pct{font-size:9px;white-space:nowrap;font-weight:700;writing-mode:vertical-rl;
      text-orientation:mixed;transform:rotate(180deg)}
    .barcol .bar-raw{width:10px;border-radius:2px 2px 0 0}
    .barcol.selected .bar-raw{outline:1.5px solid var(--accent);outline-offset:1px}
    .barcol:hover .bar-raw{filter:brightness(1.3)}
    .axis-label{font-size:10.5px;color:var(--muted-dim);text-align:center;margin-top:6px;line-height:1.5}
    .axis-label b{color:var(--muted)}
    .kw-detail{margin-top:14px;padding-top:12px;border-top:1px solid var(--border);display:none}
    .kw-detail.open{display:block}
    .dh{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:6px}
    .dh .name{font-weight:700;font-size:12.5px}
    .dh .rate{font-size:11.5px;color:var(--muted);white-space:nowrap}
    .dspark-wrap{position:relative;padding-top:18px}
    .dspark{height:46px;width:100%}
    .dspark svg{display:block}
    .dspark-labels{position:absolute;top:0;left:0;right:0;height:18px}
    .dspark-labels .lbl{position:absolute;bottom:1px;font-size:8px;font-weight:700;white-space:nowrap;
      transform:translateX(-50%) rotate(-50deg);transform-origin:bottom center;color:var(--text)}
    .drow{display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted-dim);margin-top:4px}
    .compare{margin-top:6px;font-size:11.5px;color:var(--muted)}
    .compare b{color:var(--text)}
    .compare .drop{color:var(--red);font-weight:700}
    .compare .up{color:var(--green);font-weight:700}
    .r-dead{color:var(--red)} .r-low{color:var(--yellow)} .r-ok{color:var(--green)}
    .kw-tablewrap{overflow-x:auto;border:1px solid var(--border);border-radius:10px;margin-top:12px}
    .kw-tablewrap table{width:100%;border-collapse:collapse;min-width:760px}
    .kw-tablewrap th{text-align:left;padding:10px 14px;font-size:10.5px;text-transform:uppercase;
      letter-spacing:.5px;color:var(--muted);background:var(--surface-2);
      border-bottom:1px solid var(--border);white-space:nowrap}
    .kw-tablewrap td{padding:9px 14px;border-bottom:1px solid var(--border);vertical-align:middle;
      background:var(--surface);font-size:13px}
    .kw-tablewrap tr:last-child td{border-bottom:none}
    .kw-tablewrap .cat{font-size:11px;color:var(--muted);white-space:nowrap}
    .kw-tablewrap .kw{font-weight:600}
    .kw-tablewrap input.kw-edit{background:var(--surface-2);border:1px solid var(--border);
      border-radius:5px;color:var(--text);font-size:12.5px;padding:5px 8px;font-family:inherit;width:230px}
    .status-badge{font-size:11px;padding:2px 8px;border-radius:10px;white-space:nowrap}
    .status-on{background:rgba(72,187,120,.15);color:var(--green)}
    .status-off{background:rgba(113,128,150,.2);color:var(--muted)}
    .kw-actions{display:flex;gap:6px;white-space:nowrap}
    .kw-actions button{background:none;border:1px solid var(--border);border-radius:5px;color:var(--muted);
      font-size:11.5px;padding:4px 9px;cursor:pointer;font-family:inherit}
    .kw-actions button:hover{color:var(--text);border-color:var(--accent)}
    .kw-actions button.danger:hover{color:var(--red);border-color:var(--red)}
    .kw-actions button:disabled{opacity:.5;cursor:default}
    .add-form{display:flex;align-items:center;gap:8px;margin-top:14px;background:var(--surface);
      border:1px solid var(--border);border-radius:10px;padding:12px 14px;flex-wrap:wrap}
    .add-form input{background:var(--surface-2);border:1px solid var(--border);border-radius:6px;
      color:var(--text);font-size:13px;padding:7px 10px;font-family:inherit}
    .add-form input.cat{width:150px}
    .add-form input.kw{flex:1;min-width:220px}
    .btn{background:var(--surface-2);border:1px solid var(--border);border-radius:6px;color:var(--text);
      font-size:12.5px;font-weight:600;padding:7px 14px;cursor:pointer;font-family:inherit}
    .btn:hover{border-color:var(--accent)}
    .btn.primary{background:var(--accent);border-color:var(--accent);color:#0f1117}
    .btn:disabled{opacity:.55;cursor:default}
    .hint{font-size:12px;color:var(--muted-dim);margin-bottom:14px;line-height:1.65}
    .hint b{color:var(--text)}
    .tab-page{display:none}
    .tab-page.on{display:block}

    /* ── 소믈리에 상태(2026-08-28, 목업 처리현황_목업.html 포팅) — 전부 som- 접두어로
       네임스페이스해서 위 크롤러 CSS(.dot/.seg/.ts/.page/.pct 등 재사용 클래스명)와
       충돌 방지. 색상 토큰(--bg/--surface/--plat-radio 등)은 위에서 이미 선언된
       :root 값을 그대로 재사용(같은 값이라 다시 선언 안 함). */
    .som-filterbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;
      background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:14px 18px;margin-bottom:16px}
    .som-flabel{font-size:11px;color:var(--muted-dim);text-transform:uppercase;letter-spacing:.6px;margin-right:4px}
    .som-filter-btn{padding:9px 16px;border-radius:7px;border:1px solid var(--border);
      background:var(--surface-2);cursor:pointer;font-family:inherit;
      transition:background .12s ease,border-color .12s ease,box-shadow .12s ease,transform .05s ease;box-shadow:none}
    .som-filter-btn .som-stext{font-size:13px;font-weight:700;color:var(--muted)}
    .som-filter-btn:hover{border-color:var(--muted-dim)}
    .som-filter-btn:active{transform:translateY(1px)}
    .som-filter-btn.som-active{background:rgba(99,179,237,.16);border-color:var(--accent);
      box-shadow:inset 0 1px 4px rgba(0,0,0,.35)}
    .som-filter-btn.som-active .som-stext{color:var(--text)}
    .som-filter-btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

    .som-blocks{display:grid;grid-template-columns:1fr 1fr;gap:16px}
    @media (max-width:760px){.som-blocks{grid-template-columns:1fr}}
    .som-block{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:20px 22px;margin-bottom:16px}
    .som-block-label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin:0 0 8px}
    .som-block-label-row{display:flex;align-items:baseline;justify-content:space-between;gap:12px}
    .som-block-label-row .som-block-label{margin:0 0 8px;flex:1}

    .som-headline{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
    .som-headline .som-num{font-size:38px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums;
      color:var(--text);transition:color .1s ease}
    .som-headline .som-num .som-unit{font-size:17px;font-weight:600;color:var(--muted);margin-left:2px}
    .som-pct-pill{font-size:11px;font-weight:600;color:var(--muted-dim);background:var(--surface-2);
      border:1px solid var(--border);border-radius:20px;padding:2px 9px;font-variant-numeric:tabular-nums;white-space:nowrap}

    .som-stack-bar{height:8px;border-radius:5px;background:var(--accent);overflow:hidden;margin:14px 0 18px;display:flex}
    .som-stack-bar .som-seg{height:100%;transition:width .2s ease}

    .som-overall-bar{height:6px;border-radius:5px;background:var(--surface-2);margin:12px 0 0;overflow:hidden}
    .som-overall-bar .som-fill{height:100%;background:var(--accent);border-radius:5px;min-width:3px;transition:width .2s ease}

    .som-plat-divider{display:flex;align-items:center;gap:8px;margin:18px 0 14px}
    .som-plat-divider::before,.som-plat-divider::after{content:"";flex:1;height:1px;background:var(--border)}
    .som-plat-divider span{font-size:10.5px;color:var(--muted-dim);text-transform:uppercase;letter-spacing:.6px;white-space:nowrap}

    .som-plat-rows{display:flex;flex-direction:column;gap:12px}
    .som-plat-row .som-plat-head{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:5px}
    .som-plat-row .som-plat-name{display:flex;align-items:center;gap:7px;font-size:12.5px;color:var(--text);font-weight:600}
    .som-plat-row .som-plat-name .som-dot{width:8px;height:8px;border-radius:50%;flex:none;display:inline-block}
    .som-plat-row .som-plat-num{font-size:12px;font-variant-numeric:tabular-nums;color:var(--muted)}
    .som-plat-row .som-plat-num b{color:var(--text);font-weight:700}
    .som-plat-row .som-plat-num .som-pct{color:var(--muted-dim);margin-left:6px}

    .som-mini-bar{height:5px;border-radius:4px;background:var(--surface-2);overflow:hidden}
    .som-mini-bar .som-fill{height:100%;border-radius:4px;min-width:2px;transition:width .2s ease}
    .som-mini-bar.som-goal{position:relative;overflow:visible}
    .som-mini-bar.som-goal .som-goal-mini-tick{position:absolute;top:0;bottom:0;width:1px;background:var(--muted-dim);opacity:.7}
    .som-plat-row.som-zero .som-plat-name,.som-plat-row.som-zero .som-plat-num{color:var(--muted-dim)}
    .som-plat-row.som-zero .som-plat-num b{color:var(--muted-dim);font-weight:500}

    .som-foot-note{font-size:11.5px;color:var(--muted-dim);border-top:1px dashed var(--border);
      margin-top:18px;padding-top:12px;line-height:1.65}

    .som-goal-track{position:relative;height:9px;border-radius:5px;background:var(--surface-2);margin:6px 4px 26px}
    .som-goal-fill{position:absolute;left:0;top:0;height:100%;border-radius:5px;background:var(--accent);min-width:2px}
    .som-goal-tick{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--muted-dim);border-radius:1px}
    .som-goal-tick-label{position:absolute;top:13px;transform:translateX(-50%);font-size:10px;
      color:var(--muted-dim);white-space:nowrap;font-variant-numeric:tabular-nums}
    .som-goal-tick-label.som-end{transform:translateX(-100%)}

    .som-src{font-size:11.5px;color:var(--muted-dim);text-align:right}

    .som-yield-layout{display:flex;gap:24px;align-items:stretch}
    .som-yield-left{flex:0 0 68%;max-width:68%}
    .som-yield-right{flex:0 0 calc(32% - 24px);max-width:calc(32% - 24px);
      border-left:1px solid var(--border);padding-left:24px;display:flex;flex-direction:column}
    @media (max-width:640px){
      .som-yield-layout{flex-direction:column}
      .som-yield-left,.som-yield-right{flex:1 1 auto;max-width:100%}
      .som-yield-right{border-left:none;border-top:1px solid var(--border);padding-left:0;padding-top:16px}
    }

    .som-yield-rows{display:flex;flex-direction:column;gap:4px}
    .som-yrow{display:flex;align-items:center;gap:12px;width:100%;background:none;border:none;border-radius:6px;
      padding:9px 10px;cursor:pointer;font-family:inherit;text-align:left}
    .som-yrow:hover{background:var(--surface-2)}
    .som-yrow:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
    .som-yrow-name{width:66px;flex:none;font-size:12.5px;font-weight:600;color:var(--muted);
      display:flex;align-items:center;gap:7px}
    .som-yrow-name .som-dot{width:8px;height:8px;border-radius:50%;flex:none;display:inline-block}
    .som-yrow-track{display:block;flex:1;height:8px;border-radius:5px;background:var(--surface-2);overflow:hidden}
    .som-yrow-fill{display:block;height:100%;border-radius:5px;transition:width .2s ease,background .12s ease;min-width:2px}
    .som-yrow-val{width:56px;flex:none;text-align:right;font-size:13px;font-weight:700;color:var(--text);font-variant-numeric:tabular-nums}
    .som-yrow.som-zero .som-yrow-name,.som-yrow.som-zero .som-yrow-val{color:var(--muted-dim);font-weight:500}

    .som-ysel-sub{font-size:11px;color:var(--muted-dim);font-weight:600;font-variant-numeric:tabular-nums;
      white-space:nowrap;text-transform:none;letter-spacing:0}

    .som-yhist{flex:1;display:flex;flex-direction:column}
    .som-yhist-bars{display:flex;align-items:flex-end;gap:1.5px;height:132px}
    .som-yhist-slot{flex:1;height:100%;background:var(--surface-2);border-radius:2px;
      display:flex;align-items:flex-end;overflow:hidden}
    .som-yhist-bar{width:100%;border-radius:1px 1px 0 0;min-height:0;transition:height .2s ease,background .12s ease}
    .som-yhist-ticks{display:flex;justify-content:space-between;font-size:9.5px;color:var(--muted-dim);
      margin-top:5px;font-variant-numeric:tabular-nums}
    .som-yhist-empty{flex:1;display:flex;align-items:center;justify-content:center;min-height:56px;
      font-size:12px;color:var(--muted-dim);border:1px dashed var(--border);border-radius:8px}
    .som-loading{font-size:13px;color:var(--muted-dim);padding:40px 0;text-align:center}

    /* ── 들어보기(2026-08-28) — 플랫폼→채널→에피소드 단계별 선택, 고른 것만 그때그때
       불러온다(전체를 한꺼번에 안 불러와서 빠름). ── */
    .som-listen-cols{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
    @media (max-width:760px){.som-listen-cols{grid-template-columns:1fr}}
    .som-listen-col-label{font-size:11px;color:var(--muted-dim);text-transform:uppercase;
      letter-spacing:.6px;margin-bottom:6px}
    .som-scrollbox{max-height:280px;overflow-y:auto;background:var(--surface);
      border:1px solid var(--border);border-radius:8px}
    .som-scroll-item{display:block;width:100%;text-align:left;background:none;border:none;
      border-bottom:1px solid var(--border);padding:9px 12px;cursor:pointer;font-family:inherit;color:var(--text)}
    .som-scroll-item:last-child{border-bottom:none}
    .som-scroll-item:hover{background:var(--surface-2)}
    .som-scroll-item.som-active{background:rgba(99,179,237,.16)}
    .som-scroll-item .som-si-title{font-size:13px;font-weight:600;color:var(--text);
      white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block}
    .som-scroll-item .som-si-sub{font-size:11px;color:var(--muted-dim);font-variant-numeric:tabular-nums}

    .som-seg-tbl{width:100%;border-collapse:collapse;margin-top:10px;background:var(--bg);
      border-radius:6px;overflow:hidden}
    .som-seg-tbl th{font-size:10px;color:var(--muted);text-transform:uppercase;padding:6px 8px;text-align:left}
    .som-seg-tbl td{padding:6px 8px;border-bottom:1px solid var(--border);font-size:12px;vertical-align:top}
    .som-seg-tbl audio{width:200px;height:28px}
    .som-seg-seek{color:var(--accent);text-decoration:underline;cursor:pointer;white-space:nowrap;font-family:monospace}
    .som-seg-flag{display:inline-block;font-size:9.5px;padding:1px 5px;border-radius:3px;margin-right:3px;
      background:var(--surface-2);color:var(--muted-dim)}

    /* ── 데몬 상태(2026-09-02) — 노드 > GPU > 데몬 카드 계층 ── */
    .daemon-node-title{font-size:14px;font-weight:700;margin:18px 0 10px;color:var(--text)}
    .daemon-node-title:first-child{margin-top:0}
    .daemon-gpu-title{font-size:11px;color:var(--muted);text-transform:uppercase;
      letter-spacing:.03em;margin:12px 0 6px}
    .daemon-row{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:4px}
    .daemon-box{background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:12px 16px;width:196px;color:var(--text)}
    .daemon-box .dbx-head{display:flex;align-items:center;gap:7px;font-size:12px;font-weight:700;
      margin-bottom:7px}
    .dbx-dot{width:8px;height:8px;border-radius:50%;flex:none}
    .dbx-dot.green{background:var(--green);box-shadow:0 0 6px rgba(72,187,120,.8)}
    .dbx-dot.stall{background:var(--yellow);box-shadow:0 0 6px rgba(236,201,75,.8)}
    .dbx-dot.idle{background:var(--red);box-shadow:0 0 6px rgba(252,129,129,.8)}
    .dbx-sub{font-size:11px;color:var(--muted-dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .dbx-status{color:var(--blue)}
    .dbx-status.stall{color:var(--yellow)}
    .dbx-status.idle{color:var(--red)}
    .daemon-empty{color:var(--muted-dim);font-size:12px;padding:20px 0}
  </style>
</head>
<body>
<div class="page">
  <div class="topbar">
    <h1>🎙 크롤러 모니터링</h1>
    <div class="seg">
      <button class="on" id="seg-crawler"><span class="hc-dot unknown" id="hc-crawler"></span>크롤러</button>
      <button id="seg-sommelier"><span class="hc-dot unknown" id="hc-sommelier"></span>소믈리에</button>
    </div>
    <div class="ts" id="ts">—</div>
  </div>

  <div id="crawler-view">
  <div class="subtabs">
    <button class="on" data-tab="status">상태</button>
    <button disabled>티어별<span class="soon">다음</span></button>
    <button disabled>에러 모니터링<span class="soon">다음</span></button>
    <button disabled>사이클별 stat<span class="soon">다음</span></button>
    <button data-tab="keywords">키워드별 stat</button>
  </div>

  <div class="tab-page on" id="page-status">
  <h2 class="section-title">스냅샷</h2>
  <div class="matrix" id="matrix">
    <div class="hd"></div>
    <div class="hd">전체 누적</div>
    <div class="hd">당일 (00:00 KST~)</div>
    <div class="rowlabel"><div class="name">수집시간</div><div class="hint">raw duration_sec 합</div></div>
    <div class="cell"><div class="spin">로딩중...</div></div>
    <div class="cell"><div class="spin">로딩중...</div></div>
    <div class="rowlabel"><div class="name">채널 수</div><div class="hint">등록된 채널</div></div>
    <div class="cell"><div class="spin">로딩중...</div></div>
    <div class="cell"><div class="spin">로딩중...</div></div>
    <div class="rowlabel"><div class="name">에피소드 수</div><div class="hint">다운로드 job 기준</div></div>
    <div class="cell"><div class="spin">로딩중...</div></div>
    <div class="cell"><div class="spin">로딩중...</div></div>
  </div>

  <h2 class="section-title">NAS 용량</h2>
  <div class="nas-card">
    <div class="label">NAS</div>
    <div class="nas-track"><div class="nas-fill" id="nas-fill" style="width:0%"></div></div>
    <div class="nas-val" id="nas-val">—</div>
    <div class="nas-pct" id="nas-pct"></div>
  </div>

  <h2 class="section-title">추세 — 최근 14일 일별 수집시간</h2>
  <div class="trend-card">
    <div class="trend-legend">
      <button class="legend-btn" data-platform="youtube"><span class="dot yt"></span>youtube</button>
      <button class="legend-btn" data-platform="podcast"><span class="dot pod"></span>podcast</button>
      <button class="legend-btn" data-platform="radio"><span class="dot rad"></span>radio</button>
      <span class="note" id="legend-note">오늘(점선 테두리)은 아직 진행중인 값이라 낮게 보일 수 있음</span>
    </div>
    <div class="chart-wrap" id="chart-wrap">
      <div class="gridline" style="top:0"><span class="glabel" id="grid-max">—</span></div>
      <div class="gridline" style="top:50%"><span class="glabel" id="grid-mid">—</span></div>
      <div class="gridline" style="top:100%"><span class="glabel">0h</span></div>
      <div class="bars" id="chart-bars"><div class="spin">로딩중...</div></div>
      <svg class="trend-line-svg" id="trend-line-svg"></svg>
    </div>
    <div class="chart-labels" id="chart-labels"></div>
  </div>
  </div><!-- /page-status -->

  <div class="tab-page" id="page-keywords">
    <h2 class="section-title">모니터링 — 최근 <span id="kw-cycles">20</span>사이클 기준</h2>
    <p class="hint">
      <b>"최근 N사이클"은 사이클 수 기준입니다(날짜 아님)</b> — 사이클 주기가 일정하지 않아 하루에 몇 번 도는지 들쭉날쭉하므로,
      날짜로 자르면 키워드마다 표본 크기가 달라져 신규율 비교가 불공정해집니다.
      <b>YouTube</b>는 검색량이 키워드마다 거의 똑같은 고정값(최대 200개)이라 그걸 막대로 그리면 다 같은 높이로만 보여서,
      실제로 갈리는 값인 <b>신규율(%) = 신규 등록 채널 수 ÷ 채널 검색 수</b>를 막대 높이로 씁니다.
      <b>Podcast</b>는 검색량이 카테고리마다 실제로 달라서 막대(검색량) 자체가 의미 있고, 거기에 신규율(%) 선을 겹쳐서 같이 봅니다.
      <span style="color:var(--red)">⚠</span> = 최근 <span class="kw-recent">5</span>사이클 신규율이 그 이전보다 뚜렷이 낮아진 경우(누적 신규율엔 안 드러나는 "방금 끊긴" 신호).
      막대를 클릭하면 그 카테고리의 사이클별 추이가 각 패널 아래에 펼쳐지고, 아래 관리 표도 그 카테고리만 필터링됩니다.
    </p>

    <div class="kw-panels">
      <div class="kw-panel">
        <h3>YouTube</h3>
        <div class="sub">검색어(키워드) 단위 — discovery_keywords 관리 대상 · 검색 결과 최대 200개까지만 수집</div>
        <div class="kw-legend">
          <span><span class="sw" style="background:var(--plat-youtube);opacity:.55"></span>막대 = 신규율(%), 누적</span>
        </div>
        <div class="kw-chart-wrap"><div class="kw-chart" id="kw-chart-yt"><div class="spin">로딩중...</div></div></div>
        <div class="axis-label">X축: <b>검색어(키워드)</b> — 가나다순(카테고리별 묶음), 시계열 아님</div>
        <div class="kw-detail" id="kw-detail-yt"></div>
      </div>
      <div class="kw-panel">
        <h3>Podcast</h3>
        <div class="sub">카테고리 단위 — apple_podcast 검색('/'는 쪼개서 각각 검색) + apple_chart 순회 합산</div>
        <div class="kw-legend">
          <span><span class="sw" style="background:var(--plat-podcast);opacity:.55"></span>막대 = 채널 검색 수</span>
          <span><span class="sw" style="background:var(--text)"></span>선 = 신규율(%, 자기 범위)</span>
        </div>
        <div class="kw-chart-wrap" id="kw-chart-pod-wrap">
          <div class="kw-chart" id="kw-chart-pod"><div class="spin">로딩중...</div></div>
          <svg class="combo-line-svg" id="kw-combo-svg"></svg>
        </div>
        <div class="axis-label">X축: <b>카테고리</b> — 가나다순, 시계열 아님</div>
        <div class="kw-detail" id="kw-detail-pod"></div>
      </div>
    </div>

    <h2 class="section-title">키워드 관리 (YouTube)</h2>
    <p class="hint">Podcast/Chart는 카테고리 기반으로 자동 실행돼 별도 관리 UI가 없습니다 — 카테고리를 바꾸려면 아래에서 새 키워드를 그 카테고리로 추가하세요.
      "비활성화"는 행을 지우지 않고 <b>active=0</b>으로만 바꿉니다(다음 사이클부터 크롤러가 안 씀, 언제든 되돌릴 수 있음).
      <span id="kw-filter-note" style="display:none;color:var(--text)"></span></p>
    <div class="kw-tablewrap">
      <table>
        <thead><tr><th>카테고리</th><th>키워드</th><th>누적 합계</th><th>신규율</th><th>상태</th><th>조치</th></tr></thead>
        <tbody id="kw-tbody"><tr><td colspan="6" class="spin">로딩중...</td></tr></tbody>
      </table>
    </div>
    <div class="add-form">
      <input class="cat" id="kw-add-category" placeholder="카테고리 (예: 시사/뉴스)">
      <input class="kw" id="kw-add-keyword" placeholder="새 키워드 문구">
      <button class="btn primary" id="kw-add-btn">추가</button>
    </div>
  </div><!-- /page-keywords -->
  </div><!-- /crawler-view -->

  <div id="sommelier-view" style="display:none">
  <div class="subtabs">
    <button class="on" data-tab="som-status">상태</button>
    <button data-tab="som-daemons">데몬 상태</button>
    <button disabled>Speaker<span class="soon">다음</span></button>
    <button data-tab="som-listen">들어보기</button>
  </div>

  <div class="tab-page on" id="page-som-status">
    <div class="som-filterbar">
      <span class="som-flabel">처리분 기준</span>
      <button type="button" class="som-filter-btn" id="som-sw-ko" aria-pressed="false">
        <span class="som-stext">한국어만</span>
      </button>
      <button type="button" class="som-filter-btn" id="som-sw-dem" aria-pressed="false">
        <span class="som-stext">음악제거 제외</span>
      </button>
      <button type="button" class="som-filter-btn" id="som-sw-sep" aria-pressed="false">
        <span class="som-stext">겹침 제외</span>
      </button>
    </div>

    <div id="som-loading" class="som-loading">불러오는 중...</div>

    <div id="som-content" style="display:none">
      <div class="som-blocks">
        <div class="som-block">
          <p class="som-block-label">확보 시간 — 목표 100만h 대비</p>
          <div class="som-headline">
            <div class="som-num" id="som-time-num">–<span class="som-unit">h</span></div>
            <span class="som-pct-pill" id="som-time-pill">–</span>
          </div>
          <div class="som-goal-track">
            <div class="som-goal-fill" id="som-time-bar" style="width:0%"></div>
            <div class="som-goal-tick" style="left:3%"></div>
            <div class="som-goal-tick" style="left:13%"></div>
            <div class="som-goal-tick-label" style="left:3%">1차</div>
            <div class="som-goal-tick-label" style="left:13%">2차</div>
            <div class="som-goal-tick-label som-end" style="left:100%">3차</div>
          </div>
          <div class="som-plat-divider"><span>플랫폼별</span></div>
          <div class="som-plat-rows" id="som-time-plat-rows"></div>
          <div class="som-foot-note">
            1차 3만h, 2차 13만h, 3차 100만h. 플랫폼별 목표 비율 radio:podcast:youtube = 3:3:2.
          </div>
        </div>

        <div class="som-block">
          <p class="som-block-label">확보 개수 — 세그먼트(발화) 수</p>
          <div class="som-headline">
            <div class="som-num" id="som-count-num">–<span class="som-unit">건</span></div>
          </div>
          <div class="som-stack-bar" id="som-count-stack-bar"></div>
          <div class="som-plat-divider"><span>플랫폼별</span></div>
          <div class="som-plat-rows" id="som-count-plat-rows"></div>
        </div>
      </div>

      <div class="som-block">
        <p class="som-block-label">추세 — 최근 14일 일별 확보시간 (위 필터 버튼 기준)</p>
        <div class="trend-legend">
          <button class="legend-btn" data-som-platform="youtube"><span class="dot yt"></span>youtube</button>
          <button class="legend-btn" data-som-platform="podcast"><span class="dot pod"></span>podcast</button>
          <button class="legend-btn" data-som-platform="radio"><span class="dot rad"></span>radio</button>
          <span class="note" id="som-legend-note">오늘(점선 테두리)은 아직 진행중인 값이라 낮게 보일 수 있음</span>
        </div>
        <div class="chart-wrap" id="som-chart-wrap">
          <div class="gridline" style="top:0"><span class="glabel" id="som-grid-max">—</span></div>
          <div class="gridline" style="top:50%"><span class="glabel" id="som-grid-mid">—</span></div>
          <div class="gridline" style="top:100%"><span class="glabel">0h</span></div>
          <div class="bars" id="som-chart-bars"><div class="spin">로딩중...</div></div>
          <svg class="trend-line-svg" id="som-trend-line-svg"></svg>
        </div>
        <div class="chart-labels" id="som-chart-labels"></div>
      </div>

      <div class="som-block">
        <div class="som-block-label-row">
          <p class="som-block-label">수율 — 에피소드별(세그먼트합/원본) 비율의 평균 · 원본=소믈리에 실측 길이</p>
          <span class="som-ysel-sub" id="som-ysel-sub">–</span>
        </div>
        <div class="som-yield-layout">
          <div class="som-yield-left">
            <div class="som-yield-rows" id="som-yield-chart"></div>
          </div>
          <div class="som-yield-right">
            <div class="som-yhist" id="som-yhist"></div>
          </div>
        </div>
      </div>

      <div class="som-blocks">
        <div class="som-block">
          <p class="som-block-label">처리 완료 시간 — 다운로드 완료 대비, 에피소드별</p>
          <div class="som-headline">
            <div class="som-num" id="som-proc-time-num">–<span class="som-unit">h</span></div>
            <span class="som-pct-pill" id="som-proc-time-pill">–</span>
          </div>
          <div class="som-overall-bar"><div class="som-fill" id="som-proc-time-bar" style="width:0%"></div></div>
          <div class="som-plat-divider"><span>플랫폼별</span></div>
          <div class="som-plat-rows" id="som-proc-time-plat-rows"></div>
          <div class="som-foot-note">
            분자: 처리 완료(jobs stage='process' status='done')된 에피소드의 <b>소믈리에 실측
            audio_duration_sec 합</b> ÷ 3600. 분모(다운로드 완료 전체)는 미처리 에피소드까지 포함해야
            해서 여전히 duration_sec 기준.
          </div>
        </div>

        <div class="som-block">
          <p class="som-block-label">처리 완료 개수 — 다운로드 완료 대비, 에피소드별</p>
          <div class="som-headline">
            <div class="som-num" id="som-proc-count-num">–<span class="som-unit">건</span></div>
            <span class="som-pct-pill" id="som-proc-count-pill">–</span>
          </div>
          <div class="som-overall-bar"><div class="som-fill" id="som-proc-count-bar" style="width:0%"></div></div>
          <div class="som-plat-divider"><span>플랫폼별</span></div>
          <div class="som-plat-rows" id="som-proc-count-plat-rows"></div>
          <div class="som-foot-note">
            분자: 처리 완료된 에피소드 건수(episode_url 매칭). 분모: jobs(stage='download', status='done') 건수.
            위 필터 버튼과 무관 — "몇 건을 시도해서 끝냈는지"만 본다(품질 필터는 위 확보 시간/개수에서).
          </div>
        </div>
      </div>

    </div>
  </div><!-- /page-som-status -->

  <div class="tab-page" id="page-som-listen">
    <div class="som-filterbar">
      <span class="som-flabel">플랫폼</span>
      <button type="button" class="som-filter-btn som-active" data-listen-platform="radio">
        <span class="som-stext">radio</span>
      </button>
      <button type="button" class="som-filter-btn" data-listen-platform="podcast">
        <span class="som-stext">podcast</span>
      </button>
      <button type="button" class="som-filter-btn" data-listen-platform="youtube">
        <span class="som-stext">youtube</span>
      </button>
    </div>

    <div class="som-listen-cols">
      <div>
        <div class="som-listen-col-label">채널 <span id="som-listen-channel-count"></span></div>
        <div class="som-scrollbox" id="som-listen-channels"><div class="som-loading">불러오는 중...</div></div>
      </div>
      <div>
        <div class="som-listen-col-label">에피소드 <span id="som-listen-episode-count"></span></div>
        <div class="som-scrollbox" id="som-listen-episodes"><div class="som-loading">채널을 먼저 선택하세요</div></div>
      </div>
    </div>

    <div class="som-block" id="som-listen-segwrap" style="display:none">
      <p class="som-block-label">세그먼트 — <span id="som-listen-eptitle"></span></p>
      <div class="som-filterbar">
        <span class="som-flabel">필터 (클릭해서 전체→제외→이것만 순환)</span>
        <button type="button" class="som-filter-btn" id="som-seg-f-ko" data-crit="ko" data-state="all">
          <span class="som-stext">한국어(KO): 전체</span>
        </button>
        <button type="button" class="som-filter-btn" id="som-seg-f-dem" data-crit="demucs" data-state="all">
          <span class="som-stext">음악제거: 전체</span>
        </button>
        <button type="button" class="som-filter-btn" id="som-seg-f-ovl" data-crit="overlap" data-state="all">
          <span class="som-stext">겹침: 전체</span>
        </button>
        <button type="button" class="som-filter-btn" id="som-seg-f-short" data-crit="short" data-state="all">
          <span class="som-stext">1초미만: 전체</span>
        </button>
        <span class="som-flabel" id="som-seg-f-count"></span>
      </div>
      <div id="som-listen-segments"></div>
    </div>
  </div><!-- /page-som-listen -->

  <div class="tab-page" id="page-som-daemons">
    <div id="daemon-grid"><div class="spin">로딩중...</div></div>
  </div><!-- /page-som-daemons -->
  </div><!-- /sommelier-view -->
</div>

<script>
var PLAT_VAR = {youtube:'--plat-youtube', podcast:'--plat-podcast', radio:'--plat-radio'};
var PLAT_NAME = {youtube:'youtube', podcast:'podcast', radio:'radio'};
var STACK_ORDER = ['radio', 'podcast', 'youtube'];
var DEFAULT_NOTE = '오늘(점선 테두리)은 아직 진행중인 값이라 낮게 보일 수 있음';
var activePlatform = null;
var DAYS = [];
var SCALE_MAX = 10;

function fmt1(n){ return (Math.round(n * 10) / 10).toFixed(1); }

function loadSnapshot(){
  fetch('/api/monitoring/snapshot').then(function(r){ return r.json(); }).then(function(d){
    renderMatrix(d);
    var fill = document.getElementById('nas-fill');
    var pct = d.nas.limit_gb > 0 ? (d.nas.used_gb / d.nas.limit_gb * 100) : 0;
    fill.style.width = Math.min(pct, 100) + '%';
    fill.className = 'nas-fill' + (pct > 90 ? ' danger' : pct > 75 ? ' warn' : '');
    document.getElementById('nas-val').textContent = d.nas.used_gb + ' GB / ' + d.nas.limit_gb + ' GB';
    document.getElementById('nas-pct').textContent = fmt1(pct) + '%';

    var hc = document.getElementById('hc-crawler');
    var h = d.health.crawler;
    hc.className = 'hc-dot ' + (h.ok ? 'ok' : 'down');
    hc.title = h.last_activity_at
      ? (h.ok ? '정상' : '응답없음') + ' — 마지막 활동 ' + Math.round((h.seconds_since || 0) / 60) + '분 전'
      : '활동 기록 없음';

    // 아래(소믈리에 탭)에 있던 별도 "갱신: ... KST" 표시를 없애고 여기 하나로
    // 통일(2026-09-02, 사용자 피드백) — 예전 것은 서버 datetime.now()가 실제로는
    // UTC인데 "KST"라고 잘못 라벨링돼 있었음(실측 확인, 2026-09-02 GPU6 사고
    // 조사 때 서버 시계가 UTC라는 걸 이미 확인함). 여기는 timeZone을 명시해서
    // 브라우저 로캘과 무관하게 항상 실제 KST를 보여준다.
    document.getElementById('ts').textContent = '갱신: ' + new Date().toLocaleString('ko-KR',
      {timeZone: 'Asia/Seoul', year: 'numeric', month: '2-digit', day: '2-digit',
       hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false}) + ' KST';
  }).catch(function(err){
    document.getElementById('matrix').querySelectorAll('.cell').forEach(function(c){
      c.innerHTML = '<div class="spin" style="color:var(--red)">오류: ' + err + '</div>';
    });
  });
}

function platChips(counts, unit, plus){
  return ['youtube', 'podcast', 'radio'].map(function(p){
    var v = counts[p] || 0;
    var dc = p === 'youtube' ? 'yt' : p === 'podcast' ? 'pod' : 'rad';
    var vt = unit === 'h' ? fmt1(v) + 'h' : v.toLocaleString();
    return '<span class="chip"><span class="dot ' + dc + '"></span>' + p +
      ' <span class="v">' + (plus ? '+' : '') + vt + '</span></span>';
  }).join('');
}

function renderMatrix(d){
  var cells = document.querySelectorAll('#matrix .cell');
  // 수집시간 · 전체 누적
  cells[0].innerHTML = '<div class="big">' + fmt1(d.hours.total) + 'h</div>' +
    '<div class="chips">' + platChips(d.hours.platform_total, 'h') + '</div>';
  // 수집시간 · 당일
  cells[1].innerHTML = '<div class="big">' + fmt1(d.hours.today) + 'h</div>' +
    '<div class="chips">' + platChips(d.hours.platform_today, 'h') + '</div>';
  // 채널 수 · 전체 누적
  cells[2].innerHTML = '<div class="big">' + d.channels.total.toLocaleString() +
    ' <span class="note" style="color:var(--yellow)" ' +
    'title="더 이상 자동으로 수집을 시도하지 않는 채널 수 — 사람이 직접 확인하고 풀어줘야 다시 수집됩니다. ' +
    '주로 채널이 삭제/해지됐거나, 접근 실패가 오래 누적된 경우입니다">(차단 ' + d.channels.blocked + ')</span></div>' +
    '<div class="chips">' + platChips(d.channels.platform_total, 'n') + '</div>';
  // 채널 수 · 당일
  cells[3].innerHTML = '<div class="big">+' + d.channels.new_today + '</div>' +
    '<div class="chips">' + platChips(d.channels.platform_new_today, 'n', true) + '</div>';
  // 에피소드 수 · 전체 누적
  var rate = d.episodes.success_rate;
  cells[4].innerHTML = '<div class="big">' + d.episodes.done.toLocaleString() +
    (rate == null ? '' : ' <span class="note" style="color:var(--green)" ' +
      'title="시도한 다운로드 중 완료된 비율 — 완료 ÷ (완료 + 실패). 실패는 주로 호스팅 서버 문제, ' +
      '접근 제한(연령/멤버십), 일시적 네트워크 오류 등입니다">(성공률 ' + rate + '%)</span>') + '</div>' +
    '<div class="chips">' + platChips(d.episodes.platform_total, 'n') + '</div>';
  // 에피소드 수 · 당일
  var rateToday = d.episodes.success_rate_today;
  cells[5].innerHTML = '<div class="big">' + d.episodes.done_today.toLocaleString() +
    (rateToday == null ? '' : ' <span class="note" style="color:var(--green)" ' +
      'title="오늘 시도한 다운로드 중 완료된 비율 — 완료 ÷ (완료 + 실패). 실패는 주로 호스팅 서버 문제, ' +
      '접근 제한(연령/멤버십), 일시적 네트워크 오류 등입니다">(성공률 ' + rateToday + '%)</span>') + '</div>' +
    '<div class="chips">' + platChips(d.episodes.platform_today, 'n') + '</div>';
}

function tooltip(d){
  var total = d.youtube + d.podcast + d.radio;
  return d.date + (d.today ? '(오늘, 진행중)' : '') + ' · ' + fmt1(total) + 'h ' +
    '(youtube ' + fmt1(d.youtube) + 'h · podcast ' + fmt1(d.podcast) + 'h · radio ' + fmt1(d.radio) + 'h)';
}

function renderBars(){
  var barsEl = document.getElementById('chart-bars');
  barsEl.innerHTML = DAYS.map(function(d){
    var total = d.youtube + d.podcast + d.radio;
    var pct = (total / SCALE_MAX * 100).toFixed(1);
    var segs = STACK_ORDER.map(function(p){
      var dim = activePlatform && activePlatform !== p;
      return '<div class="bar-seg" style="flex:' + Math.max(d[p] * 10, 0.01) +
        ';background:var(' + PLAT_VAR[p] + ');opacity:' + (dim ? 0.15 : 1) + '"></div>';
    }).join('');
    var labelVal = activePlatform ? d[activePlatform] : total;
    var labelColor = activePlatform ? 'var(' + PLAT_VAR[activePlatform] + ')' : '';
    return '<div class="bar-col' + (d.today ? ' today' : '') + '" title="' + tooltip(d) + '">' +
      '<span class="bar-total"' + (labelColor ? ' style="color:' + labelColor + '"' : '') + '>' +
      fmt1(labelVal) + 'h</span>' +
      '<div class="bar-stack" style="height:' + pct + '%">' + segs + '</div></div>';
  }).join('');

  document.getElementById('chart-labels').innerHTML = DAYS.map(function(d){
    return '<span class="lbl' + (d.today ? ' today' : '') + '">' + d.date + (d.today ? '(오늘)' : '') + '</span>';
  }).join('');
}

function renderLine(){
  var svg = document.getElementById('trend-line-svg');
  if(!activePlatform){ svg.innerHTML = ''; return; }
  var wrap = document.getElementById('chart-wrap');
  var wrapRect = wrap.getBoundingClientRect();
  var cols = document.querySelectorAll('#chart-bars .bar-col');
  if(!cols.length || !wrapRect.width){ return; }
  var color = 'var(' + PLAT_VAR[activePlatform] + ')';
  var pts = [];
  cols.forEach(function(col, i){
    var rect = col.getBoundingClientRect();
    var x = rect.left + rect.width / 2 - wrapRect.left;
    var val = DAYS[i][activePlatform];
    var y = wrapRect.height - (val / SCALE_MAX * wrapRect.height);
    pts.push({x: x, y: y, today: DAYS[i].today});
  });
  svg.setAttribute('viewBox', '0 0 ' + wrapRect.width + ' ' + wrapRect.height);
  var polyPoints = pts.map(function(p){ return p.x.toFixed(1) + ',' + p.y.toFixed(1); }).join(' ');
  var circles = pts.map(function(p){
    return '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + (p.today ? 3.4 : 2.6) +
      '" fill="' + color + '"' + (p.today ? ' stroke="var(--bg)" stroke-width="1.5"' : '') + '/>';
  }).join('');
  svg.innerHTML = '<polyline points="' + polyPoints + '" fill="none" stroke="' + color +
    '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>' + circles;
}

function setActive(p){
  activePlatform = (activePlatform === p) ? null : p;
  document.querySelectorAll('.legend-btn').forEach(function(b){
    b.classList.toggle('is-active', b.dataset.platform === activePlatform);
  });
  document.getElementById('legend-note').textContent = activePlatform
    ? PLAT_NAME[activePlatform] + '만 보는 중 — 추세선 표시. 다시 클릭하면 전체 보기로 돌아갑니다'
    : DEFAULT_NOTE;
  renderBars();
  requestAnimationFrame(renderLine);
}

function loadDaily(){
  fetch('/api/monitoring/daily?days=14').then(function(r){ return r.json(); }).then(function(d){
    DAYS = d.days;
    var maxTotal = DAYS.reduce(function(m, day){
      return Math.max(m, day.youtube + day.podcast + day.radio);
    }, 1);
    SCALE_MAX = Math.max(maxTotal * 1.25, 1);
    document.getElementById('grid-max').textContent = Math.round(SCALE_MAX) + 'h';
    document.getElementById('grid-mid').textContent = Math.round(SCALE_MAX / 2) + 'h';
    renderBars();
    requestAnimationFrame(renderLine);
  }).catch(function(err){
    document.getElementById('chart-bars').innerHTML =
      '<div class="spin" style="color:var(--red)">오류: ' + err + '</div>';
  });
}

document.querySelectorAll('.legend-btn').forEach(function(b){
  b.addEventListener('click', function(){ setActive(b.dataset.platform); });
});
window.addEventListener('resize', function(){ requestAnimationFrame(renderLine); });

loadSnapshot();
loadDaily();
// 상단 크롤러/소믈리에 토글의 신호등을 처음부터 채우려고(2026-09-02) —
// 소믈리에 뷰를 아직 한 번도 안 열어도(somLoaded 안 켜져도) 데몬 상태는
// 가볍게 미리 불러온다. loadSommelierStatus()(전체 소믈리에 통계, 더 무거움)는
// 여기서 안 부름 — 그건 기존대로 사용자가 소믈리에 뷰를 열 때 지연 로딩.
loadDaemons();
setInterval(loadDaemons, 60000);
setInterval(loadSnapshot, 60000);

// ── 키워드별 stat 탭 ────────────────────────────────────────────────────────
var YT_COLOR = 'var(--plat-youtube)';
var POD_COLOR = 'var(--plat-podcast)';
var ytEntries = [], podEntries = [], selectedCategory = null;
var kwLoaded = false, recentCycles = 5;

// ── 데몬 상태(2026-09-02) — 노드 > GPU > 데몬 카드 ──────────────────────────
var daemonRefreshTimer = null;

function loadDaemons(){
  fetch('/api/monitoring/sommelier/daemons')
    .then(function(r){ return r.json(); })
    .then(function(data){ renderDaemons(data.daemons || []); })
    .catch(function(){
      document.getElementById('daemon-grid').innerHTML =
        '<div class="daemon-empty">불러오기 실패 — 새로고침을 눌러보세요.</div>';
    });
}

function startDaemonAutoRefresh(){
  if(daemonRefreshTimer) return;
  daemonRefreshTimer = setInterval(loadDaemons, 30000);
}
function stopDaemonAutoRefresh(){
  if(!daemonRefreshTimer) return;
  clearInterval(daemonRefreshTimer);
  daemonRefreshTimer = null;
}

function updateSommelierHealthDot(list){
  // 상단(크롤러/소믈리에 토글) 신호등 — 데몬 하나라도 idle(빨강)이면 빨강,
  // 없고 stall(노랑)이 하나라도 있으면 노랑, 전부 정상이면 초록(2026-09-02).
  var hc = document.getElementById('hc-sommelier');
  if(!hc) return;
  if(!list.length){ hc.className = 'hc-dot unknown'; return; }
  var hasIdle = list.some(function(d){ return d.status === 'idle'; });
  var hasStall = list.some(function(d){ return d.status === 'stall'; });
  hc.className = 'hc-dot ' + (hasIdle ? 'down' : (hasStall ? 'warn' : 'ok'));
}

function renderDaemons(list){
  updateSommelierHealthDot(list);
  var grid = document.getElementById('daemon-grid');
  if(!list.length){
    grid.innerHTML = '<div class="daemon-empty">최근 1일 내 활동한 데몬이 없습니다.</div>';
    return;
  }
  // 노드 > GPU로 묶기 (2026-09-30: node-a/node-b 동시 운영 대응 — 실제 노드값으로 묶는다)
  var byNode = {};
  list.forEach(function(d){
    byNode[d.node] = byNode[d.node] || {};
    byNode[d.node][d.gpu] = byNode[d.node][d.gpu] || [];
    byNode[d.node][d.gpu].push(d);
  });

  var html = '';
  Object.keys(byNode).sort().forEach(function(node){
    html += '<div class="daemon-node-title">🖥 ' + node + '</div>';
    var gpus = byNode[node];
    Object.keys(gpus).map(Number).sort(function(a, b){ return a - b; }).forEach(function(gpu){
      html += '<div class="daemon-gpu-title">GPU ' + gpu + '</div><div class="daemon-row">';
      gpus[gpu].sort(function(a, b){ return a.daemon_idx - b.daemon_idx; }).forEach(function(d){
        var statusCls = d.status === 'stall' ? 'stall' : (d.status === 'idle' ? 'idle' : '');
        html += '<div class="daemon-box">'
          + '<div class="dbx-head"><span class="dbx-dot ' + d.status + '"></span>데몬 ' + d.daemon_idx + '</div>'
          + '<div class="dbx-sub dbx-status ' + statusCls + '">' + d.status_line + '</div>'
          + '<div class="dbx-sub">마지막 완료 ' + (d.last_completed || '—') + '</div>'
          + '</div>';
      });
      html += '</div>';
    });
  });
  grid.innerHTML = html;
}

function sum(a){ return a.reduce(function(x, y){ return x + y; }, 0); }
function rateOf(raw, nw){ return raw ? nw / raw * 100 : 0; }
function rateClass(r){ return r < 0.1 ? 'r-dead' : r < 0.3 ? 'r-low' : 'r-ok'; }

function windowRate(raw, nw, from, to){
  var r = sum(raw.slice(from, to)), n = sum(nw.slice(from, to));
  return {raw: r, new_: n, rate: r ? n / r * 100 : 0};
}

function buildEntries(rows, labelKey){
  return rows.map(function(e){
    var rawSum = sum(e.raw), newSum = sum(e.new);
    var cut = Math.max(e.raw.length - recentCycles, 0);
    var recent = windowRate(e.raw, e.new, cut, e.raw.length);
    var prior = windowRate(e.raw, e.new, 0, cut);
    // "잘 가다가 방금 끊긴" 신호 — 이전 구간엔 신규가 제법 나왔는데 최근 구간에서
    // 신규율이 절반 이하로 주저앉은 경우만 표시(누적 신규율로는 안 드러난다).
    var drop = prior.raw > 0 && prior.rate > 0.15 && recent.rate < prior.rate * 0.4;
    return {
      label: e[labelKey], category: e.category, keywordId: e.keyword_id,
      active: e.active, raw: e.raw, new_: e.new,
      rawSum: rawSum, newSum: newSum, rate: rateOf(rawSum, newSum),
      recent: recent, prior: prior, drop: drop,
    };
  }).sort(function(a, b){
    return a.category.localeCompare(b.category, 'ko') || a.label.localeCompare(b.label, 'ko');
  });
}

function renderKwChart(containerId, entries, color, combo){
  var maxVal = combo
    ? Math.max.apply(null, entries.map(function(e){ return e.rawSum; }).concat([1]))
    : Math.max.apply(null, entries.map(function(e){ return e.rate; }).concat([0.01]));
  var chart = document.getElementById(containerId);
  if(!entries.length){ chart.innerHTML = '<div class="spin">데이터 없음</div>'; return; }
  chart.innerHTML = entries.map(function(e, i){
    var barVal = combo ? e.rawSum : e.rate;
    var barH = Math.max(barVal / maxVal * 100, barVal === 0 ? 2 : 4);
    return '<div class="barcol" data-cat="' + e.category + '" title="' + e.label +
      ' · 채널 검색 수 ' + e.rawSum.toLocaleString() + ' / 신규 등록 채널 수 ' + e.newSum +
      ' (신규율 ' + e.rate.toFixed(2) + '%)">' +
      '<span class="pct ' + rateClass(e.rate) + '">' + (e.drop ? '⚠' : '') + e.rate.toFixed(2) + '%</span>' +
      '<div class="bar-raw" style="height:' + barH + '%;background:' + color + ';opacity:.55"></div>' +
      '</div>';
  }).join('');
  chart.querySelectorAll('.barcol').forEach(function(col){
    col.addEventListener('click', function(){
      var cat = col.dataset.cat;
      selectKwCategory(selectedCategory === cat ? null : cat);
    });
  });
  if(combo) requestAnimationFrame(function(){ renderComboLine(combo.wrapId, combo.svgId, entries); });
}

function renderComboLine(wrapId, svgId, entries){
  var wrap = document.getElementById(wrapId), svg = document.getElementById(svgId);
  if(!wrap || !svg) return;
  var wr = wrap.getBoundingClientRect();
  var cols = wrap.querySelectorAll('.barcol');
  if(!cols.length || !wr.width){ svg.innerHTML = ''; return; }
  var maxRate = Math.max.apply(null, entries.map(function(e){ return e.rate; }).concat([0.01]));
  var pad = wr.height * 0.06, pts = [];
  cols.forEach(function(col, i){
    var r = col.getBoundingClientRect();
    pts.push({x: r.left + r.width / 2 - wr.left,
              y: (wr.height - pad) - (entries[i].rate / maxRate) * (wr.height - pad * 2)});
  });
  svg.setAttribute('viewBox', '0 0 ' + wr.width + ' ' + wr.height);
  svg.innerHTML = '<polyline points="' +
    pts.map(function(p){ return p.x.toFixed(1) + ',' + p.y.toFixed(1); }).join(' ') +
    '" fill="none" stroke="var(--text)" stroke-width="1.8"/>' +
    pts.map(function(p){ return '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) +
      '" r="2.4" fill="var(--text)"/>'; }).join('');
}

function pointsFor(vals, max, w, h){
  var n = vals.length, pad = h * 0.12;
  return vals.map(function(v, i){
    return {x: n > 1 ? (i / (n - 1)) * w : 0,
            y: (h - pad) - (v / max) * (h - pad * 2)};
  });
}

// showArea=true(Podcast): 배경 면적 = 채널 검색 수(카테고리마다 실제로 달라 맥락이 됨)
// showArea=false(YouTube): 검색량이 고정이라 배경은 정보가 없어 캡션 한 줄로만 표시
function kwSparkline(raw, nw, color, showArea){
  var w = 300, h = 46;
  var rate = raw.map(function(r, i){ return r ? nw[i] / r * 100 : 0; });
  var ratePts = pointsFor(rate, Math.max.apply(null, rate.concat([0.01])), w, h);
  var areaMarkup = '';
  if(showArea){
    var rawPts = pointsFor(raw, Math.max.apply(null, raw.concat([1])), w, h);
    var rawLine = rawPts.map(function(p){ return p.x.toFixed(1) + ',' + p.y.toFixed(1); }).join(' ');
    areaMarkup = '<path d="M' + rawPts[0].x.toFixed(1) + ',' + h + ' L' + rawLine + ' L' +
      rawPts[rawPts.length - 1].x.toFixed(1) + ',' + h + ' Z" fill="' + color + '" fill-opacity=".18"/>';
  }
  var markers = '', labels = '';
  for(var i = 0; i < raw.length; i++){
    var tip = '사이클 ' + (i + 1) + ': 검색 채널수 ' + raw[i] + ' / 신규 등록 채널수 ' + nw[i] +
      ' (신규율 ' + rate[i].toFixed(1) + '%)';
    markers += '<circle cx="' + ratePts[i].x.toFixed(1) + '" cy="' + ratePts[i].y.toFixed(1) +
      '" r="2.2" fill="' + color + '"><title>' + tip + '</title></circle>';
    if(nw[i] > 0){
      labels += '<span class="lbl" style="left:' + (i / Math.max(raw.length - 1, 1) * 100).toFixed(1) +
        '%" title="' + tip + '">' + rate[i].toFixed(1) + '%</span>';
    }
  }
  var minRaw = Math.min.apply(null, raw), maxRaw = Math.max.apply(null, raw);
  var footer = showArea
    ? '<div class="kw-legend" style="margin:2px 0 0">' +
      '<span><span class="sw" style="background:' + color + ';opacity:.35"></span>배경 = 채널 검색 수(자기 범위)</span>' +
      '<span><span class="sw" style="background:' + color + '"></span>선 = 신규율%(자기 범위)</span></div>'
    : '<div style="font-size:10.5px;color:var(--muted-dim);margin-top:2px">' +
      (minRaw === maxRaw ? '검색 채널수 매 사이클 ' + minRaw + '개(고정)'
                         : '검색 채널수 사이클당 ' + minRaw + '~' + maxRaw + '개') +
      ' · 선은 사이클별 신규율(%)</div>';
  return '<div class="dspark-wrap"><div class="dspark-labels">' + labels + '</div>' +
    '<div class="dspark"><svg viewBox="0 0 ' + w + ' ' + h + '" preserveAspectRatio="none" width="100%" height="' + h + '">' +
    areaMarkup + '<polyline points="' +
    ratePts.map(function(p){ return p.x.toFixed(1) + ',' + p.y.toFixed(1); }).join(' ') +
    '" fill="none" stroke="' + color + '" stroke-width="2"/>' + markers + '</svg></div>' + footer + '</div>';
}

function kwEntryBlock(e, color, showArea){
  var up = e.recent.rate > e.prior.rate * 1.5;
  var cmpClass = e.drop ? 'drop' : (up ? 'up' : '');
  var cmpText = e.drop ? '최근 급감 ⚠' : (up ? '최근 상승' : '변동 없음');
  return '<div style="margin-bottom:14px">' +
    '<div class="dh"><span class="name">' + e.label + '</span>' +
    '<span class="rate">신규율 ' + e.rate.toFixed(2) + '% · 검색 ' + e.rawSum.toLocaleString() +
    ' / 신규 ' + e.newSum + '</span></div>' +
    kwSparkline(e.raw, e.new_, color, showArea) +
    '<div class="drow"><span>사이클 1</span><span>사이클 ' + e.raw.length + '(최근)</span></div>' +
    '<div class="compare">이전 신규율 <b>' + e.prior.rate.toFixed(2) + '%</b> → 최근 ' + recentCycles +
    '사이클 <b>' + e.recent.rate.toFixed(2) + '%</b> <span class="' + cmpClass + '">' + cmpText + '</span></div></div>';
}

function selectKwCategory(cat){
  selectedCategory = cat;
  document.querySelectorAll('#page-keywords .barcol').forEach(function(c){
    c.classList.toggle('selected', !!cat && c.dataset.cat === cat);
  });
  var dy = document.getElementById('kw-detail-yt'), dp = document.getElementById('kw-detail-pod');
  if(!cat){
    dy.classList.remove('open'); dy.innerHTML = '';
    dp.classList.remove('open'); dp.innerHTML = '';
  } else {
    var ys = ytEntries.filter(function(e){ return e.category === cat; });
    var ps = podEntries.filter(function(e){ return e.category === cat; });
    dy.innerHTML = ys.length ? ys.map(function(e){ return kwEntryBlock(e, YT_COLOR, false); }).join('')
      : '<div class="spin">"' + cat + '" 카테고리의 YouTube 키워드 없음</div>';
    dp.innerHTML = ps.length ? ps.map(function(e){ return kwEntryBlock(e, POD_COLOR, true); }).join('')
      : '<div class="spin">"' + cat + '" 카테고리의 Podcast 데이터 없음</div>';
    dy.classList.add('open'); dp.classList.add('open');
  }
  renderKwTable(cat ? ytEntries.filter(function(e){ return e.category === cat; }) : ytEntries);
  var note = document.getElementById('kw-filter-note');
  if(cat){ note.style.display = ''; note.textContent = '지금 "' + cat + '" 카테고리만 보이는 중 — 위 차트를 다시 클릭하면 전체로 돌아갑니다.'; }
  else { note.style.display = 'none'; }
  // 방금 본 카테고리로 바로 키워드를 추가할 수 있게 입력칸을 채워둔다
  document.getElementById('kw-add-category').value = cat || '';
}

function renderKwTable(entries){
  var tb = document.getElementById('kw-tbody');
  if(!entries.length){ tb.innerHTML = '<tr><td colspan="6" class="spin">없음</td></tr>'; return; }
  tb.innerHTML = entries.map(function(e){
    return '<tr>' +
      '<td class="cat">' + e.category + '</td>' +
      '<td class="kw"><input class="kw-edit" data-kw-id="' + e.keywordId + '" value="' + e.label + '"></td>' +
      '<td>검색 ' + e.rawSum.toLocaleString() + ' / 신규 ' + e.newSum + '</td>' +
      '<td><span class="' + rateClass(e.rate) + '" style="font-weight:700">' + e.rate.toFixed(2) + '%</span></td>' +
      '<td><span class="status-badge ' + (e.active ? 'status-on' : 'status-off') + '">' +
        (e.active ? '활성' : '비활성') + '</span></td>' +
      '<td><div class="kw-actions">' +
        '<button data-kw-save="' + e.keywordId + '">저장</button>' +
        '<button class="danger" data-kw-toggle="' + e.keywordId + '">' + (e.active ? '비활성화' : '재활성화') + '</button>' +
      '</div></td></tr>';
  }).join('');

  tb.querySelectorAll('[data-kw-save]').forEach(function(btn){
    btn.addEventListener('click', function(){
      var id = btn.dataset.kwSave;
      var input = tb.querySelector('input[data-kw-id="' + id + '"]');
      var v = input.value.trim();
      if(!v) return;
      btn.disabled = true;
      fetch('/api/keywords/' + id, {method: 'PUT', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({keyword: v})})
        .then(function(){ loadKeywordStats(); })
        .catch(function(err){ alert('실패: ' + err); btn.disabled = false; });
    });
  });
  tb.querySelectorAll('[data-kw-toggle]').forEach(function(btn){
    btn.addEventListener('click', function(){
      btn.disabled = true;
      fetch('/api/keywords/' + btn.dataset.kwToggle + '/toggle', {method: 'POST'})
        .then(function(){ loadKeywordStats(); })
        .catch(function(err){ alert('실패: ' + err); btn.disabled = false; });
    });
  });
}

function loadKeywordStats(){
  return fetch('/api/monitoring/keywords').then(function(r){ return r.json(); }).then(function(d){
    recentCycles = d.recent_cycles || 5;
    document.getElementById('kw-cycles').textContent = d.cycles;
    document.querySelectorAll('.kw-recent').forEach(function(el){ el.textContent = recentCycles; });
    ytEntries = buildEntries(d.youtube, 'keyword');
    podEntries = buildEntries(d.podcast, 'category');
    renderKwChart('kw-chart-yt', ytEntries, YT_COLOR, null);
    renderKwChart('kw-chart-pod', podEntries, POD_COLOR, {wrapId: 'kw-chart-pod-wrap', svgId: 'kw-combo-svg'});
    var keep = selectedCategory;
    selectedCategory = null;
    selectKwCategory(keep);
    kwLoaded = true;
  }).catch(function(err){
    document.getElementById('kw-chart-yt').innerHTML =
      '<div class="spin" style="color:var(--red)">오류: ' + err + '</div>';
  });
}

document.getElementById('kw-add-btn').addEventListener('click', function(){
  var btn = this;
  var category = document.getElementById('kw-add-category').value.trim();
  var keyword = document.getElementById('kw-add-keyword').value.trim();
  if(!category || !keyword){ alert('카테고리와 키워드를 모두 입력하세요.'); return; }
  btn.disabled = true;
  fetch('/api/keywords', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({category: category, keyword: keyword})})
    .then(function(){
      document.getElementById('kw-add-keyword').value = '';
      return loadKeywordStats();
    })
    .catch(function(err){ alert('실패: ' + err); })
    .then(function(){ btn.disabled = false; });
});

document.querySelectorAll('.subtabs button[data-tab]').forEach(function(btn){
  btn.addEventListener('click', function(){
    // 서브탭 바가 크롤러/소믈리에 둘로 나뉘어 있어서(2026-08-28), 클릭된 버튼이
    // 속한 바 안에서만 on 상태를 바꾼다 — 전체를 지우면 숨겨진 다른 뷰로 돌아갈 때
    // 페이지가 안 보이는 버그가 생김. (2026-09-02 버그 수정: 버튼 쪽은 bar로
    // 스코프됐는데 .tab-page 쪽은 document 전체를 지우고 있어서 위 의도가 실제로는
    // 안 지켜지고 있었음 — 크롤러 서브탭을 누르면 소믈리에 쪽 .tab-page.on까지
    // 같이 사라져서, 소믈리에로 돌아갔을 때 버튼은 선택 상태인데 내용이 안 보이는
    // 증상으로 실측 확인됨. bar와 같은 뷰(crawler-view/sommelier-view) 안의
    // .tab-page만 지우도록 스코프를 맞춤.)
    var bar = btn.closest('.subtabs');
    var viewRoot = bar.parentElement;
    bar.querySelectorAll('button[data-tab]').forEach(function(b){ b.classList.remove('on'); });
    btn.classList.add('on');
    // 서브탭을 벗어나면 화면에서 안 보이게 될 뿐 <audio>는 그대로 DOM에 남아
    // 계속 재생됨 — 탭 이동 시에는 무조건 정지(이건 전체를 대상으로 해도 무방).
    document.querySelectorAll('.tab-page audio').forEach(function(a){ a.pause(); });
    viewRoot.querySelectorAll('.tab-page').forEach(function(p){ p.classList.remove('on'); });
    document.getElementById('page-' + btn.dataset.tab).classList.add('on');
    if(btn.dataset.tab === 'keywords'){
      if(!kwLoaded) loadKeywordStats();
      // 숨겨진 동안엔 폭이 0이라 선이 안 그려진다 — 보일 때 다시 그린다
      else requestAnimationFrame(function(){ renderComboLine('kw-chart-pod-wrap', 'kw-combo-svg', podEntries); });
    }
    if(btn.dataset.tab === 'som-daemons'){
      loadDaemons();
      startDaemonAutoRefresh();
    } else {
      stopDaemonAutoRefresh();
    }
  });
});

window.addEventListener('resize', function(){
  requestAnimationFrame(function(){ renderComboLine('kw-chart-pod-wrap', 'kw-combo-svg', podEntries); });
});

// ── 크롤러/소믈리에 최상단 토글(2026-08-28) — sommelier-view는 처음 열 때만
// fetch, 이후엔 60초 주기 폴링(백엔드 자체가 60초 캐시라 그보다 자주 불러도 무의미).
(function(){
  var somLoaded = false;
  var somPollTimer = null;
  var SOM_DATA = null;
  var SOM_PLATFORMS = ['radio', 'podcast', 'youtube'];
  var SOM_PLAT_COLOR = { radio: 'var(--plat-radio)', podcast: 'var(--plat-podcast)', youtube: 'var(--plat-youtube)' };
  var SOM_GOAL_TOTAL = 1000000;
  var SOM_GOAL_RATIO = { radio: 3, podcast: 3, youtube: 2 };
  var SOM_GOAL_RATIO_SUM = 8;
  var SOM_GOAL_TIERS = [30000, 130000, 1000000];
  var SOM_GOAL_LABELS = ['1차', '2차', '3차'];
  var somSelectedYieldPlat = '전체';

  function somFmt(n, d){ return (n || 0).toLocaleString('ko-KR', {minimumFractionDigits:d, maximumFractionDigits:d}); }
  function somPct(num, den){ return den ? (num/den*100) : 0; }
  function somGoalTiersForPlat(p){
    var ratio = SOM_GOAL_RATIO[p] / SOM_GOAL_RATIO_SUM;
    return SOM_GOAL_TIERS.map(function(t){ return t*ratio; });
  }
  function somCurrentTierInfo(value, tiers){
    for (var i=0; i<tiers.length; i++){
      if (value < tiers[i]) return {label: SOM_GOAL_LABELS[i], target: tiers[i], pct: somPct(value, tiers[i])};
    }
    var last = tiers[tiers.length-1];
    return {label: SOM_GOAL_LABELS[SOM_GOAL_LABELS.length-1], target: last, pct: somPct(value, last)};
  }
  function somIsOn(id){ return document.getElementById(id).classList.contains('som-active'); }

  function somRenderGoalPlatRows(containerId, hoursByPlat){
    var el = document.getElementById(containerId);
    el.innerHTML = SOM_PLATFORMS.map(function(p){
      var val = hoursByPlat[p] || 0;
      var finalTarget = SOM_GOAL_TOTAL * SOM_GOAL_RATIO[p] / SOM_GOAL_RATIO_SUM;
      var barPct = somPct(val, finalTarget);
      var tierInfo = somCurrentTierInfo(val, somGoalTiersForPlat(p));
      var zero = val === 0;
      return '<div class="som-plat-row' + (zero ? ' som-zero' : '') + '">' +
        '<div class="som-plat-head">' +
          '<span class="som-plat-name"><span class="som-dot" style="background:' + SOM_PLAT_COLOR[p] + '"></span>' + p + '</span>' +
          '<span class="som-plat-num"><b>' + somFmt(val,1) + 'h</b><span class="som-pct">' +
            tierInfo.pct.toFixed(2) + '% · ' + tierInfo.label + ' ' + somFmt(tierInfo.target,0) + 'h 대비</span></span>' +
        '</div>' +
        '<div class="som-mini-bar som-goal">' +
          '<div class="som-fill" style="width:' + Math.max(barPct, zero?0:0.3) + '%;background:' + SOM_PLAT_COLOR[p] + '"></div>' +
          '<div class="som-goal-mini-tick" style="left:3%"></div>' +
          '<div class="som-goal-mini-tick" style="left:13%"></div>' +
        '</div></div>';
    }).join('');
  }

  function somRenderCountPlatRows(containerId, cntByPlat){
    var el = document.getElementById(containerId);
    var total = SOM_PLATFORMS.reduce(function(a,p){ return a + (cntByPlat[p]||0); }, 0);
    el.innerHTML = SOM_PLATFORMS.map(function(p){
      var val = cntByPlat[p] || 0;
      var zero = val === 0;
      var widthPct = total ? val/total*100 : 0;
      return '<div class="som-plat-row' + (zero ? ' som-zero' : '') + '">' +
        '<div class="som-plat-head">' +
          '<span class="som-plat-name"><span class="som-dot" style="background:' + SOM_PLAT_COLOR[p] + '"></span>' + p + '</span>' +
          '<span class="som-plat-num"><b>' + somFmt(val,0) + '건</b>' + (zero ? '<span class="som-pct"> · 미착수</span>' : '') + '</span>' +
        '</div>' +
        '<div class="som-mini-bar"><div class="som-fill" style="width:' + Math.max(widthPct, zero?0:0.5) + '%;background:' + SOM_PLAT_COLOR[p] + '"></div></div>' +
      '</div>';
    }).join('');
  }

  function somRenderProcRows(containerId, valByPlat, denomByPlat, unit, decimals){
    var el = document.getElementById(containerId);
    el.innerHTML = SOM_PLATFORMS.map(function(p){
      var val = (valByPlat[p] && valByPlat[p][unit === 'h' ? 'hours' : 'cnt']) || 0;
      var den = (denomByPlat[p] && denomByPlat[p][unit === 'h' ? 'hours' : 'cnt']) || 0;
      var pv = somPct(val, den);
      var zero = val === 0;
      return '<div class="som-plat-row' + (zero ? ' som-zero' : '') + '">' +
        '<div class="som-plat-head">' +
          '<span class="som-plat-name"><span class="som-dot" style="background:' + SOM_PLAT_COLOR[p] + '"></span>' + p + '</span>' +
          '<span class="som-plat-num"><b>' + somFmt(val, decimals) + unit + '</b> / ' + somFmt(den, decimals) + unit +
            '<span class="som-pct">' + pv.toFixed(2) + '%' + (zero ? ' · 미착수' : '') + '</span></span>' +
        '</div>' +
        '<div class="som-mini-bar"><div class="som-fill" style="width:' + Math.max(pv, zero?0:0.3) + '%;background:' + SOM_PLAT_COLOR[p] + '"></div></div>' +
      '</div>';
    }).join('');
  }

  var SOM_YIELD_COLOR = Object.assign({'전체': 'var(--accent)'}, SOM_PLAT_COLOR);

  function somRenderYieldChart(overall, byPlat){
    var el = document.getElementById('som-yield-chart');
    var rows = [{key:'전체', mean:overall.mean, n:overall.n}].concat(
      SOM_PLATFORMS.map(function(p){ return {key:p, mean:byPlat[p].mean, n:byPlat[p].n}; })
    );
    el.innerHTML = rows.map(function(r){
      var zero = r.n === 0;
      var sel = r.key === somSelectedYieldPlat;
      var color = SOM_YIELD_COLOR[r.key];
      return '<button type="button" class="som-yrow' + (zero?' som-zero':'') + '" data-plat="' + r.key + '" aria-pressed="' + sel + '">' +
        '<span class="som-yrow-name">' + (r.key !== '전체' ? '<span class="som-dot" style="background:'+color+'"></span>' : '') + r.key + '</span>' +
        '<span class="som-yrow-track"><span class="som-yrow-fill" style="width:' + Math.max(r.mean, zero?0:0.6) + '%;background:' + color + '"></span></span>' +
        '<span class="som-yrow-val">' + r.mean.toFixed(1) + '%</span>' +
      '</button>';
    }).join('');
    el.querySelectorAll('.som-yrow').forEach(function(btn){
      btn.addEventListener('click', function(){ somSelectedYieldPlat = btn.dataset.plat; somRenderAll(); });
    });
  }

  function somRenderYieldHistogram(overall, byPlat){
    var sel = somSelectedYieldPlat;
    var data = sel === '전체' ? overall : byPlat[sel];
    if (!data || data.n === 0){
      document.getElementById('som-ysel-sub').textContent = '처리 실적 없음';
      document.getElementById('som-yhist').innerHTML = '<div class="som-yhist-empty">아직 처리된 에피소드가 없어요</div>';
      return;
    }
    document.getElementById('som-ysel-sub').textContent = somFmt(data.n,0) + '개 에피소드의 수율 분포';
    var bins = data.bins10;
    var maxBin = Math.max.apply(null, bins.concat([1]));
    var color = SOM_YIELD_COLOR[sel];
    var barsHtml = bins.map(function(v){
      var h = Math.max(v/maxBin*100, v>0?3:0);
      return '<div class="som-yhist-slot" title="' + v + '개 에피소드"><div class="som-yhist-bar" style="height:' + h + '%;background:' + color + '"></div></div>';
    }).join('');
    document.getElementById('som-yhist').innerHTML =
      '<div class="som-yhist-bars">' + barsHtml + '</div>' +
      '<div class="som-yhist-ticks"><span>0%</span><span>100%</span><span>200%</span></div>';
  }

  // ── 추세(확보시간 일별) — 위 크롤러 '상태 > 추세' 차트와 동일한 div+SVG 렌더링을
  // 재사용하되, 데이터가 콤보(ko/dem/sep)별로 미리 캐시돼 있어 서버 재요청 없이
  // somRenderAll()에서 combo.daily를 그대로 꽂아 넣는다.
  var SOM_TREND_DAYS = [];
  var SOM_TREND_SCALE_MAX = 10;
  var somActivePlatform = null;

  function somTrendTooltip(d){
    var total = d.youtube + d.podcast + d.radio;
    return d.date + (d.today ? '(오늘, 진행중)' : '') + ' · ' + fmt1(total) + 'h ' +
      '(youtube ' + fmt1(d.youtube) + 'h · podcast ' + fmt1(d.podcast) + 'h · radio ' + fmt1(d.radio) + 'h)';
  }

  function somRenderTrendBars(){
    var barsEl = document.getElementById('som-chart-bars');
    barsEl.innerHTML = SOM_TREND_DAYS.map(function(d){
      var total = d.youtube + d.podcast + d.radio;
      var pct = (total / SOM_TREND_SCALE_MAX * 100).toFixed(1);
      var segs = STACK_ORDER.map(function(p){
        var dim = somActivePlatform && somActivePlatform !== p;
        return '<div class="bar-seg" style="flex:' + Math.max(d[p] * 10, 0.01) +
          ';background:var(' + PLAT_VAR[p] + ');opacity:' + (dim ? 0.15 : 1) + '"></div>';
      }).join('');
      var labelVal = somActivePlatform ? d[somActivePlatform] : total;
      var labelColor = somActivePlatform ? 'var(' + PLAT_VAR[somActivePlatform] + ')' : '';
      return '<div class="bar-col' + (d.today ? ' today' : '') + '" title="' + somTrendTooltip(d) + '">' +
        '<span class="bar-total"' + (labelColor ? ' style="color:' + labelColor + '"' : '') + '>' +
        fmt1(labelVal) + 'h</span>' +
        '<div class="bar-stack" style="height:' + pct + '%">' + segs + '</div></div>';
    }).join('');

    document.getElementById('som-chart-labels').innerHTML = SOM_TREND_DAYS.map(function(d){
      return '<span class="lbl' + (d.today ? ' today' : '') + '">' + d.date + (d.today ? '(오늘)' : '') + '</span>';
    }).join('');
  }

  function somRenderTrendLine(){
    var svg = document.getElementById('som-trend-line-svg');
    if(!somActivePlatform){ svg.innerHTML = ''; return; }
    var wrap = document.getElementById('som-chart-wrap');
    var wrapRect = wrap.getBoundingClientRect();
    var cols = document.querySelectorAll('#som-chart-bars .bar-col');
    if(!cols.length || !wrapRect.width){ return; }
    var color = 'var(' + PLAT_VAR[somActivePlatform] + ')';
    var pts = [];
    cols.forEach(function(col, i){
      var rect = col.getBoundingClientRect();
      var x = rect.left + rect.width / 2 - wrapRect.left;
      var val = SOM_TREND_DAYS[i][somActivePlatform];
      var y = wrapRect.height - (val / SOM_TREND_SCALE_MAX * wrapRect.height);
      pts.push({x: x, y: y, today: SOM_TREND_DAYS[i].today});
    });
    svg.setAttribute('viewBox', '0 0 ' + wrapRect.width + ' ' + wrapRect.height);
    var polyPoints = pts.map(function(p){ return p.x.toFixed(1) + ',' + p.y.toFixed(1); }).join(' ');
    var circles = pts.map(function(p){
      return '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + (p.today ? 3.4 : 2.6) +
        '" fill="' + color + '"' + (p.today ? ' stroke="var(--bg)" stroke-width="1.5"' : '') + '/>';
    }).join('');
    svg.innerHTML = '<polyline points="' + polyPoints + '" fill="none" stroke="' + color +
      '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>' + circles;
  }

  function somSetActiveTrendPlatform(p){
    somActivePlatform = (somActivePlatform === p) ? null : p;
    document.querySelectorAll('[data-som-platform]').forEach(function(b){
      b.classList.toggle('is-active', b.dataset.somPlatform === somActivePlatform);
    });
    document.getElementById('som-legend-note').textContent = somActivePlatform
      ? PLAT_NAME[somActivePlatform] + '만 보는 중 — 추세선 표시. 다시 클릭하면 전체 보기로 돌아갑니다'
      : DEFAULT_NOTE;
    somRenderTrendBars();
    requestAnimationFrame(somRenderTrendLine);
  }

  document.querySelectorAll('[data-som-platform]').forEach(function(b){
    b.addEventListener('click', function(){ somSetActiveTrendPlatform(b.dataset.somPlatform); });
  });
  window.addEventListener('resize', function(){ requestAnimationFrame(somRenderTrendLine); });

  function somRenderAll(){
    if (!SOM_DATA) return;
    var ko = somIsOn('som-sw-ko') ? 1 : 0;
    var dem = somIsOn('som-sw-dem') ? 1 : 0;
    var sep = somIsOn('som-sw-sep') ? 1 : 0;
    var key = ko + '_' + dem + '_' + sep;
    var combo = SOM_DATA.combo[key];

    var goalPct = somPct(combo.overall.hours, SOM_GOAL_TOTAL);
    var tierInfo = somCurrentTierInfo(combo.overall.hours, SOM_GOAL_TIERS);
    document.getElementById('som-time-num').innerHTML = somFmt(combo.overall.hours,1) + '<span class="som-unit">h</span>';
    document.getElementById('som-time-pill').textContent =
      tierInfo.pct.toFixed(2) + '% · ' + tierInfo.label + ' 목표 ' + somFmt(tierInfo.target,0) + 'h 대비';
    document.getElementById('som-time-bar').style.width = Math.max(goalPct, 0.15) + '%';
    somRenderGoalPlatRows('som-time-plat-rows', {
      radio: combo.by_plat.radio.hours, podcast: combo.by_plat.podcast.hours, youtube: combo.by_plat.youtube.hours,
    });

    document.getElementById('som-count-num').innerHTML = somFmt(combo.overall.seg_cnt,0) + '<span class="som-unit">건</span>';
    document.getElementById('som-count-stack-bar').innerHTML = ''; // 전체(=합계) 막대는 항상 하늘색 단색
    somRenderCountPlatRows('som-count-plat-rows', {
      radio: combo.by_plat.radio.seg_cnt, podcast: combo.by_plat.podcast.seg_cnt, youtube: combo.by_plat.youtube.seg_cnt,
    });

    SOM_TREND_DAYS = combo.daily;
    var somMaxTotal = SOM_TREND_DAYS.reduce(function(m, day){
      return Math.max(m, day.youtube + day.podcast + day.radio);
    }, 1);
    SOM_TREND_SCALE_MAX = Math.max(somMaxTotal * 1.25, 1);
    document.getElementById('som-grid-max').textContent = Math.round(SOM_TREND_SCALE_MAX) + 'h';
    document.getElementById('som-grid-mid').textContent = Math.round(SOM_TREND_SCALE_MAX / 2) + 'h';
    somRenderTrendBars();
    requestAnimationFrame(somRenderTrendLine);

    somRenderYieldChart(combo.yield_overall, combo.yield_by_plat);
    somRenderYieldHistogram(combo.yield_overall, combo.yield_by_plat);

    // 처리 완료(필터 무관, denom_overall/processed_overall 고정)
    var procPct = somPct(SOM_DATA.processed_overall.hours, SOM_DATA.denom_overall.hours);
    document.getElementById('som-proc-time-num').innerHTML = somFmt(SOM_DATA.processed_overall.hours,1) + '<span class="som-unit">h</span>';
    document.getElementById('som-proc-time-pill').textContent =
      procPct.toFixed(2) + '% · 다운로드 완료 ' + somFmt(SOM_DATA.denom_overall.hours,1) + 'h 대비';
    document.getElementById('som-proc-time-bar').style.width = Math.max(procPct, 0.15) + '%';
    somRenderProcRows('som-proc-time-plat-rows', SOM_DATA.processed_by_plat, SOM_DATA.denom_by_plat, 'h', 1);

    var procCntPct = somPct(SOM_DATA.processed_overall.cnt, SOM_DATA.denom_overall.cnt);
    document.getElementById('som-proc-count-num').innerHTML = somFmt(SOM_DATA.processed_overall.cnt,0) + '<span class="som-unit">건</span>';
    document.getElementById('som-proc-count-pill').textContent =
      procCntPct.toFixed(2) + '% · 다운로드 완료 ' + somFmt(SOM_DATA.denom_overall.cnt,0) + '건 대비';
    document.getElementById('som-proc-count-bar').style.width = Math.max(procCntPct, 0.15) + '%';
    somRenderProcRows('som-proc-count-plat-rows', SOM_DATA.processed_by_plat, SOM_DATA.denom_by_plat, '건', 0);
  }

  function loadSommelierStatus(){
    fetch('/api/monitoring/sommelier')
      .then(function(r){ return r.json(); })
      .then(function(json){
        if (!json.ready){
          document.getElementById('som-loading').textContent = '아직 첫 집계가 안 끝났어요 — 잠시 후 다시 시도합니다.';
          return;
        }
        SOM_DATA = json;
        document.getElementById('som-loading').style.display = 'none';
        document.getElementById('som-content').style.display = '';
        somRenderAll();
      })
      .catch(function(err){
        document.getElementById('som-loading').textContent = '불러오기 실패: ' + err;
      });
  }

  ['som-sw-ko', 'som-sw-dem', 'som-sw-sep'].forEach(function(id){
    document.getElementById(id).addEventListener('click', function(){
      var btn = document.getElementById(id);
      btn.classList.toggle('som-active');
      btn.setAttribute('aria-pressed', btn.classList.contains('som-active') ? 'true' : 'false');
      somRenderAll();
    });
  });

  // ── 들어보기(2026-08-28) — 플랫폼→채널→에피소드 단계별로 그때그때 fetch.
  // 기존 '/'(메인 대시보드) 페이지의 세그먼트 재생 방식(원본 오디오 하나 두고
  // 구간 클릭 시 그 시간으로 seek)을 그대로 재사용하되, manifest.jsonl 순차
  // 스캔 대신 segments 테이블 직접 조회(더 빠름)로 바꾼 버전.
  var somListenLoaded = false;
  var somListenPlatform = 'radio';

  // 기존 '/'(메인 대시보드) 페이지와 동일한 동작 — (1) 재생 중 다른 오디오를
  // 재생하면 기존 것 정지, (2) 채널/에피소드를 바꿔 목록이 새로 그려질 때도
  // 그 안에서 재생 중이던 오디오를 정지(목록만 사라지고 소리는 계속 나는
  // 문제 방지).
  document.addEventListener('play', function(e){
    document.querySelectorAll('audio').forEach(function(a){ if (a !== e.target) a.pause(); });
  }, true);

  function somListenLoadChannels(platform){
    document.querySelectorAll('#page-som-listen audio').forEach(function(a){ a.pause(); });
    somListenPlatform = platform;
    document.getElementById('som-listen-episodes').innerHTML = '<div class="som-loading">채널을 먼저 선택하세요</div>';
    document.getElementById('som-listen-episode-count').textContent = '';
    document.getElementById('som-listen-segwrap').style.display = 'none';
    var box = document.getElementById('som-listen-channels');
    box.innerHTML = '<div class="som-loading">불러오는 중...</div>';
    fetch('/api/monitoring/sommelier/channels?platform=' + encodeURIComponent(platform))
      .then(function(r){ return r.json(); })
      .then(function(rows){
        document.getElementById('som-listen-channel-count').textContent = '(' + rows.length + ')';
        if (!rows.length){ box.innerHTML = '<div class="som-loading">처리 완료된 채널이 없어요</div>'; return; }
        box.innerHTML = rows.map(function(c){
          return '<button type="button" class="som-scroll-item" data-channel-id="' + c.channel_id + '">' +
            '<span class="som-si-title">' + (c.channel_name || ('채널 ' + c.channel_id)) + '</span>' +
            '<span class="som-si-sub">처리완료 ' + c.processed_cnt + '건</span>' +
          '</button>';
        }).join('');
        box.querySelectorAll('.som-scroll-item').forEach(function(btn){
          btn.addEventListener('click', function(){
            box.querySelectorAll('.som-scroll-item').forEach(function(b){ b.classList.remove('som-active'); });
            btn.classList.add('som-active');
            somListenLoadEpisodes(btn.dataset.channelId);
          });
        });
      })
      .catch(function(err){ box.innerHTML = '<div class="som-loading">불러오기 실패: ' + err + '</div>'; });
  }

  function somListenLoadEpisodes(channelId){
    document.querySelectorAll('#page-som-listen audio').forEach(function(a){ a.pause(); });
    document.getElementById('som-listen-segwrap').style.display = 'none';
    var box = document.getElementById('som-listen-episodes');
    box.innerHTML = '<div class="som-loading">불러오는 중...</div>';
    fetch('/api/monitoring/sommelier/episodes?channel_id=' + encodeURIComponent(channelId))
      .then(function(r){ return r.json(); })
      .then(function(rows){
        document.getElementById('som-listen-episode-count').textContent = '(' + rows.length + ')';
        if (!rows.length){ box.innerHTML = '<div class="som-loading">처리 완료된 에피소드가 없어요</div>'; return; }
        box.innerHTML = rows.map(function(e){
          var dur = e.audio_duration_sec ? (e.audio_duration_sec/60).toFixed(1) + '분' : '?';
          return '<button type="button" class="som-scroll-item" data-job-id="' + e.job_id + '" data-title="' +
            e.title.replace(/"/g,'&quot;') + '">' +
            '<span class="som-si-title">' + e.title + '</span>' +
            '<span class="som-si-sub">' + e.completed_at + ' · ' + dur + ' · 세그먼트 ' + e.seg_cnt + '개</span>' +
          '</button>';
        }).join('');
        box.querySelectorAll('.som-scroll-item').forEach(function(btn){
          btn.addEventListener('click', function(){
            box.querySelectorAll('.som-scroll-item').forEach(function(b){ b.classList.remove('som-active'); });
            btn.classList.add('som-active');
            somListenLoadSegments(btn.dataset.jobId, btn.dataset.title);
          });
        });
      })
      .catch(function(err){ box.innerHTML = '<div class="som-loading">불러오기 실패: ' + err + '</div>'; });
  }

  // 필터는 이미 받아온 세그먼트 목록 안에서 클라이언트에서 걸러내기만 하므로
  // (2026-08-28) job마다 다시 fetch할 필요 없음 — 잡 하나 분량(수백~수천 건)은
  // 한 번에 다 갖고 있어도 가벼움.
  var somSegCache = { jobId: null, origUrl: null, segs: [] };
  var somSegFilters = { ko: 'all', demucs: 'all', overlap: 'all', short: 'all' };
  var SOM_SEG_CRIT_LABEL = { ko: '한국어(KO)', demucs: '음악제거', overlap: '겹침', short: '1초미만' };
  var SOM_SEG_STATE_ORDER = ['all', 'exclude', 'only'];
  var SOM_SEG_STATE_LABEL = { all: '전체', exclude: '제외', only: '이것만' };

  function somSegMatches(crit, s){
    if (crit === 'ko') return s.language === 'ko';
    if (crit === 'demucs') return !!s.demucs_removed;
    if (crit === 'overlap') return !!s.overlap_detected;
    if (crit === 'short') return (s.end_time - s.start_time) < 1.0;
    return false;
  }

  function somSegPasses(s){
    for (var crit in somSegFilters){
      var state = somSegFilters[crit];
      if (state === 'all') continue;
      var m = somSegMatches(crit, s);
      if (state === 'exclude' && m) return false;
      if (state === 'only' && !m) return false;
    }
    return true;
  }

  function somRenderSegTable(){
    var box = document.getElementById('som-listen-segments');
    var jobId = somSegCache.jobId;
    var origUrl = somSegCache.origUrl;
    var all = somSegCache.segs;
    document.getElementById('som-seg-f-count').textContent = '';
    if (!all.length){ box.innerHTML = '<div class="som-loading">세그먼트 없음</div>'; return; }
    var segs = all.filter(somSegPasses);
    document.getElementById('som-seg-f-count').textContent = segs.length + ' / ' + all.length + '건';
    // preload="none" — 세그먼트가 많은(1000+) 잡에서 필터를 누를 때마다 표를
    // 다시 그리면서 <audio> 태그도 다시 만들어지는데, 기본 preload(metadata)면
    // 브라우저가 그 개수만큼 한꺼번에 GET을 날려 단일 스레드 Flask 개발서버가
    // 밀리면서 "로딩이 안 되는" 것처럼 보이는 문제(실측, 2026-08-28) — 실제
    // 재생 버튼을 누르기 전까진 아무 요청도 안 나가게 함.
    var origHtml = origUrl
      ? '<div style="margin-bottom:10px">원본: <audio id="som-orig-' + jobId + '" controls preload="none" src="' + origUrl + '"></audio></div>'
      : '';
    if (!segs.length){ box.innerHTML = origHtml + '<div class="som-loading">필터 조건에 맞는 세그먼트가 없어요</div>'; return; }
    box.innerHTML = origHtml + '<table class="som-seg-tbl"><thead><tr>' +
      '<th>구간</th><th>화자</th><th>플래그</th><th>전사</th><th>재생</th>' +
      '</tr></thead><tbody>' + segs.map(function(s){
        var timeCell = origUrl
          ? '<a href="#" class="som-seg-seek" onclick="somSeekOriginal(\'' + jobId + '\',' + (s.start_time||0) +
            ');return false" title="원본 오디오를 이 시간으로 이동해 재생">' +
            s.start_time.toFixed(2) + '~' + s.end_time.toFixed(2) + 's</a>'
          : (s.start_time.toFixed(2) + '~' + s.end_time.toFixed(2) + 's');
        var flags = (s.overlap_detected ? '<span class="som-seg-flag">겹침</span>' : '') +
          (s.demucs_removed ? '<span class="som-seg-flag">음악제거</span>' : '') +
          (s.sepreformer_applied ? '<span class="som-seg-flag">오버랩분리</span>' : '') +
          (s.language && s.language !== 'ko' ? '<span class="som-seg-flag">' + s.language + '</span>' : '');
        return '<tr>' +
          '<td>' + timeCell + '</td>' +
          '<td style="font-family:monospace;font-size:11px">' + (s.speaker_id||'') + '</td>' +
          '<td>' + flags + '</td>' +
          '<td>' + (s.transcript||'') + '</td>' +
          '<td>' + (s.audio_url ? '<audio controls preload="none" src="' + s.audio_url + '"></audio>' : '—') + '</td>' +
        '</tr>';
      }).join('') + '</tbody></table>';
  }

  function somListenLoadSegments(jobId, title){
    document.querySelectorAll('#page-som-listen audio').forEach(function(a){ a.pause(); });
    document.getElementById('som-listen-eptitle').textContent = title;
    document.getElementById('som-listen-segwrap').style.display = '';
    var box = document.getElementById('som-listen-segments');
    box.innerHTML = '<div class="som-loading">세그먼트 로딩중...</div>';
    fetch('/api/monitoring/sommelier/segments/' + jobId)
      .then(function(r){ return r.json(); })
      .then(function(data){
        somSegCache = { jobId: jobId, origUrl: data.original_audio_url, segs: data.segments || [] };
        somRenderSegTable();
      })
      .catch(function(err){ box.innerHTML = '<div class="som-loading">불러오기 실패: ' + err + '</div>'; });
  }

  ['som-seg-f-ko', 'som-seg-f-dem', 'som-seg-f-ovl', 'som-seg-f-short'].forEach(function(id){
    var btn = document.getElementById(id);
    btn.addEventListener('click', function(){
      var crit = btn.dataset.crit;
      var next = SOM_SEG_STATE_ORDER[(SOM_SEG_STATE_ORDER.indexOf(btn.dataset.state) + 1) % SOM_SEG_STATE_ORDER.length];
      btn.dataset.state = next;
      somSegFilters[crit] = next;
      btn.classList.toggle('som-active', next !== 'all');
      btn.querySelector('.som-stext').textContent = SOM_SEG_CRIT_LABEL[crit] + ': ' + SOM_SEG_STATE_LABEL[next];
      somRenderSegTable();
    });
  });

  window.somSeekOriginal = function(jobId, startTime){
    var audio = document.getElementById('som-orig-' + jobId);
    if (!audio) return;
    audio.currentTime = startTime;
    audio.play();
  };

  // 세그먼트 행 아무 곳이나 클릭해도 재생 중인 오디오 정지 — 단, 재생 위젯
  // 자체 클릭(재생 버튼)과 구간 클릭(원본을 그 위치로 재생시키는 링크)은
  // 방금 시작한 재생을 곧바로 멈춰버리게 되므로 제외.
  document.getElementById('som-listen-segments').addEventListener('click', function(e){
    if (e.target.closest('audio') || e.target.closest('.som-seg-seek')) return;
    document.querySelectorAll('#som-listen-segments audio').forEach(function(a){ a.pause(); });
  });

  document.querySelectorAll('[data-listen-platform]').forEach(function(btn){
    btn.addEventListener('click', function(){
      document.querySelectorAll('[data-listen-platform]').forEach(function(b){ b.classList.remove('som-active'); });
      btn.classList.add('som-active');
      somListenLoadChannels(btn.dataset.listenPlatform);
    });
  });

  var somListenTabBtn = document.querySelector('.subtabs button[data-tab="som-listen"]');
  if (somListenTabBtn){
    somListenTabBtn.addEventListener('click', function(){
      if (!somListenLoaded){
        somListenLoaded = true;
        somListenLoadChannels(somListenPlatform);
      }
    });
  }

  document.getElementById('seg-crawler').addEventListener('click', function(){
    document.querySelectorAll('#sommelier-view audio').forEach(function(a){ a.pause(); });
    document.getElementById('seg-crawler').classList.add('on');
    document.getElementById('seg-sommelier').classList.remove('on');
    document.getElementById('crawler-view').style.display = '';
    document.getElementById('sommelier-view').style.display = 'none';
    if (somPollTimer){ clearInterval(somPollTimer); somPollTimer = null; }
  });
  document.getElementById('seg-sommelier').addEventListener('click', function(){
    document.querySelectorAll('#crawler-view audio').forEach(function(a){ a.pause(); });
    document.getElementById('seg-sommelier').classList.add('on');
    document.getElementById('seg-crawler').classList.remove('on');
    document.getElementById('crawler-view').style.display = 'none';
    document.getElementById('sommelier-view').style.display = '';
    if (!somLoaded){
      somLoaded = true;
      loadSommelierStatus();
    }
    // 데몬 상태(+ 상단 신호등)는 이제 페이지 로드 시점부터 자체 60초
    // 폴링으로 항상 최신 유지(위 loadDaemons()/setInterval 참고, 2026-09-02)
    // — 여기서 또 부르면 중복 폴링이라 뺌.
    if (!somPollTimer){
      somPollTimer = setInterval(loadSommelierStatus, 60000);
    }
  });
})();
</script>
</body>
</html>"""


if __name__ == "__main__":
    # threaded=True — 세그먼트 표에 <audio> 수백~1200+개가 한꺼번에 있으면
    # 브라우저가 그만큼 동시에 오디오 파일 요청을 보내는데, 기본(단일 스레드)
    # 개발서버는 이를 한 번에 하나씩만 처리해 페이지가 멈춘 것처럼 보임(실측,
    # 2026-08-28) — 요청을 스레드별로 동시에 처리하도록 함.
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)
