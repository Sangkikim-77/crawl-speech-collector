"""
aihub-speech-collector LLD-04 State Manager 패턴을 그대로 적용.
변경점:
  - dataset_id(VARCHAR) → job_id(INT AUTO_INCREMENT)
  - episode_url + stage → UNIQUE KEY (episode_url 최대 512자)
  - database: crawl_speech (aihub MySQL에 추가된 별도 DB)
  - stage 범위 확장: download / diarization / vad / snr / normalize / transcribe / emotion / manifest
"""
from __future__ import annotations

import hashlib
import os
import threading

from crawl_speech_collector.config import Config
from crawl_speech_collector.exceptions import DBConnectionError, DBPoolTimeoutError
from crawl_speech_collector.error_map import classify_download_error

try:
    from dbutils.pooled_db import PooledDB
    import pymysql
    import pymysql.cursors
    _HAS_DBUTILS = True
except ImportError:
    _HAS_DBUTILS = False


VALID_STAGES = [
    "download", "diarization", "vad", "snr",
    "normalize", "transcribe", "emotion", "manifest",
    "process",  # Pipeline 전체 처리 단계 (diarization → manifest 일괄)
]
VALID_STATUSES = ["pending", "running", "done", "failed", "failed_permanent"]

_CREATE_JOBS = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id       INT           NOT NULL AUTO_INCREMENT,
    episode_url  VARCHAR(512)  NOT NULL,
    channel_id   INT,
    stage        VARCHAR(32)   NOT NULL,
    status       VARCHAR(32)   NOT NULL DEFAULT 'pending',
    server       VARCHAR(64),
    local_path   VARCHAR(1024),
    duration_sec FLOAT,
    file_size_bytes BIGINT,
    started_at   DATETIME,
    completed_at DATETIME,
    error        TEXT,
    PRIMARY KEY (job_id),
    UNIQUE KEY uq_episode_stage (episode_url(512), stage),
    KEY idx_channel_id (channel_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_CREATE_CHECKPOINTS = """
CREATE TABLE IF NOT EXISTS checkpoints (
    job_id       INT          NOT NULL,
    stage_key    VARCHAR(256) NOT NULL,
    done         TINYINT(1)   NOT NULL DEFAULT 0,
    completed_at DATETIME,
    PRIMARY KEY (job_id, stage_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_CREATE_WORKERS = """
CREATE TABLE IF NOT EXISTS workers (
    job_id         INT         NOT NULL,
    stage          VARCHAR(32) NOT NULL,
    worker_pid     INT,
    server         VARCHAR(64),
    last_heartbeat DATETIME    NOT NULL,
    PRIMARY KEY (job_id, stage)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# 실측(2026-08-24, 배포 직후 발견): source_type이 원래 ENUM('podcast','radio',
# 'interview')였는데, "source_type 값은 이제 platform 값을 그대로 쓴다"는
# 결정(이 세션 초반) 이후 코드가 "youtube"를 넣으려 하면서 strict SQL 모드에서
# INSERT가 통째로 거부됨(Data truncated for column 'source_type') — 신규 채널
# 등록이 조용히 전부 실패(예외가 상위에서 swallow돼 로그에도 안 남았음)했던
# 근본 원인. platform과 똑같이 VARCHAR로 바꿔 이 클래스의 문제를 재발 방지.
_CREATE_CHANNELS = """
CREATE TABLE IF NOT EXISTS channels (
    channel_id           INT          NOT NULL AUTO_INCREMENT,
    channel_url          VARCHAR(512) NOT NULL,
    platform             VARCHAR(32)  NOT NULL DEFAULT 'youtube',
    channel_name         VARCHAR(256),
    category             VARCHAR(64),
    source_type          VARCHAR(32)  NOT NULL DEFAULT 'podcast',
    tier                 TINYINT      NOT NULL DEFAULT 2,
    max_hours            FLOAT        NOT NULL DEFAULT 10.0,
    collected_hours      FLOAT        NOT NULL DEFAULT 0.0,
    status               ENUM('active','saturated','blocked') NOT NULL DEFAULT 'active',
    crawl_interval_hours INT          NOT NULL DEFAULT 168,
    last_crawled_at      DATETIME,
    fail_count           INT          NOT NULL DEFAULT 0,
    last_error           TEXT,
    license_status       VARCHAR(64)  NOT NULL DEFAULT 'unknown',
    created_at           DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    youtube_page_token   TEXT,
    youtube_backlog_synced TINYINT(1) NOT NULL DEFAULT 0,
    rss_synced_before    DATETIME,
    PRIMARY KEY (channel_id),
    UNIQUE KEY uq_channel_url (channel_url(512))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# 사이클별 통계 기록(2026-08-24). raw_hits_*(검색결과)는 필터링돼 버려진
# 후보가 DB에 안 남아 사후 복구가 불가능하므로 크롤러 자체 카운터를 그대로
# 저장한다(discover_new()가 interview를 podcast에 접어 넣은 뒤의 값).
# new_reg_*/dl_attempted_*/dl_done_*는 크롤러 자체 카운터(discover_new()의
# source_type 기반 라벨링 버그로 부정확할 수 있음)를 믿지 않고, 사이클
# 시간창 기준으로 channels.platform/jobs 테이블에서 직접 재집계한 값이다
# (record_cycle_stats() 참고) — 실제 platform 기준이라 라벨 버그가 없다.
_CREATE_CYCLE_STATS = """
CREATE TABLE IF NOT EXISTS cycle_stats (
    cycle_id                INT      NOT NULL AUTO_INCREMENT,
    started_at              DATETIME NOT NULL,
    ended_at                DATETIME NOT NULL,
    elapsed_sec             FLOAT    NOT NULL,
    raw_hits_radio          INT      NOT NULL DEFAULT 0,
    raw_hits_podcast        INT      NOT NULL DEFAULT 0,
    raw_hits_youtube        INT      NOT NULL DEFAULT 0,
    new_reg_radio           INT      NOT NULL DEFAULT 0,
    new_reg_podcast         INT      NOT NULL DEFAULT 0,
    new_reg_youtube         INT      NOT NULL DEFAULT 0,
    dl_attempted_radio      INT      NOT NULL DEFAULT 0,
    dl_attempted_podcast    INT      NOT NULL DEFAULT 0,
    dl_attempted_youtube    INT      NOT NULL DEFAULT 0,
    dl_done_radio           INT      NOT NULL DEFAULT 0,
    dl_done_podcast         INT      NOT NULL DEFAULT 0,
    dl_done_youtube         INT      NOT NULL DEFAULT 0,
    youtube_cooldown_active TINYINT(1) NOT NULL DEFAULT 0,
    reg_note                TEXT,
    dl_note                 TEXT,
    PRIMARY KEY (cycle_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# 탐색 키워드 DB화(2026-08-24) — 예전엔 discovery_keywords.yaml 파일에
# 고정돼있어서 키워드가 고갈돼도(신규 계속 0건) 코드 배포 없이는 못 바꿨다.
# 이제 이 테이블이 정본이고, YAML은 DB 연결 실패 시에만 쓰는 폴백이다
# (get_active_discovery_keywords 참고). active=0으로 두면 삭제 없이 비활성화만
# 가능 — 나중에 "이 키워드 왜 뺐지" 이력 추적 가능하게.
_CREATE_DISCOVERY_KEYWORDS = """
CREATE TABLE IF NOT EXISTS discovery_keywords (
    keyword_id  INT          NOT NULL AUTO_INCREMENT,
    category    VARCHAR(64)  NOT NULL,
    keyword     VARCHAR(128) NOT NULL,
    active      TINYINT(1)   NOT NULL DEFAULT 1,
    created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (keyword_id),
    UNIQUE KEY uq_category_keyword (category, keyword)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# 키워드별 사이클마다의 수율 이력(2026-08-24) — "이 키워드가 고갈됐는지"는
# 한 사이클 스냅샷으론 판단 불가(원래도 신규 0건이 정상일 수도 있음), 여러
# 사이클에 걸친 추세를 봐야 하므로 append-only로 계속 쌓는다. cycle_stats와
# FK로 안 묶은 이유는 discover_new()가 끝나는 시점엔 아직 cycle_id가
# 채번되기 전이라(cycle_id는 사이클 전체(탐색+크롤) 종료 후 record_cycle_stats
# 호출 시점에야 생성됨) — checked_at으로 시간 상관관계만 필요시 조회한다.
_CREATE_KEYWORD_STATS = """
CREATE TABLE IF NOT EXISTS keyword_stats (
    stat_id     BIGINT       NOT NULL AUTO_INCREMENT,
    source      VARCHAR(16)  NOT NULL,
    category    VARCHAR(64)  NOT NULL,
    keyword     VARCHAR(128) NOT NULL,
    raw_hits    INT          NOT NULL DEFAULT 0,
    new_reg     INT          NOT NULL DEFAULT 0,
    checked_at  DATETIME     NOT NULL,
    cycle_started_at DATETIME,
    cycle_id    INT,
    PRIMARY KEY (stat_id),
    KEY idx_category_keyword (category, keyword),
    KEY idx_checked_at (checked_at),
    KEY idx_cycle_started_at (cycle_started_at),
    KEY idx_cycle_id (cycle_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


def _round_robin_by_channel(candidates: list[dict], limit: int) -> list[dict]:
    """claim_unprocessed_downloads()가 오버페치한 후보(completed_at 전역
    정렬 순)를 채널별로 라운드로빈 분배해 상위 limit개를 뽑는다(2026-08-27).
    각 채널 내부 순서(먼저 완료된 job 우선)는 유지된다 — candidates가
    이미 그 순서로 정렬돼 들어오기 때문에 채널별로 나눠도 보존됨."""
    by_channel: dict[int | None, list[dict]] = {}
    channel_order: list[int | None] = []
    for job in candidates:
        cid = job["channel_id"]
        if cid not in by_channel:
            by_channel[cid] = []
            channel_order.append(cid)
        by_channel[cid].append(job)

    selected: list[dict] = []
    while len(selected) < limit:
        took_any = False
        for cid in channel_order:
            queue = by_channel[cid]
            if queue:
                selected.append(queue.pop(0))
                took_any = True
                if len(selected) >= limit:
                    break
        if not took_any:
            break
    return selected


class StateManager:
    HEARTBEAT_INTERVAL_SEC = 60

    def __init__(self, config: Config, server_id: str = "h100"):
        if not _HAS_DBUTILS:
            raise ImportError("DBUtils + pymysql 필요: pip install dbutils pymysql")
        self.server_id = server_id
        self.pool = self._init_pool(config)
        self._init_tables()
        self._heartbeat_timer: threading.Timer | None = None

    def _init_pool(self, config: Config) -> PooledDB:
        db = config.database
        try:
            return PooledDB(
                creator=pymysql,
                maxconnections=db.pool_size,
                blocking=True,
                connect_timeout=30,
                host=db.host,
                port=db.port,
                user=db.user,
                password=db.password,
                database=db.database,
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
            )
        except Exception as exc:
            raise DBConnectionError(f"MySQL 커넥션 풀 초기화 실패: {exc}") from exc

    def _init_tables(self) -> None:
        for ddl in (_CREATE_JOBS, _CREATE_CHECKPOINTS, _CREATE_WORKERS, _CREATE_CHANNELS,
                    _CREATE_CYCLE_STATS, _CREATE_DISCOVERY_KEYWORDS, _CREATE_KEYWORD_STATS):
            conn = self.pool.connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(ddl)
                conn.commit()
            finally:
                conn.close()

    def _conn(self):
        try:
            return self.pool.connection()
        except Exception as exc:
            raise DBPoolTimeoutError(f"커넥션 풀 획득 타임아웃: {exc}") from exc

    # ── 잡 상태 관리 ──────────────────────────────────────────

    def upsert_job(self, episode_url: str, stage: str, status: str,
                   error: str | None = None,
                   local_path: str | None = None,
                   channel_id: int | None = None,
                   duration_sec: float | None = None,
                   file_size_bytes: int | None = None,
                   audio_duration_sec: float | None = None) -> int:
        """
        잡 UPSERT. job_id 반환 (신규 생성 또는 기존 row).
        started_at: status='running'일 때만 NOW() 설정
        completed_at: status='done'/'failed'일 때만 NOW() 설정
        local_path: Crawler가 download=done 시 저장, 이후 UPDATE에서는 유지
        duration_sec: Crawler가 download=done 시 저장한 실제 재생시간(초) —
                      모니터링 대시보드가 매번 ffprobe로 재계산하지 않도록
        file_size_bytes: Crawler가 download=done 시 저장한 실제 파일 크기(바이트) —
                      모니터링 대시보드가 매번 du -sb로 NAS 전체를 스캔하지 않도록
        audio_duration_sec: Sommelier가 process=done 시 저장(2026-08-28) — JSON
                      metadata.audio_duration_seconds(실제 디코딩 기반). duration_sec
                      (다운로드 시점 RSS/yt-dlp 메타데이터)보다 신뢰도 높음(ffprobe
                      대조 검증, 손상 파일에서 최대 38% 오차 확인) — 모니터링이 매번
                      JSON 파일을 다시 스캔하지 않도록 여기 캐싱.
        """
        if stage not in VALID_STAGES:
            raise ValueError(f"유효하지 않은 stage: {stage!r}")
        if status not in VALID_STATUSES:
            raise ValueError(f"유효하지 않은 status: {status!r}")

        sql = f"""
            INSERT INTO jobs
                (episode_url, channel_id, stage, status, server, local_path,
                 duration_sec, file_size_bytes, audio_duration_sec,
                 started_at, completed_at, error)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                    {"NOW()" if status == "running" else "NULL"},
                    {"NOW()" if status in ("done", "failed", "failed_permanent") else "NULL"},
                    %s)
            ON DUPLICATE KEY UPDATE
                status=VALUES(status),
                server=VALUES(server),
                channel_id=COALESCE(VALUES(channel_id), channel_id),
                local_path=COALESCE(VALUES(local_path), local_path),
                duration_sec=COALESCE(VALUES(duration_sec), duration_sec),
                file_size_bytes=COALESCE(VALUES(file_size_bytes), file_size_bytes),
                audio_duration_sec=COALESCE(VALUES(audio_duration_sec), audio_duration_sec),
                started_at=COALESCE(VALUES(started_at), started_at),
                completed_at=VALUES(completed_at),
                error=VALUES(error)
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (episode_url, channel_id, stage, status,
                                  self.server_id, local_path, duration_sec,
                                  file_size_bytes, audio_duration_sec, error))
                conn.commit()
                cur.execute(
                    "SELECT job_id FROM jobs WHERE episode_url=%s AND stage=%s",
                    (episode_url, stage),
                )
                row = cur.fetchone()
                return row["job_id"] if row else 0
        finally:
            conn.close()

    def get_job_status(self, episode_url: str, stage: str) -> str | None:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status FROM jobs WHERE episode_url=%s AND stage=%s",
                    (episode_url, stage),
                )
                row = cur.fetchone()
                return row["status"] if row else None
        finally:
            conn.close()

    def list_jobs(self, status: str | None = None,
                  stage: str | None = None,
                  server: str | None = None) -> list[dict]:
        clauses, params = [], []
        if status:
            clauses.append("status=%s")
            params.append(status)
        if stage:
            clauses.append("stage=%s")
            params.append(stage)
        if server:
            clauses.append("server=%s")
            params.append(server)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(f"SELECT * FROM jobs {where}", params)
                return cur.fetchall()
        finally:
            conn.close()

    # ── 체크포인트 관리 ───────────────────────────────────────

    def set_checkpoint(self, job_id: int, stage_key: str) -> None:
        sql = """
            INSERT INTO checkpoints (job_id, stage_key, done, completed_at)
            VALUES (%s, %s, 1, NOW())
            ON DUPLICATE KEY UPDATE done=1, completed_at=NOW()
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (job_id, stage_key))
            conn.commit()
        finally:
            conn.close()

    def is_checkpoint_done(self, job_id: int, stage_key: str) -> bool:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT done FROM checkpoints WHERE job_id=%s AND stage_key=%s",
                    (job_id, stage_key),
                )
                row = cur.fetchone()
                return bool(row and row["done"])
        finally:
            conn.close()

    def get_pending_episodes(
        self, stage: str, all_episode_urls: list[str]
    ) -> list[str]:
        """미완료 에피소드 URL 반환 (이어받기 핵심).

        status='done'은 물론 'failed_permanent'(404/DNS 실패/멤버십 전용 등
        재시도해도 절대 성공 못 하는 유형)도 제외한다 — 안 그러면 죽은
        URL이 매 사이클 무한 재시도되며 로그/시간을 낭비한다. 'failed'
        (일시적 실패로 추정되는 것)는 계속 재시도 대상에 남긴다.
        """
        if not all_episode_urls:
            return []
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                placeholders = ",".join(["%s"] * len(all_episode_urls))
                cur.execute(
                    f"SELECT episode_url FROM jobs "
                    f"WHERE stage=%s AND status IN ('done', 'failed_permanent') "
                    f"AND episode_url IN ({placeholders})",
                    [stage] + all_episode_urls,
                )
                excluded = {row["episode_url"] for row in cur.fetchall()}
            return [u for u in all_episode_urls if u not in excluded]
        finally:
            conn.close()

    def filter_new_episodes(self, stage: str, all_episode_urls: list[str]) -> list[str]:
        """get_pending_episodes 별칭 — cli.py 호환용."""
        return self.get_pending_episodes(stage, all_episode_urls)

    def get_unprocessed_downloads(self, limit: int = 10, platform: str | None = None) -> list[dict]:
        """
        처리 대기 중인 download-done 잡 반환.
        조건: stage='download', status='done'
              AND stage='process' 잡이 아직 없는 episode_url만
        channels를 LEFT JOIN해 license_status/channel_id/source_type/platform 포함 반환
        (channel_id/source_type은 Sommelier 연동에서 speaker_id/저장 경로 구성에 사용,
        platform은 아래 필터 조건용).

        platform 지정 시 실제 호스팅 플랫폼(youtube/podcast/radio)만 필터
        (Sommelier 단계적 검증용, 2026-08-23 — 예: 진짜 방송사 RSS(radio)만
        먼저 돌려보기). source_type(콘텐츠 성격: podcast/radio/interview)이
        아니라 platform으로 필터하는 이유 — source_type='radio'인 채널도
        전용 라디오 크롤러가 없어 실제로는 대부분 youtube.com URL로
        받아오므로(channel_discovery.py 참고), source_type 필터로는
        "진짜 방송사 RSS radio"와 "라디오 성격의 유튜브 콘텐츠"를 구분할 수
        없다 — platform은 URL 패턴으로만 정해지는 값이라 정확히 구분된다.
        Processor 데몬이 폴링에 사용.
        """
        platform_clause = "AND c.platform = %s " if platform else ""
        sql = f"""
            SELECT j.job_id, j.episode_url, j.local_path, j.completed_at,
                   c.channel_id,
                   COALESCE(c.source_type, 'podcast') AS source_type,
                   COALESCE(c.platform, 'podcast') AS platform,
                   COALESCE(c.license_status, 'unknown') AS license_status
            FROM jobs j
            LEFT JOIN channels c ON j.channel_id = c.channel_id
            WHERE j.stage = 'download'
              AND j.status = 'done'
              {platform_clause}
              AND NOT EXISTS (
                  SELECT 1 FROM jobs j2
                  WHERE j2.episode_url = j.episode_url
                    AND j2.stage = 'process'
              )
            ORDER BY j.completed_at ASC
            LIMIT %s
        """
        params = (platform, limit) if platform else (limit,)
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()
        finally:
            conn.close()

    def claim_unprocessed_downloads(self, limit: int = 10, platform: str | None = None,
                                     server_id: str = "", initial_sample_size: int = 5,
                                     round_window: int = 3) -> list[dict]:
        """
        get_unprocessed_downloads()와 조건은 동일하지만, 조회와 동시에
        jobs(stage='process', status='running') 행을 같은 트랜잭션 안에서
        만들어 즉시 선점(claim)한다.

        GPU 8슬롯 × 슬롯당 10데몬(2026-08-27 정정 — 총 80개 동시)에서
        Sommelier 데몬을 동시에 띄우는 구성(2026-08-22)에서 필요 —
        get_unprocessed_downloads()만 쓰면 여러 데몬이 동시에 폴링할
        때 같은 job을 중복으로 집어가는 레이스 컨디션이 생긴다. SELECT ...
        FOR UPDATE SKIP LOCKED로 잠긴 행은 다른 트랜잭션이 자동으로
        건너뛰므로, 이 함수를 쓰는 모든 워커가 겹치지 않게 나눠 가진다.
        동시 호출자가 80개 규모라 개별 쿼리 비용이 곧바로 DB 전체 부하로
        곱해진다 — 아래 쿼리 설계에서 인덱스 활용 여부를 신경쓴 이유.

        반환된 job은 이미 status='running'으로 확정된 상태 — 호출부는
        처리 후 upsert_job(episode_url, "process", "done"/"failed")만
        호출하면 된다(같은 (episode_url, stage='process') unique key라
        UPDATE로 처리됨).

        단일 데몬만 돌릴 때는 get_unprocessed_downloads()로도 충분하지만,
        동시 실행을 염두에 둔 코드는 항상 이 함수를 써야 한다.

        claim 우선순위 3단계(2026-08-27, 채널 수율 기반 tier 조절 +
        고tier 우선 이용 목적, 사용자와 합의한 설계):
        0단계(보편 최저선) — channels.claimed_count가 initial_sample_size
              (기본 5) 미만인 채널의 job. tier 무관, 채널 간 라운드로빈.
              모든 채널이 다운로드 낭비 전에 최소한의 수율 신호는 확보하게
              함 — tier=1이 아무리 바빠도 이 단계는 절대 안 건너뜀.
        1단계(tier=1 영구 라운드로빈) — 0단계를 넘긴(claimed_count>=5)
              채널 중 tier=1(시드 채널)만, claimed_count < (tier=1 채널들의
              현재 claimed_count 최솟값 + round_window)인 것만 후보로.
              이 임계값을 매 호출마다 "현재 최솟값" 기준으로 다시 계산하기
              때문에 tier=1 안에서 어느 한 채널만 계속 앞서나가지 못하고
              라운드가 영구히 반복됨(라운드당 최대 round_window개씩).
        2단계(tier≠1 영구 라운드로빈) — 1단계와 동일한 방식, tier=1이 아닌
              채널 대상. 1단계 후보가 없거나(tier=1 채널 자체가 없음) 부족할
              때만 도달.
        (안전망) 위 세 단계로도 limit을 못 채우면 channel_id가 없는 고아
              job까지 포함해 순수 completed_at ASC로 나머지를 채움 — 정상
              운영에서는 거의 안 탐.

        tier가 앞서는 이유: tier=1은 사람이 고른 시드 채널이라 tier=2(자동
        발견)보다 결과물 가치가 높다고 판단 — 그런데 이걸 그냥
        "ORDER BY tier ASC"로 두면 tier=1 백로그가 큰 동안 tier=2는 순번이
        아예 안 와서 저 위 0단계의 존재 이유(수율 나쁜 채널 빨리 걸러
        다운로드 낭비 방지)가 무의미해진다 — 그래서 0단계로 전 채널
        최소 보장을 깔고, 그 위에서만 tier 우선순위를 적용함.

        claimed_count vs processed_count — 캐시 컬럼이 두 개로 나뉜
        이유(2026-08-27, 실사용 batch_size=1 확인 후 정정):
        - claimed_count: 이 함수가 job을 claim하는 바로 이 트랜잭션
          안에서 즉시 +1(아래 루프). 우선순위 배분은 이걸로 판단한다.
        - processed_count: GPU 처리가 실제로 끝나(stage='process',
          status='done') increment_channel_processed_count()가 +1 —
          완료까지 수 분 걸릴 수 있어 claim 우선순위 판단에는 못 씀
          (tier 판정용으로만 씀, claim_unprocessed_downloads()는 이제
          이 컬럼을 안 읽는다).
          실사용 batch_size가 1이라는 걸 몰랐을 때는 이 둘을 하나로
          합쳐서(processed_count만으로) 우선순위를 매겼는데, 그러면
          "channel_id=16이 오래된 job 25개를 갖고 있을 때 claim이
          한 번에 1개씩 25번 연속 channel_id=16만 뽑히는" 문제를 못
          막는다 — GPU 처리가 끝나기 전까진 processed_count가 그대로
          0이라 claim 시점엔 여전히 "미달" 상태로 보이기 때문.

        구현 변천(2026-08-27, 전부 운영 DB 실측):
        1) ROW_NUMBER() 윈도우 함수 + 상관 서브쿼리 — 58.2초(후보
           118,693행). LIMIT이 윈도우 함수를 통과 못 해 후보 전체를
           정렬해야 했고, 상관 서브쿼리가 행마다 재실행됐다.
        2) 캐시 컬럼을 ORDER BY 계산식으로 그대로 둠 — 2.3초. 여전히
           filesort, 게다가 채널 내 순번을 몰라 한 채널이 batch를
           통째로 가져가는 회귀 발생.
        3) count 조건을 WHERE로 이동해 쿼리 분리 — 각각 ORDER BY가
           j.completed_at 단일 컬럼이라 top-N 힙 정렬을 타 0.4초대.
           오버페치 + Python 라운드로빈으로 회귀 재발 방지(회귀 테스트로
           고정).
        4) 우선순위 컬럼을 processed_count에서 claimed_count(claim
           즉시 증가)로 교체 — 실사용 batch_size=1에서 GPU 처리 완료
           전까지 연속 claim이 같은 채널만 보는 문제를 직접 막음.
        5) (현재) 0단계 고정 임계값(5) 이후를 "영구 종료"가 아니라
           tier 우선 + MIN(claimed_count)+round_window 기반 동적
           라운드로 확장 — 3)의 오버페치+라운드로빈 함수를 tier별로
           재사용해서 "5개 이후엔 그냥 FIFO"였던 걸 "tier=1부터 영구
           라운드로빈"으로 바꿈.
        """
        platform_clause = "AND c.platform = %s " if platform else ""
        fetch_limit = max(limit * 20, 100)

        def _select_cols() -> str:
            return """
                SELECT j.job_id, j.episode_url, j.local_path, j.completed_at,
                       j.duration_sec,
                       c.channel_id,
                       COALESCE(c.source_type, 'podcast') AS source_type,
                       COALESCE(c.platform, 'podcast') AS platform,
                       COALESCE(c.license_status, 'unknown') AS license_status
            """

        floor_sql = f"""
            {_select_cols()}
            FROM jobs j
            JOIN channels c ON j.channel_id = c.channel_id
            WHERE j.stage = 'download'
              AND j.status = 'done'
              AND c.claimed_count < %s
              {platform_clause}
              AND NOT EXISTS (
                  SELECT 1 FROM jobs j2
                  WHERE j2.episode_url = j.episode_url
                    AND j2.stage = 'process'
              )
            ORDER BY j.completed_at ASC
            LIMIT %s
            FOR UPDATE SKIP LOCKED
        """

        def tier_round_sql(tier_predicate: str) -> str:
            return f"""
                {_select_cols()}
                FROM jobs j
                JOIN channels c ON j.channel_id = c.channel_id
                WHERE j.stage = 'download'
                  AND j.status = 'done'
                  AND c.claimed_count >= %s
                  AND c.claimed_count < %s
                  AND {tier_predicate}
                  {platform_clause}
                  AND NOT EXISTS (
                      SELECT 1 FROM jobs j2
                      WHERE j2.episode_url = j.episode_url
                        AND j2.stage = 'process'
                  )
                ORDER BY j.completed_at ASC
                LIMIT %s
                FOR UPDATE SKIP LOCKED
            """

        absolute_fallback_sql = f"""
            {_select_cols()}
            FROM jobs j
            LEFT JOIN channels c ON j.channel_id = c.channel_id
            WHERE j.stage = 'download'
              AND j.status = 'done'
              {platform_clause}
              AND NOT EXISTS (
                  SELECT 1 FROM jobs j2
                  WHERE j2.episode_url = j.episode_url
                    AND j2.stage = 'process'
              )
            ORDER BY j.completed_at ASC
            LIMIT %s
            FOR UPDATE SKIP LOCKED
        """

        conn = self._conn()
        try:
            with conn.cursor() as cur:
                # 0단계: 보편 최저선(tier 무관)
                floor_params = (
                    (initial_sample_size, platform, fetch_limit)
                    if platform else (initial_sample_size, fetch_limit)
                )
                cur.execute(floor_sql, floor_params)
                jobs = _round_robin_by_channel(cur.fetchall(), limit)

                # 1단계: tier=1 영구 라운드로빈
                # MIN은 반드시 claimed_count >= initial_sample_size(이미
                # 0단계를 졸업한 채널)로 제한해야 함 — 안 그러면 아직
                # 0단계도 못 넘긴 채널(대부분, 지금 운영 DB 기준 tier<>1
                # 4030개 중 대다수)의 claimed_count=0이 MIN에 섞여 들어와
                # threshold가 initial_sample_size보다 낮게 나오고,
                # "claimed_count >= 5 AND claimed_count < 3" 같은 공집합
                # 조건이 돼버린다(실측 확인, 2026-08-27).
                if len(jobs) < limit:
                    cur.execute(
                        "SELECT MIN(claimed_count) AS m FROM channels "
                        "WHERE tier = 1 AND claimed_count >= %s",
                        (initial_sample_size,),
                    )
                    min1 = cur.fetchone()["m"]
                    if min1 is not None:
                        threshold1 = min1 + round_window
                        remaining = limit - len(jobs)
                        params1 = (
                            (initial_sample_size, threshold1, platform, fetch_limit)
                            if platform else (initial_sample_size, threshold1, fetch_limit)
                        )
                        cur.execute(tier_round_sql("c.tier = 1"), params1)
                        jobs += _round_robin_by_channel(cur.fetchall(), remaining)

                # 2단계: tier<>1 영구 라운드로빈(위와 동일한 이유로 MIN을
                # claimed_count >= initial_sample_size로 제한). 그런
                # 채널이 아직 하나도 없으면(0단계가 아직 다 안 끝남)
                # min2가 NULL이므로 이 단계 자체를 건너뛰고 안전망으로
                # 넘어간다 — 억지로 0을 대입하지 않는다.
                if len(jobs) < limit:
                    cur.execute(
                        "SELECT MIN(claimed_count) AS m FROM channels "
                        "WHERE tier <> 1 AND claimed_count >= %s",
                        (initial_sample_size,),
                    )
                    min2 = cur.fetchone()["m"]
                    if min2 is not None:
                        threshold2 = min2 + round_window
                        remaining = limit - len(jobs)
                        params2 = (
                            (initial_sample_size, threshold2, platform, fetch_limit)
                            if platform else (initial_sample_size, threshold2, fetch_limit)
                        )
                        cur.execute(tier_round_sql("c.tier <> 1"), params2)
                        jobs += _round_robin_by_channel(cur.fetchall(), remaining)

                # 안전망: 위 세 단계로도 못 채우면(고아 job 등) 순수 FIFO
                if len(jobs) < limit:
                    remaining = limit - len(jobs)
                    fallback_params = (platform, remaining) if platform else (remaining,)
                    cur.execute(absolute_fallback_sql, fallback_params)
                    jobs += cur.fetchall()

                claimed = []
                for job in jobs:
                    # FOR UPDATE SKIP LOCKED로도 못 막는 레이스가 실측
                    # 확인됨(2026-09-08, gpu1-4/gpu3-3 데몬 크래시 원인) —
                    # 다른 데몬이 같은 episode_url을 이미 process 단계로
                    # claim해버리면 uq_episode_stage 유니크 제약에 걸린다.
                    # 예외를 그대로 두면 이 함수 밖(daemon main())까지
                    # 전파돼 프로세스 전체가 죽으므로(컨테이너가 --rm이라
                    # 흔적도 없이 사라짐), 이미 다른 데몬이 가져간 것으로
                    # 보고 이 job만 건너뛴다.
                    try:
                        cur.execute(
                            """
                            INSERT INTO jobs (episode_url, channel_id, stage, status, server,
                                              local_path, started_at)
                            VALUES (%s, %s, 'process', 'running', %s, %s, NOW())
                            """,
                            (job["episode_url"], job["channel_id"], server_id, job["local_path"]),
                        )
                    except pymysql.err.IntegrityError:
                        continue
                    cur.execute(
                        "UPDATE channels SET claimed_count = claimed_count + 1 "
                        "WHERE channel_id = %s",
                        (job["channel_id"],),
                    )
                    claimed.append(job)
            conn.commit()
            return claimed
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def increment_channel_processed_count(self, channel_id: int) -> None:
        """
        channels.processed_count +1 — job이 stage='process', status='done'
        으로 확정될 때 호출부(sommelier_process.py._process_one_job)에서
        한 번만 호출한다(2026-08-27). claim_unprocessed_downloads()의
        초기 수율 샘플링 우선순위 판단에 씀. stage='process' job은
        claim_unprocessed_downloads()의 NOT EXISTS 조건상 한 번 생기면
        재시도 대상에서 빠지므로(재클레임 없음) 같은 job에 대해 이 함수가
        두 번 불릴 일은 현재 호출 경로상 없음 — 그래서 매 호출마다 그냥
        +1(트랜지션 감지 없이)만 해도 이중 카운트 위험이 없다.
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE channels SET processed_count = processed_count + 1 "
                    "WHERE channel_id = %s",
                    (channel_id,),
                )
            conn.commit()
        finally:
            conn.close()

    # ── Heartbeat 관리 ────────────────────────────────────────

    def update_heartbeat(self, job_id: int, stage: str) -> None:
        sql = """
            INSERT INTO workers (job_id, stage, worker_pid, server, last_heartbeat)
            VALUES (%s, %s, %s, %s, NOW())
            ON DUPLICATE KEY UPDATE
                worker_pid=VALUES(worker_pid),
                server=VALUES(server),
                last_heartbeat=NOW()
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (job_id, stage, os.getpid(), self.server_id))
            conn.commit()
        finally:
            conn.close()

    def start_heartbeat(self, job_id: int, stage: str) -> None:
        """백그라운드 Heartbeat 타이머 시작 (60초 주기)."""
        try:
            self.update_heartbeat(job_id, stage)
        except Exception as exc:
            print(f"[StateManager] heartbeat 초기 갱신 실패(무시): {exc}", flush=True)

        def _tick():
            try:
                self.update_heartbeat(job_id, stage)
            except Exception as exc:
                # DB 커넥션 일시 장애 등으로 갱신이 실패해도 재예약은 계속해야
                # 함 — 여기서 멈추면 이후 heartbeat가 영구적으로 끊긴다.
                print(f"[StateManager] heartbeat 갱신 실패(재시도 계속): {exc}", flush=True)
            finally:
                self._heartbeat_timer = threading.Timer(
                    self.HEARTBEAT_INTERVAL_SEC, _tick
                )
                self._heartbeat_timer.daemon = True
                self._heartbeat_timer.start()

        self._heartbeat_timer = threading.Timer(
            self.HEARTBEAT_INTERVAL_SEC, _tick
        )
        self._heartbeat_timer.daemon = True
        self._heartbeat_timer.start()

    def stop_heartbeat(self) -> None:
        if self._heartbeat_timer:
            self._heartbeat_timer.cancel()
            self._heartbeat_timer = None

    def get_stale_jobs(self, timeout_sec: int = 300) -> list[dict]:
        sql = """
            SELECT j.job_id, j.episode_url, j.stage, j.server, w.last_heartbeat
            FROM jobs j
            JOIN workers w ON j.job_id = w.job_id AND j.stage = w.stage
            WHERE j.status = 'running'
            AND w.last_heartbeat < NOW() - INTERVAL %s SECOND
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (timeout_sec,))
                return cur.fetchall()
        finally:
            conn.close()

    def mark_stale_as_failed(self, job_id: int, stage: str) -> None:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET status='failed', error='stale: heartbeat timeout' "
                    "WHERE job_id=%s AND stage=%s",
                    (job_id, stage),
                )
            conn.commit()
        finally:
            conn.close()

    # ── 채널 관리 ─────────────────────────────────────────────

    def upsert_channel(self, channel_url: str, **kwargs) -> int:
        """
        채널 UPSERT. channel_id 반환.
        kwargs: channel_name, category, source_type, tier,
                max_hours, crawl_interval_hours, platform, license_status
        신규 등록만 되고 기존 채널의 status/collected_hours는 변경하지 않음.
        """
        sql = """
            INSERT INTO channels
                (channel_url, platform, channel_name, category, source_type,
                 tier, max_hours, crawl_interval_hours, license_status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                channel_name          = COALESCE(VALUES(channel_name), channel_name),
                category              = COALESCE(VALUES(category), category),
                tier                  = LEAST(tier, VALUES(tier)),
                crawl_interval_hours  = VALUES(crawl_interval_hours),
                license_status        = IF(VALUES(license_status) != 'unknown',
                                          VALUES(license_status), license_status)
        """
        params = (
            channel_url,
            kwargs.get("platform", "youtube"),
            kwargs.get("channel_name", ""),
            kwargs.get("category", ""),
            kwargs.get("source_type", "podcast"),
            kwargs.get("tier", 2),
            kwargs.get("max_hours", 10.0),
            kwargs.get("crawl_interval_hours", 168),
            kwargs.get("license_status", "unknown"),
        )
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                conn.commit()
                cur.execute(
                    "SELECT channel_id FROM channels WHERE channel_url=%s",
                    (channel_url,),
                )
                row = cur.fetchone()
                return row["channel_id"] if row else 0
        finally:
            conn.close()

    def get_channels_to_crawl(self, tier: int | None = None) -> list[dict]:
        """
        크롤링 대상 채널 반환.
        조건: status='active' AND (last_crawled_at IS NULL OR 주기 도래)
        tier 지정 시 해당 tier만 반환.
        """
        params: list = []
        tier_clause = ""
        if tier is not None:
            tier_clause = "AND tier=%s "
            params.append(tier)

        sql = f"""
            SELECT * FROM channels
            WHERE status='active'
              {tier_clause}
              AND (last_crawled_at IS NULL
                   OR last_crawled_at < NOW() - INTERVAL crawl_interval_hours HOUR)
            ORDER BY tier ASC, last_crawled_at ASC
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()
        finally:
            conn.close()

    def get_all_channel_urls(self) -> set[str]:
        """등록된 모든 채널 URL 집합 반환 (discover_new 중복 체크용)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT channel_url FROM channels")
                return {row["channel_url"] for row in cur.fetchall()}
        finally:
            conn.close()

    def get_cached_rss_info(self, rss_url: str) -> tuple[str, str] | None:
        """rss_feed_cache에서 (license_status, language) 조회, 없으면 None.

        discover 사이클마다 in-memory 캐시(channel_discovery._rss_lang_cache)만
        쓰면 컨테이너 재시작 때마다 전부 날아가 같은 URL을 계속 재조회하게
        된다(실측 2026-08-22) — DB에 영속시켜 재시작 후에도 재사용한다.
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT license_status, language FROM rss_feed_cache WHERE url_hash=%s",
                    (hashlib.md5(rss_url.encode()).hexdigest(),),
                )
                row = cur.fetchone()
                return (row["license_status"], row["language"]) if row else None
        finally:
            conn.close()

    def cache_rss_info(self, rss_url: str, license_status: str, language: str) -> None:
        """rss_feed_cache에 (license_status, language) 저장/갱신."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO rss_feed_cache (url_hash, rss_url, license_status, language) "
                    "VALUES (%s, %s, %s, %s) "
                    "ON DUPLICATE KEY UPDATE license_status=VALUES(license_status), "
                    "language=VALUES(language), checked_at=CURRENT_TIMESTAMP",
                    (hashlib.md5(rss_url.encode()).hexdigest(), rss_url[:1000], license_status, language),
                )
                conn.commit()
        finally:
            conn.close()

    def insert_segment(self, *, job_id: int, channel_id: int, seg_index: int,
                        speaker_id: str, source_type: str, audio_path: str,
                        transcript: str | None, start_time: float, end_time: float,
                        source_url: str, file_size_bytes: int | None = None,
                        snr_before: float | None = None, snr_after: float | None = None,
                        license_status: str = "unknown", verbatim_flag: bool = True,
                        demucs_removed: bool = False, sepreformer_applied: bool = False,
                        language: str | None = None,
                        text_whisper: str | None = None, text_nemotron: str | None = None,
                        text_qwen3_asr: str | None = None) -> None:
        """Sommelier가 만든 세그먼트 1건을 segments 테이블에 기록.

        manifest.jsonl(RFP 지정 최종 납품 스키마, CLAUDE.md — 변경 금지)을
        대체하는 게 아니라 병행(dual-write)한다 — manifest.jsonl이 여전히
        정본이고, 이 테이블은 channel_id/job_id 기준 조회용 인덱스
        (모니터링이 매번 manifest.jsonl 전체를 스캔하지 않도록, 2026-08-23).
        audio_path UNIQUE라 같은 job이 재처리돼도 덮어쓰기(idempotent).

        demucs_removed/sepreformer_applied(2026-08-27) — 모니터링에서
        "음악제거된 세그먼트만/overlap분리된 세그먼트만 따로 듣기",
        "이 둘 제외하고 수율 계산"에 쓰기 위해 추가. 소믈리에 원본 세그먼트의
        "demucs"/"sepreformer" 필드를 그대로 옮겨옴 — is_separated(항상
        True로 나오는 버그 있는 필드, 2026-08-27 확인)는 신뢰 못 해서 안 씀.

        language(2026-08-27) — Whisper 자동감지 언어. 언어 게이트(asr()) 적용
        이후 처리분은 항상 "ko"만 들어옴(비한국어는 ASR 자체가 스킵되므로
        segments 행 자체가 안 생김) — 과거 데이터 백필(backfill_language.py)
        에서만 ko 아닌 값이 나올 수 있음.

        text_whisper/text_nemotron/text_qwen3_asr(2026-08-27) — 한국어 3모델
        앙상블 개별 모델 원문. transcript는 ROVER 다수결 최종 결과만 담으므로
        모델별 비교/디버깅용으로 별도 보존(사용자 요청). 앙상블 미적용
        세그먼트(비한국어 스킵, 앙상블 이전 처리분)는 전부 NULL.
        """
        sql = """
            INSERT INTO segments (job_id, channel_id, seg_index, speaker_id, source_type,
                                   audio_path, transcript, start_time, end_time,
                                   file_size_bytes, snr_before, snr_after,
                                   license_status, source_url, verbatim_flag,
                                   demucs_removed, sepreformer_applied, language,
                                   text_whisper, text_nemotron, text_qwen3_asr)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                transcript=VALUES(transcript),
                end_time=VALUES(end_time),
                file_size_bytes=VALUES(file_size_bytes),
                snr_before=VALUES(snr_before),
                snr_after=VALUES(snr_after),
                demucs_removed=VALUES(demucs_removed),
                sepreformer_applied=VALUES(sepreformer_applied),
                language=VALUES(language),
                text_whisper=VALUES(text_whisper),
                text_nemotron=VALUES(text_nemotron),
                text_qwen3_asr=VALUES(text_qwen3_asr)
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (
                    job_id, channel_id, seg_index, speaker_id, source_type,
                    audio_path, transcript, start_time, end_time,
                    file_size_bytes, snr_before, snr_after,
                    license_status, source_url, verbatim_flag,
                    demucs_removed, sepreformer_applied, language,
                    text_whisper, text_nemotron, text_qwen3_asr,
                ))
            conn.commit()
        finally:
            conn.close()

    def jobs_done_missing_file_size(self) -> list[dict]:
        """file_size_bytes가 아직 없는 완료 다운로드 job의 (job_id, local_path)
        목록 반환 — file_size_bytes 컬럼 추가 이전에 이미 완료된 job 백필용
        (admin --backfill-sizes)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT job_id, local_path FROM jobs
                       WHERE stage='download' AND status='done'
                         AND local_path IS NOT NULL AND file_size_bytes IS NULL"""
                )
                return list(cur.fetchall())
        finally:
            conn.close()

    def set_job_file_size(self, job_id: int, file_size_bytes: int) -> None:
        """job_id의 file_size_bytes 직접 설정 (백필용)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET file_size_bytes=%s WHERE job_id=%s",
                    (file_size_bytes, job_id),
                )
            conn.commit()
        finally:
            conn.close()

    def jobs_done_for_duration_backfill(self, source_type: str | None = None,
                                         only_missing: bool = False,
                                         limit: int | None = None) -> list[dict]:
        """duration_sec을 ffprobe 실측값으로 (재)채울 완료 다운로드 job의
        (job_id, local_path) 목록 — admin --backfill-durations용.

        실측(2026-08-28): RSS/yt-dlp 메타데이터 우선 방식이 라디오 소스
        duration_sec의 38.3%를 NULL로 남기고 일부는 실제 파일과 수 초
        어긋나게 했다. only_missing=False(기본)면 이미 값이 있는 job도
        재측정 대상에 포함한다 — 메타데이터가 있지만 틀린 경우까지 통일
        하기 위함. only_missing=True면 NULL인 job만(1차 우선순위 백필).
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                query = (
                    "SELECT j.job_id, j.local_path FROM jobs j "
                    "JOIN channels c ON c.channel_id = j.channel_id "
                    "WHERE j.stage='download' AND j.status='done' "
                    "AND j.local_path IS NOT NULL"
                )
                params: list = []
                if only_missing:
                    query += " AND j.duration_sec IS NULL"
                if source_type:
                    query += " AND c.source_type=%s"
                    params.append(source_type)
                if limit:
                    query += " LIMIT %s"
                    params.append(limit)
                cur.execute(query, params)
                return list(cur.fetchall())
        finally:
            conn.close()

    def set_job_duration(self, job_id: int, duration_sec: float) -> None:
        """job_id의 duration_sec 직접 설정 (백필용)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE jobs SET duration_sec=%s WHERE job_id=%s",
                    (duration_sec, job_id),
                )
            conn.commit()
        finally:
            conn.close()

    def total_file_size_bytes(self) -> int:
        """완료된 다운로드 job의 file_size_bytes 총합 — 모니터 대시보드가
        매번 du -sb로 NAS 전체를 스캔하지 않고 이 값을 쓴다."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT COALESCE(SUM(file_size_bytes), 0) AS total
                       FROM jobs WHERE stage='download' AND status='done'"""
                )
                return int(cur.fetchone()["total"])
        finally:
            conn.close()

    def mark_channel_crawled(self, channel_id: int) -> None:
        """last_crawled_at = NOW() 갱신 + fail_count/last_error 초기화.

        이 메서드는 채널 크롤 사이클 전체(에피소드 목록 조회~다운로드)가
        예외 없이 끝났을 때만 호출된다(cli.py _crawl_one 참고) — 즉 호출
        시점 자체가 "이번엔 채널 레벨 에러 없이 성공"이라는 신호이므로,
        과거 일시적 실패로 쌓인 fail_count/last_error를 여기서 리셋해야
        정상화된 채널이 계속 "주의 채널"로 잘못 남지 않는다.
        status='blocked'는 별도(수동 차단) 정책이라 여기서 건드리지 않는다.
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE channels
                       SET last_crawled_at=NOW(), fail_count=0, last_error=NULL
                       WHERE channel_id=%s""",
                    (channel_id,),
                )
            conn.commit()
        finally:
            conn.close()

    def update_youtube_pagination(self, channel_id: int, page_token: str | None,
                                    backlog_synced: bool) -> None:
        """YouTube Data API 백카탈로그 순회 커서 갱신(channel_discovery.py
        _fetch_youtube_episodes 참고). page_token=None이면서 backlog_synced=True면
        "과거 전체를 한 바퀴 다 돌았다"는 뜻 — 이후로는 최신 페이지만 계속 확인."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE channels
                       SET youtube_page_token=%s, youtube_backlog_synced=%s
                       WHERE channel_id=%s""",
                    (page_token, 1 if backlog_synced else 0, channel_id),
                )
            conn.commit()
        finally:
            conn.close()

    def update_rss_watermark(self, channel_id: int, synced_before) -> None:
        """RSS 워터마크 갱신 — pubDate < synced_before인 에피소드는 이미
        done/failed_permanent로 확인됨(2026-08-24, channel_discovery.py
        _fetch_rss_episodes 참고). 호출부가 이미 "뒤로 안 가게" 체크하지만,
        방어적으로 GREATEST로 한 번 더 막는다(레이스/재시도로 옛날 값이
        나중에 들어와도 워터마크가 되돌아가지 않도록)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE channels
                       SET rss_synced_before = GREATEST(COALESCE(rss_synced_before, %s), %s)
                       WHERE channel_id=%s""",
                    (synced_before, synced_before, channel_id),
                )
            conn.commit()
        finally:
            conn.close()

    # ── 탐색 키워드 DB화 (2026-08-24) ────────────────────────────────

    def get_active_discovery_keywords(self) -> dict[str, list[str]]:
        """discovery_keywords.yaml과 동일한 형태({카테고리: [키워드,...]})로
        DB(active=1)에서 읽는다. discover_new()의 category_keywords 인자로
        그대로 넘길 수 있음."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT category, keyword FROM discovery_keywords WHERE active=1 "
                    "ORDER BY category, keyword_id"
                )
                rows = cur.fetchall()
        finally:
            conn.close()
        result: dict[str, list[str]] = {}
        for r in rows:
            result.setdefault(r["category"], []).append(r["keyword"])
        return result

    def list_discovery_keywords_with_recent_stats(self, days: int = 3) -> list[dict]:
        """모니터 "키워드 관리" 탭용 — 키워드별 최근 N일 raw_hits/new_reg 합계
        + 마지막 확인 시각. 최근 통계가 아예 없는(신규 등록/한 번도 안 돈)
        키워드도 0으로 보여야 하므로 LEFT JOIN."""
        conn = self._conn()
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
                         AND s.checked_at >= NOW() - INTERVAL %s DAY
                       GROUP BY k.keyword_id, k.category, k.keyword, k.active
                       ORDER BY k.category, k.keyword_id""",
                    (days,),
                )
                return list(cur.fetchall())
        finally:
            conn.close()

    def add_discovery_keyword(self, category: str, keyword: str) -> int:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO discovery_keywords (category, keyword) VALUES (%s, %s) "
                    "ON DUPLICATE KEY UPDATE active=1",
                    (category, keyword),
                )
                conn.commit()
                cur.execute(
                    "SELECT keyword_id FROM discovery_keywords WHERE category=%s AND keyword=%s",
                    (category, keyword),
                )
                row = cur.fetchone()
                return row["keyword_id"] if row else 0
        finally:
            conn.close()

    def update_discovery_keyword_text(self, keyword_id: int, new_keyword: str) -> None:
        """고갈된 키워드를 새 문구로 교체 — 다음 사이클부터 바로 반영된다
        (discover_new()가 매 사이클 DB에서 다시 읽으므로 재배포 불필요)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE discovery_keywords SET keyword=%s WHERE keyword_id=%s",
                    (new_keyword, keyword_id),
                )
            conn.commit()
        finally:
            conn.close()

    def set_discovery_keyword_active(self, keyword_id: int, active: bool) -> None:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE discovery_keywords SET active=%s WHERE keyword_id=%s",
                    (1 if active else 0, keyword_id),
                )
            conn.commit()
        finally:
            conn.close()

    def mark_channel_status(self, channel_id: int, status: str) -> None:
        """status 직접 변경 (saturated | blocked | active)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE channels SET status=%s WHERE channel_id=%s",
                    (status, channel_id),
                )
            conn.commit()
        finally:
            conn.close()

    def record_channel_error(self, channel_id: int, error: str,
                             failure_limit: int = 3,
                             quarantine_tier: int = 10,
                             quarantine_interval_hours: int = 2160) -> None:
        """fail_count 증가 + last_error 기록. failure_limit회 연속 채널 접근
        실패(에피소드 목록 조회 자체가 안 되는 경우, 개별 다운로드 실패와는
        다름) 시 격리 tier로 전환한다.

        예전엔 status='blocked'로 만들어 사람이 수동으로 풀어야 했는데
        (실측: pod.ssenhosting.com 호스트 자체가 죽으며 669개 채널이 한꺼번에
        blocked됨, 2026-08-22), 다운로드 실패 격리(demote_channel_to_quarantine
        직접 호출부, 1개월 주기)와 같은 tier=10을 쓰되 채널 접근 자체가
        안 되는 건 더 심각한 신호로 보고 3개월 주기로 재시도한다 — 사람
        개입 없이도 호스트가 살아나면 자동으로 감지되고 복구된다.
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE channels SET fail_count = fail_count + 1, last_error = %s "
                    "WHERE channel_id=%s",
                    (error, channel_id),
                )
                conn.commit()
                cur.execute(
                    "SELECT fail_count FROM channels WHERE channel_id=%s", (channel_id,)
                )
                row = cur.fetchone()
        finally:
            conn.close()
        if row and row["fail_count"] >= failure_limit:
            self.demote_channel_to_quarantine(channel_id, quarantine_tier, quarantine_interval_hours)

    def permanently_block_channel(self, channel_id: int, tier: int = 99) -> None:
        """채널이 확정적으로(플랫폼이 명시적으로 알려준 사유로) 영구히
        사라진 경우 — 자가치유 격리(tier=9/10, 자동 재시도)와 달리 재시도해도
        의미가 없어 곧장 status='blocked' + tier로 표시한다. 사람이 확인 후
        필요하면 직접 active로 되돌려야 한다(실측: 유튜브 "채널이 존재하지
        않음"/"커뮤니티 가이드라인 위반으로 삭제됨"/"계정 해지됨" 등,
        2026-08-22)."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE channels SET status='blocked', tier=%s WHERE channel_id=%s",
                    (tier, channel_id),
                )
            conn.commit()
        finally:
            conn.close()

    def demote_channel_to_quarantine(self, channel_id: int, quarantine_tier: int = 10,
                                      quarantine_interval_hours: int = 720) -> None:
        """다운로드 호스트 자체가 죽은 것으로 추정되는 채널(연속 영구실패
        서킷브레이커 발동)을 격리 tier로 전환 — status='blocked'와 달리
        active 상태를 유지한 채 월간 주기로만 재시도한다.

        last_crawled_at도 NOW()로 갱신 — 안 하면 get_channels_to_crawl()의
        "last_crawled_at IS NULL → 무조건 due" 분기 때문에, 채널이 매번
        fetch_episodes()에서만 실패해(mark_channel_crawled 호출 자체가
        한 번도 안 됨) last_crawled_at이 계속 NULL로 남아 tier/interval을
        완전히 무시하고 매 사이클 재시도되는 버그가 있었다(실측 2026-08-22:
        ssenhosting tier=10 채널 707개 중 다수가 last_crawled_at=NULL 상태로
        격리 후에도 매 사이클 계속 재시도되며 fail_count만 계속 증가).
        """
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE channels SET tier=%s, crawl_interval_hours=%s, last_crawled_at=NOW() "
                    "WHERE channel_id=%s",
                    (quarantine_tier, quarantine_interval_hours, channel_id),
                )
            conn.commit()
        finally:
            conn.close()

    def restore_channel_from_quarantine(self, channel_id: int, quarantine_tier: int = 10,
                                        default_tier: int = 2,
                                        default_interval_hours: int = 4) -> None:
        """격리 tier였던 채널이 서킷브레이커 없이 정상 완주하면 기본 tier/주기로
        복구(개별 채널의 과거 tier는 추적하지 않음 — 조만간 수율 기반 tier
        재산정이 도입되면 어차피 재조정될 값이라 원상복구 의미가 없음).
        quarantine_tier가 아닌 채널에는 아무 효과 없음."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE channels SET tier=%s, crawl_interval_hours=%s
                       WHERE channel_id=%s AND tier=%s""",
                    (default_tier, default_interval_hours, channel_id, quarantine_tier),
                )
            conn.commit()
        finally:
            conn.close()

    def downgrade_permanent_failures(self, job_ids: list[int]) -> None:
        """서킷브레이커를 유발한 job들을 failed_permanent→failed로 되돌린다 —
        채널이 격리 후 재크롤될 때(1달 뒤) 그 URL들도 다시 재시도 대상에
        포함되도록. 호스트 장애로 인한 실패인지 실제로 삭제된 콘텐츠인지
        이 시점엔 알 수 없어, 재시도 기회를 한 번 더 주는 쪽을 택한다."""
        if not job_ids:
            return
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                placeholders = ",".join(["%s"] * len(job_ids))
                cur.execute(
                    f"""UPDATE jobs SET status='failed'
                        WHERE job_id IN ({placeholders}) AND status='failed_permanent'""",
                    job_ids,
                )
            conn.commit()
        finally:
            conn.close()

    def db_now(self):
        """DB 서버 현재 시각(NOW()) 반환 — 사이클 시작/종료 타임스탬프를
        이걸로 잡아야 channels.created_at/jobs.completed_at(둘 다 서버
        NOW() 기준)과 클라이언트/서버 시간대 불일치 없이 비교 가능하다."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT NOW() AS now")
                return cur.fetchone()["now"]
        finally:
            conn.close()

    def record_cycle_stats(self, started_at, ended_at, elapsed_sec: float,
                           raw_by_platform: dict, youtube_cooldown_active: bool = False,
                           keyword_stats: list[dict] | None = None) -> dict:
        """사이클 통계를 cycle_stats에 기록하고, 계산된 집계를 반환한다(2026-08-24).

        keyword_stats(discover_new()가 반환한 키워드별 성과 리스트)도 같이
        받아서 이 함수 안에서 cycle_id와 함께 keyword_stats 테이블에 저장한다
        — discover_new() 직후(사이클 중간, cycle_id 채번 전)에 따로 저장하지
        않는 이유: 그때 저장하면 cycle_id를 못 넣거나(예측 필요) 예측이
        틀릴 위험(탐색은 성공, 크롤 실패로 이 함수 자체가 스킵되면 다음
        사이클이 같은 cycle_id를 받아 뒤섞임)이 있다. 여기서 한 번에
        cycle_stats INSERT 직후 실제 cycle_id로 같이 넣으면 그 위험이
        아예 없다.

        반환값을 cli.py의 "■ 사이클 종료" 요약 로그에도 그대로 쓴다 — 예전엔
        로그(크롤러 자체 인메모리 카운터)와 DB 저장값(여기서 재집계한 값)이
        서로 다른 계산식이라 어긋날 여지가 있었는데, 로그가 이 반환값을
        쓰면 "로그에 찍힌 숫자 = DB에 저장된 숫자"가 항상 보장된다.

        raw_hits_*(검색결과)는 필터링돼 버려진 후보가 DB에 안 남아 사후
        복구가 불가능하므로 호출자(discover_new() 결과)가 넘긴 값을 그대로
        쓴다 — 단 "interview"는 platform이 아니므로 podcast에 접어 넣는다.

        new_reg_*/dl_attempted_*/dl_done_*는 호출자의 자체 카운터를 쓰지
        않고 [started_at, ended_at] 구간을 channels.platform(신규등록)과
        jobs+channels 조인(다운로드, stage='download')으로 직접 재집계한다
        — discover_new()의 raw_by_platform/new_by_platform이 실제로는
        source_type 기준이라 platform과 어긋나는 라벨링 버그가 있었기
        때문(2026-08-23/24 확인, [[project_channel_quarantine_tier]]류
        메모와 별개로 크롤러 세션에서 발견됨).

        reg_note/dl_note: 사람이 매번 로그를 grep해서 채우던 리포트의
        9/16번 칼럼을 최대한 자동화한 것 — dl_note는 error_map.py의
        분류 기준으로 정확히 집계되지만, reg_note는 신규등록이 0인 "이유"
        자체가 구조화된 신호로 다 설명되지 않아(known_urls 필터/비한국어
        필터 등은 DB에서 구분 불가) 있는 신호(raw hit 0/필터링 추정/유튜브
        쿨다운)만 반영한 근사치다.
        """
        raw = {
            "radio": raw_by_platform.get("radio", 0),
            "podcast": raw_by_platform.get("podcast", 0) + raw_by_platform.get("interview", 0),
            "youtube": raw_by_platform.get("youtube", 0),
        }
        platforms = ("radio", "podcast", "youtube")
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT platform, COUNT(*) n FROM channels "
                    "WHERE created_at BETWEEN %s AND %s GROUP BY platform",
                    (started_at, ended_at),
                )
                new_reg = {r["platform"]: r["n"] for r in cur.fetchall()}

                cur.execute(
                    """SELECT COALESCE(c.platform,'unknown') AS platform, j.status, COUNT(*) n
                       FROM jobs j
                       LEFT JOIN channels c ON c.channel_id = j.channel_id
                       WHERE j.stage='download' AND j.completed_at BETWEEN %s AND %s
                       GROUP BY platform, j.status""",
                    (started_at, ended_at),
                )
                dl_attempted: dict = {}
                dl_done: dict = {}
                for r in cur.fetchall():
                    p = r["platform"]
                    dl_attempted[p] = dl_attempted.get(p, 0) + r["n"]
                    if r["status"] == "done":
                        dl_done[p] = dl_done.get(p, 0) + r["n"]

                # dl_note: 실패/영구실패 job의 error 텍스트를 error_map으로
                # 분류해 플랫폼별 상위 카테고리+건수를 집계.
                cur.execute(
                    """SELECT COALESCE(c.platform,'unknown') AS platform, j.error
                       FROM jobs j
                       LEFT JOIN channels c ON c.channel_id = j.channel_id
                       WHERE j.stage='download' AND j.status IN ('failed','failed_permanent')
                         AND j.completed_at BETWEEN %s AND %s""",
                    (started_at, ended_at),
                )
                cat_counts: dict = {p: {} for p in platforms}
                for r in cur.fetchall():
                    p = r["platform"] if r["platform"] in cat_counts else None
                    if p is None:
                        continue
                    cat = classify_download_error(r["error"])
                    cat_counts[p][cat.label] = cat_counts[p].get(cat.label, 0) + 1

                # 키워드별 기여도(2026-08-24) — reg_note에 "누가 몇 건 냈고
                # 누가 0건이었는지"까지 보여주기 위해 호출자가 넘긴
                # keyword_stats(discover_new()의 인메모리 결과, 아직 DB에
                # 안 쓴 상태)를 그대로 묶어 쓴다 — DB 조회가 필요 없다.
                # source='youtube'는 platform=youtube에 1:1 대응(정확),
                # source='apple_podcast'는 platform=podcast에 대응(대부분
                # 맞지만 드물게 radio가 섞일 수 있음 — _detect_platform 참고).
                # radio는 키워드 검색이 아니라 방송사 카탈로그 전수조회
                # (phase 1)라 키워드가 없다. podcast는 apple_podcast(키워드
                # 검색)와 apple_chart(장르차트, genre_id 단위) 둘 다 합쳐야
                # 한다 — 실측(2026-08-24): 하나만 보면 "신규 14건 등록"인데
                # 보여주는 키워드 기여는 0건이라 앞뒤가 안 맞는 것처럼
                # 보였음(팟캐스트 채널 중 상당수가 장르차트/방송사카탈로그
                # 경로로 등록되는데 그중 장르차트를 빼놓고 있었음).
                kw_by_source: dict[str, list[dict]] = {"youtube": [], "apple_podcast": [], "apple_chart": []}
                for r in (keyword_stats or []):
                    kw_by_source.setdefault(r["source"], []).append(r)

                def _kw_label(r: dict) -> str:
                    # apple_chart는 keyword 자리가 사람이 못 읽는 genre_id
                    # 숫자다(예: "1304") — 그 row 자신의 category 필드(수집
                    # 시점에 이미 정확히 기록됨, GENRE_MAP 역매핑 불필요)를
                    # 같이 보여줘서 "카테고리(장르ID)"로 읽히게 한다
                    # (2026-08-24, "1304 3"만 보고는 뭔지 알 수 없다는 지적).
                    if r["source"] == "apple_chart":
                        return f"{r['category']}({r['keyword']})"
                    return r["keyword"]

                def _keyword_breakdown(sources: list[str]) -> str:
                    rows = [r for s in sources for r in kw_by_source.get(s, [])]
                    if not rows:
                        return ""
                    contributors = sorted((r for r in rows if r["new_reg"] > 0),
                                          key=lambda r: -r["new_reg"])
                    zero_count = sum(1 for r in rows if r["new_reg"] == 0)
                    parts = ", ".join(f"{_kw_label(r)} {r['new_reg']}" for r in contributors)
                    zero_note = f"{'; ' if parts else ''}신규0 키워드 {zero_count}개" if zero_count else ""
                    return f" [{parts}{zero_note}]" if (parts or zero_note) else ""

                def _dl_note(p: str) -> str:
                    if dl_attempted.get(p, 0) == 0:
                        return "해당없음(시도 없음)"
                    top = sorted(cat_counts[p].items(), key=lambda kv: kv[1], reverse=True)[:3]
                    if not top:
                        return "100% 성공"
                    return ", ".join(f"{label} {n}" for label, n in top)

                def _reg_note(p: str) -> str:
                    """실측(2026-08-24): raw/new_reg 격차가 커도(예: youtube
                    raw 5200→신규 24) 예전엔 "신규 24건 등록됨"만 찍혀 왜
                    나머지가 안 됐는지 안 보였다 — raw 숫자는 이미 별도
                    컬럼(raw_hits_*)에 있으니 다시 안 적되, 대신 실제
                    메커니즘을 명시한다. 유튜브는 언어필터가 아예 없음
                    (channel_discovery.py phase 2에 _is_korean() 호출 자체가
                    없음, 확인됨) — 중복(known_urls)/카테고리당 등록상한만
                    적용된다. RSS 기반(podcast/radio)은 중복 외에 언어필터도
                    실제로 있어 원인을 하나로 특정할 수 없다."""
                    if p == "youtube" and youtube_cooldown_active:
                        return "유튜브 쿨다운"
                    if raw[p] == 0:
                        return "검색 결과 없음"
                    n = new_reg.get(p, 0)
                    reason = ("중복/카테고리당 상한 제외(언어필터 없음)" if p == "youtube"
                              else "중복 또는 비한국어 필터로 제외 추정")
                    kw_sources = {"youtube": ["youtube"], "podcast": ["apple_podcast", "apple_chart"]}.get(p, [])
                    kw_note = _keyword_breakdown(kw_sources)
                    if n == 0:
                        return f"전부 {reason}{kw_note}"
                    if n < raw[p]:
                        return f"신규 {n}건 등록, 나머지는 {reason}{kw_note}"
                    return f"신규 {n}건 등록됨(raw 전량){kw_note}"

                reg_note = " | ".join(f"{p}: {_reg_note(p)}" for p in platforms)
                dl_note = " | ".join(f"{p}: {_dl_note(p)}" for p in platforms)

                cur.execute(
                    """INSERT INTO cycle_stats
                        (started_at, ended_at, elapsed_sec,
                         raw_hits_radio, raw_hits_podcast, raw_hits_youtube,
                         new_reg_radio, new_reg_podcast, new_reg_youtube,
                         dl_attempted_radio, dl_attempted_podcast, dl_attempted_youtube,
                         dl_done_radio, dl_done_podcast, dl_done_youtube,
                         youtube_cooldown_active, reg_note, dl_note)
                       VALUES (%s,%s,%s, %s,%s,%s, %s,%s,%s, %s,%s,%s, %s,%s,%s, %s,%s,%s)""",
                    (started_at, ended_at, elapsed_sec,
                     raw["radio"], raw["podcast"], raw["youtube"],
                     new_reg.get("radio", 0), new_reg.get("podcast", 0), new_reg.get("youtube", 0),
                     dl_attempted.get("radio", 0), dl_attempted.get("podcast", 0), dl_attempted.get("youtube", 0),
                     dl_done.get("radio", 0), dl_done.get("podcast", 0), dl_done.get("youtube", 0),
                     int(youtube_cooldown_active), reg_note, dl_note),
                )
                cycle_id = cur.lastrowid

                # keyword_stats도 여기서 같이 저장 — 이 시점엔 cycle_id가
                # 이미 채번돼 있어 정확한 값을 바로 넣는다(예측/사후보정
                # 불필요, 2026-08-24).
                if keyword_stats:
                    cur.executemany(
                        """INSERT INTO keyword_stats
                            (source, category, keyword, raw_hits, new_reg,
                             checked_at, cycle_started_at, cycle_id)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                        [(r["source"], r["category"], r["keyword"], r["raw_hits"], r["new_reg"],
                          started_at, started_at, cycle_id) for r in keyword_stats],
                    )
            conn.commit()
            return {
                "cycle_id": cycle_id,
                "raw": raw,
                "new_reg": {p: new_reg.get(p, 0) for p in platforms},
                "dl_attempted": {p: dl_attempted.get(p, 0) for p in platforms},
                "dl_done": {p: dl_done.get(p, 0) for p in platforms},
                "reg_note": reg_note,
                "dl_note": dl_note,
            }
        finally:
            conn.close()

    # ── 유틸리티 ─────────────────────────────────────────────

    def summary(self) -> dict:
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT status, COUNT(*) as cnt FROM jobs GROUP BY status")
                by_status = {row["status"]: row["cnt"] for row in cur.fetchall()}

                cur.execute("SELECT server, COUNT(*) as cnt FROM jobs GROUP BY server")
                by_server = {row["server"]: row["cnt"] for row in cur.fetchall()}

                cur.execute("SELECT COUNT(*) as cnt FROM checkpoints WHERE done=1")
                done_cp = cur.fetchone()["cnt"]

                cur.execute("SELECT COUNT(*) as cnt FROM checkpoints")
                total_cp = cur.fetchone()["cnt"]

                stale = len(self.get_stale_jobs())

            return {
                "total_jobs": sum(by_status.values()),
                "by_status": by_status,
                "by_server": by_server,
                "stale_count": stale,
                "checkpoints_done": done_cp,
                "checkpoints_total": total_cp,
            }
        finally:
            conn.close()

    def reset_job(self, job_id: int) -> None:
        """잡 전체 상태 초기화. 운영자 수동 호출 전용."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM checkpoints WHERE job_id=%s", (job_id,))
                cur.execute("DELETE FROM workers WHERE job_id=%s", (job_id,))
                cur.execute("DELETE FROM jobs WHERE job_id=%s", (job_id,))
            conn.commit()
        finally:
            conn.close()
