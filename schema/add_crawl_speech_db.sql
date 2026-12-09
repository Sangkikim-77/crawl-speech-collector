-- gpu-node02 MySQL에 crawl_speech DB 추가
-- aihub-speech-collector MySQL 컨테이너에 적용 (기존 aihub_collector DB 유지)
-- 적용: docker exec -i aihub-db mysql -u root -p < schema/add_crawl_speech_db.sql

CREATE DATABASE IF NOT EXISTS crawl_speech
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_unicode_ci;

CREATE USER IF NOT EXISTS 'crawl_speech'@'%' IDENTIFIED BY '${CRAWL_DB_PASSWORD}';
GRANT ALL PRIVILEGES ON crawl_speech.* TO 'crawl_speech'@'%';
FLUSH PRIVILEGES;

USE crawl_speech;

CREATE TABLE IF NOT EXISTS jobs (
    job_id       INT          NOT NULL AUTO_INCREMENT,
    episode_url  VARCHAR(512) NOT NULL,
    stage        VARCHAR(32)  NOT NULL,  -- download|diarization|vad|snr|normalize|transcribe|emotion|manifest
    status       VARCHAR(32)  NOT NULL DEFAULT 'pending',  -- pending|running|done|failed
    server       VARCHAR(64),            -- 'cpu' | 'h100'
    started_at   DATETIME,
    completed_at DATETIME,
    error        TEXT,
    PRIMARY KEY (job_id),
    UNIQUE KEY uq_episode_stage (episode_url(512), stage),
    KEY idx_status_stage (status, stage)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS checkpoints (
    job_id       INT          NOT NULL,
    stage_key    VARCHAR(256) NOT NULL,
    done         TINYINT(1)   NOT NULL DEFAULT 0,
    completed_at DATETIME,
    PRIMARY KEY (job_id, stage_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS workers (
    job_id         INT         NOT NULL,
    stage          VARCHAR(32) NOT NULL,
    worker_pid     INT,
    server         VARCHAR(64),
    last_heartbeat DATETIME    NOT NULL,
    PRIMARY KEY (job_id, stage)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 채널 구독/탐색 관리 테이블
-- tier=1: seed(고정 구독), tier=2: discover(탐색 발견)
-- status: active → saturated(max_hours 도달) | blocked(수동 차단)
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
    created_at           DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    processed_count      INT          NOT NULL DEFAULT 0,
    claimed_count        INT          NOT NULL DEFAULT 0,
    PRIMARY KEY (channel_id),
    UNIQUE KEY uq_channel_url (channel_url(512))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- jobs 테이블에 local_path 컬럼 추가 (MySQL 8.0 호환 — 이미 존재하면 SKIP)
SET @col_lp = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'jobs'
      AND COLUMN_NAME  = 'local_path'
);
SET @sql_lp = IF(@col_lp = 0,
    'ALTER TABLE jobs ADD COLUMN local_path VARCHAR(1024) AFTER server',
    'SELECT ''local_path already exists''');
PREPARE stmt FROM @sql_lp;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- jobs 테이블에 channel_id 컬럼 추가 (MySQL 8.0 호환 — 이미 존재하면 SKIP)
SET @col_exists = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'jobs'
      AND COLUMN_NAME  = 'channel_id'
);
SET @sql_col = IF(@col_exists = 0,
    'ALTER TABLE jobs ADD COLUMN channel_id INT AFTER episode_url',
    'SELECT ''channel_id already exists''');
PREPARE stmt FROM @sql_col;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @idx_exists = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.STATISTICS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'jobs'
      AND INDEX_NAME   = 'idx_channel_id'
);
SET @sql_idx = IF(@idx_exists = 0,
    'ALTER TABLE jobs ADD KEY idx_channel_id (channel_id)',
    'SELECT ''idx_channel_id already exists''');
PREPARE stmt FROM @sql_idx;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- channels 테이블에 license_status 컬럼 추가 (이미 존재하면 SKIP)
SET @col_lic = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'license_status'
);
SET @sql_lic = IF(@col_lic = 0,
    'ALTER TABLE channels ADD COLUMN license_status VARCHAR(64) NOT NULL DEFAULT ''unknown'' AFTER last_error',
    'SELECT ''license_status already exists''');
PREPARE stmt FROM @sql_lic;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- jobs 테이블에 duration_sec 컬럼 추가 (다운로드 시점 재생시간 저장 —
-- 모니터링 대시보드가 매번 ffprobe 재계산하지 않도록. 이미 존재하면 SKIP)
SET @col_dur = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'jobs'
      AND COLUMN_NAME  = 'duration_sec'
);
SET @sql_dur = IF(@col_dur = 0,
    'ALTER TABLE jobs ADD COLUMN duration_sec FLOAT AFTER local_path',
    'SELECT ''duration_sec already exists''');
PREPARE stmt FROM @sql_dur;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- 채널 탐색(discover) 시 RSS 피드의 language/license 판별 결과 영속 캐시.
-- 기존엔 channel_discovery.py의 in-memory dict만 써서 컨테이너 재시작마다
-- (오늘만 3차례) 캐시가 전부 날아가 같은 URL을 계속 재조회했음(실측
-- 2026-08-22) — 특히 Apple 장르차트는 최대 200개 항목 중 미등록 채널마다
-- 순차로 RSS를 fetch해 사이클당 수분씩 걸리는 원인이었다.
-- url_hash(md5)를 PK로 쓰는 이유: RSS URL 길이가 제각각이라 그대로 PK로
-- 쓰면 utf8mb4 인덱스 바이트 한도에 걸릴 수 있음.
CREATE TABLE IF NOT EXISTS rss_feed_cache (
    url_hash       CHAR(32)     NOT NULL PRIMARY KEY,
    rss_url        VARCHAR(1000) NOT NULL,
    license_status VARCHAR(32)  NOT NULL,
    language       VARCHAR(16)  NOT NULL DEFAULT '',
    checked_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- channels 테이블에 youtube_page_token/youtube_backlog_synced 컬럼 추가
-- (YouTube Data API v3 playlistItems.list 백카탈로그 순회 커서, 2026-08-24.
-- 이미 존재하면 SKIP)
SET @col_ytpt = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'youtube_page_token'
);
SET @sql_ytpt = IF(@col_ytpt = 0,
    'ALTER TABLE channels ADD COLUMN youtube_page_token TEXT AFTER created_at',
    'SELECT ''youtube_page_token already exists''');
PREPARE stmt FROM @sql_ytpt;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @col_ytbs = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'youtube_backlog_synced'
);
SET @sql_ytbs = IF(@col_ytbs = 0,
    'ALTER TABLE channels ADD COLUMN youtube_backlog_synced TINYINT(1) NOT NULL DEFAULT 0 AFTER youtube_page_token',
    'SELECT ''youtube_backlog_synced already exists''');
PREPARE stmt FROM @sql_ytbs;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- channels 테이블에 rss_synced_before 컬럼 추가
-- (RSS 백카탈로그 대조 쿼리 축소용 워터마크, 2026-08-24. 이미 존재하면 SKIP)
SET @col_rsb = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'rss_synced_before'
);
SET @sql_rsb = IF(@col_rsb = 0,
    'ALTER TABLE channels ADD COLUMN rss_synced_before DATETIME AFTER youtube_backlog_synced',
    'SELECT ''rss_synced_before already exists''');
PREPARE stmt FROM @sql_rsb;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- keyword_stats 테이블에 cycle_started_at/cycle_id 컬럼 추가
-- (record_cycle_stats()가 사이클 종료 시 실제 채번된 cycle_id와 함께
-- keyword_stats를 저장하도록 바뀌면서 필요, 2026-08-24. 이미 존재하면 SKIP)
SET @col_ksca = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'keyword_stats'
      AND COLUMN_NAME  = 'cycle_started_at'
);
SET @sql_ksca = IF(@col_ksca = 0,
    'ALTER TABLE keyword_stats ADD COLUMN cycle_started_at DATETIME AFTER checked_at, '
    'ADD KEY idx_cycle_started_at (cycle_started_at)',
    'SELECT ''cycle_started_at already exists''');
PREPARE stmt FROM @sql_ksca;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @col_ksci = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'keyword_stats'
      AND COLUMN_NAME  = 'cycle_id'
);
SET @sql_ksci = IF(@col_ksci = 0,
    'ALTER TABLE keyword_stats ADD COLUMN cycle_id INT AFTER cycle_started_at, '
    'ADD KEY idx_cycle_id (cycle_id)',
    'SELECT ''cycle_id already exists''');
PREPARE stmt FROM @sql_ksci;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- channels.source_type을 ENUM에서 VARCHAR로 완화
-- (실측 2026-08-24, 배포 직후 발견: "source_type 값은 platform 값을 그대로
-- 쓴다"는 결정 이후 코드가 "youtube"를 넣으려 하면 strict SQL 모드에서
-- INSERT가 통째로 거부됨(Data truncated) — 신규 채널 등록이 조용히 전부
-- 실패한 근본 원인이었음. 이미 VARCHAR면 SKIP.)
SET @st_type = (
    SELECT DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'source_type'
);
SET @sql_st = IF(@st_type = 'enum',
    'ALTER TABLE channels MODIFY COLUMN source_type VARCHAR(32) NOT NULL DEFAULT ''podcast''',
    'SELECT ''source_type already VARCHAR''');
PREPARE stmt FROM @sql_st;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- Sommelier 처리 결과의 세그먼트 단위 조회용 테이블(2026-08-23).
-- manifest.jsonl(RFP 지정 납품 스키마, CLAUDE.md 참고 — 변경 금지)을
-- 대체하는 게 아니라 병행(dual-write) — manifest.jsonl이 여전히 최종
-- 납품 정본이고, 이 테이블은 channel_id/job_id로 빠르게 조회하기 위한
-- 인덱스 성격(모니터링이 매번 manifest.jsonl 전체를 스캔하지 않도록).
-- FK 제약은 channels/jobs 관계와 동일하게 걸지 않음(이 스키마의 기존
-- 관례 — channel_id/job_id도 인덱스만 있고 FOREIGN KEY 없음).
CREATE TABLE IF NOT EXISTS segments (
    segment_id      BIGINT       NOT NULL AUTO_INCREMENT,
    job_id          INT          NOT NULL,
    channel_id      INT          NOT NULL,
    seg_index       INT          NOT NULL,        -- 에피소드 내 순번(0,1,2...)
    speaker_id      VARCHAR(64)  NOT NULL,
    source_type     VARCHAR(32)  NOT NULL,
    audio_path      VARCHAR(512) NOT NULL,
    transcript      TEXT,
    start_time      FLOAT        NOT NULL,
    end_time        FLOAT        NOT NULL,
    duration        FLOAT GENERATED ALWAYS AS (end_time - start_time) STORED,
    file_size_bytes BIGINT,
    snr_before      FLOAT,
    snr_after       FLOAT,
    license_status  VARCHAR(32),
    source_url      VARCHAR(512) NOT NULL,
    verbatim_flag   TINYINT(1)   NOT NULL DEFAULT 1,
    demucs_removed      TINYINT(1) NOT NULL DEFAULT 0,  -- 이 세그먼트에 Demucs 음악제거 적용됐는지
    sepreformer_applied TINYINT(1) NOT NULL DEFAULT 0,  -- 이 세그먼트(의 일부)에 SepReformer overlap 분리 적용됐는지
    language        VARCHAR(8),  -- Whisper 언어감지 결과(ko/en/...) — NULL이면 아직 미확인
    text_whisper    TEXT,  -- 한국어 3모델 앙상블 개별 결과(2026-08-27) — 앙상블 미적용 세그먼트는 NULL
    text_nemotron   TEXT,  -- transcript(앙상블 다수결 결과)와 별도로 모델별 원문 보존, 사후분석/모델 비교용
    text_qwen3_asr  TEXT,
    created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (segment_id),
    UNIQUE KEY uq_audio_path (audio_path(512)),
    KEY idx_job (job_id),
    KEY idx_channel (channel_id),
    KEY idx_source_url (source_url(255))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- segments.source_type도 channels와 동일한 이유로 ENUM → VARCHAR 완화
-- (2026-08-24, 같은 근본원인의 잠재 재발 지점 — 아직 실제로 터지진 않았지만
-- source_type='youtube'인 채널의 에피소드가 Sommelier로 처리되는 순간 터짐).
SET @seg_st_type = (
    SELECT DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'source_type'
);
SET @sql_seg_st = IF(@seg_st_type = 'enum',
    'ALTER TABLE segments MODIFY COLUMN source_type VARCHAR(32) NOT NULL',
    'SELECT ''segments.source_type already VARCHAR''');
PREPARE stmt FROM @sql_seg_st;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- channels 테이블에 processed_count 컬럼 추가 (2026-08-27, claim_unprocessed_
-- downloads()가 채널당 처리완료 건수로 초기 수율 샘플링 우선순위를 매기는데
-- 씀 — 애초엔 ROW_NUMBER() 윈도우 함수 + 상관 서브쿼리로 매 claim 호출마다
-- 실시간 계산했으나, 운영 DB(118,693 후보 행)에서 실측 58.2초(기존 0.32초
-- 대비 약 180배) 걸려 캐시 컬럼 방식으로 교체함. 이미 존재하면 SKIP)
SET @col_pc = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'processed_count'
);
SET @sql_pc = IF(@col_pc = 0,
    'ALTER TABLE channels ADD COLUMN processed_count INT NOT NULL DEFAULT 0 AFTER created_at',
    'SELECT ''processed_count already exists''');
PREPARE stmt FROM @sql_pc;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- processed_count 백필/재동기화 — jobs(stage='process', status='done')
-- 실제 이력에서 다시 집계하므로 재실행해도 항상 정답으로 수렴(idempotent).
UPDATE channels c
SET c.processed_count = (
    SELECT COUNT(*) FROM jobs j
    WHERE j.channel_id = c.channel_id
      AND j.stage = 'process' AND j.status = 'done'
);

-- channels 테이블에 claimed_count 컬럼 추가(2026-08-27) — claim_unprocessed_
-- downloads()의 claim 우선순위 판단 전용(processed_count와 분리한 이유는
-- 위 컬럼의 주석 참고: processed_count는 GPU 처리 완료 시점에만 올라서
-- 실사용 batch_size=1 환경에서 "GPU 처리 끝나기 전까지 연속 claim이 전부
-- 같은 채널만 보는" 문제를 못 막았음 — 실측 확인). 이미 존재하면 SKIP
SET @col_cc = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'channels'
      AND COLUMN_NAME  = 'claimed_count'
);
SET @sql_cc = IF(@col_cc = 0,
    'ALTER TABLE channels ADD COLUMN claimed_count INT NOT NULL DEFAULT 0 AFTER processed_count',
    'SELECT ''claimed_count already exists''');
PREPARE stmt FROM @sql_cc;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- claimed_count 백필/재동기화 — stage='process'로 한 번이라도 넘어간
-- job은 상태(running/done/failed)와 무관하게 이미 "claim된 것"이므로
-- status 조건 없이 집계(재실행해도 idempotent).
UPDATE channels c
SET c.claimed_count = (
    SELECT COUNT(*) FROM jobs j
    WHERE j.channel_id = c.channel_id
      AND j.stage = 'process'
);

-- segments 테이블에 demucs_removed/sepreformer_applied 컬럼 추가(2026-08-27)
-- — 모니터링에서 "음악제거된 세그먼트만/overlap분리된 세그먼트만 듣기",
-- "이 둘 제외하고 수율 계산"에 씀. 이미 존재하면 SKIP
SET @col_dr = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'demucs_removed'
);
SET @sql_dr = IF(@col_dr = 0,
    'ALTER TABLE segments ADD COLUMN demucs_removed TINYINT(1) NOT NULL DEFAULT 0 AFTER verbatim_flag',
    'SELECT ''demucs_removed already exists''');
PREPARE stmt FROM @sql_dr;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @col_sa = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'sepreformer_applied'
);
SET @sql_sa = IF(@col_sa = 0,
    'ALTER TABLE segments ADD COLUMN sepreformer_applied TINYINT(1) NOT NULL DEFAULT 0 AFTER demucs_removed',
    'SELECT ''sepreformer_applied already exists''');
PREPARE stmt FROM @sql_sa;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- segments 테이블에 language 컬럼 추가(2026-08-27) — Whisper가 language="ko"
-- 강제 없이 자동감지한 결과. args.korean 강제 때문에 실제 비한국어 오디오도
-- "한국어인 척" 전사되며 헛소리(예: 무음/노이즈 구간이 "1,2,3,4,5..."로 전사)
-- 를 냈던 세그먼트를 걸러내는 데 씀. NULL이면 아직 백필 전. 이미 존재하면 SKIP
SET @col_lang = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'language'
);
SET @sql_lang = IF(@col_lang = 0,
    'ALTER TABLE segments ADD COLUMN language VARCHAR(8) AFTER sepreformer_applied',
    'SELECT ''language already exists''');
PREPARE stmt FROM @sql_lang;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- segments 테이블에 text_whisper/text_nemotron/text_qwen3_asr 컬럼 추가
-- (2026-08-27) — 한국어 3모델 앙상블(Whisper+Nemotron+Qwen3-ASR) 도입 후
-- transcript(ROVER 다수결 결과)만 남기지 말고 모델별 원문도 보존해서
-- 사후 비교/디버깅에 쓸 수 있게 함(사용자 요청). 앙상블 미적용 세그먼트
-- (비한국어 스킵, 앙상블 이전 처리분)는 전부 NULL. 이미 존재하면 SKIP
SET @col_tw = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'text_whisper'
);
SET @sql_tw = IF(@col_tw = 0,
    'ALTER TABLE segments ADD COLUMN text_whisper TEXT AFTER language',
    'SELECT ''text_whisper already exists''');
PREPARE stmt FROM @sql_tw;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @col_tn = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'text_nemotron'
);
SET @sql_tn = IF(@col_tn = 0,
    'ALTER TABLE segments ADD COLUMN text_nemotron TEXT AFTER text_whisper',
    'SELECT ''text_nemotron already exists''');
PREPARE stmt FROM @sql_tn;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @col_tq = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'text_qwen3_asr'
);
SET @sql_tq = IF(@col_tq = 0,
    'ALTER TABLE segments ADD COLUMN text_qwen3_asr TEXT AFTER text_nemotron',
    'SELECT ''text_qwen3_asr already exists''');
PREPARE stmt FROM @sql_tq;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- segments 테이블에 overlap_detected 컬럼 추가(2026-08-28) — sepreformer_applied는
-- "실제로 SepReformer가 오디오를 분리했는지"만 의미한다(겹침이 overlap_threshold=1.0초
-- 미만이면 감지 자체가 스킵되어 분리도 안 되고 sepreformer_applied=0으로 남음, 실측
-- 확인 — job 19515/19022에서 1초 미만 겹침 39/53쌍이 누락되어 수율이 100%를 살짝
-- 넘김). overlap_detected는 분리 여부와 무관하게 "겹침이 조금이라도 감지됐는지"를
-- 별도로 기록해서, 수율 계산 시 이 필드로 겹치는 세그먼트를 전부 제외할 수 있게 함.
-- sepreformer_applied의 기존 의미("실제 정제 여부")는 그대로 유지 — 재정의 아님.
-- 이미 존재하면 SKIP
SET @col_od = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'segments'
      AND COLUMN_NAME  = 'overlap_detected'
);
SET @sql_od = IF(@col_od = 0,
    'ALTER TABLE segments ADD COLUMN overlap_detected TINYINT(1) NOT NULL DEFAULT 0 AFTER sepreformer_applied',
    'SELECT ''overlap_detected already exists''');
PREPARE stmt FROM @sql_od;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

-- jobs 테이블에 audio_duration_sec 컬럼 추가(2026-08-28) — 소믈리에 JSON의
-- audio_duration_seconds(실제 오디오 디코딩 기반)를 stage='process' 행에 캐싱.
-- 실측 검증(ffprobe 대조) 결과 jobs.duration_sec(다운로드 시점 RSS/yt-dlp 메타데이터,
-- 손상 파일에서 최대 38% 오차)보다 신뢰도가 높음 — 모니터링(처리 완료 시간, 수율
-- 분모)에서 매번 JSON 파일 2,400개+를 스캔하지 않도록 여기 저장해두고 쓴다.
-- 다운로드 단계(stage='download') 행에는 값이 없음(NULL) — 처리 완료된 것만 채워짐.
-- 이미 존재하면 SKIP
SET @col_ads = (
    SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'crawl_speech'
      AND TABLE_NAME   = 'jobs'
      AND COLUMN_NAME  = 'audio_duration_sec'
);
SET @sql_ads = IF(@col_ads = 0,
    'ALTER TABLE jobs ADD COLUMN audio_duration_sec FLOAT AFTER duration_sec',
    'SELECT ''audio_duration_sec already exists''');
PREPARE stmt FROM @sql_ads;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;
