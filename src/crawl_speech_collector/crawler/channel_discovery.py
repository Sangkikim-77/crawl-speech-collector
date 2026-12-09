from __future__ import annotations

import calendar
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from crawl_speech_collector.exceptions import ChannelUnreachableError, YouTubeQuotaExceededError
from crawl_speech_collector.youtube_gate import (
    apply_cookies_if_bot_detected,
    bot_detected_flag,
    is_bot_detection_error,
    youtube_cooldown,
)


class _SilentYdlLogger:
    """yt-dlp의 raw stderr 출력을 억제.

    quiet/no_warnings만으로는 치명적 에러(예: "channel does not exist")가
    여전히 형식 없이 stderr에 직접 찍힌다 — 호출부(fetch_episodes 등)가
    같은 예외를 잡아서 이미 [워커태그] 형식으로 다시 로그를 남기므로,
    여기서는 완전히 무시해도 정보 손실이 없다.
    """

    def debug(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        pass


_BROADCASTER_RSS_DOMAINS = (
    "api.kbs.co.kr", "static.api.kbs.co.kr", "world.kbs.co.kr",
    "minicast.imbc.com", "podcastfile.imbc.com",
    "wizard2.sbs.co.kr",
)


def _detect_platform(url: str) -> str:
    """URL 패턴으로 플랫폼 자동 감지 (youtube / podcast / radio, 상호배타적).

    "podcast"는 RSS 배포 기술 자체가 아니라 일반 스튜디오급 1~2인
    인터뷰/토크 콘텐츠를 뜻한다. "radio"는 KBS/MBC/SBS 등 지상파 방송사가
    **자체 도메인으로 직접 운영하는 공식 RSS 피드**일 때만 부여한다 —
    실제로 iTunes Search API로 확인된, 방송사 자체 발행 피드 도메인
    (`_BROADCASTER_RSS_DOMAINS`) 기준. 키워드/장르 추정이 아니라 URL
    도메인만으로 판별하므로 세 값은 겹치지 않는다.
    iTunes lookup이 필요한지는 fetch_episodes()에서 URL 패턴으로
    그때그때 판단한다.
    """
    if any(domain in url for domain in _BROADCASTER_RSS_DOMAINS):
        return "radio"
    if "youtube.com" in url or "youtu.be" in url:
        return "youtube"
    # 그 외(Apple Podcasts 링크, RSS 피드, omny.fm 같은 오디오 CDN 등)는
    # 전부 "podcast" — 실제 오디오 CDN URL은 .xml/.rss 확장자가 없는
    # 경우가 흔해서(예: traffic.omny.fm/.../audio.mp3) 확장자로 판별하지 않는다.
    return "podcast"


# 재생시간으로 있을 법하지 않은 값 방어 — 실측(2026-08-22): KudoCast RSS
# 피드가 특정 에피소드의 <itunes:duration>에 재생시간 대신 파일 바이트
# 크기(51266300, 약 48.9MB)를 잘못 넣어놔서 "콜론 없는 순수 숫자는 초"로
# 해석하는 분기가 그대로 14240시간(593일)을 반환 — 채널 collected_hours
# 집계를 통째로 왜곡시켰다. 하루(86400초)를 넘으면 피드 오류로 보고 버린다.
_MAX_PLAUSIBLE_DURATION_SEC = 86400


def _parse_itunes_duration(text: str) -> float | None:
    """RSS <itunes:duration> 값("HH:MM:SS"/"MM:SS"/"SS") → 초 단위 float."""
    if not text:
        return None
    parts = text.strip().split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    if len(parts) == 3:
        h, m, s = parts
        seconds = h * 3600 + m * 60 + s
    elif len(parts) == 2:
        m, s = parts
        seconds = m * 60 + s
    elif len(parts) == 1:
        seconds = parts[0]
    else:
        return None
    if seconds <= 0 or seconds > _MAX_PLAUSIBLE_DURATION_SEC:
        return None
    return seconds


_SEARCH_POOL = 200

# YouTube Data API v3 — 채널 에피소드 목록 조회 전용(탐색/검색은 여전히
# yt-dlp 기반 스크래핑, 변경 없음). channel_url이 UC 채널ID를 포함하는
# 표준 /channel/UCxxxx 형태일 때만 사용(2026-08-24, live DB 확인:
# 2901/2903 채널이 이 형태). 그 외(핸들 URL 등 2건)는 _fetch_youtube_episodes_legacy로.
_YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
_UC_CHANNEL_ID_RE = re.compile(r"/channel/(UC[\w-]+)")


def _extract_uc_channel_id(channel_url: str) -> str | None:
    m = _UC_CHANNEL_ID_RE.search(channel_url)
    return m.group(1) if m else None


def _parse_entry_pubdate(entry) -> datetime | None:
    """RSS 엔트리의 발행일(published_parsed/updated_parsed, feedparser가 UTC로
    정규화한 time.struct_time) → naive UTC datetime. 못 뽑으면 None(호출부는
    None을 "워터마크로 안전하게 건너뛸 수 없음"으로 취급해 항상 재확인한다)."""
    for key in ("published_parsed", "updated_parsed"):
        t = entry.get(key)
        if t:
            try:
                return datetime.fromtimestamp(calendar.timegm(t), tz=timezone.utc).replace(tzinfo=None)
            except Exception:
                continue
    return None


def _playlist_items_to_urls(playlist_items_response: dict) -> list[str]:
    urls = []
    for item in playlist_items_response.get("items", []):
        vid_id = (item.get("contentDetails") or {}).get("videoId")
        if vid_id:
            urls.append(f"https://www.youtube.com/watch?v={vid_id}")
    return urls


class ChannelDiscovery:
    """
    채널 탐색 및 에피소드 목록 추출.

    플랫폼:
      youtube  — YouTube에서 받는 콘텐츠 (라디오/팟캐스트 성격이 아닌 것)
      podcast  — RSS 기반 팟캐스트 전체 (Apple Podcasts 링크는 iTunes API로
                 실제 피드를 조회하고, 이미 RSS 피드 URL이면 바로 파싱)
      radio    — 라디오 방송 콘텐츠. 실제로는 대부분 YouTube URL로 받아오지만
                 (전용 라디오 크롤러는 아직 없음), 콘텐츠 성격상 platform을
                 radio로 분류 — 어디서 받아오는지(URL 패턴)와 platform 라벨은
                 별개이므로 fetch_episodes()는 platform 인자를 참고하지 않고
                 URL 패턴만으로 실제 수집 방식을 판단한다.

    수동 시드 등록 (load_seeds, 수동 1회성 — 데몬 자동 호출은 2026-08-22 폐지):
        load_seeds()     — discovery_keywords.yaml의 seed_channels 섹션(있는
                           경우) → DB upsert용 dict 목록. tier는 앞으로
                           수율 기반으로만 정해져야 해서 이 경로에서도
                           tier=1을 하드코딩하지 않는 쪽으로 재검토 필요.
        fetch_episodes() — 등록된 채널에서 최신 에피소드 URL 목록

    자동 탐색 (discover, 매 사이클 자동 실행):
        discover_new()   — 카테고리 키워드 검색 → 미등록 채널 정보 목록
    """

    def __init__(self) -> None:
        # RSS로 에피소드를 조회할 때 <itunes:duration>에서 확인한 실제
        # 재생시간(초)을 episode_url 기준으로 캐시 — yt-dlp가 방송사 mp3에서
        # duration 메타데이터를 못 읽어오는 경우의 대체값으로 Crawler가 사용.
        self.episode_duration_hints: dict[str, float] = {}

        # RSS license/language 조회 결과 캐시 (rss_url → (license_status, language)).
        # 장르 차트는 매 사이클 거의 동일한 top-N을 반환하는데, 언어 필터로
        # 걸러진(비한국어) 항목은 known_urls에 절대 안 들어가므로 known_urls
        # 스킵만으로는 매 사이클 계속 재조회된다 — 데몬 프로세스 생존 기간
        # 동안은 이 캐시로 재조회를 막는다.
        self._rss_lang_cache: dict[str, tuple[str, str]] = {}

    def load_seeds(self, yaml_path: str | Path) -> list[dict]:
        """discovery_keywords.yaml의 seed_channels 섹션(있는 경우) 파싱 —
        수동 1회성 등록용(`crawl --mode seed`), 데몬 루프는 더 이상 자동
        호출하지 않는다. tier는 수율 기반으로만 바뀌어야 하므로(2026-08-22
        결정) 여기서도 1을 부여하지 않고 discover와 동일한 기본값(2)을 쓴다."""
        import yaml

        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        channels = []
        for ch in data.get("seed_channels", []):
            if not ch.get("url"):
                continue
            channels.append({
                "channel_url": ch["url"],
                "channel_name": ch.get("name", ""),
                "category": ch.get("category", ""),
                "source_type": ch.get("source_type", "podcast"),
                "platform": ch.get("platform") or _detect_platform(ch["url"]),
                "tier": 2,
                "max_hours": float(ch.get("max_hours", 20.0)),
                "crawl_interval_hours": int(ch.get("crawl_interval_hours", 168)),
                "license_status": ch.get("license_status", "unknown"),
            })
        return channels

    def load_discovery_keywords(self, yaml_path: str | Path) -> dict[str, list[str]]:
        """discovery_keywords.yaml의 discovery_categories 섹션 파싱."""
        import yaml

        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data.get("discovery_categories", {})

    # ── 에피소드 목록 추출 ────────────────────────────────────────────

    def fetch_episodes(self, channel_url: str, limit: int = 10, *,
                        sm=None, channel_id: int | None = None,
                        youtube_page_token: str | None = None,
                        youtube_backlog_synced: bool = False,
                        rss_synced_before: datetime | None = None) -> list[str]:
        """
        채널 URL에서 에피소드 URL 목록 반환.

        실제 수집 방식은 channel_url의 URL 패턴만으로 판단한다 (아래 참고).
        DB의 platform 분류값(youtube/podcast/radio)은 콘텐츠 성격 라벨일
        뿐 수집 방식과는 별개다 — radio로 분류된 채널도 실제로는 YouTube
        URL인 경우가 대부분이라, platform 라벨로 수집 방식을 분기하면
        잘못된 파서를 타게 된다.

        URL 패턴 자동 감지:
          youtube.com/youtu.be           — YouTube Data API v3(playlistItems.list)
          podcasts.apple.com/itunes.apple.com — iTunes API로 실제 RSS URL 조회 후 파싱
          그 외 (.rss/.xml/…)             — RSS 피드 직접 파싱

        limit은 YouTube/RSS 모두 "한 번에 요청하는 개수"로 쓰이지만 의미가
        다르다. RSS는 feedparser가 어차피 피드 전체를 한 번에 받아오므로
        limit을 적용하지 않고 항상 전체를 반환한다(호출부가 filter_new_episodes()
        이후 자기 목표 개수만큼 취함 — 2026-08-24, 856개 채널이 fetch 상한에
        막혀있던 문제 해결). YouTube는 Data API 호출 1회가 쿼터 비용이 들어
        "전체"를 매번 받을 수 없으므로, sm/channel_id를 넘기면 채널별로
        영속된 페이지네이션 커서(channels.youtube_page_token/youtube_backlog_synced)를
        이용해 사이클마다 조금씩(최신 페이지 + 백카탈로그 한 페이지) 전진한다.
        sm/channel_id를 안 넘기면(또는 UC 채널ID를 URL에서 못 뽑으면, 또는
        YOUTUBE_API_KEY 미설정/쿼터초과) 예전 yt-dlp 스크래핑으로 폴백한다.

        RSS는 전체를 매번 "받기"는 하지만(공짜), 받은 뒤 DB(jobs)와
        대조해 이미 done/failed_permanent인 URL을 빼는 작업은 채널
        총 에피소드 수에 비례해 매 사이클 반복된다 — 채널 하나가 수천
        개면 이 대조 쿼리의 IN 리스트도 그만큼 커진다(2026-08-24 논의).
        rss_synced_before(channels.rss_synced_before)를 넘기면, 그 날짜
        이전(발행일 pubDate 기준)은 "이미 다 확인됨"으로 보고 대조 쿼리
        자체를 건너뛴다 — 발행일을 못 뽑는 엔트리는 안전하게 항상
        재확인한다. 워터마크는 매 사이클 끝에 "그때까지 확인한 것 중
        아직 안 끝난 것들의 가장 오래된 발행일"로 갱신되어, 아직 안
        끝난 에피소드를 건너뛸 일은 없다.

        Raises:
            ChannelUnreachableError: 접근 실패 시
        """
        if "youtube.com" in channel_url or "youtu.be" in channel_url:
            return self._fetch_youtube_episodes(
                channel_url, limit, sm=sm, channel_id=channel_id,
                page_token=youtube_page_token, backlog_synced=youtube_backlog_synced,
            )

        rss_url = channel_url
        if "podcasts.apple.com" in channel_url or "itunes.apple.com" in channel_url:
            rss_url = self._apple_podcasts_to_rss(channel_url)
        return self._fetch_rss_episodes(
            rss_url, sm=sm, channel_id=channel_id, synced_before=rss_synced_before)

    def _fetch_youtube_episodes(self, channel_url: str, limit: int, *,
                                 sm=None, channel_id: int | None = None,
                                 page_token: str | None = None,
                                 backlog_synced: bool = False) -> list[str]:
        """YouTube Data API v3 playlistItems.list 기반 에피소드 목록 조회.

        설계(2026-08-24): 커서 하나로 "최신 확인"과 "백카탈로그 전진"을
        같이 하면, 채널이 클수록(예: 2만개짜리) 한 바퀴 도는 데 수백
        사이클이 걸려 그동안 신규 업로드 감지가 지연된다. 그래서 매
        사이클 최신 페이지는 항상 확인하고, 별도로 backlog_synced가 될
        때까지만 백카탈로그 커서를 한 페이지씩 추가로 전진시킨다.
        - backlog_synced=True: 최신 페이지 1회 호출로 끝(과거 전체는 이미
          한 바퀴 다 돈 상태 — 다시 안 걸어도 됨, 새 영상은 계속 앞에
          추가되니 최신 확인만으로 충분).
        - backlog_synced=False: 최신 페이지(1회) + 저장된 커서로 백카탈로그
          한 페이지 더(1회, 첫 크롤이라 커서가 없으면 이번엔 시작점만
          기록하고 스킵) — 커서가 끝(nextPageToken 없음)에 닿으면
          backlog_synced=True로 전환.
        sm/channel_id가 주어지면 갱신된 커서를 DB에 영속한다.
        """
        uc_id = _extract_uc_channel_id(channel_url)
        api_key = os.environ.get("YOUTUBE_API_KEY")
        if not uc_id or not api_key:
            return self._fetch_youtube_episodes_legacy(channel_url, limit)

        uploads_playlist_id = "UU" + uc_id[2:]
        max_results = min(limit, 50)
        try:
            if backlog_synced:
                front = self._call_youtube_playlist_items(uploads_playlist_id, None, max_results, api_key)
                return _playlist_items_to_urls(front)

            front = self._call_youtube_playlist_items(uploads_playlist_id, None, max_results, api_key)
            front_urls = _playlist_items_to_urls(front)
            front_next_token = front.get("nextPageToken")

            if page_token is None:
                # 이 채널의 첫 API 크롤 — 중복 호출(같은 최신 페이지를 두 번
                # 받는 것) 없이, 다음 사이클부터 백카탈로그를 걸을 시작점만 기록.
                backlog_urls: list[str] = []
                new_token = front_next_token
            else:
                backlog = self._call_youtube_playlist_items(uploads_playlist_id, page_token, max_results, api_key)
                backlog_urls = _playlist_items_to_urls(backlog)
                new_token = backlog.get("nextPageToken")

            synced_now = new_token is None
            if sm and channel_id:
                try:
                    sm.update_youtube_pagination(channel_id, new_token, synced_now)
                except Exception:
                    pass
            return front_urls + backlog_urls
        except YouTubeQuotaExceededError:
            return self._fetch_youtube_episodes_legacy(channel_url, limit)

    def _call_youtube_playlist_items(self, playlist_id: str, page_token: str | None,
                                      max_results: int, api_key: str) -> dict:
        params = {
            "part": "contentDetails",
            "playlistId": playlist_id,
            "maxResults": str(max_results),
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        url = f"{_YOUTUBE_API_BASE}/playlistItems?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            reason = ""
            try:
                errors = json.loads(body).get("error", {}).get("errors", [])
                reason = errors[0].get("reason", "") if errors else ""
            except Exception:
                pass
            if reason == "quotaExceeded":
                raise YouTubeQuotaExceededError(f"YouTube Data API 쿼터 초과: {body}") from exc
            if reason == "playlistNotFound" or exc.code == 404:
                raise ChannelUnreachableError(
                    f"YouTube 채널 접근 실패 (playlistNotFound, playlist={playlist_id}): {body}"
                ) from exc
            raise ChannelUnreachableError(f"YouTube Data API 오류({exc.code}): {body}") from exc
        except YouTubeQuotaExceededError:
            raise
        except Exception as exc:
            raise ChannelUnreachableError(f"YouTube Data API 호출 실패: {exc}") from exc

    def _fetch_youtube_episodes_legacy(self, channel_url: str, limit: int) -> list[str]:
        """예전 yt-dlp 스크래핑 방식(2026-08-24 이전 기본 경로).
        UC 채널ID를 URL에서 못 뽑거나(핸들 URL 등), YOUTUBE_API_KEY 미설정,
        Data API 쿼터초과 시 폴백 경로로 유지."""
        # 실측(2026-08-22): 다운로드 쪽이 유튜브 세션 rate-limit 쿨다운에
        # 들어가도 이 목록조회는 별도 게이트가 없어 계속 유튜브를 두드리고
        # 있었음 — 다운로드 쪽과 동일하게 "실패로 기록하지 않고 조용히
        # 건너뜀"(다음 사이클에 자연히 재시도)으로 맞춘다.
        if youtube_cooldown.active():
            return []

        try:
            import yt_dlp
        except ImportError as exc:
            raise ChannelUnreachableError("yt-dlp 미설치") from exc

        url = channel_url
        if "youtube.com" in url and "/videos" not in url and "/playlist" not in url:
            url = url.rstrip("/") + "/videos"

        ydl_opts = {
            "quiet": True,
            "noprogress": True,
            "no_warnings": True,
            "extract_flat": "in_playlist",
            "playlistend": limit,
            "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
            "socket_timeout": 30,  # 미설정 시 무한 블로킹 위험 — crawler.py 참고
            "logger": _SilentYdlLogger(),
        }
        try:
            with apply_cookies_if_bot_detected(ydl_opts):
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=False)
        except Exception as exc:
            if is_bot_detection_error(str(exc)):
                bot_detected_flag.trigger()
            raise ChannelUnreachableError(f"YouTube 채널 접근 실패 ({channel_url}): {exc}") from exc

        urls = []
        for entry in (info.get("entries") or []):
            if not entry:
                continue
            vid_id = entry.get("id", "")
            ep_url = (
                entry.get("webpage_url")
                or entry.get("url")
                or (f"https://www.youtube.com/watch?v={vid_id}" if vid_id else "")
            )
            if ep_url and vid_id:
                urls.append(ep_url)
        return urls[:limit]

    def _fetch_rss_episodes(self, rss_url: str, *, sm=None, channel_id: int | None = None,
                             synced_before: datetime | None = None) -> list[str]:
        """feedparser로 팟캐스트 RSS <enclosure> URL 추출 — 피드 전체를 받는다.

        예전엔 여기서 `limit`으로 앞부분만 잘라 반환했는데, feedparser가
        애초에 피드 전체를 한 번의 HTTP 요청으로 이미 다 받아온 뒤라 이
        절단은 순수하게 로컬 연산(문자열 파싱)만 버리는 것 — 네트워크
        비용은 0인데 결과만 버리는 셈이었다. 그 결과 에피소드가 fetch
        상한(예: 팟캐스트 65개)보다 많은 채널은 오래된 백카탈로그를
        영원히 볼 기회가 없었다(실측 2026-08-24: 256개 채널이 정확히
        상한 개수에서 100% 종결 상태로 멈춰있었음). limit 절단은 호출부
        (실제 다운로드 목표 개수만큼)에서 처리한다.

        피드는 매번 전체를 받지만(공짜), 그중 이미 done/failed_permanent인
        URL을 DB(jobs)와 대조해 빼는 작업은 채널 총 에피소드 수에 비례해
        매 사이클 반복된다 — synced_before(watermark)를 넘기면 그 발행일
        이전 엔트리는 "이미 다 확인됨"으로 보고 이 대조 쿼리 자체에서
        제외한다(2026-08-24). 발행일을 못 뽑는 엔트리는 안전하게 항상
        포함해 대조한다. sm/channel_id가 있으면 이번에 확인한 것 중 아직
        안 끝난 것들의 최소 발행일로 워터마크를 전진시킨다 — 아직 안
        끝난 에피소드보다 뒤로 전진하는 일은 없다(channels.rss_synced_before,
        update_rss_watermark 참고).
        """
        try:
            import feedparser
        except ImportError as exc:
            raise ChannelUnreachableError("feedparser 미설치") from exc

        try:
            feed = feedparser.parse(rss_url)
        except Exception as exc:
            raise ChannelUnreachableError(f"RSS 피드 접근 실패 ({rss_url}): {exc}") from exc

        if feed.get("bozo") and not feed.entries:
            raise ChannelUnreachableError(
                f"RSS 피드 접근 실패 ({rss_url}): {feed.get('bozo_exception', 'parse error')}"
            )

        dated_urls: list[tuple[str, datetime | None]] = []
        for entry in feed.entries:
            ep_url = ""
            # <enclosure> 태그 (팟캐스트 오디오 URL)
            if entry.get("enclosures"):
                ep_url = entry.enclosures[0].get("href", "")
                if ep_url:
                    duration = _parse_itunes_duration(entry.get("itunes_duration", ""))
                    if duration:
                        self.episode_duration_hints[ep_url] = duration
            if not ep_url:
                # 일부 피드는 <link>에 오디오 URL이 있음 — 단, 망가진 피드는
                # <link>에 순수 텍스트(제목/노트 등)가 들어있는 경우가 있어
                # (실측: "'태양 에너지'" 같은 값이 그대로 episode_url로 들어가
                # 매 사이클 헛재시도 발생) URL 형식인지 검증 후에만 채택한다.
                link = entry.get("link", "")
                if link and link.startswith(("http://", "https://")):
                    ep_url = link
            if not ep_url:
                continue
            dated_urls.append((ep_url, _parse_entry_pubdate(entry)))

        if synced_before is not None:
            to_check = [(u, d) for u, d in dated_urls if d is None or d >= synced_before]
        else:
            to_check = dated_urls
        check_urls = [u for u, _ in to_check]

        if sm:
            try:
                pending = set(sm.get_pending_episodes("download", check_urls))
            except Exception:
                pending = set(check_urls)
        else:
            pending = set(check_urls)

        if sm and channel_id and to_check:
            pending_dates = [d for u, d in to_check if u in pending and d is not None]
            if pending_dates:
                new_watermark = min(pending_dates)
            else:
                checked_dates = [d for _, d in to_check if d is not None]
                new_watermark = min(checked_dates) if checked_dates else None
            if new_watermark is not None and (synced_before is None or new_watermark > synced_before):
                try:
                    sm.update_rss_watermark(channel_id, new_watermark)
                except Exception:
                    pass

        return [u for u in check_urls if u in pending]

    def _apple_podcasts_to_rss(self, apple_url: str) -> str:
        """
        Apple Podcasts URL → iTunes Lookup API → 실제 RSS 피드 URL.
        예: https://podcasts.apple.com/kr/podcast/id437788220
        """
        m = re.search(r"/id(\d+)", apple_url)
        if not m:
            raise ChannelUnreachableError(
                f"Apple Podcasts ID를 찾을 수 없음: {apple_url}"
            )
        podcast_id = m.group(1)
        api_url = f"https://itunes.apple.com/lookup?id={podcast_id}"
        try:
            with urllib.request.urlopen(api_url, timeout=10) as resp:
                data = json.loads(resp.read())
        except Exception as exc:
            raise ChannelUnreachableError(
                f"iTunes API 호출 실패 (id={podcast_id}): {exc}"
            ) from exc

        results = data.get("results") or []
        feed_url = results[0].get("feedUrl") if results else None
        if not feed_url:
            raise ChannelUnreachableError(
                f"RSS 피드 URL 없음 (Apple Podcasts id={podcast_id})"
            )
        return feed_url

    # ── 라이선스 자동 감지 ─────────────────────────────────────────────

    def detect_youtube_license(self, channel_url: str) -> str:
        """
        YouTube 채널의 첫 번째 영상 license 필드로 채널 라이선스 감지.
        "Creative Commons Attribution license" → cc_by
        그 외 또는 감지 실패 → proprietary
        """
        # 유튜브 세션 쿨다운 중엔 감지를 시도하지 않고 안전한 기본값으로
        # 폴백(기존 예외 처리 폴백과 동일) — 신규 채널 등록 자체는 막지 않는다.
        if youtube_cooldown.active():
            return "proprietary"

        try:
            import yt_dlp
        except ImportError:
            return "proprietary"

        url = channel_url.rstrip("/") + "/videos"
        ydl_opts = {
            "quiet": True,
            "noprogress": True,
            "no_warnings": True,
            "extract_flat": False,
            "playlistend": 1,
            "skip_download": True,
            "socket_timeout": 30,  # 미설정 시 무한 블로킹 위험 — crawler.py 참고
            "logger": _SilentYdlLogger(),
        }
        try:
            with apply_cookies_if_bot_detected(ydl_opts):
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=False)
            entries = info.get("entries") or []
            if entries:
                license_text = (entries[0].get("license") or "").lower()
                if "creative commons" in license_text:
                    return "cc_by"
        except Exception as exc:
            if is_bot_detection_error(str(exc)):
                bot_detected_flag.trigger()
        return "proprietary"

    def detect_rss_license(self, rss_url: str) -> str:
        """RSS 피드를 파싱해 라이선스만 감지 (하위 호환용 — 언어까지 필요하면
        _rss_license_and_language() 사용해서 feedparser.parse() 중복 호출 피할 것)."""
        license_status, _ = self._rss_license_and_language(rss_url)
        return license_status

    @staticmethod
    def _is_korean(language: str, ch_name: str) -> bool:
        """<language> 태그가 있으면 그걸로, 없으면(방송사 피드도 종종 누락—
        실측: SBSCNBC MONEY) 채널명에 한글이 하나라도 있는지로 보조 판별한다.
        완벽하진 않지만(한글 없는 실제 한국 팟캐스트 오탐 가능) 태그 부재 시
        기본 통과보다는 훨씬 안전하다."""
        if language:
            return language.startswith("ko")
        return bool(re.search(r"[가-힣]", ch_name))

    def _rss_license_and_language(self, rss_url: str, sm=None) -> tuple[str, str]:
        """
        RSS 피드를 한 번만 파싱해 (license_status, language) 함께 반환.

        license_status 판단 우선순위:
          1. <creativeCommons:license> 또는 <atom:link rel="license"> 태그
          2. <copyright> 텍스트 패턴 (방송사명, 무단전재 키워드)
          3. copyright 텍스트 존재 → proprietary
          4. 감지 불가 → unknown
        license_status 반환값: cc_by | non_commercial | proprietary | unknown

        language는 RSS <language> 태그 원문 소문자(예: "ko", "en-us"), 없으면 "".

        feedparser.parse()는 자체 timeout 인자가 없고 소켓 default timeout에
        의존한다 — 응답 없는 서버 하나가 이 호출을 무기한 블로킹시켜 discover
        사이클 전체를 멈출 수 있어(crawler.py의 socket_timeout 부재 버그와
        동일 패턴), 호출 구간에서만 소켓 default timeout을 강제한다.

        sm(StateManager)이 주어지면 in-memory 캐시보다 먼저 DB 캐시
        (rss_feed_cache)를 확인/기록한다 — in-memory 캐시는 프로세스가
        재시작되면 사라지는데(실측 2026-08-22: 하루에도 여러 번 재시작),
        같은 URL을 매번 재조회하는 비용이 discover 사이클 지연의 주 원인이라
        DB에 영속시켜 재시작 후에도 재사용한다.
        """
        if rss_url in self._rss_lang_cache:
            return self._rss_lang_cache[rss_url]

        if sm is not None:
            try:
                cached = sm.get_cached_rss_info(rss_url)
            except Exception:
                cached = None
            if cached is not None:
                self._rss_lang_cache[rss_url] = cached
                return cached

        import socket
        prev_timeout = socket.getdefaulttimeout()
        try:
            import feedparser
            socket.setdefaulttimeout(15)
            feed = feedparser.parse(rss_url)
        except Exception:
            self._rss_lang_cache[rss_url] = ("unknown", "")
            return self._rss_lang_cache[rss_url]
        finally:
            socket.setdefaulttimeout(prev_timeout)

        result = self._classify_feed(feed.get("feed", {}))
        self._rss_lang_cache[rss_url] = result
        if sm is not None:
            try:
                sm.cache_rss_info(rss_url, result[0], result[1])
            except Exception:
                pass  # 캐시 저장 실패는 무시 — 다음 사이클에 다시 fetch하면 됨
        return result

    def _fetch_rss_info_parallel(self, rss_urls, sm=None, max_workers: int = 8) -> dict[str, tuple[str, str]]:
        """rss_urls 각각의 (license_status, language)를 병렬로 조회.

        이전엔 후보 하나씩 순차로 fetch해(각 최대 15초 타임아웃) 장르차트
        하나에 최대 200개 후보 중 미등록 채널이 많으면 수분씩 걸렸다(실측
        2026-08-22: 147~265초). ThreadPoolExecutor로 동시에 여러 개를
        받아 벽시계 시간을 동시성 배수만큼 줄인다.
        """
        from concurrent.futures import ThreadPoolExecutor

        unique_urls = list(dict.fromkeys(rss_urls))  # 순서 보존 dedup
        results: dict[str, tuple[str, str]] = {}
        if not unique_urls:
            return results
        with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_urls))) as ex:
            futures = {ex.submit(self._rss_license_and_language, u, sm): u for u in unique_urls}
            for fut, url in futures.items():
                try:
                    results[url] = fut.result()
                except Exception:
                    results[url] = ("unknown", "")
        return results

    @staticmethod
    def _classify_feed(feed_obj: dict) -> tuple[str, str]:
        """파싱된 feedparser feed 객체에서 (license_status, language) 판별."""
        language = (feed_obj.get("language") or "").lower()

        # 1. Creative Commons 명시 태그
        cc_license = (
            feed_obj.get("license", "")
            or feed_obj.get("creativecommons_license", "")
            or ""
        )
        # feedparser가 atom:link rel="license" 를 tags로 수집하기도 함
        for tag in feed_obj.get("tags", []):
            if "creativecommons" in tag.get("term", "").lower():
                cc_license = tag["term"]
                break
        if "creativecommons.org/licenses/" in cc_license:
            if "/by-nc" in cc_license or "/by-sa" in cc_license:
                return "non_commercial", language
            if "/by/" in cc_license or cc_license.endswith("/by"):
                return "cc_by", language
            return "non_commercial", language  # 그 외 CC는 보수적으로 non_commercial

        # 2. copyright 텍스트 패턴
        copyright_text = (
            feed_obj.get("rights", "")
            or feed_obj.get("copyright", "")
            or ""
        )
        ct_lower = copyright_text.lower()

        # 방송사 명시
        broadcast_corps = ["mbc", "kbs", "sbs", "cbs", "ebs", "jtbc", "tvn", "ytn", "tbs"]
        if any(corp in ct_lower for corp in broadcast_corps):
            return "proprietary", language

        # 무단 사용 금지 명시
        no_use_kw = ["무단전재", "무단복제", "무단 전재", "무단 복제",
                     "영리 목적", "사전 동의", "all rights reserved"]
        if any(kw in ct_lower for kw in no_use_kw):
            return "proprietary", language

        # 비상업적만 허용 명시
        nc_kw = ["비영리", "비상업", "non-commercial", "noncommercial"]
        if any(kw in ct_lower for kw in nc_kw):
            return "non_commercial", language

        # copyright 텍스트가 존재하되 위 패턴 미해당 → 보수적으로 proprietary
        if copyright_text.strip():
            return "proprietary", language

        return "unknown", language

    # ── Tier 2 탐색 ───────────────────────────────────────────────────

    def discover_new(
        self,
        category_keywords: dict[str, list[str]],
        known_urls: set[str],
        limit_per_category: int = 5,
        apple_limit_per_category: int | None = None,
        log_fn=None,
        log_tag: str = "",
        sm=None,
    ) -> list[dict]:
        """
        카테고리별 키워드 → 미등록 새 채널 정보 반환.
        소스: 방송사 공식 카탈로그 전수 조회(검색 아님) + YouTube 검색 +
        Apple Podcasts 검색. 개별 키워드/소스 실패는 무시하고 계속 진행.

        Listen Notes API는 제거함 — 무료 티어 rate limit(429)이 걸리고,
        일부 결과는 rss 필드 자체를 안 줘서(유료 전용) 오히려 잘못된 데이터가
        등록되는 버그(channel_url에 API 에러 메시지가 저장됨)까지 있었다.
        Apple Podcasts 검색과 커버리지가 크게 겹쳐서 대체 가능하다고 판단.

        할당량(limit_per_category)은 소스별로 "독립적으로" 적용한다 — 예전엔
        YouTube 검색이 먼저 실행되며 공유 할당량을 다 채워버려서, Apple
        Podcasts 검색이 사실상 실행될 기회가 없었다(항상 YouTube 결과로만
        채워짐). 이제 각 소스가 카테고리당 최대 limit_per_category개를 서로
        독립적으로 채우므로, 결과가 한쪽으로 쏠리지 않는다.

        category_keywords의 값(키워드 문구)은 YouTube 검색 전용이다 — 방송사
        라이브/편집 클립 노이즈를 피하려고 "~ 유튜브 토크" 식으로 일부러
        구체화한 문구인데, Apple Podcasts(iTunes Search)는 이미 media=podcast로
        범위가 좁혀져 있어 이런 문구를 쓰면 오히려 결과가 0건이거나 엉뚱한
        쇼가 걸린다(실측 확인). 그래서 Apple Podcasts 검색은 카테고리명 그
        자체를 검색어로 쓴다.
        """
        import time as _time

        def _phase_log(msg: str) -> None:
            if log_fn:
                log_fn(msg, tag=log_tag)

        found: dict[str, dict] = {}
        # 사이클 요약 로그(_run_discover_cycle)용 — 4개 소스가 돌려준 원본
        # 후보 총합(dedup 전). filtered_out(=raw_hits-new_registered)은
        # 최종 반환 직전에 한 번에 계산한다(소스마다 필터 사유가 섞여 있어
        # "겹침"만 순수 분리는 안 되므로 근사 수율 지표로만 사용).
        total_raw_hits = 0
        # 플랫폼별(podcast/radio/youtube) raw_hits 집계 — 시간당 리포트에
        # "검색결과/등록갯수"를 플랫폼별로 보여달라는 요청(2026-08-22) 대응.
        # 반드시 실제 URL 기준(_detect_platform)으로 판별한다 — "팟캐스트
        # 검색(3/4단계)"으로 찾았어도 feedUrl이 youtube.com인 경우가 실제로
        # 있어(2026-08-24 확인), 이름/카테고리 추정(_infer_source_type, 폐기됨)은
        # source_type ENUM 제약상 "youtube"를 절대 리턴할 수 없어 이런 경우를
        # 항상 놓쳤다.
        raw_by_platform: dict[str, int] = {}
        # 키워드별 성과(2026-08-24, keyword_stats 테이블용) — 유튜브/Apple
        # 검색 루프에 이미 있던 지역변수(keyword_new/term_new 등)를 로그로만
        # 흘려보내지 않고 모아서 반환한다("이 키워드 고갈됐나"는 로그를
        # grep해서 알 수 없고 DB에 쌓여야 추세를 볼 수 있음).
        keyword_stats: list[dict] = []
        _phase_log("탐색 시작")

        # ── 방송사 공식 카탈로그 전수 조회 (검색이 아니라 퍼블리셔 계정
        #    전체 프로그램 목록 — 할당량과 무관하게 항상 전부 가져옴) ──────
        t0 = _time.monotonic()
        n_before = len(found)
        for ch in self._discover_broadcaster_shows(known_urls=known_urls, log_fn=log_fn, log_tag=log_tag, sm=sm):
            total_raw_hits += 1
            raw_by_platform[ch["source_type"]] = raw_by_platform.get(ch["source_type"], 0) + 1
            if ch["channel_url"] not in known_urls and ch["channel_url"] not in found:
                found[ch["channel_url"]] = ch
        _phase_log(f"탐색 1/4 방송사 카탈로그 완료 — 신규 {len(found)-n_before}개 "
                    f"({_time.monotonic()-t0:.0f}초)")

        # ── YouTube 탐색 (카테고리당 독립 할당량) ────────────────────
        try:
            import yt_dlp
        except ImportError:
            yt_dlp = None

        t0 = _time.monotonic()
        n_before = len(found)
        # 실측(2026-08-22): 다운로드 쪽 세션 rate-limit 쿨다운 중에도 이
        # 키워드 검색(ytsearch)이 계속 유튜브를 두드리고 있었음 — 쿨다운
        # 중엔 이 탐색 소스 전체를 건너뛴다(다른 소스(방송사 카탈로그 등)는
        # 계속 진행).
        if yt_dlp and youtube_cooldown.active():
            if log_fn:
                log_fn(f"⚠ 유튜브 세션 rate-limit 중(남은 {int(youtube_cooldown.remaining_sec()/60)}분) "
                       f"— 이번 사이클 유튜브 탐색 건너뜀", tag=log_tag)
            yt_dlp = None
        if yt_dlp:
            ydl_opts = {"quiet": True, "noprogress": True, "no_warnings": True,
                        "extract_flat": "in_playlist",
                        "socket_timeout": 30,  # 미설정 시 무한 블로킹 위험 — crawler.py 참고
                        "logger": _SilentYdlLogger()}
            with apply_cookies_if_bot_detected(ydl_opts):
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    for category, keywords in category_keywords.items():
                        src_found = 0
                        for keyword in keywords:
                            if src_found >= limit_per_category:
                                break
                            keyword_new = 0
                            entry_count = 0
                            try:
                                info = ydl.extract_info(
                                    f"ytsearch{_SEARCH_POOL}:{keyword}", download=False
                                )
                                entries = info.get("entries") or []
                                entry_count = len(entries)
                                total_raw_hits += entry_count
                                raw_by_platform["youtube"] = raw_by_platform.get("youtube", 0) + entry_count
                                for entry in entries:
                                    if not entry or src_found >= limit_per_category:
                                        break
                                    ch_url = entry.get("channel_url") or entry.get("uploader_url", "")
                                    if not ch_url or ch_url in known_urls or ch_url in found:
                                        continue
                                    ch_name = entry.get("channel") or entry.get("uploader", "")
                                    found[ch_url] = {
                                        "channel_url": ch_url,
                                        "channel_name": ch_name,
                                        "category": category,
                                        "source_type": "youtube",
                                        "platform": "youtube",
                                        "tier": 2,
                                        "max_hours": 10.0,
                                        "crawl_interval_hours": 4,  # 2티어 임시값(수율 기반 티어 도입 전까지) — 원래 168(1주)
                                        "license_status": self.detect_youtube_license(ch_url),
                                    }
                                    src_found += 1
                                    keyword_new += 1
                            except Exception as exc:
                                if is_bot_detection_error(str(exc)):
                                    bot_detected_flag.trigger()
                                continue
                            finally:
                                _phase_log(
                                    f"  YouTube 검색어 \"{keyword}\" — 결과 {entry_count}개, 신규 채널 {keyword_new}개"
                                )
                                keyword_stats.append({
                                    "source": "youtube", "category": category, "keyword": keyword,
                                    "raw_hits": entry_count, "new_reg": keyword_new,
                                })
        _phase_log(f"탐색 2/4 YouTube 검색 완료 — 신규 {len(found)-n_before}개 "
                    f"({_time.monotonic()-t0:.0f}초)")

        # ── Apple Podcasts (iTunes Search API) 탐색 (카테고리당 독립 할당량) ──
        # iTunes Search API의 term은 이미 media=podcast로 범위가 좁혀진 상태의
        # 제목/설명 텍스트 매칭이라, YouTube용으로 만든 정교한 문구("~ 유튜브
        # 토크" 등)를 그대로 쓰면 오히려 결과가 0건이거나 엉뚱한 쇼가 걸린다
        # (실측 확인됨). 카테고리명 그 자체가 훨씬 정확한 결과를 준다 — 단,
        # "과학/기술"처럼 "/"가 들어간 카테고리는 그 문자열 그대로는 거의
        # 매칭이 안 돼(실측: limit=200에도 1개) "/"로 분리해 각 단어를
        # 따로 검색한다("과학", "기술" 각각).
        t0 = _time.monotonic()
        n_before = len(found)
        apple_limit = apple_limit_per_category or limit_per_category
        for category in category_keywords:
            src_found = 0
            search_terms = category.split("/") if "/" in category else [category]
            for term in search_terms:
                if src_found >= apple_limit:
                    break
                term_new = 0
                ch_results, term_raw_by_platform = self._discover_apple_podcasts(
                    term, category, known_urls=known_urls,
                    log_fn=log_fn, log_tag=log_tag, sm=sm,
                )
                term_results = len(ch_results)
                for st, cnt in term_raw_by_platform.items():
                    total_raw_hits += cnt
                    raw_by_platform[st] = raw_by_platform.get(st, 0) + cnt
                for ch in ch_results:
                    if src_found >= apple_limit:
                        break
                    if ch["channel_url"] not in known_urls and ch["channel_url"] not in found:
                        found[ch["channel_url"]] = ch
                        src_found += 1
                        term_new += 1
                _phase_log(
                    f"  Apple 검색어 \"{term}\" — 미등록 후보 {term_results}개(이미 등록된 채널 제외), 신규 채널 {term_new}개"
                )
                # term_results(len(ch_results))는 known_urls/언어필터를 이미
                # 통과한 "미등록 후보" 수라 youtube의 entry_count(순수 원본)와
                # 의미가 다르다 — keyword_stats는 term_raw_by_platform 합계
                # (진짜 원본, 필터 전)를 raw_hits로 써서 두 source 간 의미를 맞춘다.
                keyword_stats.append({
                    "source": "apple_podcast", "category": category, "keyword": term,
                    "raw_hits": sum(term_raw_by_platform.values()), "new_reg": term_new,
                })
        _phase_log(f"탐색 3/4 Apple 키워드검색 완료 — 신규 {len(found)-n_before}개 "
                    f"({_time.monotonic()-t0:.0f}초)")

        # ── Apple Podcasts 장르 차트 탐색 (검색어 고갈 보완, 카테고리당 최대 200개) ──
        t0 = _time.monotonic()
        n_before = len(found)
        for category in category_keywords:
            for genre_id in self._APPLE_PODCAST_GENRE_MAP.get(category, []):
                pair_t0 = _time.monotonic()
                pair_before = len(found)
                chart_results, chart_raw_by_platform = self._discover_apple_charts(
                    genre_id, category, limit=200, known_urls=known_urls,
                    log_fn=log_fn, log_tag=log_tag, sm=sm,
                )
                for st, cnt in chart_raw_by_platform.items():
                    total_raw_hits += cnt
                    raw_by_platform[st] = raw_by_platform.get(st, 0) + cnt
                for ch in chart_results:
                    if ch["channel_url"] not in known_urls and ch["channel_url"] not in found:
                        found[ch["channel_url"]] = ch
                pair_new = len(found) - pair_before
                _phase_log(f"  장르차트 {category}/{genre_id} — 신규 "
                            f"{pair_new}개 ({_time.monotonic()-pair_t0:.0f}초)")
                # 실측(2026-08-24): phase 2/3만 keyword_stats에 모으고 이
                # phase 4(장르차트)를 빠뜨렸었다 — 장르차트도 "이 장르ID가
                # 계속 신규 0건이면 GENRE_MAP에서 빼야 하나" 판단에 필요.
                # 키워드 문구가 없어 genre_id를 keyword 자리에 넣는다.
                keyword_stats.append({
                    "source": "apple_chart", "category": category, "keyword": str(genre_id),
                    "raw_hits": sum(chart_raw_by_platform.values()), "new_reg": pair_new,
                })
        _phase_log(f"탐색 4/4 Apple 장르차트 완료 — 신규 {len(found)-n_before}개 "
                    f"({_time.monotonic()-t0:.0f}초)")

        new_by_platform: dict[str, int] = {}
        for ch in found.values():
            st = ch.get("platform", "podcast")
            new_by_platform[st] = new_by_platform.get(st, 0) + 1

        stats = {
            # raw_hits: 4개 소스가 실제로 돌려준 원본 후보 총합(dedup 전).
            # filtered_out: raw_hits 중 최종 신규 등록(new_registered)으로
            # 안 이어진 개수 — known_urls 중복, 비한국어 필터, URL 누락 등이
            # 섞여 있어 "겹침"만 순수하게 분리하지는 못한다(소스별로 필터
            # 사유가 결과 안에 섞여 나옴). 대략적인 수율 지표로만 사용.
            "raw_hits": total_raw_hits,
            "new_registered": len(found),
            "filtered_out": max(0, total_raw_hits - len(found)),
            # raw_by_platform: youtube/podcast/radio 중 실제 URL 기준
            # (_detect_platform)으로 정확히 분리(필터 전 원본 후보 시점
            # 기준). new_by_platform: 최종 등록된 채널의 실제 platform
            # 필드 기준으로 동일하게 분리(2026-08-22~24, 시간당 리포트용
            # — "apple"/source_type 라벨은 쓰지 않는다).
            "raw_by_platform": raw_by_platform,
            "new_by_platform": new_by_platform,
            "keyword_stats": keyword_stats,
        }
        return list(found.values()), stats

    _BROADCASTER_ARTIST_IDS = {
        "KBS": "1522633555",
        "MBC": "1525919783",
        "SBS": "1449897043",
    }

    def _discover_broadcaster_shows(
        self, category: str = "라디오", known_urls: set[str] | None = None,
        log_fn=None, log_tag: str = "", sm=None,
    ) -> list[dict]:
        """KBS/MBC/SBS 공식 퍼블리셔(artistId) 계정의 전체 팟캐스트 프로그램을
        iTunes lookup API로 한 번에 조회 — 키워드 검색이 아니라 전수 조사.
        방송 3사는 발행 계정이 고정돼 있어 검색보다 훨씬 안정적으로 전부
        가져올 수 있다(실측: KBS 34개, MBC 82개, SBS 172개).

        known_urls가 주어지면 이미 등록된 채널은 license/language 조회(RSS
        피드 네트워크 호출)를 건너뛴다 — 매 사이클 거의 같은 목록이 반복
        조회되므로 이 스킵 없이는 사이클마다 불필요한 요청이 쌓인다.

        sm(StateManager)이 주어지면 DB 영속 캐시를 쓰고, 미등록 채널의
        RSS 조회를 병렬로 처리한다(§_fetch_rss_info_parallel).
        """
        import urllib.parse
        results = []
        for broadcaster, artist_id in self._BROADCASTER_ARTIST_IDS.items():
            params = urllib.parse.urlencode({
                "id": artist_id, "entity": "podcast", "country": "kr", "limit": 200,
            })
            api_url = f"https://itunes.apple.com/lookup?{params}"
            req = urllib.request.Request(
                api_url, headers={"User-Agent": "crawl-speech-collector/1.0"}
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read())
            except Exception as exc:
                if log_fn:
                    log_fn(f"⚠ 방송사 카탈로그({broadcaster}) 요청 실패: {type(exc).__name__}: {exc}",
                           tag=log_tag)
                continue

            candidates = []
            for item in (data.get("results") or []):
                if item.get("wrapperType") != "track":
                    continue
                rss_url = item.get("feedUrl") or ""
                if not rss_url:
                    continue
                if known_urls and rss_url in known_urls:
                    continue
                ch_name = item.get("collectionName") or item.get("trackName", "")
                candidates.append((rss_url, ch_name))

            rss_info = self._fetch_rss_info_parallel([c[0] for c in candidates], sm=sm)
            for rss_url, ch_name in candidates:
                license_status, language = rss_info.get(rss_url, ("unknown", ""))
                if not self._is_korean(language, ch_name):
                    continue  # 방송사 계정도 간혹 해외판/영문 프로그램을 끼워 냄
                platform = _detect_platform(rss_url)
                results.append({
                    "channel_url": rss_url,
                    "channel_name": ch_name,
                    "category": category,
                    "source_type": platform,
                    "platform": platform,
                    "tier": 2,
                    "max_hours": 10.0,
                    "crawl_interval_hours": 4,  # 2티어 임시값(수율 기반 티어 도입 전까지) — 원래 168(1주)
                    "license_status": license_status,
                })
        return results

    def _discover_apple_podcasts(
        self, keyword: str, category: str,
        known_urls: set[str] | None = None,
        log_fn=None, log_tag: str = "", sm=None,
    ) -> tuple[list[dict], dict[str, int]]:
        """
        iTunes Search API로 한국어 팟캐스트 탐색 → RSS 피드 URL 반환.
        API 키 불필요. feedUrl 없는 결과는 제외.
        실패 시 조용히 빈 목록 반환.

        검색 요청은 항상 iTunes Search API의 실사용 상한(200)으로 고정한다 —
        "이번 사이클에 몇 개를 실제로 등록할지"는 호출부(discover_new)의
        apple_limit_per_category가 결정하는 별개의 문제라, 이 함수 자체의
        요청 크기를 그 값에 얽매이게 하면 (원래처럼 limit*3=20*3=60으로
        캡핑됨) 실제로 존재하는 결과보다 적게 검색해오는 혼동이 생긴다.

        반환하는 두 번째 값은 raw_by_platform(youtube/podcast/radio별
        원본 건수) — item의 feedUrl을 _detect_platform()으로 즉시 판별해
        known_urls/언어 필터를 타기 전 전체 원본 API 매칭 건수를 실제
        platform 기준으로 정확히 나눈다(2026-08-24, 이름/카테고리 추정은
        source_type ENUM 제약상 "youtube"를 리턴할 수 없어 폐기).
        """
        import urllib.parse
        params = urllib.parse.urlencode({
            "term": keyword,
            "media": "podcast",
            "entity": "podcast",
            "country": "kr",
            "lang": "ko_kr",
            "limit": 200,
        })
        api_url = f"https://itunes.apple.com/search?{params}"
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "crawl-speech-collector/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
        except Exception as exc:
            if log_fn:
                log_fn(f"⚠ Apple 키워드검색({keyword}) 요청 실패: {type(exc).__name__}: {exc}", tag=log_tag)
            return [], {}

        raw_items = data.get("results") or []
        if log_fn:
            # 원본 API 매칭 건수 — 아래 results는 known_urls(이미 등록된 채널)
            # 제외 후 개수라, 이게 없으면 "결과 0개"가 API 문제인지 이미
            # 다 등록된 채널이라 그런 것인지 구분이 안 된다(실측 혼동 발생).
            log_fn(f"    (API 원본 매칭 {len(raw_items)}건)", tag=log_tag)

        raw_by_platform: dict[str, int] = {}
        candidates = []
        for item in raw_items:
            ch_name = item.get("trackName") or item.get("collectionName", "")
            rss_url = item.get("feedUrl") or ""
            # platform은 실제 URL 기준으로 판별(_detect_platform) — 이름/카테고리
            # 추정(_infer_source_type)은 더 이상 쓰지 않는다(2026-08-24 결정:
            # "팟캐스트 검색"으로 찾았어도 feedUrl이 youtube.com인 경우가 실제로
            # 있어, raw_hits 집계도 실제 platform 기준이어야 정확함).
            st = _detect_platform(rss_url)
            raw_by_platform[st] = raw_by_platform.get(st, 0) + 1
            if not rss_url:
                continue
            if known_urls and rss_url in known_urls:
                continue
            candidates.append((rss_url, ch_name))

        rss_info = self._fetch_rss_info_parallel([c[0] for c in candidates], sm=sm)
        results = []
        for rss_url, ch_name in candidates:
            license_status, language = rss_info.get(rss_url, ("unknown", ""))
            if not self._is_korean(language, ch_name):
                continue  # term 검색은 영어/일본어 쇼도 곧잘 매칭됨
            platform = _detect_platform(rss_url)
            results.append({
                "channel_url": rss_url,
                "channel_name": ch_name,
                "category": category,
                "source_type": platform,
                "platform": platform,
                "tier": 2,
                "max_hours": 10.0,
                "crawl_interval_hours": 4,  # 2티어 임시값(수율 기반 티어 도입 전까지) — 원래 168(1주)
                "license_status": license_status,
            })
        return results, raw_by_platform

    # 우리 카테고리 → Apple Podcasts 장르 ID. iTunes Search API(_discover_apple_podcasts)는
    # 카테고리명을 검색어로 그대로 써서 매 사이클 동일한 top-20만 반환해 첫 사이클 이후
    # 고갈된다 — 장르 차트는 최대 200개라 스냅샷이 훨씬 크다(실측: genre id 라벨 확인 완료).
    # 겹치는 장르(1324, 1309)는 카테고리 2개가 각각 호출해 중복 조회하지만 known_urls/found로
    # 자연히 dedup되므로 문제 없음.
    _APPLE_PODCAST_GENRE_MAP = {
        "경제": [1321],            # Business
        "과학/기술": [1318, 1533],  # Technology, Science
        "교양/인문": [1324],        # Society & Culture
        "자기계발": [1304],         # Education
        "의학/건강": [1512],        # Health & Fitness
        "법률/사회": [1511, 1324],  # Government, Society & Culture
        "예능": [1303, 1309],      # Comedy, TV & Film
        "일상/토크": [1324],        # Society & Culture
        "도서": [1301],            # Arts
        "대중문화": [1309],         # TV & Film
        # 실측 확인(2026-08-21): 존재하지 않는 genre_id는 API가 조용히 전체
        # 인기차트로 폴백하므로(예: 1307/1311/1315/1316/1321 중 일부), 아래
        # 5개는 개별 호출로 서로 다른 1위가 나오는 것까지 확인한 유효 ID만 등록.
        "아동/가족": [1305],        # Kids & Family
        "음악": [1310],            # Music
        "종교/영성": [1314],        # Religion & Spirituality
        "역사": [1487],            # History
        "실화범죄": [1489],         # True Crime
    }

    def _discover_apple_charts(
        self, genre_id: int, category: str, limit: int = 200,
        known_urls: set[str] | None = None,
        log_fn=None, log_tag: str = "", sm=None,
    ) -> tuple[list[dict], dict[str, int]]:
        """iTunes Top Podcasts RSS 차트로 장르별 인기 팟캐스트 탐색.

        차트 entry는 feedUrl이 없고 podcasts.apple.com 페이지 링크만 주므로,
        트랙 ID를 모아 iTunes Lookup API에 한 번에 배치 조회한다(entry마다
        개별 조회하면 최대 200회 요청이 되어 레이트리밋 위험이 있음).

        known_urls로 이미 등록된 채널은 license/language 판별용 RSS 재조회를
        건너뛴다 — 차트는 매 사이클 거의 동일한 top-N을 반환하므로 이 스킵이
        없으면 한 사이클에 최대 200개(장르당) × 언어/라이선스 확인 네트워크
        호출이 반복돼 사이클이 크게 느려진다(실측: 첫 배포 사이클 총 61분).

        반환하는 두 번째 값은 raw_by_platform(youtube/podcast/radio별
        원본 건수) — 차트 entry 자체엔 feedUrl이 없어(im:name만으로는
        실제 platform을 판별 못함) lookup 결과가 나온 뒤에야 집계한다
        (2026-08-24, 이름/카테고리 추정은 폐기 — lookup 실패 시 이번
        genre_id는 raw_hits 집계에서 빠진다).
        """
        api_url = f"https://itunes.apple.com/kr/rss/toppodcasts/limit={limit}/genre={genre_id}/json"
        req = urllib.request.Request(api_url, headers={"User-Agent": "crawl-speech-collector/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
        except Exception as exc:
            if log_fn:
                log_fn(f"⚠ 장르차트 {genre_id} RSS 요청 실패: {type(exc).__name__}: {exc}", tag=log_tag)
            return [], {}

        entries = data.get("feed", {}).get("entry") or []
        if isinstance(entries, dict):
            entries = [entries]

        track_ids = []
        for entry in entries:
            href = ((entry.get("link") or {}).get("attributes") or {}).get("href", "")
            m = re.search(r"/id(\d+)", href)
            if m:
                track_ids.append(m.group(1))
        if not track_ids:
            return [], {}

        # raw_by_platform은 실제 URL(_detect_platform) 기준이어야 하는데,
        # 차트 entry 자체엔 feedUrl이 없어(docstring 참고) 아래 lookup 결과가
        # 나온 뒤에야 판별 가능하다 — 그래서 lookup 실패 시 이번 genre_id의
        # raw_hits는 집계하지 못하고 빈 값으로 넘어간다(2026-08-24, 이름/카테고리
        # 추정(_infer_source_type)은 더 이상 쓰지 않기로 함).
        from urllib.parse import urlencode
        params = urlencode({"id": ",".join(track_ids), "country": "kr"})
        lookup_url = f"https://itunes.apple.com/lookup?{params}"
        req2 = urllib.request.Request(lookup_url, headers={"User-Agent": "crawl-speech-collector/1.0"})
        try:
            with urllib.request.urlopen(req2, timeout=15) as resp:
                lookup_data = json.loads(resp.read())
        except Exception as exc:
            if log_fn:
                log_fn(f"⚠ 장르차트 {genre_id} lookup 요청 실패: {type(exc).__name__}: {exc}", tag=log_tag)
            return [], {}

        raw_by_platform: dict[str, int] = {}
        candidates = []
        for item in (lookup_data.get("results") or []):
            rss_url = item.get("feedUrl") or ""
            st = _detect_platform(rss_url) if rss_url else "podcast"
            raw_by_platform[st] = raw_by_platform.get(st, 0) + 1
            if not rss_url:
                continue
            if known_urls and rss_url in known_urls:
                continue
            ch_name = item.get("collectionName") or item.get("trackName", "")
            candidates.append((rss_url, ch_name))

        # 실측(2026-08-22): 장르 차트는 글로벌 인기작 위주라 200개 중 상당수가
        # 영어/일본어 쇼 — 예전엔 이 중 미등록 채널을 하나씩 순차 RSS
        # fetch(최대 15초 타임아웃)해 사이클당 최대 265초까지 걸렸다.
        # 병렬 조회 + DB 영속 캐시(sm)로 재시작 후에도 반복 비용을 없앤다.
        rss_info = self._fetch_rss_info_parallel([c[0] for c in candidates], sm=sm)
        results = []
        for rss_url, ch_name in candidates:
            license_status, language = rss_info.get(rss_url, ("unknown", ""))
            if not self._is_korean(language, ch_name):
                continue  # 장르 차트는 글로벌 인기작 위주라 영어/일본어 쇼가 많이 섞임
            platform = _detect_platform(rss_url)
            results.append({
                "channel_url": rss_url,
                "channel_name": ch_name,
                "category": category,
                "source_type": platform,
                "platform": platform,
                "tier": 2,
                "max_hours": 10.0,
                "crawl_interval_hours": 4,  # 2티어 임시값(수율 기반 티어 도입 전까지) — 원래 168(1주)
                "license_status": license_status,
            })
        return results, raw_by_platform
