---
name: crawler-cycle-report
description: Use when analyzing or reporting on crawl-speech-collector's crawler daemon logs (cycle summaries, discovery/download stats, "크롤 로그 분석해줘" style requests) for this project.
---

# Crawler Cycle Report

## Overview

This project's crawler daemon log analysis must always be reported as a fixed 16-column
table, one row per cycle — never prose, never a different layout. This format was locked
in after repeated corrections in the same session: source_type leaking into platform
columns, target-counts reported as real attempts, and vague/generic reasons for gaps.

## The 16 columns (exact order)

| # | Column | Notes |
|---|---|---|
| 1 | 사이클 번호 | |
| 2 | 소요시간 | |
| 3 | 검색 결과 — 라디오 | |
| 4 | 검색 결과 — 팟캐스트 | |
| 5 | 검색 결과 — 유튜브 | |
| 6 | 신규 등록 — 라디오 | |
| 7 | 신규 등록 — 팟캐스트 | |
| 8 | 신규 등록 — 유튜브 | |
| 9 | 신규 등록 안 한 이유 | must name all 3 platforms in this one cell |
| 10 | 다운로드 시도 — 라디오 | real attempts, not target |
| 11 | 다운로드 시도 — 팟캐스트 | real attempts, not target |
| 12 | 다운로드 시도 — 유튜브 | real attempts, not target |
| 13 | 다운로드 완료 — 라디오 | |
| 14 | 다운로드 완료 — 팟캐스트 | |
| 15 | 다운로드 완료 — 유튜브 | |
| 16 | 100% 완료 못한 이유 | must name all 3 platforms in this one cell |

Columns 3–8 and 10–15: every platform gets a number, even 0. Never omit a platform's cell.

Columns 9 and 16: always address all three platforms by name in the cell, even when a
platform has no gap — write "라디오: 해당없음" rather than leaving it out. Never leave
either cell as a single generic sentence covering only one platform.

## Platform is not source_type — the recurring mistake

`platform` has exactly three possible values: `youtube`, `podcast`, `radio` (this is the
entire return set of `_detect_platform()` in `channel_discovery.py`). Nothing else exists.

`source_type` (`podcast`/`radio`/`interview`, from `_infer_source_type()` keyword
matching) is a *different, independent* column on `channels` and must never be reported
as if it were platform.

**"interview" is not a platform.** It cannot appear as a column value or as a sibling of
radio/podcast/youtube anywhere in the table. Any "interview"-classified hit comes from
Apple Podcasts search/charts, whose RSS feed URLs are essentially never youtube.com or a
KBS/MBC/SBS domain — so by `_detect_platform()`'s own logic it is `platform=podcast`.
Fold its count into the podcast column.

The crawler's own `discover_breakdown` log line (built in `cli.py`) mixes these two
dimensions: YouTube-search hits are tagged with the literal key `"youtube"` (a real
platform value), while Apple-search/chart hits are tagged by `_infer_source_type()`
result (`podcast`/`radio`/`interview` — source_type, not platform). **Never copy that
log line's breakdown straight into the table.** When a channel's platform actually
matters for the reason columns, verify it against `channels.platform` in the DB rather
than trusting the log's own bucket label.

## "시도" means a real attempt happened

A channel that never acquired a YouTube download slot contributes **0** to that
platform's attempted count for that cycle — not its full candidate/target list size.
Only count a URL where `_fetch_episode_with_watchdog()` (or equivalent) actually ran.

## Reasons must be grounded, not guessed

Before filling columns 9 and 16, grep the actual log lines for that cycle's time window.
Do not write a generic assumption. Real reasons seen in this project's logs:

- 이미 등록된 채널(known_urls 필터) / 비한국어 필터 / 그 사이클에 raw hit 자체가 0건
- 그 플랫폼의 어떤 채널도 `crawl_interval_hours` 문턱을 이 사이클 창에서 못 넘음
  (실패 아님 — 정상적인 "이번엔 대상 자체가 없음")
- 유튜브 동시 다운로드 슬롯 부족(세마포어 경합)
- 멤버십 전용 콘텐츠(영구실패로 스킵)
- HTTP 416 Range Not Satisfiable / HTTP 500
- 호스트 자체 장애(죽은 채널)
- `cookies.txt` 동시 읽기/쓰기 레이스 컨디션(Netscape 포맷 에러)
- "Premieres in N hours" — 아직 방영 전이라 원천적으로 다운로드 불가(정상 케이스)

"대상 채널 자체가 0개였다"는 실패가 아니라 정당한 이유다 — 실패처럼 보이게 쓰지 말 것.

## Quick checklist before sending the table

- [ ] 16 columns present, in the exact order above
- [ ] No "interview" appears anywhere as if it were a platform
- [ ] Every 3–8/10–15 cell has a number (0 allowed, blank not allowed)
- [ ] Columns 9 and 16 name all three platforms explicitly
- [ ] Every reason is grep-grounded in that cycle's actual log window, not generic
- [ ] Attempted counts (10–12) are real attempt counts, not candidate/target counts
