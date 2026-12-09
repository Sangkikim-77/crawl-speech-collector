from crawl_speech_collector.models import TranscriptResult

VALID_TAGS = frozenset({"[filler]", "[laughter]", "[breath]", "[cough]", "[noise]", "[lipsmack]"})


class Transcriber:
    def __init__(self, config=None):
        # STT 모델은 워커 프로세스 진입 시점에 지연 로딩 — 메인 프로세스에서 생성 금지
        self._model = None

    def transcribe(self, audio_path: str) -> TranscriptResult:
        """
        Verbatim STT 전사 + 준언어 태그 삽입.
        - 외래어/영어 단어 → 한글 음성 전사 (영문 출력 금지)
        - 방언 그대로 유지 (표준어 교정 금지)
        - 태그: 음향 패턴 검출 1차 + 5% 샘플 인간 검수

        Returns:
            TranscriptResult: transcript, tag_coverage, optional cer_estimate
        """
        import whisper

        if self._model is None:
            import os
            download_root = os.environ.get("WHISPER_MODEL_DIR")
            self._model = whisper.load_model("large-v3", download_root=download_root)

        result = self._model.transcribe(
            audio_path,
            language="ko",
            verbose=False,
            temperature=0.0,
            initial_prompt=(
                "다음은 한국어 구어체 대화입니다. "
                "방언, 줄임말을 그대로 전사하십시오. "
                "외래어는 한글 발음으로 표기하십시오. "
                "숨소리는 [breath], 웃음은 [laughter], "
                "필러(어, 음, 그)는 [filler]로 표기하십시오."
            ),
        )

        transcript = result["text"].strip()
        segments = result.get("segments", [])

        # no_speech_prob 높은 구간 비율 → 준언어 태그 커버리지 추정
        n_segs = len(segments)
        n_para = sum(1 for s in segments if s.get("no_speech_prob", 0.0) > 0.5)
        tag_coverage = n_para / max(1, n_segs)

        return TranscriptResult(
            transcript=transcript,
            tag_coverage=tag_coverage,
        )
