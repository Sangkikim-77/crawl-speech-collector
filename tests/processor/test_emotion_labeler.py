import pytest
from crawl_speech_collector.processor.emotion_labeler import EmotionLabeler, VALID_EMOTIONS


class TestEmotionLabeler:
    """KPI: 출력 레이블이 8종 중 하나."""

    def _labeler(self, model_output: str):
        labeler = EmotionLabeler()
        labeler._run_model = lambda audio, transcript: model_output
        return labeler

    @pytest.mark.parametrize("emotion", sorted(VALID_EMOTIONS))
    def test_valid_emotions_pass(self, mono_wav_16k, emotion):
        labeler = self._labeler(emotion)
        assert labeler.label(mono_wav_16k, "테스트") == emotion

    def test_unknown_label_raises(self, mono_wav_16k):
        labeler = self._labeler("happy")  # not in VALID_EMOTIONS
        with pytest.raises(ValueError, match="알 수 없는 감정 레이블"):
            labeler.label(mono_wav_16k, "테스트")

    def test_real_model_returns_valid_emotion(self, mono_wav_16k):
        """구현된 _run_model이 VALID_EMOTIONS 중 하나를 반환한다."""
        result = EmotionLabeler().label(mono_wav_16k, "테스트")
        assert result in VALID_EMOTIONS

    # ── 텍스트 교차검증 (LLD §8.2) ───────────────────────────────────

    def test_label_with_crosscheck_agree(self, mono_wav_16k):
        """음향/텍스트 레이블이 일치하면 text_emotion이 동일 레이블."""
        labeler = EmotionLabeler()
        labeler._run_model = lambda audio, t: "joy"
        labeler._text_classify = lambda t: "joy"
        audio_em, text_em = labeler.label_with_crosscheck(mono_wav_16k, "기쁜 테스트")
        assert audio_em == "joy"
        assert text_em == "joy"

    def test_label_with_crosscheck_disagree(self, mono_wav_16k):
        """음향/텍스트 레이블이 불일치해도 audio_emotion을 최종 결과로 반환."""
        labeler = EmotionLabeler()
        labeler._run_model = lambda audio, t: "joy"
        labeler._text_classify = lambda t: "sadness"
        audio_em, text_em = labeler.label_with_crosscheck(mono_wav_16k, "슬픈 텍스트")
        assert audio_em == "joy"
        assert text_em == "sadness"

    def test_label_with_crosscheck_empty_transcript(self, mono_wav_16k):
        """빈 전사 텍스트는 텍스트 교차검증 생략 → text_emotion이 None."""
        labeler = EmotionLabeler()
        labeler._run_model = lambda audio, t: "neutral"
        audio_em, text_em = labeler.label_with_crosscheck(mono_wav_16k, "")
        assert audio_em == "neutral"
        assert text_em is None

    def test_label_with_crosscheck_model_error_returns_none(self, mono_wav_16k):
        """텍스트 분류 모델 오류 시 text_emotion이 None (게이트 아님)."""
        labeler = EmotionLabeler()
        labeler._run_model = lambda audio, t: "joy"

        def _fail(t):
            raise RuntimeError("모델 로드 실패")

        labeler._text_classify = _fail
        audio_em, text_em = labeler.label_with_crosscheck(mono_wav_16k, "오류 테스트")
        assert audio_em == "joy"
        assert text_em is None
