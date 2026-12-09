import pytest
import numpy as np
from crawl_speech_collector.processor.instruction_selector import (
    InstructionSelector, INSTRUCTION_RATIO_MIN, INSTRUCTION_DIVERSITY_MIN,
)
from crawl_speech_collector.models import ProcessedUtterance


def _utt(emotion="joy", snr_before=40.0, duration=5.0) -> ProcessedUtterance:
    return ProcessedUtterance(
        audio_path="seg.wav",
        snr_before=snr_before,
        snr_after=snr_before,  # 테스트에서는 롤백 없이 동일 값
        start_time=0.0,
        end_time=duration,
        emotion_label=emotion,
    )


class TestInstructionSelector:
    """KPI: 선택 비중 >= 10%, 동일 감정 내 지시문 고유 문장 비율 >= 70%."""

    def test_minimum_ratio_constant(self):
        assert INSTRUCTION_RATIO_MIN == 0.10, "RFP §6 기준 10% 이상 고정"

    def test_empty_input_returns_empty(self):
        assert InstructionSelector().select_for_instruction([]) == []

    def test_select_preserves_non_neutral_emotion(self):
        utts = [_utt("joy")] * 10 + [_utt("neutral")] * 90
        result = InstructionSelector().select_for_instruction(utts)
        assert len(result) >= int(len(utts) * INSTRUCTION_RATIO_MIN)

    def test_select_supplements_when_below_ratio(self):
        # 2개의 non-neutral + 98개의 neutral, min_count = 10
        utts = [_utt("anger")] * 2 + [_utt("neutral")] * 98
        result = InstructionSelector().select_for_instruction(utts)
        assert len(result) >= int(len(utts) * INSTRUCTION_RATIO_MIN)

    def test_select_low_snr_excluded(self):
        utts = [_utt("joy", snr_before=30.0)] * 50  # SNR 30dB → 제외
        result = InstructionSelector().select_for_instruction(utts)
        assert result == []

    # ── diversity ────────────────────────────────────────────────
    def test_check_diversity_empty_returns_zero(self):
        assert InstructionSelector().check_diversity([]) == 0.0

    def test_check_diversity_single_returns_one(self):
        assert InstructionSelector().check_diversity(["문장1"]) == 1.0

    def test_check_diversity_with_mock_model(self):
        """sentence-transformers 없이 다양성 계산 로직만 검증."""
        selector = InstructionSelector()
        # 직교 임베딩(코사인 유사도=0) → 2개 모두 고유
        mock = type("M", (), {"encode": staticmethod(lambda texts, **kw: np.eye(len(texts), dtype=np.float32))})()
        selector._st_model = mock
        result = selector.check_diversity(["문장1", "문장2"])
        assert result == 1.0

    def test_check_diversity_identical_sentences(self):
        """완전 동일 임베딩(코사인 유사도=1) → 고유 문장 0개."""
        selector = InstructionSelector()
        ones = np.ones((2, 4), dtype=np.float32)
        ones = ones / np.linalg.norm(ones, axis=1, keepdims=True)
        mock = type("M", (), {"encode": staticmethod(lambda texts, **kw: ones)})()
        selector._st_model = mock
        result = selector.check_diversity(["같은문장", "같은문장"])
        assert result == 0.0

    # ── 텍스트 교차검증 agreement rate (LLD §8.2) ─────────────────────

    def test_compute_agreement_rate_empty(self):
        assert InstructionSelector().compute_agreement_rate([]) == 0.0

    def test_compute_agreement_rate_none_checked(self):
        """text_emotion_label이 모두 None이면 0.0 (미검증 배치)."""
        utts = [_utt("joy")] * 5  # text_emotion_label=None by default
        assert InstructionSelector().compute_agreement_rate(utts) == 0.0

    def test_compute_agreement_rate_all_agreed(self):
        utts = [_utt("joy")] * 5
        for u in utts:
            u.text_emotion_label = "joy"
        assert InstructionSelector().compute_agreement_rate(utts) == 1.0

    def test_compute_agreement_rate_partial(self):
        agreed = [_utt("joy") for _ in range(3)]
        for u in agreed:
            u.text_emotion_label = "joy"
        disagreed = [_utt("joy") for _ in range(7)]
        for u in disagreed:
            u.text_emotion_label = "sadness"
        rate = InstructionSelector().compute_agreement_rate(agreed + disagreed)
        assert abs(rate - 0.3) < 1e-6

    def test_select_agreed_utterances_sorted_first(self):
        """text_emotion_label이 미리 설정된 경우, 합의된 발화가 결과 앞에 정렬됨."""
        agreed = [_utt("joy") for _ in range(3)]
        for u in agreed:
            u.text_emotion_label = "joy"   # 합의

        not_agreed = [_utt("joy") for _ in range(17)]
        for u in not_agreed:
            u.text_emotion_label = "sadness"  # 불일치

        result = InstructionSelector().select_for_instruction(agreed + not_agreed)
        # 합의된 3개가 앞에 위치
        assert all(u.text_emotion_label == "joy" for u in result[:3])

    def test_select_with_emotion_labeler_runs_crosscheck(self):
        """emotion_labeler 제공 시 transcript가 있는 발화의 text_emotion_label을 설정."""
        from crawl_speech_collector.processor.emotion_labeler import EmotionLabeler

        labeler = EmotionLabeler()
        labeler._run_model = lambda audio, t: "joy"
        labeler._text_classify = lambda t: "joy"

        u = _utt("joy")
        u.transcript = "기쁜 발화입니다"  # transcript 설정

        selector = InstructionSelector(emotion_labeler=labeler)
        result = selector.select_for_instruction([u] * 20)

        # 선별된 발화에 text_emotion_label이 설정됐는지 확인
        checked = [r for r in result if r.text_emotion_label is not None]
        assert len(checked) > 0
