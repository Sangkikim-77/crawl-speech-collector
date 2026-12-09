#!/usr/bin/env python
"""
HuggingFace 모델 사전 다운로드 스크립트.

실행 방법 (CPU 서버 gpu-node02, 인터넷 연결 필요):
    make download-models

다운로드 경로:
    HF 캐시 (pyannote, emotion, sentence-transformers):
        /data/shared/models/hf_cache  (HF_HOME 환경변수)
    Whisper:
        /data/shared/models/whisper   (WHISPER_MODEL_DIR 환경변수)

H100 런타임은 HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1 로 NAS 캐시에서만 로드.
이미 다운로드된 모델은 자동으로 스킵.
"""
import os
import sys
from pathlib import Path

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_HOME = os.environ.get("HF_HOME", "/data/shared/models/hf_cache")
WHISPER_DIR = os.environ.get("WHISPER_MODEL_DIR", "/data/shared/models/whisper")
SPEECHBRAIN_CACHE = os.environ.get("SPEECHBRAIN_CACHE", "/data/shared/models/speechbrain")

os.makedirs(HF_HOME, exist_ok=True)
os.makedirs(WHISPER_DIR, exist_ok=True)
os.makedirs(SPEECHBRAIN_CACHE, exist_ok=True)

print(f"HF_HOME           : {HF_HOME}")
print(f"WHISPER_DIR       : {WHISPER_DIR}")
print(f"SPEECHBRAIN_CACHE : {SPEECHBRAIN_CACHE}")
print(f"HF_TOKEN          : {'설정됨' if HF_TOKEN else '없음 (pyannote 다운로드 실패할 수 있음)'}")
print()

if HF_TOKEN:
    from huggingface_hub import login
    login(token=HF_TOKEN, add_to_git_credential=False)


def _hf_cached(model_id: str) -> bool:
    """HF 캐시에 모델 디렉토리가 존재하면 True."""
    cache_name = "models--" + model_id.replace("/", "--")
    return (Path(HF_HOME) / "hub" / cache_name).exists()


errors = []

# 1. Whisper large-v3
print("[1/6] Whisper large-v3 다운로드...")
whisper_model_path = Path(WHISPER_DIR) / "large-v3.pt"
if whisper_model_path.exists():
    print("      스킵 (이미 존재)")
else:
    try:
        import whisper
        whisper.load_model("large-v3", download_root=WHISPER_DIR)
        print("      완료")
    except Exception as e:
        print(f"      실패: {e}", file=sys.stderr)
        errors.append("whisper")

# 2. 텍스트 감정 분류 (hun3359/klue-bert-base-sentiment)
print("[2/6] hun3359/klue-bert-base-sentiment 다운로드...")
if _hf_cached("hun3359/klue-bert-base-sentiment"):
    print("      스킵 (이미 존재)")
else:
    try:
        from transformers import pipeline as hf_pipeline
        hf_pipeline("text-classification", model="hun3359/klue-bert-base-sentiment")
        print("      완료")
    except Exception as e:
        print(f"      실패: {e}", file=sys.stderr)
        errors.append("sentiment")

# 3. Sentence Transformers (paraphrase-multilingual-MiniLM-L12-v2)
print("[3/6] paraphrase-multilingual-MiniLM-L12-v2 다운로드...")
if _hf_cached("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
    print("      스킵 (이미 존재)")
else:
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        print("      완료")
    except Exception as e:
        print(f"      실패: {e}", file=sys.stderr)
        errors.append("sentence_transformer")

# 4. PyAnnote speaker-diarization-3.1 + segmentation-3.0 (둘 다 gated, HF_TOKEN 필요)
for repo_id in ("pyannote/speaker-diarization-3.1", "pyannote/segmentation-3.0"):
    label = f"[4/6] {repo_id} 다운로드..."
    print(label)
    if _hf_cached(repo_id):
        print("      스킵 (이미 존재)")
        continue
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id, token=HF_TOKEN or None)
        print("      완료")
    except Exception as e:
        print(f"      실패: {e}", file=sys.stderr)
        errors.append(repo_id)

# 5. pyannote/wespeaker-voxceleb-resnet34-LM (speaker-diarization-3.1 내부 서브모델)
print("[5/6] pyannote/wespeaker-voxceleb-resnet34-LM 다운로드...")
if _hf_cached("pyannote/wespeaker-voxceleb-resnet34-LM"):
    print("      스킵 (이미 존재)")
else:
    try:
        from huggingface_hub import snapshot_download
        snapshot_download("pyannote/wespeaker-voxceleb-resnet34-LM", token=HF_TOKEN or None)
        print("      완료")
    except Exception as e:
        print(f"      실패: {e}", file=sys.stderr)
        errors.append("pyannote/wespeaker-voxceleb-resnet34-LM")

# 6. speechbrain/spkrec-ecapa-voxceleb (LLD §3.3 confidence proxy — 화자 임베딩 모델)
print("[6/6] speechbrain/spkrec-ecapa-voxceleb 다운로드...")
ecapa_savedir = Path(SPEECHBRAIN_CACHE) / "spkrec-ecapa-voxceleb"
if ecapa_savedir.exists() and any(ecapa_savedir.iterdir()):
    print("      스킵 (이미 존재)")
else:
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ecapa_savedir),
        )
        print("      완료")
    except Exception as e:
        print(f"      실패: {e}", file=sys.stderr)
        errors.append("speechbrain")

print()
if errors:
    print(f"실패한 모델: {', '.join(errors)}", file=sys.stderr)
    sys.exit(1)
else:
    print("모든 모델 다운로드 완료.")
    print(f"  HF 캐시  → {HF_HOME}")
    print(f"  Whisper  → {WHISPER_DIR}")
