"""Local paths. The model is Qwen/Qwen3-1.7B from the Hugging Face Hub, pinned to the revision every result here was
measured with; it is downloaded on first use if it is not in the local cache. Set MODEL_PATH to use another copy."""
import os

MODEL_REPO = 'Qwen/Qwen3-1.7B'
MODEL_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'


def _model_path():
    if os.environ.get('MODEL_PATH'):
        return os.environ['MODEL_PATH']
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_files_only=True)
    except Exception:
        return snapshot_download(MODEL_REPO, revision=MODEL_REVISION)


MODEL_PATH = _model_path()
FLORES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'raw', 'flores200_dataset')
