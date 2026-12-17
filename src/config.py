from huggingface_hub import hf_hub_download
from pathlib import Path

MODEL_PATH = Path(hf_hub_download(repo_id="nisansya/fraud-model", filename="fraud_model.pkl"))
SCALER_PATH = Path(hf_hub_download(repo_id="nisansya/fraud-model", filename="scaler.pkl"))
THRESHOLD_PATH = Path(hf_hub_download(repo_id="nisansya/fraud-model", filename="threshold.pkl"))
