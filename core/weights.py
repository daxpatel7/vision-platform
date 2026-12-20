"""Download the model weights on first start.
The weights are not stored in Git: they live in a GitHub Release."""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://github.com/daxpatel7/vision-platform/releases/download/weights/"

# local path -> asset name in the GitHub Release
WEIGHTS = {
    "models/freshness_classifier.pt": "freshness_classifier.pt",
    "models/detector/fruit_detector.pt": "fruit_detector.pt",
    "modules/freshness/weights/best.pt": "v1_detector_best.pt",
}


def ensure_weights():
    """Download every missing weight file (does nothing when the files already exist)."""
    for relative_path, asset in WEIGHTS.items():
        destination = ROOT / relative_path
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        part = destination.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + asset, part)
        part.rename(destination)
