from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms

from core.base_module import BaseModule

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_weights():
    """Look for freshness_classifier.pt anywhere under the models/ folder."""
    matches = sorted((PROJECT_ROOT / "models").rglob("freshness_classifier.pt"))
    if not matches:
        raise FileNotFoundError("freshness_classifier.pt not found under the models/ folder")
    return matches[0]


class FreshnessNet(nn.Module):
    """Same architecture as the Kaggle training notebook: MobileNetV3-Small with two heads."""

    def __init__(self, n_fruits):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None)
        self.features, self.pool = base.features, nn.AdaptiveAvgPool2d(1)
        self.fruit_head = nn.Linear(576, n_fruits)
        self.state_head = nn.Linear(576, 2)

    def forward(self, x):
        z = self.pool(self.features(x)).flatten(1)
        return self.fruit_head(z), self.state_head(z)


class FruitClassifier(BaseModule):
    """Takes the image of ONE fruit and returns its type and fresh/rotten state."""

    name = "classifier"

    def load(self):
        ckpt = torch.load(find_weights(), map_location="cpu")
        self.fruits = ckpt["fruits"]
        self.net = FreshnessNet(len(self.fruits))
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()
        self.tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def predict(self, image, top_k=3, **_):
        x = self.tf(image.convert("RGB")).unsqueeze(0)
        fruit_logits, state_logits = self.net(x)
        fruit_p = fruit_logits.softmax(1)[0]
        rotten = float(state_logits.softmax(1)[0][1])      # index 1 = Rotten, as in training
        top = fruit_p.topk(min(top_k, len(self.fruits)))
        return {
            "fruit": self.fruits[int(top.indices[0])],
            "fruit_confidence": round(float(top.values[0]), 3),
            "top_fruits": [(self.fruits[int(i)], round(float(v), 3))
                           for v, i in zip(top.values, top.indices)],
            "state": "rotten" if rotten >= 0.5 else "fresh",
            "state_confidence": round(max(rotten, 1 - rotten), 3),
            "rotten_probability": round(rotten, 3),
        }
