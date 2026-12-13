from abc import ABC, abstractmethod


class BaseModule(ABC):
    """Har module (freshness, plant_health, waste...) isse inherit karega."""
    name = "base"

    @abstractmethod
    def load(self):
        """Model weights load karo."""

    @abstractmethod
    def predict(self, image):
        """PIL image lo, result list/dict return karo."""