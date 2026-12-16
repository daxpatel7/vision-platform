from modules.freshness.detector import FreshnessDetector
from modules.fruit_pipeline.pipeline import FruitPipeline
from modules.fruit_pipeline.pipeline_v2 import FruitPipelineV2

# To add a new module: import it and add it to this tuple.
_MODULES = {cls.name: cls for cls in (FreshnessDetector, FruitPipeline, FruitPipelineV2)}
_loaded = {}


def list_modules():
    return list(_MODULES.keys())


def get_module(name: str):
    if name not in _MODULES:
        raise ValueError(f"Module '{name}' not found. Available: {list_modules()}")
    if name not in _loaded:
        module = _MODULES[name]()
        module.load()
        _loaded[name] = module
    return _loaded[name]
