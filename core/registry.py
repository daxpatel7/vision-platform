from modules.freshness.detector import FreshnessDetector

# Naya module add karna ho toh bas yahan ek line aur import
_MODULES = {
    FreshnessDetector.name: FreshnessDetector,
}

_loaded = {}


def list_modules():
    return list(_MODULES.keys())


def get_module(name: str):
    if name not in _MODULES:
        raise ValueError(f"Module '{name}' nahi mila. Available: {list_modules()}")
    if name not in _loaded:
        m = _MODULES[name]()
        m.load()
        _loaded[name] = m
    return _loaded[name]