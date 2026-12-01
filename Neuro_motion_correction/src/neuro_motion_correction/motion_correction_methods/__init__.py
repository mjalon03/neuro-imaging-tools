"""Registry of runnable upstream motion-correction methods."""
from ..backends.catalog import EXTERNAL as PIPELINES


def get_pipeline(key):
    try:
        return PIPELINES[key]
    except KeyError:
        raise ValueError(f"Unavailable registration method: {key}") from None
