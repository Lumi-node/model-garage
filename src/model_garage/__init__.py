"""
Model Garage: edit the weights of language models part by part, with the controls built in.

The surgery harness is in ``model_garage.surgery``. The names exported here are the older
inspection tools.
"""

__version__ = "0.2.0"

from model_garage.core.hooks import HookManager
from model_garage.core.loader import ModelLoader, quick_load
from model_garage.core.tensor import Projector, TensorUtils
from model_garage.registry.models import ModelFamily, ModelRegistry, PartType

__all__ = [
    "ModelLoader",
    "quick_load",
    "HookManager",
    "TensorUtils",
    "Projector",
    "ModelRegistry",
    "ModelFamily",
    "PartType",
]
