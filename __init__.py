"""
Nepal Migration Prediction Package
"""

__version__ = "1.0.0"
__author__ = "Md Saddam Khan"
__email__ = ""

from .data_preprocessing import NepalCensusDataProcessor
from .model_architectures import create_mlp_model, compile_model
from .evaluate import ModelEvaluator

__all__ = [
    'NepalCensusDataProcessor',
    'create_mlp_model',
    'compile_model',
    'ModelEvaluator'
]
