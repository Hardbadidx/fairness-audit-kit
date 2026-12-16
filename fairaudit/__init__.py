"""Fairness Audit Kit: audit a classifier's scores and decisions by group."""
from .audit import audit, CONFIG
from .model_card import model_card

__all__ = ["audit", "model_card", "CONFIG"]
__version__ = "1.0.0"
