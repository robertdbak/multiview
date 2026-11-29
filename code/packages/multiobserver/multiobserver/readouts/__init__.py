"""Supervised and classification Bayesian Errors-in-Variables (EIV) readouts."""

from __future__ import annotations

from .classification import ClassificationMultiObserver
from .regression import SupervisedMultiObserver

__all__ = [
    "ClassificationMultiObserver",
    "SupervisedMultiObserver",
]
