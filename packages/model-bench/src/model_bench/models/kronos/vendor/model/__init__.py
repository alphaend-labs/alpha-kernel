"""Vendored Kronos model entrypoints."""

from .kronos import Kronos, KronosPredictor, KronosTokenizer

model_dict = {
    "kronos_tokenizer": KronosTokenizer,
    "kronos": Kronos,
    "kronos_predictor": KronosPredictor,
}

__all__ = [
    "Kronos",
    "KronosPredictor",
    "KronosTokenizer",
    "model_dict",
]
