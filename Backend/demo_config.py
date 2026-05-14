"""Demo modu ayarlari ve ortak davranis bayraklari."""

from __future__ import annotations

import os

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


DEMO_MODE = _env_flag("TATLI_DEMO_MODE", True)
DEMO_RAG_TOP_K = 1
DEMO_MT5_NUM_BEAMS = 4
DEMO_MT5_REPETITION_PENALTY = 1.1
DEMO_MT5_MAX_GEN_DEFAULT = 120
DEMO_MT5_MAX_GEN_COMMENT = 96
DEMO_MT5_MAX_GEN_FULL = 200


def demo_rag_top_k() -> int:
    return DEMO_RAG_TOP_K


def demo_mt5_max_gen(*, comment_only: bool = False) -> int:
    if comment_only:
        return DEMO_MT5_MAX_GEN_COMMENT
    if DEMO_MODE:
        return DEMO_MT5_MAX_GEN_DEFAULT
    return DEMO_MT5_MAX_GEN_FULL


def demo_mt5_generate_kwargs() -> dict:
    if DEMO_MODE:
        return {
            "do_sample": False,
            "num_beams": DEMO_MT5_NUM_BEAMS,
            "repetition_penalty": DEMO_MT5_REPETITION_PENALTY,
            "early_stopping": True,
        }
    return {
        "do_sample": True,
        "top_k": 50,
        "top_p": 0.92,
        "temperature": 0.75,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.3,
    }
