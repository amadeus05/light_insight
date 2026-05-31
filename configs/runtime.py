"""Mutable MODEL runtime state.

This file intentionally has no default values — only placeholders (None / []).

Values are assigned at runtime by configs.loader.apply_model_config(), which reads
configs/models/<name>.py (MODEL dict). Triggered on import from config.py and from CLI:

    python train.py --model lgbm_swing_1h
    python etl.py --model lgbm_swing_1h

Source of truth for defaults: configs/models/lgbm_swing_1h.py (or another profile).
"""

from pathlib import Path

ACTIVE_MODEL_CONFIG: dict = {}
ACTIVE_FEATURE_SET: str | None = None
LABELING_ONLY_FEATURE_COLUMNS: list[str] = []

SYMBOLS: list[str] = []
TIMEFRAME: str | None = None
HTF_TIMEFRAME: str | None = None
ACTIVE_EXCHANGE: str | None = None
SIMULATION_BASE_EXCHANGE: str | None = None
START_DATE: str | None = None
END_DATE: str | None = None

HORIZON: int | None = None
TP_PCT: float | None = None
SL_PCT: float | None = None
ENABLE_ADAPTIVE_HORIZON: bool | None = None
ADAPTIVE_HORIZON_MIN: int | None = None
ADAPTIVE_HORIZON_MAX: int | None = None
ADAPTIVE_HORIZON_VOL_LOW: float | None = None
ADAPTIVE_HORIZON_VOL_HIGH: float | None = None

USE_DYNAMIC_BARRIERS: bool | None = None
BARRIER_ATR_MULTIPLIER: float | None = None
BARRIER_RVOL_MULTIPLIER: float | None = None
BARRIER_TP_TO_SL_RATIO: float | None = None
BARRIER_MIN_PCT: float | None = None
BARRIER_MAX_PCT: float | None = None

ENABLE_FEATURE_CLIP: bool | None = None
FEATURE_CLIP_LOWER_Q: float | None = None
FEATURE_CLIP_UPPER_Q: float | None = None
USE_SYMBOL_FEATURE: bool | None = None

DIRECTIONAL_PROBA_THRESHOLD: float | None = None
CONFIDENCE_THRESHOLD: float | None = None
MIN_SIGNAL_GAP: float | None = None
RISK_PER_TRADE: float | None = None
LEVERAGE: float | None = None
BACKTEST_MAX_OPEN_POSITIONS: int | None = None

MODELS_DIR: Path | None = None
