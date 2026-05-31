"""Configuration contract for light_insight.

Three layers — do not mix defaults across layers:

1. ENV (`config.py`, read once at import)
   Deployment-specific values: paths, secrets, active model selector.
   Override via environment variables or shell; never commit secrets.

2. MODEL (`configs/models/*.py` + `configs/feature_sets.py`)
   Experiment profile: data universe, labeling, features, walk-forward, trading
   policy tied to a model. Loaded by `config.apply_model_config(name)`.

3. ENGINE (`configs/engine/` hardcoded constants)
   Shared infrastructure: exchange API limits, backtest simulator, training loop,
   feature-builder windows. Same for all models unless you change engine modules.

Entry points that use model/runtime settings must call `apply_model_config()`
before reading `cfg.SYMBOLS`, `cfg.HORIZON`, feature sets, etc.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Layer 1: environment variables
# ---------------------------------------------------------------------------
ENV_VARS: dict[str, str] = {
    "ACTIVE_MODEL": "Default model profile (--model). Maps to configs.models.<name>.",
    "DB_PATH": "Default parquet root. Overridden when model data.root is set.",
    "EXECUTION_DB_PATH": "Live/sim execution DB path (optional).",
    "EXECUTION_DB_TYPE": "Execution DB backend, default sqlite.",
    "SUPABASE_URL": "Supabase project URL for trades persistence.",
    "SUPABASE_KEY": "Supabase anon/service key (prefer SUPABASE_SERVICE_KEY in prod).",
    "SUPABASE_SERVICE_KEY": "Alternative to SUPABASE_KEY.",
}

# ---------------------------------------------------------------------------
# Layer 2: model config schema
# ---------------------------------------------------------------------------
MODEL_TOP_LEVEL_KEYS = (
    "name",
    "model_type",
    "data",
    "features",
    "labeling",
    "walk_forward",
    "training",
    "trading",
    "artifacts",
)

MODEL_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "data": ("exchange", "symbols", "timeframe", "htf_timeframe", "start_date"),
    "features": ("set",),
    "labeling": ("type", "horizon_bars", "take_pct", "stop_pct", "adaptive_horizon", "barriers"),
    "labeling.adaptive_horizon": ("enabled", "min_bars", "max_bars", "vol_low", "vol_high"),
    "labeling.barriers": ("mode", "atr_multiplier", "rvol_multiplier", "tp_to_sl_ratio", "min_pct", "max_pct"),
    "walk_forward": (
        "split_mode",
        "monthly_window_mode",
        "monthly_train_months",
        "monthly_test_months",
        "n_splits",
    ),
    "training": ("seed", "feature_clip_enabled", "feature_clip_lower_q", "feature_clip_upper_q", "use_symbol_feature"),
    "trading": (
        "confidence_threshold",
        "directional_proba_threshold",
        "min_signal_gap",
        "risk_per_trade",
        "leverage",
        "max_open_positions",
    ),
    "artifacts": ("model_name", "models_dir"),
}

MODEL_OPTIONAL_KEYS: dict[str, tuple[str, ...]] = {
    "data": ("end_date", "root"),
}

# Keys copied into module-level cfg.* by apply_model_config()
RUNTIME_GLOBALS: dict[str, str] = {
    "SYMBOLS": "data.symbols",
    "TIMEFRAME": "data.timeframe",
    "HTF_TIMEFRAME": "data.htf_timeframe",
    "ACTIVE_EXCHANGE": "data.exchange",
    "START_DATE": "data.start_date",
    "END_DATE": "data.end_date (optional)",
    "HORIZON": "labeling.horizon_bars",
    "TP_PCT": "labeling.take_pct",
    "SL_PCT": "labeling.stop_pct",
    "ENABLE_ADAPTIVE_HORIZON": "labeling.adaptive_horizon.enabled",
    "ADAPTIVE_HORIZON_MIN": "labeling.adaptive_horizon.min_bars",
    "ADAPTIVE_HORIZON_MAX": "labeling.adaptive_horizon.max_bars",
    "ADAPTIVE_HORIZON_VOL_LOW": "labeling.adaptive_horizon.vol_low",
    "ADAPTIVE_HORIZON_VOL_HIGH": "labeling.adaptive_horizon.vol_high",
    "USE_DYNAMIC_BARRIERS": "labeling.barriers.mode == dynamic",
    "BARRIER_ATR_MULTIPLIER": "labeling.barriers.atr_multiplier",
    "BARRIER_RVOL_MULTIPLIER": "labeling.barriers.rvol_multiplier",
    "BARRIER_TP_TO_SL_RATIO": "labeling.barriers.tp_to_sl_ratio",
    "BARRIER_MIN_PCT": "labeling.barriers.min_pct",
    "BARRIER_MAX_PCT": "labeling.barriers.max_pct",
    "ENABLE_FEATURE_CLIP": "training.feature_clip_enabled",
    "FEATURE_CLIP_LOWER_Q": "training.feature_clip_lower_q",
    "FEATURE_CLIP_UPPER_Q": "training.feature_clip_upper_q",
    "USE_SYMBOL_FEATURE": "training.use_symbol_feature",
    "CONFIDENCE_THRESHOLD": "trading.confidence_threshold",
    "DIRECTIONAL_PROBA_THRESHOLD": "trading.directional_proba_threshold",
    "MIN_SIGNAL_GAP": "trading.min_signal_gap",
    "RISK_PER_TRADE": "trading.risk_per_trade",
    "LEVERAGE": "trading.leverage",
    "BACKTEST_MAX_OPEN_POSITIONS": "trading.max_open_positions",
    "MODELS_DIR": "artifacts.models_dir",
    "ACTIVE_FEATURE_SET": "features.set (via configs/feature_sets.py)",
}

# Read from ACTIVE_MODEL_CONFIG only — not copied to flat cfg globals
MODEL_CONFIG_DIRECT: dict[str, str] = {
    "walk_forward": "Walk-forward CLI defaults (train.py, bt_walk_forward.py)",
    "training.seed": "Random seed for training",
    "artifacts.model_name": "Saved artifact basename (train.py, bt.py)",
}

FEATURE_SETS_MODULE = "configs.feature_sets.FEATURE_SETS"

# ---------------------------------------------------------------------------
# Layer 3: engine constants (configs/engine/)
# ---------------------------------------------------------------------------
ENGINE_GROUPS: dict[str, tuple[str, ...]] = {
    "paths": ("BACKTEST_CHARTS_DIR", "ALLOW_REBUILD_RAW_FROM_FEATURE_ONLY"),
    "exchange_api": (
        "BYBIT_KLINE_URL",
        "BYBIT_OPEN_INTEREST_URL",
        "BYBIT_FUNDING_RATE_URL",
        "BYBIT_CATEGORY",
        "BYBIT_LIMIT",
        "BYBIT_FUNDING_LIMIT",
        "BYBIT_OPEN_INTEREST_LIMIT",
        "BYBIT_FUNDING_INTERVAL_MS",
        "BYBIT_TIMEOUT",
        "BYBIT_RETRY_COUNT",
        "BYBIT_RETRY_SLEEP",
        "BYBIT_MAX_WORKERS",
        "BYBIT_WS_PING_SEC",
        "BYBIT_WS_RECONNECT_SEC",
        "BINANCE_BASE_URL",
        "BINANCE_LIMIT",
        "BINANCE_FUNDING_LIMIT",
        "BINANCE_FUNDING_INTERVAL_MS",
        "BINANCE_TIMEOUT",
        "BINANCE_MAX_WORKERS",
        "BINANCE_RETRY_COUNT",
        "BINANCE_RETRY_SLEEP",
        "BINANCE_REQUEST_WEIGHT_LIMIT_PER_MINUTE",
    ),
    "feature_builders": (
        "EMA_FAST_WINDOW",
        "EMA_SLOW_WINDOW",
        "RSI_LENGTH",
        "MCC_SIGN_BTC_WINDOW",
        "MCC_SIGN_BTC_MIN_PERIODS",
        "MARKET_ZSCORE_WINDOW",
        "REALIZED_VOL_WINDOW_1H",
        "RANGE_COMPRESSION_SHORT_WINDOW_1H",
        "RANGE_COMPRESSION_LONG_WINDOW_1H",
        "VOLUME_RATIO_WINDOW_1H",
        "VOLUME_ZSCORE_WINDOW_1H",
        "VOLUME_24H_WINDOW_1H",
        "REALIZED_VOL_WINDOW_4H",
        "RANGE_WINDOW_4H",
        "VWAP_WINDOW_4H",
        "EMA_SLOPE_BASE_WINDOW_4H",
        "EMA_SLOPE_WINDOW_4H",
        "OPEN_INTEREST_ZSCORE_WINDOW_1H",
        "OPEN_INTEREST_CHANGE_LOOKBACK_8H",
        "OPEN_INTEREST_CHANGE_LOOKBACK_24H",
        "PREMIUM_INDEX_ZSCORE_WINDOW_1H",
        "PREMIUM_INDEX_CHANGE_LOOKBACK_1H",
        "FUNDING_ZSCORE_WINDOW_1H",
        "FUNDING_CHANGE_LOOKBACK_1H",
    ),
    "training_engine": (
        "SAMPLE_WEIGHT_HALF_LIFE_DAYS",
        "REGIME_AWARE_WEIGHTING",
        "REGIME_RECENT_DAYS_BOOST",
        "REGIME_RECENT_BOOST_FACTOR",
        "REGIME_WEIGHT_STRENGTH",
        "REGIME_WEIGHT_STRENGTH_CAP",
        "REGIME_WEIGHT_SLOPE_SCALE_4H",
        "SAMPLE_WEIGHT_MIN",
        "SAMPLE_WEIGHT_MAX",
        "EARLY_STOPPING_ROUNDS",
        "UNSTABLE_FOLD_MIN_BEST_ITER",
        "UNSTABLE_FOLD_FALLBACK_MIN_ESTIMATORS",
        "UNSTABLE_FOLD_FALLBACK_DEFAULT_ESTIMATORS",
        "INTERNAL_EVAL_MIN_FRACTION",
        "INTERNAL_EVAL_MAX_FRACTION",
        "INTERNAL_EVAL_STEP_FRACTION",
        "INTERNAL_EVAL_MAX_CLASS_RATE_DIFF",
    ),
    "backtest_engine": (
        "BACKTEST_INITIAL_BALANCE",
        "TAKER_COM",
        "SLIPPAGE",
        "ALLOW_LONGS",
        "ALLOW_SHORTS",
        "BACKTEST_MAX_NEW_POSITIONS_PER_BAR",
        "BACKTEST_SL_COOLDOWN_BARS",
        "BACKTEST_MAX_SL_PER_DAY",
        "BACKTEST_REDUCE_RISK_AFTER_CONSECUTIVE_LOSSES",
        "BACKTEST_REDUCED_RISK_PER_TRADE",
    ),
}

# Separate experiment stacks — not part of configs/models/
EXTERNAL_EXPERIMENT_CONFIGS: tuple[str, ...] = (
    "lstm/config_lstm.py",
    "lstm_candles/config_lstm_candles.py",
)

ENTRY_POINTS_REQUIRE_APPLY: tuple[str, ...] = (
    "train.py",
    "bt.py",
    "bt_walk_forward.py",
    "etl.py",
)


def _require_keys(section: dict[str, Any], keys: tuple[str, ...], path: str, model_name: str) -> None:
    for key in keys:
        if key not in section:
            raise ValueError(f"configs.models.{model_name} section '{path}' missing required key '{key}'")


def validate_model_config(model: dict[str, Any], model_name: str) -> None:
    if not isinstance(model, dict):
        raise ValueError(f"configs.models.{model_name} must expose MODEL dict")

    for key in ("name", "model_type", "data", "features", "labeling", "training", "trading", "artifacts"):
        if key not in model:
            raise ValueError(f"configs.models.{model_name} missing top-level key '{key}'")

    data = model["data"]
    features = model["features"]
    labeling = model["labeling"]
    training = model["training"]
    trading = model["trading"]
    artifacts = model["artifacts"]
    walk_forward = model.get("walk_forward")

    if not all(isinstance(section, dict) for section in (data, features, labeling, training, trading, artifacts)):
        raise ValueError(f"configs.models.{model_name} sections data/features/labeling/training/trading/artifacts must be dicts")

    _require_keys(data, MODEL_REQUIRED_KEYS["data"], "data", model_name)
    _require_keys(features, MODEL_REQUIRED_KEYS["features"], "features", model_name)
    _require_keys(labeling, MODEL_REQUIRED_KEYS["labeling"], "labeling", model_name)
    _require_keys(training, MODEL_REQUIRED_KEYS["training"], "training", model_name)
    _require_keys(trading, MODEL_REQUIRED_KEYS["trading"], "trading", model_name)
    _require_keys(artifacts, MODEL_REQUIRED_KEYS["artifacts"], "artifacts", model_name)

    adaptive = labeling.get("adaptive_horizon")
    barriers = labeling.get("barriers")
    if not isinstance(adaptive, dict):
        raise ValueError(f"configs.models.{model_name} section 'labeling.adaptive_horizon' must be a dict")
    if not isinstance(barriers, dict):
        raise ValueError(f"configs.models.{model_name} section 'labeling.barriers' must be a dict")

    _require_keys(adaptive, MODEL_REQUIRED_KEYS["labeling.adaptive_horizon"], "labeling.adaptive_horizon", model_name)
    _require_keys(barriers, MODEL_REQUIRED_KEYS["labeling.barriers"], "labeling.barriers", model_name)

    if walk_forward is None:
        raise ValueError(f"configs.models.{model_name} missing 'walk_forward' section")
    if not isinstance(walk_forward, dict):
        raise ValueError(f"configs.models.{model_name} section 'walk_forward' must be a dict")
    _require_keys(walk_forward, MODEL_REQUIRED_KEYS["walk_forward"], "walk_forward", model_name)

    feature_set = str(features["set"])
    from configs.feature_sets import FEATURE_SETS

    if feature_set not in FEATURE_SETS:
        known = ", ".join(sorted(FEATURE_SETS))
        raise ValueError(
            f"configs.models.{model_name} references unknown feature set '{feature_set}'. Known: {known}"
        )
