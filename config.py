import os
from pathlib import Path


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


# --- BASE ---
DB_PATH = str(_env_str("DB_PATH", "./data/market_data.db"))
SYMBOLS = [
    "BTC/USDT",
    "BNB/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "DOGE/USDT",
]

TIMEFRAME = "1h"
HTF_TIMEFRAME = "4h"

# --- DATA LOADING ---
ACTIVE_EXCHANGE = "bybit"
SIMULATION_BASE_EXCHANGE = "bybit"
SIMULATION_DB_PATH = DB_PATH
START_DATE = "2023-01-01"
END_DATE = "2026-03-27 21:00:00"
BYBIT_LIMIT = 1000
BYBIT_RETRY_SLEEP = 0.33
BINANCE_BASE_URL = "https://fapi.binance.com"
BINANCE_LIMIT = 1000
BINANCE_TIMEOUT = 20
BINANCE_MAX_WORKERS = 3
BINANCE_RETRY_COUNT = 5
BINANCE_RETRY_SLEEP = 0.25
BINANCE_REQUEST_WEIGHT_LIMIT_PER_MINUTE = 2400
BACKTEST_INITIAL_BALANCE = 100

ENABLE_FEATURE_CLIP = True
FEATURE_CLIP_LOWER_Q = 0.01
FEATURE_CLIP_UPPER_Q = 0.99
USE_SYMBOL_FEATURE = False
ACTIVE_EXPERIMENT = "hybrid_v1_labels_v2_train"
LABELING_PROFILE = "v1"
TRAINING_PROFILE = "v2"
MANUAL_DISABLED_FEATURE_COLUMNS = [
    "return_1h_24",
    "return_4h_3",
    "distance_to_session_low_1h",
    "slope_acceleration_1h_12_24",
    "range_compression_1h",
    "hour_cos_1h",
    "relative_strength_vs_btc_24h",
    "return_4h_1",
    "distance_to_session_high_1h",
    "return_1h_12",
    "return_1h_6",
    "is_weekend_1h",
    "crowded_longs_score_1h",
    "crowded_shorts_score_1h",
    "linear_regression_slope_atr_1h_24",
    "distance_to_rolling_low_4h",
    "residual_return_24h",
    "delta_market_breadth_ema_fast_slow_1h",
    "high_vol_stress_indicator",
    "breakout_quality_4h",
    "counter_market_penalty_1h",
    "signal_x_high_vol_stress",
    "vol_regime_classification",
    "trend_efficiency_x_vol_stability",
    "signal_market_agreement_1h",
    "breakout_quality_4h_x_volume_ratio_1h",
    "premium_index_zscore_7d",
    "volume_zscore_1h",
    "shorts_overheated_1h",
    "trend_persistence_score_24",
    "volatility_acceleration_1h",
    "dollar_volume_zscore_1h",
    "premium_index_1h",
    "realized_vol_vs_ema",
    "ema_fast_slow_x_vol_of_vol",
    "trend_efficiency_24h_x_volatility_regime_change_1h",
    "market_pressure_x_vol_regime",
    "trend_efficiency_24h",
    "trend_persistence_score_12",
    "donchian_width_change_4h",
    "open_interest_zscore_7d",
    "beta_to_btc_24h",
    "ema_fast_slow_x_market_breadth_ema_fast_slow_1h",
    "market_breadth_ema_fast_slow_1h_zscore",
    "market_directional_pressure_1h",
    "market_dispersion_return_4h_3",
    "range_width_atr_1h_48",
    "volume_24h_zscore",
    "open_interest_change_pct_24h",
    "open_interest_change_pct_8h",
    "hour_sin_1h",
    "volume_ratio_1h",
    "longs_overheated_1h",
    "funding_rate_change_24h",
    "open_interest_funding_crowding_1h",
    "donchian_width_atr_4h",
    "ema_slope_acceleration_1h",
    "vol_ratio",
    "funding_rate_zscore_7d",
    "trend_alignment_1h_4h",
    "return_4h_7",
    "vol_of_vol_1h",
    "realized_vol_1h",
    "bollinger_bandwidth_atr_1h_20",
    "bollinger_percent_b_1h_20",
    "distance_to_rolling_high_4h",
    "volatility_regime_stability",
    "market_abs_avg_ema_slope_4h",
    "market_avg_ema_slope_4h",
    "market_breadth_pos_return_4h_14",
    "market_mean_return_4h_14",
    "cross_sectional_rank_4h",
    "zscore_vs_vwap_1h",
    "linear_regression_slope_atr_1h_12",
    "range_position_1h_48",
    "mean_reversion_pressure_1h",
]

# --- FEATURE BUILD ---
FEATURE_PROFILES = {
    "all": "__all__",
    "empty": [],
    "base_only": [
        "realized_vol_1h",
        "ema_fast_slow",
        "return_1h_24",
        "linear_regression_slope_atr_1h_24",
        "trend_efficiency_24h",
        "atr_ratio_1h",
        "range_compression_1h",
        "price_position_1h",
        "relative_strength_vs_btc_24h",
        "residual_return_24h",
        "return_4h_3",
        "return_4h_14",
        "ema_slope_4h",
        "realized_vol_4h_returns_20",
        "market_breadth_pos_return_4h_3",
        "market_dispersion_return_4h_3",
        "zscore_vs_vwap_4h",
        "vol_ratio",
        "price_position_4h",
        "adx_4h",
    ],
}
FEATURE_BUILD_REQUEST = {
    "profile": "all",
    "include_features": [],
    "exclude_features": [],
    "exclude_blocks": [],
}

MCC_SIGN_BTC_WINDOW = 24
MCC_SIGN_BTC_MIN_PERIODS = None
RSI_LENGTH = 14

# --- ML LABELING (Triple Barrier) ---
HORIZON = 12
TP_PCT = 0.03
SL_PCT = 0.015

ENABLE_ADAPTIVE_HORIZON = True
ADAPTIVE_HORIZON_MIN = 12
ADAPTIVE_HORIZON_MAX = 24
ADAPTIVE_HORIZON_VOL_LOW = 0.005
ADAPTIVE_HORIZON_VOL_HIGH = 0.025


def effective_max_label_horizon() -> int:
    base_horizon = max(1, int(HORIZON))
    if not bool(ENABLE_ADAPTIVE_HORIZON):
        return base_horizon
    h_min = int(ADAPTIVE_HORIZON_MIN)
    h_max = int(ADAPTIVE_HORIZON_MAX)
    if h_min > h_max:
        h_min, h_max = h_max, h_min
    h_min = max(1, h_min)
    h_max = max(h_min, h_max)
    return max(base_horizon, h_max)


USE_DYNAMIC_BARRIERS = True
BARRIER_ATR_MULTIPLIER = 1.25
BARRIER_RVOL_MULTIPLIER = 0.75
BARRIER_TP_TO_SL_RATIO = 2.0
BARRIER_MIN_PCT = 0.0075
BARRIER_MAX_PCT = 0.06

SAMPLE_WEIGHT_HALF_LIFE_DAYS = 180.0
REGIME_AWARE_WEIGHTING = True
REGIME_RECENT_DAYS_BOOST = 60.0
REGIME_RECENT_BOOST_FACTOR = 1.5

ALLOW_REBUILD_RAW_FROM_FEATURE_ONLY = False

# --- TRADING ---
TAKER_COM = 0.0004
SLIPPAGE = 0.0003
LEVERAGE = 1
RISK_PER_TRADE = 0.01
DIRECTIONAL_PROBA_THRESHOLD = 0.44
CONFIDENCE_THRESHOLD = 0.44
MIN_SIGNAL_GAP = 0.01
ALLOW_LONGS = True
ALLOW_SHORTS = True
BACKTEST_MAX_NEW_POSITIONS_PER_BAR = 1
BACKTEST_MAX_OPEN_POSITIONS = 1
BACKTEST_SL_COOLDOWN_BARS = 8
BACKTEST_MAX_SL_PER_DAY = 3
BACKTEST_REDUCE_RISK_AFTER_CONSECUTIVE_LOSSES = 2
BACKTEST_REDUCED_RISK_PER_TRADE = 0.005

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

BACKTEST_CHARTS_DIR = Path("backtest_charts")
BACKTEST_CHARTS_DIR.mkdir(exist_ok=True)

EXECUTION_DB_PATH = _env_str("EXECUTION_DB_PATH")
EXECUTION_DB_TYPE = str(_env_str("EXECUTION_DB_TYPE", "sqlite")).lower()
SUPABASE_URL = _env_str("SUPABASE_URL", "https://jjuatlyxubeglxkrpaji.supabase.co")
SUPABASE_KEY = _env_str("SUPABASE_KEY") or _env_str("SUPABASE_SERVICE_KEY")

REGIME_WEIGHT_STRENGTH = 0.18
REGIME_WEIGHT_STRENGTH_CAP = 0.25
REGIME_WEIGHT_SLOPE_SCALE_4H = 0.08
SAMPLE_WEIGHT_MIN = 0.8
SAMPLE_WEIGHT_MAX = 1.35
EARLY_STOPPING_ROUNDS = 200
UNSTABLE_FOLD_MIN_BEST_ITER = 25
UNSTABLE_FOLD_FALLBACK_MIN_ESTIMATORS = 150
UNSTABLE_FOLD_FALLBACK_DEFAULT_ESTIMATORS = 250
