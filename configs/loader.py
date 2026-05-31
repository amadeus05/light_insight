import importlib
from pathlib import Path

from configs import env, runtime
from configs.contract import validate_model_config


def is_model_config_loaded() -> bool:
    return runtime.ACTIVE_FEATURE_SET is not None and runtime.HORIZON is not None


def ensure_model_config_loaded(context: str = "operation") -> None:
    if is_model_config_loaded():
        return
    raise RuntimeError(
        f"Model config is not loaded for {context}. "
        f"Call config.apply_model_config() first (see configs.contract.ENTRY_POINTS_REQUIRE_APPLY)."
    )


def effective_max_label_horizon() -> int:
    ensure_model_config_loaded("effective_max_label_horizon")
    base_horizon = max(1, int(runtime.HORIZON))
    if not bool(runtime.ENABLE_ADAPTIVE_HORIZON):
        return base_horizon
    h_min = int(runtime.ADAPTIVE_HORIZON_MIN or base_horizon)
    h_max = int(runtime.ADAPTIVE_HORIZON_MAX or base_horizon)
    if h_min > h_max:
        h_min, h_max = h_max, h_min
    h_min = max(1, h_min)
    h_max = max(h_min, h_max)
    return max(base_horizon, h_max)


def load_model_config(model_name: str) -> dict:
    module = importlib.import_module(f"configs.models.{model_name}")
    model = getattr(module, "MODEL", None)
    if not isinstance(model, dict):
        raise ValueError(f"configs.models.{model_name} must expose MODEL dict")
    validate_model_config(model, model_name)
    return model


def resolve_feature_set(feature_set_name: str) -> list[str]:
    from configs.feature_sets import FEATURE_SETS

    if feature_set_name not in FEATURE_SETS:
        known = ", ".join(sorted(FEATURE_SETS))
        raise ValueError(f"Unknown feature set '{feature_set_name}'. Known feature sets: {known}")

    resolved: list[str] = []
    seen: set[str] = set()

    def add_item(item: str) -> None:
        if item.startswith("@"):
            nested_name = item[1:]
            for nested_item in resolve_feature_set(nested_name):
                add_item(nested_item)
            return
        if item not in seen:
            seen.add(item)
            resolved.append(item)

    for feature_name in FEATURE_SETS[feature_set_name]:
        add_item(str(feature_name))
    return resolved


def apply_model_config(model_name: str | None = None) -> dict:
    selected_model = model_name or env.ACTIVE_MODEL
    model = load_model_config(selected_model)

    data = model["data"]
    features = model["features"]
    labeling = model["labeling"]
    adaptive = labeling["adaptive_horizon"]
    barriers = labeling["barriers"]
    training = model["training"]
    trading = model["trading"]
    artifacts = model["artifacts"]

    env.ACTIVE_MODEL = selected_model
    runtime.ACTIVE_MODEL_CONFIG = model

    if "root" in data:
        env.DB_PATH = str(data["root"])
    env.SIMULATION_DB_PATH = env.DB_PATH

    runtime.SYMBOLS = list(data["symbols"])
    runtime.TIMEFRAME = str(data["timeframe"])
    runtime.HTF_TIMEFRAME = str(data["htf_timeframe"])
    runtime.ACTIVE_EXCHANGE = str(data["exchange"])
    runtime.SIMULATION_BASE_EXCHANGE = runtime.ACTIVE_EXCHANGE
    runtime.START_DATE = str(data["start_date"])
    runtime.END_DATE = data.get("end_date")

    feature_set_name = str(features["set"])
    runtime.ACTIVE_FEATURE_SET = feature_set_name
    feature_list = resolve_feature_set(runtime.ACTIVE_FEATURE_SET)
    runtime.LABELING_ONLY_FEATURE_COLUMNS = []
    if str(barriers["mode"]).lower() == "dynamic" and "realized_vol_1h" not in feature_list:
        runtime.LABELING_ONLY_FEATURE_COLUMNS.append("realized_vol_1h")

    runtime.HORIZON = int(labeling["horizon_bars"])
    runtime.TP_PCT = float(labeling["take_pct"])
    runtime.SL_PCT = float(labeling["stop_pct"])

    runtime.ENABLE_ADAPTIVE_HORIZON = bool(adaptive["enabled"])
    runtime.ADAPTIVE_HORIZON_MIN = int(adaptive["min_bars"])
    runtime.ADAPTIVE_HORIZON_MAX = int(adaptive["max_bars"])
    runtime.ADAPTIVE_HORIZON_VOL_LOW = float(adaptive["vol_low"])
    runtime.ADAPTIVE_HORIZON_VOL_HIGH = float(adaptive["vol_high"])

    runtime.USE_DYNAMIC_BARRIERS = str(barriers["mode"]).lower() == "dynamic"
    runtime.BARRIER_ATR_MULTIPLIER = float(barriers["atr_multiplier"])
    runtime.BARRIER_RVOL_MULTIPLIER = float(barriers["rvol_multiplier"])
    runtime.BARRIER_TP_TO_SL_RATIO = float(barriers["tp_to_sl_ratio"])
    runtime.BARRIER_MIN_PCT = float(barriers["min_pct"])
    runtime.BARRIER_MAX_PCT = float(barriers["max_pct"])

    runtime.ENABLE_FEATURE_CLIP = bool(training["feature_clip_enabled"])
    runtime.FEATURE_CLIP_LOWER_Q = float(training["feature_clip_lower_q"])
    runtime.FEATURE_CLIP_UPPER_Q = float(training["feature_clip_upper_q"])
    runtime.USE_SYMBOL_FEATURE = bool(training["use_symbol_feature"])

    runtime.CONFIDENCE_THRESHOLD = float(trading["confidence_threshold"])
    runtime.DIRECTIONAL_PROBA_THRESHOLD = float(trading["directional_proba_threshold"])
    runtime.MIN_SIGNAL_GAP = float(trading["min_signal_gap"])
    runtime.RISK_PER_TRADE = float(trading["risk_per_trade"])
    runtime.LEVERAGE = float(trading["leverage"])
    runtime.BACKTEST_MAX_OPEN_POSITIONS = int(trading["max_open_positions"])

    runtime.MODELS_DIR = Path(artifacts["models_dir"])
    runtime.MODELS_DIR.mkdir(exist_ok=True, parents=True)
    return model


def get_walk_forward_defaults() -> dict:
    ensure_model_config_loaded("get_walk_forward_defaults")
    return dict(runtime.ACTIVE_MODEL_CONFIG.get("walk_forward", {}))


def get_artifact_defaults() -> dict:
    ensure_model_config_loaded("get_artifact_defaults")
    return dict(runtime.ACTIVE_MODEL_CONFIG.get("artifacts", {}))
