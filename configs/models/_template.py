"""Template for a new model profile. Copy to `<name>.py` and fill in values.

Contract: configs/contract.py
Feature sets: configs/feature_sets.py
Load: config.apply_model_config("<name>") or --model <name>
"""

MODEL = {
    "name": "my_model",
    "model_type": "lightgbm",
    "data": {
        "exchange": "bybit",
        "root": "./data",
        "symbols": ["BTC/USDT", "ETH/USDT"],
        "timeframe": "1h",
        "htf_timeframe": "4h",
        "start_date": "2023-01-01",
        "end_date": None,
    },
    "features": {
        "set": "my_feature_set_v1",
    },
    "labeling": {
        "type": "binary_directional",
        "horizon_bars": 12,
        "take_pct": 0.03,
        "stop_pct": 0.015,
        "adaptive_horizon": {
            "enabled": False,
            "min_bars": 12,
            "max_bars": 24,
            "vol_low": 0.005,
            "vol_high": 0.025,
        },
        "barriers": {
            "mode": "dynamic",
            "atr_multiplier": 1.25,
            "rvol_multiplier": 0.75,
            "tp_to_sl_ratio": 2.0,
            "min_pct": 0.0075,
            "max_pct": 0.06,
        },
    },
    "walk_forward": {
        "split_mode": "monthly",
        "monthly_window_mode": "expanding",
        "monthly_train_months": 6,
        "monthly_test_months": 1,
        "n_splits": 5,
    },
    "training": {
        "seed": 42,
        "feature_clip_enabled": True,
        "feature_clip_lower_q": 0.01,
        "feature_clip_upper_q": 0.99,
        "use_symbol_feature": False,
    },
    "trading": {
        "confidence_threshold": 0.44,
        "directional_proba_threshold": 0.44,
        "min_signal_gap": 0.01,
        "risk_per_trade": 0.01,
        "leverage": 1,
        "max_open_positions": 1,
    },
    "artifacts": {
        "model_name": "my_model_target",
        "models_dir": "models",
    },
}
