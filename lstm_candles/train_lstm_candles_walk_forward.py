import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score, matthews_corrcoef, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import bt
import config as cfg
import train
from lstm.dataset import SequenceDataset, SequenceStandardizer, build_history_by_symbol
from lstm.model import LSTMClassifier
from lstm_candles import config_lstm_candles as raw_cfg
from lstm_candles.data import load_candle_sequence_frames
from src.persistence.repositories.historical_kline_repo import HistoricalKlineRepository

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

THREE_CLASS_LABEL_TO_CLASS = {-1: 0, 0: 1, 1: 2}
THREE_CLASS_CLASS_TO_LABEL = {0: -1, 1: 0, 2: 1}
NO_TRADE_CLASS = 1
LONG_CLASS = 2


def parse_args():
    parser = argparse.ArgumentParser(description="Train LSTM on candle-sequence semi-raw inputs with walk-forward OOS.")
    parser.add_argument("--db-path", default=cfg.DB_PATH, help="Path to parquet data directory.")
    parser.add_argument("--symbols", nargs="+", default=cfg.SYMBOLS, help="Symbols to load.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of TimeSeriesSplit folds.")
    parser.add_argument("--split-mode", choices=["tscv", "monthly"], default="monthly")
    parser.add_argument("--monthly-train-months", type=int, default=6)
    parser.add_argument("--monthly-test-months", type=int, default=1)
    parser.add_argument("--monthly-window-mode", choices=["expanding", "rolling"], default="expanding")
    parser.add_argument(
        "--purge-gap",
        type=int,
        default=cfg.effective_max_label_horizon(),
    )
    parser.add_argument("--sequence-length", type=int, default=raw_cfg.SEQUENCE_LENGTH)
    parser.add_argument("--batch-size", type=int, default=raw_cfg.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=raw_cfg.EPOCHS)
    parser.add_argument("--hidden-size", type=int, default=raw_cfg.HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=raw_cfg.NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=raw_cfg.DROPOUT)
    parser.add_argument("--lr", type=float, default=raw_cfg.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=raw_cfg.WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=raw_cfg.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--min-epochs-before-early-stop", type=int, default=raw_cfg.MIN_EPOCHS_BEFORE_EARLY_STOP)
    parser.add_argument("--early-stopping-min-delta", type=float, default=raw_cfg.EARLY_STOPPING_MIN_DELTA)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--model-name", default=raw_cfg.MODEL_NAME)
    parser.add_argument("--predictions-name", default=raw_cfg.PREDICTIONS_NAME)
    parser.add_argument("--skip-backtest", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_train_eval_indices(dataset: SequenceDataset, validation_fraction: float, purge_gap_timestamps: int):
    n_items = len(dataset)
    if n_items < 2:
        return list(range(n_items)), []

    sample_timestamps = np.asarray([pd.Timestamp(sample.timestamp) for sample in dataset.samples])
    unique_timestamps = np.unique(sample_timestamps)
    if len(unique_timestamps) < 2:
        return list(range(n_items)), []

    eval_size = max(1, int(len(unique_timestamps) * validation_fraction))
    if eval_size >= len(unique_timestamps):
        eval_size = 1

    train_timestamps = unique_timestamps[:-eval_size]
    eval_timestamps = unique_timestamps[-eval_size:]
    if len(train_timestamps) == 0:
        return [], list(range(n_items))

    if purge_gap_timestamps > 0:
        purge_count = min(int(purge_gap_timestamps), len(train_timestamps))
        if purge_count > 0:
            train_timestamps = train_timestamps[:-purge_count]

    if len(train_timestamps) == 0:
        return [], []

    train_ts_set = set(train_timestamps.tolist())
    eval_ts_set = set(eval_timestamps.tolist())
    train_indices = [idx for idx, ts in enumerate(sample_timestamps) if ts in train_ts_set]
    eval_indices = [idx for idx, ts in enumerate(sample_timestamps) if ts in eval_ts_set]
    return train_indices, eval_indices


def class_counts_for_indices(dataset: SequenceDataset, indices: list[int]) -> dict[int, int]:
    counts = {0: 0, 1: 0, 2: 0}
    for index in indices:
        sample = dataset.samples[index]
        label = int(dataset.sample_frame.iloc[sample.row_index][train.TARGET_COLUMN])
        counts[label] = counts.get(label, 0) + 1
    return counts


def downsample_no_trade_indices(dataset: SequenceDataset, indices: list[int], ratio: float, seed: int) -> list[int]:
    ratio = float(ratio)
    if ratio < 0:
        raise ValueError("NO_TRADE_DOWNSAMPLE_RATIO must be non-negative.")
    if ratio == 0:
        return list(indices)

    by_class = {0: [], 1: [], 2: []}
    for index in indices:
        sample = dataset.samples[index]
        label = int(dataset.sample_frame.iloc[sample.row_index][train.TARGET_COLUMN])
        by_class.setdefault(label, []).append(index)

    directional_count = len(by_class.get(0, [])) + len(by_class.get(2, []))
    max_no_trade = int(round(directional_count * ratio))
    no_trade_indices = by_class.get(NO_TRADE_CLASS, [])
    if max_no_trade <= 0 or len(no_trade_indices) <= max_no_trade:
        return list(indices)

    rng = np.random.default_rng(seed)
    kept_no_trade = rng.choice(no_trade_indices, size=max_no_trade, replace=False).tolist()
    balanced = by_class.get(0, []) + kept_no_trade + by_class.get(2, [])
    return sorted(balanced)


def build_class_weight_tensor(dataset: SequenceDataset, indices: list[int], device) -> torch.Tensor | None:
    if not bool(getattr(raw_cfg, "USE_CLASS_WEIGHTS", True)):
        return None

    counts = class_counts_for_indices(dataset, indices)
    total = float(sum(counts.values()))
    if total <= 0:
        return None

    num_classes = 3.0
    max_weight = float(getattr(raw_cfg, "CLASS_WEIGHT_MAX", 4.0))
    weights = []
    for class_id in (0, 1, 2):
        count = float(counts.get(class_id, 0))
        weight = total / (num_classes * count) if count > 0 else 0.0
        if max_weight > 0:
            weight = min(weight, max_weight)
        weights.append(weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def class_distribution(values: np.ndarray) -> dict[str, int]:
    values = np.asarray(values, dtype=int)
    return {
        "short": int((values == 0).sum()),
        "no_trade": int((values == 1).sum()),
        "long": int((values == 2).sum()),
    }


def run_epoch(model, loader, criterion, optimizer, device, train_mode: bool):
    model.train(train_mode)
    total_loss = 0.0
    total_rows = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        if train_mode:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train_mode):
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            if train_mode:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), raw_cfg.GRADIENT_CLIP)
                optimizer.step()
        total_loss += float(loss.item()) * len(y_batch)
        total_rows += len(y_batch)
    return total_loss / max(total_rows, 1)


def predict_dataset(model, dataset: SequenceDataset, batch_size: int, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probas = []
    preds = []
    with torch.no_grad():
        for x_batch, _ in loader:
            logits = model(x_batch.to(device))
            proba = torch.softmax(logits, dim=1).cpu().numpy()
            probas.append(proba)
            preds.append(np.argmax(proba, axis=1))
    if not probas:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.vstack(probas), np.concatenate(preds)


def evaluate_three_class_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    directional_mask = y_true != NO_TRADE_CLASS
    directional_metrics = {
        "rows": int(directional_mask.sum()),
        "accuracy": None,
        "roc_auc": None,
    }
    if directional_mask.any():
        directional_true = (y_true[directional_mask] == LONG_CLASS).astype(int)
        directional_pred = np.where(y_proba[directional_mask, LONG_CLASS] >= y_proba[directional_mask, 0], 1, 0)
        directional_metrics["accuracy"] = float(accuracy_score(directional_true, directional_pred))
        if len(set(directional_true.tolist())) > 1:
            directional_metrics["roc_auc"] = float(roc_auc_score(directional_true, y_proba[directional_mask, LONG_CLASS]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=["short", "no_trade", "long"],
            output_dict=True,
            zero_division=0,
        ),
        "class_distribution": {
            "short": int((y_true == 0).sum()),
            "no_trade": int((y_true == 1).sum()),
            "long": int((y_true == 2).sum()),
        },
        "prediction_distribution": {
            "short": int((y_pred == 0).sum()),
            "no_trade": int((y_pred == 1).sum()),
            "long": int((y_pred == 2).sum()),
        },
        "directional_metrics": directional_metrics,
        "oos_rows": int(len(y_true)),
    }


def train_fold_model(train_dataset: SequenceDataset, args, device, train_indices: list[int], eval_indices: list[int]):
    fit_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(Subset(train_dataset, eval_indices or train_indices), batch_size=args.batch_size, shuffle=False)

    model = LSTMClassifier(
        input_size=len(train_dataset.feature_columns),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=3,
    ).to(device)
    class_weights = build_class_weight_tensor(train_dataset, train_indices, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_eval_loss = float("inf")
    stale_epochs = 0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, fit_loader, criterion, optimizer, device, train_mode=True)
        eval_loss = run_epoch(model, eval_loader, criterion, optimizer, device, train_mode=False)
        if eval_loss < (best_eval_loss - args.early_stopping_min_delta):
            best_eval_loss = eval_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1

        logger.info("epoch=%s train_loss=%.5f eval_loss=%.5f", epoch, train_loss, eval_loss)
        if epoch >= args.min_epochs_before_early_stop and stale_epochs >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_eval_loss


def load_candidate_and_training_frames(db_path: str, symbols: list[str]):
    repository = HistoricalKlineRepository(db_path=db_path)
    frame = repository.load_feature_dataset(symbols)
    frame = frame.dropna(subset=[train.TIMESTAMP_COLUMN, train.SYMBOL_COLUMN, train.TARGET_COLUMN]).copy()
    frame = frame.sort_values(train.TIMESTAMP_COLUMN).reset_index(drop=True)
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    end_cutoff = train.get_end_date_cutoff()
    if end_cutoff is not None and not pd.isna(end_cutoff):
        frame = frame.loc[frame[train.TIMESTAMP_COLUMN] <= end_cutoff].copy()

    all_timestamps = np.sort(frame[train.TIMESTAMP_COLUMN].dropna().unique())
    symbol_categories = list(dict.fromkeys(symbols))
    candidate_frame = frame.copy()
    training_frame = candidate_frame.copy()
    training_frame[train.TARGET_COLUMN] = training_frame[train.TARGET_COLUMN].astype(int).map(THREE_CLASS_LABEL_TO_CLASS)
    if training_frame[train.TARGET_COLUMN].isna().any():
        raise ValueError("Unexpected Target values for 3-class candle-LSTM training.")
    training_frame[train.TARGET_COLUMN] = training_frame[train.TARGET_COLUMN].astype(int)
    candidate_frame[train.SYMBOL_COLUMN] = pd.Categorical(
        candidate_frame[train.SYMBOL_COLUMN],
        categories=symbol_categories,
    )
    training_frame[train.SYMBOL_COLUMN] = pd.Categorical(
        training_frame[train.SYMBOL_COLUMN],
        categories=symbol_categories,
    )
    candidate_frame.attrs["all_timestamps"] = all_timestamps
    training_frame.attrs["all_timestamps"] = all_timestamps
    return candidate_frame, training_frame


def load_frames(db_path: str, symbols: list[str]):
    candidate_frame, training_frame = load_candidate_and_training_frames(db_path, symbols)
    candle_frame, feature_columns = load_candle_sequence_frames(db_path, symbols)
    history_by_symbol = build_history_by_symbol(candle_frame, feature_columns)
    return candidate_frame, training_frame, history_by_symbol, feature_columns


def build_features_meta(predictions: pd.DataFrame, feature_columns: list[str], symbols: list[str], args) -> dict:
    return {
        "feature_columns": feature_columns,
        "label_mapping": {"short": 0, "no_trade": 1, "long": 2},
        "inverse_label_mapping": {str(key): value for key, value in THREE_CLASS_CLASS_TO_LABEL.items()},
        "symbols": list(symbols),
        "rows": int(len(predictions)),
        "task_type": "lstm_candles_3class_walk_forward_oos",
        "train_period": {
            "start": str(pd.to_datetime(predictions[train.TIMESTAMP_COLUMN]).min()),
            "end": str(pd.to_datetime(predictions[train.TIMESTAMP_COLUMN]).max()),
        },
        "wfv_n_splits": int(args.n_splits),
        "wfv_purge_gap": int(args.purge_gap),
        "wfv_split_mode": str(args.split_mode),
        "wfv_monthly_train_months": int(args.monthly_train_months),
        "wfv_monthly_test_months": int(args.monthly_test_months),
        "wfv_monthly_window_mode": str(args.monthly_window_mode),
        "feature_clip": {
            "enabled": False,
            "bounds": {},
            "note": "Candle-sequence LSTM uses fold-local standardization.",
        },
    }


def walk_forward_lstm(candidate_frame, training_frame, history_by_symbol, feature_columns, args, device):
    unique_ts = np.asarray(
        training_frame.attrs.get("all_timestamps", np.sort(candidate_frame[train.TIMESTAMP_COLUMN].unique()))
    )
    timestamp_splits = train.build_timestamp_splits(
        unique_ts=unique_ts,
        n_splits=args.n_splits,
        split_mode=args.split_mode,
        monthly_train_months=args.monthly_train_months,
        monthly_test_months=args.monthly_test_months,
        monthly_window_mode=args.monthly_window_mode,
    )
    if args.max_folds is not None:
        timestamp_splits = timestamp_splits[: args.max_folds]

    all_y_true = []
    all_y_pred = []
    all_y_proba = []
    prediction_frames = []
    fold_details = []
    last_model_state = None

    for fold_idx, original_train_timestamps, test_timestamps in timestamp_splits:
        train_timestamps = original_train_timestamps
        if args.purge_gap > 0 and len(train_timestamps) > args.purge_gap:
            train_timestamps = train_timestamps[:-args.purge_gap]

        train_df = training_frame.loc[training_frame[train.TIMESTAMP_COLUMN].isin(set(train_timestamps))].copy()
        prediction_df = candidate_frame.loc[candidate_frame[train.TIMESTAMP_COLUMN].isin(set(test_timestamps))].copy()
        if train_df.empty or prediction_df.empty:
            logger.warning("Fold %s skipped: empty train/test.", fold_idx)
            continue
        if len(sorted(train_df[train.TARGET_COLUMN].unique().tolist())) < 3:
            logger.warning("Fold %s skipped: train has fewer than 3 classes.", fold_idx)
            continue

        raw_train_dataset = SequenceDataset(train_df, history_by_symbol, feature_columns, args.sequence_length)
        if len(raw_train_dataset) < raw_cfg.MIN_TRAIN_ROWS:
            logger.warning("Fold %s skipped: only %s train sequences.", fold_idx, len(raw_train_dataset))
            continue

        internal_eval_purge = max(args.sequence_length - 1, int(args.purge_gap))
        train_indices, eval_indices = split_train_eval_indices(
            raw_train_dataset,
            raw_cfg.VALIDATION_FRACTION,
            purge_gap_timestamps=internal_eval_purge,
        )
        if not train_indices or not eval_indices:
            logger.warning("Fold %s skipped: empty train/eval after internal purge.", fold_idx)
            continue

        original_train_counts = class_counts_for_indices(raw_train_dataset, train_indices)
        train_indices = downsample_no_trade_indices(
            raw_train_dataset,
            train_indices,
            ratio=float(getattr(raw_cfg, "NO_TRADE_DOWNSAMPLE_RATIO", 1.0)),
            seed=int(args.seed + fold_idx),
        )
        balanced_train_counts = class_counts_for_indices(raw_train_dataset, train_indices)
        eval_counts = class_counts_for_indices(raw_train_dataset, eval_indices)
        logger.info(
            "Fold %s class balance | train_before=%s | train_after=%s | eval=%s | class_weights=%s",
            fold_idx,
            original_train_counts,
            balanced_train_counts,
            eval_counts,
            bool(getattr(raw_cfg, "USE_CLASS_WEIGHTS", True)),
        )

        standardizer = SequenceStandardizer().fit(raw_train_dataset.sequences_array(train_indices))
        train_dataset = SequenceDataset(train_df, history_by_symbol, feature_columns, args.sequence_length, standardizer=standardizer)
        prediction_dataset = SequenceDataset(
            prediction_df,
            history_by_symbol,
            feature_columns,
            args.sequence_length,
            standardizer=standardizer,
        )
        if len(prediction_dataset) == 0:
            logger.warning("Fold %s skipped: no prediction sequences.", fold_idx)
            continue

        logger.info(
            "Fold %s/%s | train_seq=%s | prediction_seq=%s | features=%s",
            fold_idx,
            len(timestamp_splits),
            len(train_dataset),
            len(prediction_dataset),
            len(feature_columns),
        )
        model, best_epoch, best_eval_loss = train_fold_model(
            train_dataset,
            args,
            device,
            train_indices=train_indices,
            eval_indices=eval_indices,
        )
        proba, pred = predict_dataset(model, prediction_dataset, args.batch_size, device)
        meta = prediction_dataset.metadata_frame()
        y_true = meta[train.TARGET_COLUMN].astype(int).map(THREE_CLASS_LABEL_TO_CLASS).to_numpy(dtype=int)

        if len(y_true) > 0:
            all_y_true.append(y_true)
            all_y_pred.append(pred)
            all_y_proba.append(proba)
        prediction_frames.append(
            pd.DataFrame(
                {
                    train.TIMESTAMP_COLUMN: meta[train.TIMESTAMP_COLUMN].values,
                    train.SYMBOL_COLUMN: meta[train.SYMBOL_COLUMN].values,
                    train.TARGET_COLUMN: meta[train.TARGET_COLUMN].values,
                    "prediction": pred,
                    "p_short": proba[:, 0],
                    "p_no_trade": proba[:, 1],
                    "p_long": proba[:, 2],
                    "fold": fold_idx,
                }
            )
        )
        accuracy = float(accuracy_score(y_true, pred)) if len(y_true) > 0 else None
        directional_mask = y_true != NO_TRADE_CLASS
        directional_accuracy = None
        directional_roc_auc = None
        if directional_mask.any():
            directional_pred = np.where(proba[directional_mask, LONG_CLASS] >= proba[directional_mask, 0], 1, 0)
            directional_true = (y_true[directional_mask] == LONG_CLASS).astype(int)
            directional_accuracy = float(accuracy_score(directional_true, directional_pred))
            if len(set(directional_true.tolist())) > 1:
                directional_roc_auc = float(roc_auc_score(directional_true, proba[directional_mask, LONG_CLASS]))
        prediction_distribution = class_distribution(pred)
        target_distribution = class_distribution(y_true)
        logger.info(
            "Fold %s predictions | target=%s | pred=%s | directional_pred_rate=%.2f%%",
            fold_idx,
            target_distribution,
            prediction_distribution,
            100.0 * (prediction_distribution["short"] + prediction_distribution["long"]) / max(len(pred), 1),
        )
        fold_details.append(
            {
                "fold": int(fold_idx),
                "split_mode": args.split_mode,
                "train_sequences": int(len(train_dataset)),
                "prediction_sequences": int(len(prediction_dataset)),
                "metric_sequences": int(len(y_true)),
                "directional_metric_sequences": int(directional_mask.sum()),
                "best_epoch": int(best_epoch),
                "best_eval_loss": float(best_eval_loss),
                "accuracy": accuracy,
                "directional_accuracy": directional_accuracy,
                "directional_roc_auc": directional_roc_auc,
                "target_distribution": target_distribution,
                "prediction_distribution": prediction_distribution,
                "timestamp_boundaries": {
                    "train_start": train.format_timestamp(train_timestamps[0]),
                    "train_end_after_purge": train.format_timestamp(train_timestamps[-1]),
                    "test_start": train.format_timestamp(test_timestamps[0]),
                    "test_end": train.format_timestamp(test_timestamps[-1]),
                },
            }
        )
        last_model_state = {
            "model_state_dict": model.state_dict(),
            "feature_columns": feature_columns,
            "standardizer": standardizer.to_payload(),
            "num_classes": 3,
            "label_mapping": {"short": 0, "no_trade": 1, "long": 2},
            "inverse_label_mapping": {str(key): value for key, value in THREE_CLASS_CLASS_TO_LABEL.items()},
            "class_balance": {
                "use_class_weights": bool(getattr(raw_cfg, "USE_CLASS_WEIGHTS", True)),
                "class_weight_max": float(getattr(raw_cfg, "CLASS_WEIGHT_MAX", 4.0)),
                "no_trade_downsample_ratio": float(getattr(raw_cfg, "NO_TRADE_DOWNSAMPLE_RATIO", 1.0)),
            },
            "args": vars(args),
        }

    if not prediction_frames:
        raise RuntimeError("All candle-sequence LSTM walk-forward folds were skipped.")
    if not all_y_true:
        raise RuntimeError("No directional candle-sequence LSTM OOS rows were available for metrics.")

    y_true_all = np.concatenate(all_y_true)
    y_pred_all = np.concatenate(all_y_pred)
    y_proba_all = np.vstack(all_y_proba)
    metrics = evaluate_three_class_model(y_true_all, y_pred_all, y_proba_all)
    return metrics, fold_details, pd.concat(prediction_frames, ignore_index=True), last_model_state


def save_payload(metrics, fold_details, predictions, model_state, feature_columns, args):
    cfg.MODELS_DIR.mkdir(exist_ok=True)
    predictions_path = cfg.MODELS_DIR / f"{args.predictions_name}.csv"
    metrics_path = cfg.MODELS_DIR / f"{args.model_name}_metrics.json"
    model_path = cfg.MODELS_DIR / f"{args.model_name}.pt"
    features_path = cfg.MODELS_DIR / f"{args.model_name}_features.json"

    predictions.to_csv(predictions_path, index=False)
    payload = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_type": "LSTMClassifier",
        "symbols": list(args.symbols),
        "sequence_length": int(args.sequence_length),
        "feature_count": int(len(feature_columns)),
        "oos_metrics": metrics,
        "fold_details": fold_details,
        "class_balance": {
            "use_class_weights": bool(getattr(raw_cfg, "USE_CLASS_WEIGHTS", True)),
            "class_weight_max": float(getattr(raw_cfg, "CLASS_WEIGHT_MAX", 4.0)),
            "no_trade_downsample_ratio": float(getattr(raw_cfg, "NO_TRADE_DOWNSAMPLE_RATIO", 1.0)),
        },
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    features_path.write_text(
        json.dumps(
            {
                "feature_columns": feature_columns,
                "sequence_length": int(args.sequence_length),
                "symbols": list(args.symbols),
                "num_classes": 3,
                "label_mapping": {"short": 0, "no_trade": 1, "long": 2},
                "inverse_label_mapping": {str(key): value for key, value in THREE_CLASS_CLASS_TO_LABEL.items()},
                "class_balance": {
                    "use_class_weights": bool(getattr(raw_cfg, "USE_CLASS_WEIGHTS", True)),
                    "class_weight_max": float(getattr(raw_cfg, "CLASS_WEIGHT_MAX", 4.0)),
                    "no_trade_downsample_ratio": float(getattr(raw_cfg, "NO_TRADE_DOWNSAMPLE_RATIO", 1.0)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if model_state is not None:
        torch.save(model_state, model_path)

    logger.info("Saved candle-LSTM predictions to %s", predictions_path)
    logger.info("Saved candle-LSTM metrics to %s", metrics_path)
    logger.info("Saved candle-LSTM model snapshot to %s", model_path)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    candidate_frame, training_frame, history_by_symbol, feature_columns = load_frames(args.db_path, args.symbols)
    target_counts = training_frame[train.TARGET_COLUMN].value_counts().sort_index().to_dict()
    logger.info(
        "Loaded candle-LSTM candidate rows=%s | training rows=%s | class_counts=%s | symbols=%s | features=%s | seq_len=%s",
        len(candidate_frame),
        len(training_frame),
        target_counts,
        ", ".join(args.symbols),
        len(feature_columns),
        args.sequence_length,
    )

    metrics, fold_details, predictions, model_state = walk_forward_lstm(
        candidate_frame=candidate_frame,
        training_frame=training_frame,
        history_by_symbol=history_by_symbol,
        feature_columns=feature_columns,
        args=args,
        device=device,
    )
    save_payload(metrics, fold_details, predictions, model_state, feature_columns, args)
    logger.info(
        "Candle-LSTM 3-class OOS | acc=%.4f | bal_acc=%.4f | f1=%.4f | directional_auc=%s | mcc=%.4f",
        metrics["accuracy"],
        metrics["balanced_accuracy"],
        metrics["f1_macro"],
        train.format_metric_for_log(metrics["directional_metrics"]["roc_auc"]),
        metrics["mcc"],
    )

    if not args.skip_backtest:
        features_meta = build_features_meta(predictions, feature_columns, args.symbols, args)
        chart_path = cfg.BACKTEST_CHARTS_DIR / "equity_curve_lstm_candles_walk_forward.png"
        bt.backtest(
            features_meta=features_meta,
            predictions=predictions,
            equity_curve_path=chart_path,
            result_title="LSTM CANDLES WALK-FORWARD OOS BACKTEST",
            db_path=args.db_path,
        )


if __name__ == "__main__":
    main()
