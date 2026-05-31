from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

import config as cfg
from config import DB_PATH
from src.contracts.exchange_contract import ExchangeContract
from src.types.common import FundingRatePoint, HistoricalKline, OpenInterestPoint, Symbol


logger = logging.getLogger(__name__)


class HistoricalKlineRepository:
    LEGACY_EXCHANGE_CODE = "bybit"

    CANDLE_COLUMNS = [
        "symbol",
        "timeframe",
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
    ]
    FUNDING_COLUMNS = ["symbol", "funding_time", "funding_rate"]
    PREMIUM_INDEX_COLUMNS = ["symbol", "timeframe", "open_time", "open", "high", "low", "close"]
    OPEN_INTEREST_COLUMNS = ["symbol", "timeframe", "timestamp", "open_interest"]
    SYNC_STATE_COLUMNS = ["dataset", "symbol", "timeframe", "empty_since_ts", "last_checked_ts"]

    def __init__(
        self,
        db_path: str = DB_PATH,
        exchange_code: str | None = None,
        connection_factory: Callable | None = None,
    ) -> None:
        self.db_path = db_path
        self.data_root = self._resolve_data_root(db_path)
        self.exchange_code = self._normalize_exchange_code(exchange_code or getattr(cfg, "ACTIVE_EXCHANGE", "bybit"))
        self.connection_factory = connection_factory

    def init_schema(self) -> None:
        for path in [
            self.data_root / "raw" / "klines",
            self.data_root / "raw" / "funding",
            self.data_root / "raw" / "premium_index_klines",
            self.data_root / "raw" / "open_interest",
            self.data_root / "raw" / "_sync_state",
            self.data_root / "features",
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def get_last_open_time(self, symbol: str | Symbol, timeframe: str) -> int | None:
        return self._max_int(self._read_candles(symbol, timeframe), "open_time")

    def get_first_open_time(self, symbol: str | Symbol, timeframe: str) -> int | None:
        return self._min_int(self._read_candles(symbol, timeframe), "open_time")

    def get_candle_count(self, symbol: str | Symbol, timeframe: str) -> int:
        return len(self._read_candles(symbol, timeframe))

    def get_last_funding_time(self, symbol: str | Symbol) -> int | None:
        return self._max_int(self._read_funding(symbol), "funding_time")

    def save_funding_rates(
        self,
        symbol: str | Symbol,
        funding_points: list[FundingRatePoint],
    ) -> int:
        if not funding_points:
            return 0

        symbol_name = self._symbol_name(symbol)
        rows = [
            {
                "symbol": symbol_name,
                "funding_time": point.funding_time,
                "funding_rate": point.funding_rate,
            }
            for point in funding_points
        ]
        new_frame = pd.DataFrame(rows, columns=self.FUNDING_COLUMNS)
        return self._merge_parquet(
            path=self._funding_path(symbol),
            new_frame=new_frame,
            subset=["symbol", "funding_time"],
            sort_by=["funding_time"],
            columns=self.FUNDING_COLUMNS,
        )

    def get_last_premium_index_open_time(self, symbol: str | Symbol, timeframe: str) -> int | None:
        return self._max_int(self._read_premium_index(symbol, timeframe), "open_time")

    def save_premium_index_klines(
        self,
        symbol: str | Symbol,
        timeframe: str,
        candles: list[HistoricalKline],
    ) -> int:
        if not candles:
            return 0

        symbol_name = self._symbol_name(symbol)
        rows = [
            {
                "symbol": symbol_name,
                "timeframe": timeframe,
                "open_time": candle.open_time,
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
            }
            for candle in candles
        ]
        new_frame = pd.DataFrame(rows, columns=self.PREMIUM_INDEX_COLUMNS)
        return self._merge_parquet(
            path=self._premium_index_path(symbol, timeframe),
            new_frame=new_frame,
            subset=["symbol", "timeframe", "open_time"],
            sort_by=["open_time"],
            columns=self.PREMIUM_INDEX_COLUMNS,
        )

    def load_premium_index_klines(self, symbol: str | Symbol, timeframe: str) -> pd.DataFrame:
        df = self._read_premium_index(symbol, timeframe)
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "premium_index_close"])
        output = df[["open_time", "close"]].copy()
        output.rename(columns={"open_time": "timestamp", "close": "premium_index_close"}, inplace=True)
        output["timestamp"] = pd.to_datetime(output["timestamp"], unit="ms")
        output["premium_index_close"] = pd.to_numeric(output["premium_index_close"], errors="coerce")
        return output.sort_values("timestamp").reset_index(drop=True)

    def get_last_open_interest_time(self, symbol: str | Symbol, timeframe: str) -> int | None:
        return self._max_int(self._read_open_interest(symbol, timeframe), "timestamp")

    def save_open_interest(
        self,
        symbol: str | Symbol,
        timeframe: str,
        open_interest_points: list[OpenInterestPoint],
    ) -> int:
        if not open_interest_points:
            return 0

        symbol_name = self._symbol_name(symbol)
        rows = [
            {
                "symbol": symbol_name,
                "timeframe": timeframe,
                "timestamp": point.timestamp,
                "open_interest": point.open_interest,
            }
            for point in open_interest_points
        ]
        new_frame = pd.DataFrame(rows, columns=self.OPEN_INTEREST_COLUMNS)
        return self._merge_parquet(
            path=self._open_interest_path(symbol, timeframe),
            new_frame=new_frame,
            subset=["symbol", "timeframe", "timestamp"],
            sort_by=["timestamp"],
            columns=self.OPEN_INTEREST_COLUMNS,
        )

    def load_open_interest(self, symbol: str | Symbol, timeframe: str) -> pd.DataFrame:
        df = self._read_open_interest(symbol, timeframe)
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "open_interest"])
        output = df[["timestamp", "open_interest"]].copy()
        output["timestamp"] = pd.to_datetime(output["timestamp"], unit="ms")
        output["open_interest"] = pd.to_numeric(output["open_interest"], errors="coerce")
        return output.sort_values("timestamp").reset_index(drop=True)

    def load_funding_rates(self, symbol: str | Symbol) -> pd.DataFrame:
        df = self._read_funding(symbol)
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "funding_rate"])
        output = df[["funding_time", "funding_rate"]].copy()
        output.rename(columns={"funding_time": "timestamp"}, inplace=True)
        output["timestamp"] = pd.to_datetime(output["timestamp"], unit="ms")
        output["funding_rate"] = pd.to_numeric(output["funding_rate"], errors="coerce")
        return output.sort_values("timestamp").reset_index(drop=True)

    def get_sync_state(self, dataset: str, symbol: str | Symbol, timeframe: str) -> dict | None:
        df = self._read_sync_state()
        if df.empty:
            return None

        symbol_name = self._symbol_name(symbol)
        match = df.loc[
            (df["dataset"] == dataset)
            & (df["symbol"] == symbol_name)
            & (df["timeframe"] == timeframe)
        ]
        if match.empty:
            return None
        row = match.iloc[-1]
        return {
            "empty_since_ts": self._none_if_na(row.get("empty_since_ts")),
            "last_checked_ts": self._none_if_na(row.get("last_checked_ts")),
        }

    def upsert_sync_state(
        self,
        dataset: str,
        symbol: str | Symbol,
        timeframe: str,
        empty_since_ts: int,
        last_checked_ts: int,
    ) -> None:
        row = pd.DataFrame(
            [
                {
                    "dataset": dataset,
                    "symbol": self._symbol_name(symbol),
                    "timeframe": timeframe,
                    "empty_since_ts": empty_since_ts,
                    "last_checked_ts": last_checked_ts,
                }
            ],
            columns=self.SYNC_STATE_COLUMNS,
        )
        self._merge_parquet(
            path=self._sync_state_path(),
            new_frame=row,
            subset=["dataset", "symbol", "timeframe"],
            sort_by=["dataset", "symbol", "timeframe"],
            columns=self.SYNC_STATE_COLUMNS,
            keep="last",
        )

    def clear_sync_state(self, dataset: str, symbol: str | Symbol, timeframe: str) -> None:
        path = self._sync_state_path()
        df = self._read_sync_state()
        if df.empty:
            return
        symbol_name = self._symbol_name(symbol)
        output = df.loc[
            ~(
                (df["dataset"] == dataset)
                & (df["symbol"] == symbol_name)
                & (df["timeframe"] == timeframe)
            )
        ].copy()
        self._write_parquet(path, output)

    def save_candles(
        self,
        symbol: str | Symbol,
        timeframe: str,
        candles: list[HistoricalKline],
    ) -> int:
        if not candles:
            return 0

        symbol_name = self._symbol_name(symbol)
        rows = [
            {
                "symbol": symbol_name,
                "timeframe": timeframe,
                "open_time": candle.open_time,
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
                "volume": candle.volume,
                "quote_volume": candle.quote_volume,
            }
            for candle in candles
        ]
        new_frame = pd.DataFrame(rows, columns=self.CANDLE_COLUMNS)
        return self._merge_parquet(
            path=self._candles_path(symbol, timeframe),
            new_frame=new_frame,
            subset=["symbol", "timeframe", "open_time"],
            sort_by=["open_time"],
            columns=self.CANDLE_COLUMNS,
        )

    def load_candles(self, symbol: str | Symbol, timeframe: str) -> pd.DataFrame:
        df = self._read_candles(symbol, timeframe)
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        output = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
        output.rename(columns={"open_time": "timestamp"}, inplace=True)
        output["timestamp"] = pd.to_datetime(output["timestamp"], unit="ms")
        for column in ["open", "high", "low", "close", "volume"]:
            output[column] = pd.to_numeric(output[column], errors="coerce")
        return output.sort_values("timestamp").reset_index(drop=True)

    def fetch_candles_range(
        self,
        symbol: str | Symbol,
        timeframe: str,
        start_ts: int,
        end_ts: int,
    ) -> list[HistoricalKline]:
        df = self._filter_range(self._read_candles(symbol, timeframe), "open_time", start_ts, end_ts)
        return [
            HistoricalKline(
                open_time=int(row.open_time),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
                quote_volume=float(row.quote_volume),
            )
            for row in df.itertuples(index=False)
        ]

    def fetch_premium_index_klines_range(
        self,
        symbol: str | Symbol,
        timeframe: str,
        start_ts: int,
        end_ts: int,
    ) -> list[HistoricalKline]:
        df = self._filter_range(self._read_premium_index(symbol, timeframe), "open_time", start_ts, end_ts)
        return [
            HistoricalKline(
                open_time=int(row.open_time),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=0.0,
                quote_volume=0.0,
            )
            for row in df.itertuples(index=False)
        ]

    def fetch_open_interest_range(
        self,
        symbol: str | Symbol,
        timeframe: str,
        start_ts: int,
        end_ts: int,
    ) -> list[OpenInterestPoint]:
        df = self._filter_range(self._read_open_interest(symbol, timeframe), "timestamp", start_ts, end_ts)
        return [
            OpenInterestPoint(
                timestamp=int(row.timestamp),
                open_interest=float(row.open_interest),
            )
            for row in df.itertuples(index=False)
        ]

    def fetch_funding_rates_range(
        self,
        symbol: str | Symbol,
        start_ts: int,
        end_ts: int,
    ) -> list[FundingRatePoint]:
        df = self._filter_range(self._read_funding(symbol), "funding_time", start_ts, end_ts)
        return [
            FundingRatePoint(
                funding_time=int(row.funding_time),
                funding_rate=float(row.funding_rate),
            )
            for row in df.itertuples(index=False)
        ]

    def sync_funding_rates(
        self,
        exchange: ExchangeContract,
        symbol: str | Symbol,
        start_date: str,
        end_date: str | None = None,
        dataset: str = "funding_rates",
    ) -> int:
        exchange_code = self._normalize_exchange_code(exchange.get_exchange_code())
        if exchange_code != self.exchange_code:
            raise ValueError(
                f"Repository exchange_code={self.exchange_code} does not match exchange={exchange_code}"
            )

        normalized_symbol = exchange.normalize_symbol(symbol)
        interval_ms = exchange.get_funding_interval_ms(normalized_symbol)
        last_ts = self.get_last_funding_time(normalized_symbol)
        start_ts = last_ts + interval_ms if last_ts else self._parse_iso_datetime_to_utc_ms(start_date)
        end_ts = self._resolve_end_ts(end_date)
        logger.info(
            f"[{normalized_symbol}-funding] sync plan: "
            f"last_ts={self._format_ts(last_ts)}, "
            f"start_ts={self._format_ts(start_ts)}, "
            f"end_ts={self._format_ts(end_ts)}"
        )

        should_continue, start_ts = self._apply_empty_sync_state(
            dataset=dataset,
            symbol=normalized_symbol,
            timeframe="funding",
            start_ts=start_ts,
            end_ts=end_ts,
            step_ms=interval_ms,
            log_prefix=f"{normalized_symbol}-funding",
        )
        if not should_continue:
            return 0
        if start_ts > end_ts:
            logger.info(f"[{normalized_symbol}-funding] data is already loaded up to {end_date}")
            return 0

        try:
            funding_points = exchange.fetch_funding_rates(normalized_symbol, start_ts, end_ts)
        except Exception as exc:
            logger.error(f"load error for {normalized_symbol}-funding: {exc}")
            return 0

        total_loaded = self.save_funding_rates(normalized_symbol, funding_points)
        if total_loaded > 0:
            self.clear_sync_state(dataset=dataset, symbol=normalized_symbol, timeframe="funding")
            return total_loaded

        empty_since_ts = start_ts
        if funding_points:
            latest_fetched_ts = max(point.funding_time for point in funding_points)
            empty_since_ts = max(empty_since_ts, int(latest_fetched_ts) + interval_ms)
        self.upsert_sync_state(dataset, normalized_symbol, "funding", empty_since_ts, end_ts)
        return total_loaded

    def sync_premium_index_klines(
        self,
        exchange: ExchangeContract,
        symbol: str | Symbol,
        timeframe: str,
        start_date: str,
        end_date: str | None = None,
        dataset: str = "premium_index_klines",
    ) -> int:
        exchange_code = self._normalize_exchange_code(exchange.get_exchange_code())
        if exchange_code != self.exchange_code:
            raise ValueError(
                f"Repository exchange_code={self.exchange_code} does not match exchange={exchange_code}"
            )

        normalized_symbol = exchange.normalize_symbol(symbol)
        timeframe_ms = exchange.get_timeframe_ms(timeframe)
        last_ts = self.get_last_premium_index_open_time(normalized_symbol, timeframe)
        start_ts = last_ts + timeframe_ms if last_ts else self._parse_iso_datetime_to_utc_ms(start_date)
        end_ts = self._resolve_end_ts(end_date)
        logger.info(
            f"[{normalized_symbol}-premium-{timeframe}] sync plan: "
            f"last_ts={self._format_ts(last_ts)}, "
            f"start_ts={self._format_ts(start_ts)}, "
            f"end_ts={self._format_ts(end_ts)}"
        )

        should_continue, start_ts = self._apply_empty_sync_state(
            dataset=dataset,
            symbol=normalized_symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
            step_ms=timeframe_ms,
            log_prefix=f"{normalized_symbol}-premium-{timeframe}",
        )
        if not should_continue:
            return 0
        if start_ts > end_ts:
            logger.info(f"[{normalized_symbol}-premium-{timeframe}] data is already loaded up to {end_date}")
            return 0

        try:
            candles = exchange.fetch_premium_index_klines(normalized_symbol, timeframe, start_ts, end_ts)
        except Exception as exc:
            logger.error(f"load error for {normalized_symbol}-premium-{timeframe}: {exc}")
            return 0

        total_loaded = self.save_premium_index_klines(normalized_symbol, timeframe, candles)
        if total_loaded > 0:
            self.clear_sync_state(dataset=dataset, symbol=normalized_symbol, timeframe=timeframe)
            return total_loaded

        empty_since_ts = start_ts
        if candles:
            latest_fetched_ts = max(candle.open_time for candle in candles)
            empty_since_ts = max(empty_since_ts, int(latest_fetched_ts) + timeframe_ms)
        self.upsert_sync_state(dataset, normalized_symbol, timeframe, empty_since_ts, end_ts)
        return total_loaded

    def sync_open_interest(
        self,
        exchange: ExchangeContract,
        symbol: str | Symbol,
        timeframe: str,
        start_date: str,
        end_date: str | None = None,
        dataset: str = "open_interest",
    ) -> int:
        exchange_code = self._normalize_exchange_code(exchange.get_exchange_code())
        if exchange_code != self.exchange_code:
            raise ValueError(
                f"Repository exchange_code={self.exchange_code} does not match exchange={exchange_code}"
            )

        normalized_symbol = exchange.normalize_symbol(symbol)
        timeframe_ms = exchange.get_timeframe_ms(timeframe)
        last_ts = self.get_last_open_interest_time(normalized_symbol, timeframe)
        start_ts = last_ts + timeframe_ms if last_ts else self._parse_iso_datetime_to_utc_ms(start_date)
        end_ts = self._resolve_end_ts(end_date)
        logger.info(
            f"[{normalized_symbol}-{timeframe}-open-interest] sync plan: "
            f"last_ts={self._format_ts(last_ts)}, "
            f"start_ts={self._format_ts(start_ts)}, "
            f"end_ts={self._format_ts(end_ts)}"
        )

        should_continue, start_ts = self._apply_empty_sync_state(
            dataset=dataset,
            symbol=normalized_symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
            step_ms=timeframe_ms,
            log_prefix=f"{normalized_symbol}-{timeframe}-open-interest",
        )
        if not should_continue:
            return 0
        if start_ts > end_ts:
            logger.info(f"[{normalized_symbol}-{timeframe}-open-interest] data is already loaded up to {end_date}")
            return 0

        try:
            open_interest_points = exchange.fetch_open_interest(normalized_symbol, timeframe, start_ts, end_ts)
        except Exception as exc:
            logger.error(f"load error for {normalized_symbol}-{timeframe}-open-interest: {exc}")
            return 0

        total_loaded = self.save_open_interest(normalized_symbol, timeframe, open_interest_points)
        if total_loaded > 0:
            self.clear_sync_state(dataset=dataset, symbol=normalized_symbol, timeframe=timeframe)
            return total_loaded

        empty_since_ts = start_ts
        if open_interest_points:
            latest_fetched_ts = max(point.timestamp for point in open_interest_points)
            empty_since_ts = max(empty_since_ts, int(latest_fetched_ts) + timeframe_ms)
        self.upsert_sync_state(dataset, normalized_symbol, timeframe, empty_since_ts, end_ts)
        return total_loaded

    def save_features(self, symbol: str | Symbol, df: pd.DataFrame) -> None:
        path = self._features_path(symbol)
        output = df.copy()
        self._write_parquet(path, output)
        logger.info(f"{self._symbol_name(symbol)} features saved ({len(output)} rows) to {path}")

    def list_tables(self) -> set[str]:
        features = {path.stem for path in self._features_dir().glob("*.parquet")}
        raw = set()
        for path in (self.data_root / "raw").rglob("*.parquet"):
            raw.add(path.stem)
        return features | raw

    def load_features(self, symbol: str | Symbol) -> pd.DataFrame:
        path = self._features_path(symbol)
        symbol_name = self._symbol_name(symbol)
        if not path.exists():
            logger.warning("Skipping %s: feature parquet not found at %s", symbol_name, path)
            return pd.DataFrame()

        frame = self._read_parquet(path)
        if frame.empty:
            logger.warning("Skipping %s: feature parquet is empty at %s", symbol_name, path)
            return frame

        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame["symbol"] = symbol_name
        return frame.sort_values("timestamp").reset_index(drop=True)

    def load_feature_dataset(self, symbols: list[str | Symbol]) -> pd.DataFrame:
        frames = [self.load_features(symbol) for symbol in symbols]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            raise RuntimeError("No feature parquet files found. Run etl.py first to populate data/features.")
        return pd.concat(frames, ignore_index=True)

    def feature_table_exists(self, symbol: str | Symbol) -> bool:
        return self._features_path(symbol).exists()

    def sync_candles(
        self,
        exchange: ExchangeContract,
        symbol: str | Symbol,
        timeframe: str,
        start_date: str,
        end_date: str | None = None,
        dataset: str = "candles",
    ) -> int:
        exchange_code = self._normalize_exchange_code(exchange.get_exchange_code())
        if exchange_code != self.exchange_code:
            raise ValueError(
                f"Repository exchange_code={self.exchange_code} does not match exchange={exchange_code}"
            )

        normalized_symbol = exchange.normalize_symbol(symbol)
        timeframe_ms = exchange.get_timeframe_ms(timeframe)
        existing_row_count = self.get_candle_count(normalized_symbol, timeframe)
        last_ts = self.get_last_open_time(normalized_symbol, timeframe)

        if (
            existing_row_count == 0
            and last_ts is None
            and self.feature_table_exists(normalized_symbol)
            and not bool(getattr(cfg, "ALLOW_REBUILD_RAW_FROM_FEATURE_ONLY", False))
        ):
            logger.warning(
                f"[{normalized_symbol}-{timeframe}] raw candles are missing, but the feature parquet already exists. "
                "Skipping automatic full backfill to avoid unexpected re-download. "
                "Set ALLOW_REBUILD_RAW_FROM_FEATURE_ONLY=True to force a rebuild."
            )
            return 0

        start_ts = last_ts + timeframe_ms if last_ts else self._parse_iso_datetime_to_utc_ms(start_date)
        end_ts = self._resolve_end_ts(end_date)
        logger.info(
            f"[{normalized_symbol}-{timeframe}] sync plan: "
            f"rows_in_store={existing_row_count}, "
            f"last_ts={self._format_ts(last_ts)}, "
            f"start_ts={self._format_ts(start_ts)}, "
            f"end_ts={self._format_ts(end_ts)}"
        )

        should_continue, start_ts = self._apply_empty_sync_state(
            dataset=dataset,
            symbol=normalized_symbol,
            timeframe=timeframe,
            start_ts=start_ts,
            end_ts=end_ts,
            step_ms=timeframe_ms,
            log_prefix=f"{normalized_symbol}-{timeframe}",
        )
        if not should_continue:
            return 0
        if start_ts > end_ts:
            logger.info(f"[{normalized_symbol}-{timeframe}] data is already loaded up to {end_date}")
            return 0

        try:
            candles = exchange.fetch_klines(normalized_symbol, timeframe, start_ts, end_ts)
        except Exception as exc:
            logger.error(f"load error for {normalized_symbol}-{timeframe}: {exc}")
            return 0

        total_loaded = self.save_candles(normalized_symbol, timeframe, candles)
        if total_loaded > 0:
            self.clear_sync_state(dataset=dataset, symbol=normalized_symbol, timeframe=timeframe)
            return total_loaded

        empty_since_ts = start_ts
        if candles:
            latest_fetched_ts = max(candle.open_time for candle in candles)
            empty_since_ts = max(empty_since_ts, int(latest_fetched_ts) + timeframe_ms)
        self.upsert_sync_state(dataset, normalized_symbol, timeframe, empty_since_ts, end_ts)
        return total_loaded

    @staticmethod
    def _symbol_name(symbol: str | Symbol) -> str:
        return str(symbol) if isinstance(symbol, Symbol) else str(Symbol.from_string(symbol))

    @staticmethod
    def _symbol_dir(symbol: str | Symbol) -> str:
        return Symbol.from_string(HistoricalKlineRepository._symbol_name(symbol)).base_asset

    def feature_table_name(self, symbol: str | Symbol) -> str:
        symbol_stub = self._symbol_name(symbol).replace("/", "_") + "_features"
        if self.exchange_code == self.LEGACY_EXCHANGE_CODE:
            return symbol_stub
        return f"{self.exchange_code}_{symbol_stub}"

    @staticmethod
    def _format_ts(timestamp_ms: int | None) -> str:
        if timestamp_ms is None:
            return "None"
        return datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    @staticmethod
    def _parse_iso_datetime_to_utc_ms(value: str) -> int:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        return int(parsed.timestamp() * 1000)

    @staticmethod
    def _normalize_exchange_code(exchange_code: str) -> str:
        return exchange_code.strip().lower()

    @staticmethod
    def _resolve_data_root(db_path: str) -> Path:
        path = Path(db_path)
        if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            return path.parent if str(path.parent) else Path(".")
        return path

    def _resolve_end_ts(self, end_date: str | None) -> int:
        return (
            self._parse_iso_datetime_to_utc_ms(end_date)
            if end_date
            else int(datetime.now(timezone.utc).timestamp() * 1000)
        )

    def _apply_empty_sync_state(
        self,
        dataset: str,
        symbol: str | Symbol,
        timeframe: str,
        start_ts: int,
        end_ts: int,
        step_ms: int,
        log_prefix: str,
    ) -> tuple[bool, int]:
        sync_state = self.get_sync_state(dataset=dataset, symbol=symbol, timeframe=timeframe)
        if not sync_state or sync_state.get("empty_since_ts") is None:
            return True, start_ts

        empty_since_ts = int(sync_state["empty_since_ts"])
        last_checked_ts = int(sync_state.get("last_checked_ts") or end_ts)
        adjusted_start_ts = max(start_ts, last_checked_ts + step_ms)
        next_retry_ts = last_checked_ts + step_ms
        if adjusted_start_ts >= empty_since_ts and end_ts < next_retry_ts:
            logger.info(
                f"[{log_prefix}] no newer points after "
                f"{self._format_ts(empty_since_ts)}; "
                f"skipping repeated empty backfill until {self._format_ts(next_retry_ts)}"
            )
            return False, adjusted_start_ts
        return True, adjusted_start_ts

    def _candles_path(self, symbol: str | Symbol, timeframe: str) -> Path:
        return self.data_root / "raw" / "klines" / timeframe / self._symbol_dir(symbol) / f"{self.exchange_code}.parquet"

    def _funding_path(self, symbol: str | Symbol) -> Path:
        return self.data_root / "raw" / "funding" / self._symbol_dir(symbol) / f"{self.exchange_code}.parquet"

    def _premium_index_path(self, symbol: str | Symbol, timeframe: str) -> Path:
        return self.data_root / "raw" / "premium_index_klines" / timeframe / self._symbol_dir(symbol) / f"{self.exchange_code}.parquet"

    def _open_interest_path(self, symbol: str | Symbol, timeframe: str) -> Path:
        return self.data_root / "raw" / "open_interest" / timeframe / self._symbol_dir(symbol) / f"{self.exchange_code}.parquet"

    def _sync_state_path(self) -> Path:
        return self.data_root / "raw" / "_sync_state" / f"{self.exchange_code}.parquet"

    def _features_dir(self) -> Path:
        return self.data_root / "features"

    def _features_path(self, symbol: str | Symbol) -> Path:
        return self._features_dir() / f"{self.feature_table_name(symbol)}.parquet"

    def _read_candles(self, symbol: str | Symbol, timeframe: str) -> pd.DataFrame:
        return self._read_dataset(
            self._candles_path(symbol, timeframe),
            self.CANDLE_COLUMNS,
            sort_by=["open_time"],
        )

    def _read_funding(self, symbol: str | Symbol) -> pd.DataFrame:
        return self._read_dataset(
            self._funding_path(symbol),
            self.FUNDING_COLUMNS,
            sort_by=["funding_time"],
        )

    def _read_premium_index(self, symbol: str | Symbol, timeframe: str) -> pd.DataFrame:
        return self._read_dataset(
            self._premium_index_path(symbol, timeframe),
            self.PREMIUM_INDEX_COLUMNS,
            sort_by=["open_time"],
        )

    def _read_open_interest(self, symbol: str | Symbol, timeframe: str) -> pd.DataFrame:
        return self._read_dataset(
            self._open_interest_path(symbol, timeframe),
            self.OPEN_INTEREST_COLUMNS,
            sort_by=["timestamp"],
        )

    def _read_sync_state(self) -> pd.DataFrame:
        return self._read_dataset(
            self._sync_state_path(),
            self.SYNC_STATE_COLUMNS,
            sort_by=["dataset", "symbol", "timeframe"],
        )

    def _read_dataset(self, path: Path, columns: list[str], sort_by: list[str]) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame(columns=columns)
        frame = self._read_parquet(path)
        for column in columns:
            if column not in frame.columns:
                frame[column] = pd.NA
        frame = frame[columns].copy()
        return frame.sort_values(sort_by).reset_index(drop=True)

    @staticmethod
    def _read_parquet(path: Path) -> pd.DataFrame:
        return pd.read_parquet(path)

    def _write_parquet(self, path: Path, frame: pd.DataFrame) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(f"{path.suffix}.tmp")
        frame.to_parquet(temp_path, index=False)
        temp_path.replace(path)

    def _merge_parquet(
        self,
        path: Path,
        new_frame: pd.DataFrame,
        subset: list[str],
        sort_by: list[str],
        columns: list[str],
        keep: str = "first",
    ) -> int:
        existing = self._read_dataset(path, columns, sort_by) if path.exists() else pd.DataFrame(columns=columns)
        existing_keys = set(self._key_tuples(existing, subset))

        combined = pd.concat([existing, new_frame[columns]], ignore_index=True)
        combined.drop_duplicates(subset=subset, keep=keep, inplace=True)
        combined.sort_values(sort_by, inplace=True)
        combined.reset_index(drop=True, inplace=True)
        self._write_parquet(path, combined)

        new_keys = set(self._key_tuples(new_frame, subset))
        return len(new_keys - existing_keys)

    @staticmethod
    def _key_tuples(frame: pd.DataFrame, subset: list[str]) -> list[tuple]:
        if frame.empty:
            return []
        return [tuple(row) for row in frame[subset].itertuples(index=False, name=None)]

    @staticmethod
    def _filter_range(frame: pd.DataFrame, column: str, start_ts: int, end_ts: int) -> pd.DataFrame:
        if frame.empty:
            return frame
        output = frame.loc[(frame[column] >= start_ts) & (frame[column] <= end_ts)].copy()
        return output.sort_values(column).reset_index(drop=True)

    @staticmethod
    def _max_int(frame: pd.DataFrame, column: str) -> int | None:
        if frame.empty or column not in frame.columns:
            return None
        value = pd.to_numeric(frame[column], errors="coerce").max()
        if pd.isna(value):
            return None
        return int(value)

    @staticmethod
    def _min_int(frame: pd.DataFrame, column: str) -> int | None:
        if frame.empty or column not in frame.columns:
            return None
        value = pd.to_numeric(frame[column], errors="coerce").min()
        if pd.isna(value):
            return None
        return int(value)

    @staticmethod
    def _none_if_na(value):
        return None if pd.isna(value) else value
