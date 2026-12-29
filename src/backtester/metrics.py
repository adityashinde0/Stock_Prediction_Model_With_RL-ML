"""
Financial Strategy Backtester Module
Simulates trading based on model signals and calculates Sharpe Ratio, Sortino Ratio,
Max Drawdown, Win Rate, Profit Factor, Trade Count, and Cumulative Returns.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import INITIAL_CAPITAL, TRANSACTION_FEE, get_annualization_factor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("StrategyBacktester")


class StrategyBacktester:
    """
    Backtests trading signals against historical market prices and computes risk-adjusted metrics.
    """

    def __init__(
        self,
        initial_capital: float = INITIAL_CAPITAL,
        fee: float = TRANSACTION_FEE,
        slippage: float = 0.0,
        execution: str = "close",
    ):
        if not np.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError(
                f"initial_capital must be a finite positive number, got {initial_capital!r}."
            )
        if not np.isfinite(fee) or fee < 0:
            raise ValueError(
                f"fee must be a finite non-negative number, got {fee!r}."
            )
        if not np.isfinite(slippage) or slippage < 0:
            raise ValueError(
                f"slippage must be a finite non-negative number, got {slippage!r}."
            )
        if execution not in ("close", "next_open"):
            raise ValueError(
                f"Unsupported execution mode '{execution}'. Expected 'close' or 'next_open'."
            )
        self.initial_capital = float(initial_capital)
        self.fee = float(fee)
        self.slippage = float(slippage)
        self.execution = execution

    def run_backtest(
        self,
        df: pd.DataFrame,
        signal_column: str = "Signal",
        interval: str = "1d",
        ticker: str = "",
        risk_free_rate: float = 0.0,
        return_curve: bool = False,
    ) -> Any:
        """
        Runs a simulation over historical data where:
          - BUY (3) / STRONG BUY (4) -> Enter 100% Long
          - SELL (1) / STRONG SELL (0) -> Exit to 100% Cash
          - NEUTRAL (2) or NaN -> Hold current position

        When `return_curve=True`, returns `(metrics_dict, curve_df)`.
        """
        if df is None or df.empty:
            raise ValueError("Cannot run backtest on an empty DataFrame.")
        if signal_column not in df.columns:
            raise ValueError(f"Column '{signal_column}' not found in DataFrame for backtesting.")
        if "Adj Close" not in df.columns:
            raise ValueError("Column 'Adj Close' not found in DataFrame for backtesting.")

        data = df.copy()
        cash = float(self.initial_capital)
        shares = 0.0
        entry_equity = 0.0
        position = 0  # 0 = Cash, 1 = Long
        last_valid_price = 0.0
        pending_signal: Optional[int] = None
        portfolio_values: List[float] = []
        trade_returns: List[float] = []

        use_next_open = self.execution == "next_open" and "Open" in data.columns
        total_cost = self.fee + self.slippage

        for _, row in data.iterrows():
            price = float(row["Adj Close"])
            raw_sig = row[signal_column]

            if pd.isna(price) or price <= 0:
                portfolio_values.append(cash + (shares * last_valid_price))
                continue

            # Execute prior bar's signal at this bar's Open when using next_open mode
            if use_next_open and pending_signal is not None:
                open_px = float(row["Open"])
                exec_px = open_px if np.isfinite(open_px) and open_px > 0 else price
                if pending_signal in (3, 4) and position == 0:
                    entry_equity = cash
                    fill_px = exec_px * (1.0 + self.slippage)
                    shares = (cash * (1.0 - self.fee)) / fill_px
                    cash = 0.0
                    position = 1
                elif pending_signal in (0, 1) and position == 1:
                    fill_px = exec_px * (1.0 - self.slippage)
                    cash = shares * fill_px * (1.0 - self.fee)
                    if entry_equity > 0:
                        trade_returns.append((cash - entry_equity) / entry_equity)
                    shares = 0.0
                    position = 0
                pending_signal = None

            last_valid_price = price

            if pd.notna(raw_sig):
                signal = int(raw_sig)
                if use_next_open:
                    if signal in (0, 1, 3, 4):
                        pending_signal = signal
                else:
                    if signal in (3, 4) and position == 0:
                        entry_equity = cash
                        shares = (cash * (1.0 - total_cost)) / price
                        cash = 0.0
                        position = 1
                    elif signal in (0, 1) and position == 1:
                        cash = shares * price * (1.0 - total_cost)
                        if entry_equity > 0:
                            trade_returns.append((cash - entry_equity) / entry_equity)
                        shares = 0.0
                        position = 0

            portfolio_values.append(cash + (shares * price))

        data["Portfolio_Value"] = portfolio_values
        data["Strategy_Return"] = data["Portfolio_Value"].pct_change().fillna(0.0)
        valid_bench = data["Adj Close"].where(data["Adj Close"] > 0).ffill()
        non_na_bench = valid_bench.dropna()
        first_price = float(non_na_bench.iloc[0]) if not non_na_bench.empty else 0.0
        data["Benchmark_Value"] = (
            self.initial_capital * (valid_bench.bfill() / first_price)
            if first_price > 0
            else self.initial_capital
        )

        rolling_max = data["Portfolio_Value"].cummax()
        data["Drawdown_Pct"] = (
            (data["Portfolio_Value"] - rolling_max) / rolling_max.replace(0, np.nan)
        ).fillna(0.0) * 100.0

        open_position = position == 1
        unrealized_trade_return_pct: Optional[float] = None
        if open_position and portfolio_values:
            unrealized_trade_return_pct = (
                ((portfolio_values[-1] - entry_equity) / entry_equity) * 100.0
                if entry_equity > 0
                else 0.0
            )

        metrics = self.calculate_metrics(
            data,
            trade_returns=trade_returns,
            interval=interval,
            ticker=ticker,
            risk_free_rate=risk_free_rate,
            open_position=open_position,
            unrealized_trade_return_pct=unrealized_trade_return_pct,
        )
        if return_curve:
            curve_cols = ["Adj Close", "Portfolio_Value", "Benchmark_Value", "Drawdown_Pct", "Strategy_Return"]
            return metrics, data[curve_cols].copy()
        return metrics

    def calculate_metrics(
        self,
        data: pd.DataFrame,
        trade_returns: List[float] | None = None,
        interval: str = "1d",
        ticker: str = "",
        risk_free_rate: float = 0.0,
        open_position: bool = False,
        unrealized_trade_return_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Computes financial KPIs: Total Return, Benchmark Return, Sharpe Ratio,
        Sortino Ratio, Max Drawdown, Win Rate, Profit Factor, and Closed Trade Count.
        """
        if data is None or data.empty:
            raise ValueError("Cannot compute metrics on an empty DataFrame.")

        final_value = float(data["Portfolio_Value"].iloc[-1])
        total_return = ((final_value - self.initial_capital) / self.initial_capital) * 100.0

        benchmark_final = float(data["Benchmark_Value"].iloc[-1])
        benchmark_return = ((benchmark_final - self.initial_capital) / self.initial_capital) * 100.0

        bars_per_year = get_annualization_factor(interval=interval, ticker=ticker)
        rf_per_bar = risk_free_rate / bars_per_year
        excess_returns = data["Strategy_Return"] - rf_per_bar

        mean_ret = float(np.mean(excess_returns))
        std_ret = float(np.std(excess_returns))
        sharpe_ratio = (mean_ret / std_ret) * np.sqrt(bars_per_year) if std_ret > 0 else 0.0

        downside = excess_returns[excess_returns < 0]
        downside_std = float(np.std(downside)) if len(downside) > 0 else 0.0
        sortino_ratio = (
            (mean_ret / downside_std) * np.sqrt(bars_per_year) if downside_std > 0 else 0.0
        )

        rolling_max = data["Portfolio_Value"].cummax()
        drawdown = (data["Portfolio_Value"] - rolling_max) / rolling_max.replace(0, np.nan)
        max_drawdown = float(drawdown.min()) * 100.0 if drawdown.notna().any() else 0.0

        trades = trade_returns or []
        total_trades = len(trades)
        wins = [r for r in trades if r > 0]
        losses = [r for r in trades if r <= 0]
        win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0

        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = (
            round(gross_profit / gross_loss, 2)
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )

        return {
            "initial_capital": self.initial_capital,
            "final_portfolio_value": round(final_value, 2),
            "strategy_total_return_pct": round(total_return, 2),
            "benchmark_hold_return_pct": round(benchmark_return, 2),
            "sharpe_ratio": round(float(sharpe_ratio), 2),
            "sortino_ratio": round(float(sortino_ratio), 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "total_trades": total_trades,
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": profit_factor,
            "open_position": bool(open_position),
            "unrealized_trade_return_pct": (
                round(float(unrealized_trade_return_pct), 2)
                if open_position and unrealized_trade_return_pct is not None
                else None
            ),
        }

    def run_ema_crossover_baseline(
        self,
        df: pd.DataFrame,
        fast: int = 7,
        slow: int = 21,
        interval: str = "1d",
        ticker: str = "",
    ) -> Dict[str, Any]:
        """Evaluates a simple EMA fast/slow crossover baseline on the exact same cost model."""
        if df is None or df.empty:
            raise ValueError("Cannot run EMA baseline on an empty DataFrame.")
        tmp = df.copy()
        ema_fast = tmp["Adj Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = tmp["Adj Close"].ewm(span=slow, adjust=False).mean()
        tmp["_EMA_Sig"] = np.where(ema_fast > ema_slow, 3, 1)
        return self.run_backtest(
            tmp, signal_column="_EMA_Sig", interval=interval, ticker=ticker
        )


# --- Standalone Verification Block ---
if __name__ == "__main__":
    from src.data.fetcher import MarketDataFetcher
    from src.data.indicators import TechnicalIndicatorEngine
    from src.models.signal_classifier import SignalClassifier

    logger.info("Running out-of-sample backtest verification on BTC-USD...")
    raw_df = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="2y", interval="1d")
    processed_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval="1d", ticker="BTC-USD"
    )

    classifier = SignalClassifier()
    classifier.train(processed_df, ticker="BTC-USD", interval="1d")

    # Evaluate on the strictly out-of-sample last 20% chronological slice using MODEL predictions
    split_idx = int(len(processed_df) * 0.8)
    oos_df = processed_df.iloc[split_idx:].copy()
    oos_df["Signal"] = classifier.predict_series(oos_df)

    backtester = StrategyBacktester()
    results = backtester.run_backtest(
        oos_df, signal_column="Signal", interval="1d", ticker="BTC-USD"
    )

    print("\n--- Financial Strategy Backtester Verification (Out-of-Sample) ---")
    print(f"Initial Capital         : ${results['initial_capital']}")
    print(f"Final Portfolio Value   : ${results['final_portfolio_value']}")
    print(f"Strategy Total Return   : {results['strategy_total_return_pct']}%")
    print(f"Buy-and-Hold Benchmark  : {results['benchmark_hold_return_pct']}%")
    print(f"Annualized Sharpe Ratio : {results['sharpe_ratio']}")
    print(f"Annualized Sortino Ratio: {results['sortino_ratio']}")
    print(f"Maximum Drawdown        : {results['max_drawdown_pct']}%")
    print(f"Closed Trades / WinRate : {results['total_trades']} / {results['win_rate_pct']}%")
    print(f"Profit Factor           : {results['profit_factor']}")
