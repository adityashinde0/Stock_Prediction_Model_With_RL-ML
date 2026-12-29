"""Offline unit & integration tests for M3: Self-Learning Loop, Device/IPO Guards,
News Sentiment Consensus Adjustment, Walk-Forward Aggregation, and Model Benchmark."""

import json
import os
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts import benchmark_models, evaluate_and_update
from src.backtester.walk_forward import (
    WalkForwardValidator,
    aggregate_multi_ticker_walk_forward,
)
from src.config import FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V4
from src.data.indicators import TechnicalIndicatorEngine
from src.models.consensus import apply_news_sentiment_adjustment
from src.models.forecaster import TORCH_AVAILABLE, PriceTrajectoryForecaster
from src.models.rl_agent import DQNTradingAgent
from src.models.self_learning import PredictionEvaluator, SelfLearningPipeline
from src.models.signal_classifier import SignalClassifier
from src.storage.memory_store import MemoryStore


def _make_ohlcv(
    start: str = "2024-01-01",
    periods: int = 320,
    freq: str = "B",
    seed: int = 42,
    shock_at: int | None = None,
    shock_pct: float = -0.10,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=periods, freq=freq)
    rets = rng.normal(0.0006, 0.012, periods)
    if shock_at is not None and 0 <= shock_at < periods:
        rets[shock_at] = shock_pct
    prices = 100.0 * np.cumprod(1.0 + rets)
    prices = np.maximum(prices, 5.0)
    return pd.DataFrame(
        {
            "Open": prices * 0.997,
            "High": prices * 1.012,
            "Low": prices * 0.988,
            "Close": prices,
            "Adj Close": prices,
            "Volume": rng.integers(150_000, 3_000_000, periods),
        },
        index=dates,
    )


def test_forecaster_bday_vs_calendar_stepping_and_short_ipo_fallback(tmp_path):
    """
    Verifies trading-day BDay stepping for equity frames without weekend bars,
    calendar stepping for crypto/weekend frames, device='cuda' CPU fallback,
    and automatic quantile_gb/sklearn routing for short IPOs (25..69 rows).
    """
    # 1. Weekday-only equity frame ending on a Friday
    bday_raw = _make_ohlcv(start="2023-09-01", periods=360, freq="B", seed=7)
    # Trim so last bar is a Friday
    while bday_raw.index[-1].dayofweek != 4:
        bday_raw = bday_raw.iloc[:-1]
    bday_proc = TechnicalIndicatorEngine.add_all_indicators(
        bday_raw, interval="1d", ticker="AAPL", adaptive_warmup=True
    )

    fc = PriceTrajectoryForecaster(
        forecast_horizon=5,
        model_path=tmp_path / "bday_fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
        backend="quantile_gb",
        device="cuda",  # falls back cleanly to cpu when CUDA is unavailable
    )
    fc.train(bday_proc, ticker="AAPL", interval="1d", save=False)
    traj_eq = fc.forecast_trajectory(bday_proc, interval="1d", ticker="AAPL")
    first_fc_eq = pd.Timestamp(traj_eq["forecast_dates"][0])
    # Friday -> Monday (+3 calendar days)
    assert first_fc_eq.dayofweek == 0
    assert (first_fc_eq - bday_proc.index[-1]) == pd.Timedelta(days=3)

    # Explicit business_days=False overrides to calendar days (Friday -> Saturday)
    traj_cal_override = fc.forecast_trajectory(
        bday_proc, interval="1d", ticker="AAPL", business_days=False
    )
    assert (pd.Timestamp(traj_cal_override["forecast_dates"][0]) - bday_proc.index[-1]) == pd.Timedelta(days=1)

    # Crypto ticker preserves calendar day stepping even if index happens to lack weekends
    traj_crypto = fc.forecast_trajectory(bday_proc, interval="1d", ticker="BTC-USD")
    assert (pd.Timestamp(traj_crypto["forecast_dates"][0]) - bday_proc.index[-1]) == pd.Timedelta(days=1)

    # 2. Short-IPO safety: 50 processed rows (< SEQ_LEN + 10) routes to quantile_gb without ValueError
    short_proc_45 = bday_proc.tail(45).copy()
    fc_short_45 = PriceTrajectoryForecaster(
        forecast_horizon=7,
        model_path=tmp_path / "short45_fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
        backend="auto",
        device="cpu",
    )
    m45 = fc_short_45.train(short_proc_45, ticker="NEWIPO", interval="1d", save=False)
    assert m45["backend"] == "quantile_gb"

    # 28 processed rows with horizon=14 -> 14 target rows (< 25) routes to sklearn cleanly
    short_proc_28 = bday_proc.tail(28).copy()
    fc_short_28 = PriceTrajectoryForecaster(
        forecast_horizon=14,
        model_path=tmp_path / "short28_fc.pth",
        feature_schema=FEATURE_SCHEMA_V2,
        backend="auto",
        device="cpu",
    )
    m28 = fc_short_28.train(short_proc_28, ticker="TINYIPO", interval="1d", save=False)
    assert m28["backend"] == "sklearn"

    # 3. 4GB VRAM guards & evaluate_on_df on DL backend (if PyTorch installed)
    if TORCH_AVAILABLE:
        fc_dl = PriceTrajectoryForecaster(
            forecast_horizon=7,
            model_path=tmp_path / "dl_vram.pth",
            feature_schema=FEATURE_SCHEMA_V2,
            backend="dl",
            device="cuda",
        )
        fc_dl.BATCH_SIZE = 128
        fc_dl.HIDDEN_SIZE = 256
        fc_dl.MAX_EPOCHS = 2
        fc_dl.train(bday_proc.iloc[:120], ticker="AAPL", interval="1d", save=False)
        assert fc_dl.metadata["batch_size"] <= 32
        assert fc_dl.metadata["hidden_size"] <= 64
        ev = fc_dl.evaluate_on_df(bday_proc.iloc[120:])
        assert ev["n_samples"] > 0 and ev["rmse"] is not None


def test_rl_agent_device_guard_and_evaluate_on_df(tmp_path):
    """DQNTradingAgent resolves device='cuda' safely on CPU-only host and clamps batch/hidden."""
    raw = _make_ohlcv(periods=280, freq="D", seed=11)
    proc = TechnicalIndicatorEngine.add_all_indicators(raw, interval="1d", ticker="BTC-USD")
    agent = DQNTradingAgent(
        model_path=tmp_path / "rl.pth",
        feature_schema=FEATURE_SCHEMA_V2,
        hidden_dim=256,
        device="cuda",
    )
    assert agent.hidden_dim <= 64
    meta = agent.train(proc.iloc[:60], episodes=2, batch_size=128, ticker="BTC-USD", save=False)
    assert meta["batch_size"] <= 32
    ev = agent.evaluate_on_df(proc.iloc[60:], interval="1d", ticker="BTC-USD")
    assert "sharpe_ratio" in ev and ev["n_eval"] == len(proc) - 60


def test_apply_news_sentiment_adjustment_bounds_and_abstention():
    """Verifies bounded news adjustment (<=8% prob shift, <=±1% drift) and neutral safety."""
    base_sig = {
        "signal_class": 1,
        "signal_label": "SELL",
        "confidence_score": 44.0,
        "class_probabilities": {
            "STRONG SELL": 10.0,
            "SELL": 44.0,
            "NEUTRAL / HOLD": 10.0,
            "BUY": 26.0,
            "STRONG BUY": 10.0,
        },
    }
    base_traj = {
        "last_observed_price": 100.0,
        "forecast_prices": [100.0 + i * 0.1 for i in range(1, 15)],
        "upper_bounds": [102.0 + i * 0.1 for i in range(1, 15)],
        "lower_bounds": [98.0 + i * 0.1 for i in range(1, 15)],
    }

    # Inactive when coverage=0 or |sentiment| < 0.15
    no_op = apply_news_sentiment_adjustment(
        base_sig, base_traj, {"coverage_count": 3, "sentiment_score": 0.10}
    )
    assert no_op["news_adjustment_applied"]["applied"] is False
    assert no_op["signal_res"]["signal_class"] == 1
    assert no_op["trajectory_res"]["forecast_prices"] == base_traj["forecast_prices"]

    # Bullish strong news shifts <= 8% points and <= +1.0% end drift without mutating inputs
    bull = apply_news_sentiment_adjustment(
        base_sig,
        base_traj,
        {"coverage_count": 4, "sentiment_score": 1.0},
        max_prob_shift=0.08,
        max_drift_shift_pct=1.0,
    )
    assert bull["news_adjustment_applied"]["applied"] is True
    assert abs(bull["news_adjustment_applied"]["prob_shift_pct"]) <= 8.0 + 1e-6
    assert bull["news_adjustment_applied"]["drift_shift_pct"] == pytest.approx(1.0)
    assert abs(sum(bull["signal_res"]["class_probabilities"].values()) - 100.0) <= 0.05
    # Verify original dicts untouched
    assert base_sig["class_probabilities"]["SELL"] == 44.0

    orig_end = base_traj["forecast_prices"][-1]
    new_end = bull["trajectory_res"]["forecast_prices"][-1]
    assert new_end == pytest.approx(round(orig_end * 1.01, 2), abs=0.02)

    # Abstained signal (signal_class=2 while argmax != 2) stays NEUTRAL / HOLD
    abstained = dict(base_sig, signal_class=2, signal_label="NEUTRAL / HOLD")
    res_abs = apply_news_sentiment_adjustment(
        abstained, base_traj, {"coverage_count": 5, "sentiment_score": 0.9}
    )
    assert res_abs["signal_res"]["signal_class"] == 2
    assert res_abs["signal_res"]["signal_label"] == "NEUTRAL / HOLD"


def test_classifier_extra_weights_eval_and_walk_forward_aggregation(tmp_path):
    """Verifies extra_sample_weights, evaluate_on_df, short-IPO WF skip, and multi-ticker aggregation."""
    raw = _make_ohlcv(periods=320, freq="B", seed=21)
    proc = TechnicalIndicatorEngine.add_all_indicators(
        raw, interval="1d", ticker="AAPL", adaptive_warmup=True
    )
    extra_w = np.ones(len(proc), dtype=np.float64)
    extra_w[:10] = 1.25

    clf = SignalClassifier(
        model_path=tmp_path / "weighted_clf.pkl",
        feature_schema=FEATURE_SCHEMA_V4,
        labeling_mode="triple_barrier",
        backend="hist_gb",
        calibrate=True,
    )
    clf.train(proc.iloc[:90], forward_periods=5, ticker="AAPL", save=True, extra_sample_weights=extra_w[:90])

    reloaded = SignalClassifier(model_path=tmp_path / "weighted_clf.pkl")
    assert reloaded.load_model() is True
    ev = reloaded.evaluate_on_df(proc.iloc[90:], forward_periods=5, interval="1d", ticker="AAPL")
    assert ev["n_eval"] == len(proc) - 90
    assert "sharpe_ratio" in ev and "oos_balanced_accuracy" in ev

    wf = WalkForwardValidator(
        n_splits=3, feature_schema=FEATURE_SCHEMA_V4, clf_backend="hist_gb", labeling_mode="triple_barrier"
    )
    skipped = wf.run(proc.iloc[:40], ticker="NEWIPO", raise_on_insufficient_rows=False)
    assert skipped["status"] == "skipped_insufficient_rows"
    valid_wf = wf.run(proc, ticker="AAPL", raise_on_insufficient_rows=False)
    assert valid_wf["status"] == "ok"

    agg = aggregate_multi_ticker_walk_forward({"AAPL": valid_wf, "NEWIPO": skipped})
    assert agg["tickers_evaluated"] == ["AAPL"]
    assert agg["skipped_tickers"] == ["NEWIPO"]
    assert agg["mean_sharpe_across_tickers"] == valid_wf["summary"]["mean_sharpe_ratio"]


def test_prediction_evaluator_lifecycle_settlement_and_categorization(tmp_path):
    """Tests PARTIALLY_SETTLED, SETTLED (weekend->Monday), EXPIRED, ERROR, and idempotency."""
    db_path = tmp_path / "eval_test.db"
    market_df = _make_ohlcv(start="2025-01-01", periods=60, freq="B", seed=33, shock_at=10, shock_pct=-0.09)

    class _MockFetcher:
        @staticmethod
        def fetch_full_history(ticker: str, interval: str = "1d", use_disk_cache: bool = True):
            if ticker == "MISSING.NS":
                return pd.DataFrame()
            return market_df

    with MemoryStore(db_path=db_path) as store:
        # 1. Valid prediction anchored on 2025-01-02; signal_target on 2025-01-09, target on Saturday 2025-01-18 -> Monday 2025-01-20
        p1 = store.save_prediction(
            source="ticker",
            ticker="AAPL",
            currency="USD",
            interval="1d",
            anchor_date="2025-01-02T21:00:00Z",
            signal_target_date="2025-01-09T21:00:00Z",
            target_date="2025-01-18T21:00:00Z",
            observed_price=100.0,
            predicted_price=105.0,
            predicted_direction="UP",
            signal_class=4,
            signal_label="STRONG BUY",
            confidence_score=72.0,
            model_version="v4_test",
            feature_schema=FEATURE_SCHEMA_V4,
            predicted_trajectory=[101.0 + i * 0.3 for i in range(14)],
            anomaly_context={"Event_Shock_Score": -3.2},
        )
        # 2. Missing ticker past 30d grace -> EXPIRED
        p2 = store.save_prediction(
            source="chart_image",
            ticker="MISSING.NS",
            currency="INR",
            interval="1d",
            anchor_date="2024-11-01T10:00:00Z",
            signal_target_date="2024-11-08T10:00:00Z",
            target_date="2024-11-20T10:00:00Z",
            observed_price=500.0,
            predicted_price=510.0,
            predicted_direction="UP",
            signal_class=3,
            signal_label="BUY",
            confidence_score=60.0,
            model_version="v4_test",
            feature_schema=FEATURE_SCHEMA_V4,
            predicted_trajectory=[505.0] * 14,
            contaminated=1,
        )
        # 3. Corrupt prediction payload -> ERROR
        p3 = store.save_prediction(
            source="ticker",
            ticker="AAPL",
            interval="1d",
            anchor_date="2025-01-02T21:00:00Z",
            signal_target_date="2025-01-09T21:00:00Z",
            target_date="2025-01-18T21:00:00Z",
            observed_price=-10.0,
            predicted_price=100.0,
            predicted_direction="UP",
            signal_class=3,
            signal_label="BUY",
            confidence_score=55.0,
            model_version="v4_test",
            feature_schema=FEATURE_SCHEMA_V4,
            predicted_trajectory=[100.0] * 14,
        )

        evaluator = PredictionEvaluator(store=store, fetcher=_MockFetcher)

        # Partial settlement as of 2025-01-10 (signal_5bar due, trajectory_14bar not due)
        res1 = evaluator.settle_due_predictions(as_of="2025-01-10T22:00:00Z")
        assert res1["partially_settled"] == 1
        assert res1["expired"] == 1
        assert res1["errors"] == 1
        assert store.get_prediction(p1)["status"] == "PARTIALLY_SETTLED"
        assert store.get_prediction(p2)["status"] == "EXPIRED"
        assert store.get_prediction(p3)["status"] == "ERROR"

        # Full settlement as of 2025-01-25 -> settles trajectory_14bar on Monday 2025-01-20
        res2 = evaluator.settle_due_predictions(as_of="2025-01-25T22:00:00Z")
        assert res2["fully_settled"] == 1
        p1_rec = store.get_prediction(p1)
        assert p1_rec["status"] == "SETTLED"
        assert set(p1_rec["outcomes"].keys()) == {"signal_5bar", "trajectory_14bar"}
        assert p1_rec["outcomes"]["trajectory_14bar"]["actual_date"].startswith("2025-01-20")
        assert p1_rec["outcomes"]["trajectory_14bar"]["error_category"] in {
            "HIT",
            "MAGNITUDE_MISS",
            "SHOCK_REVERSAL",
            "REGIME_SHIFT",
            "DIRECTION_MISS",
        }

        # Idempotent re-run records 0 new outcomes
        res3 = evaluator.settle_due_predictions(as_of="2025-01-25T22:00:00Z")
        assert res3["settled_outcomes"] == 0


def test_self_learning_pipeline_anti_contamination_promotion_and_rollback(tmp_path):
    """
    Verifies:
      - Min settled threshold gating
      - Contaminated misses excluded from upweighting while clean train misses get <= 1.25x
      - Promotion on initial/improving candidate with .sha256 verification
      - Rejection on regression preserving original checkpoints
      - Atomic .bak rollback on swap error
    """
    db_path = tmp_path / "sl.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    raw = _make_ohlcv(start="2023-01-02", periods=320, freq="B", seed=55)

    class _MockFetcher:
        @staticmethod
        def fetch_full_history(ticker: str, interval: str = "1d", use_disk_cache: bool = True):
            return raw

    proc = TechnicalIndicatorEngine.add_all_indicators(raw, interval="1d", ticker="AAPL", adaptive_warmup=True)
    holdout_start = int(len(proc) * 0.8)
    train_anchor_dates = [proc.index[i].strftime("%Y-%m-%dT21:00:00Z") for i in (10, 15, 20, 25, 30)]
    contam_date = proc.index[35].strftime("%Y-%m-%dT21:00:00Z")

    with MemoryStore(db_path=db_path) as store:
        # 1. Insert 2 clean outcomes -> below min_settled=5 -> skipped
        for i in range(2):
            pid = store.save_prediction(
                source="ticker",
                ticker="AAPL",
                interval="1d",
                anchor_date=train_anchor_dates[i],
                signal_target_date=train_anchor_dates[i],
                target_date=train_anchor_dates[i],
                observed_price=100.0,
                predicted_price=105.0,
                predicted_direction="UP",
                signal_class=4,
                signal_label="STRONG BUY",
                confidence_score=70.0,
                model_version="v4",
                feature_schema=FEATURE_SCHEMA_V4,
                predicted_trajectory=[105.0] * 14,
                contaminated=0,
            )
            store.record_outcome(
                pid,
                "signal_5bar",
                {
                    "actual_date": train_anchor_dates[i],
                    "actual_price": 95.0,
                    "actual_return_pct": -5.0,
                    "abs_price_error": 10.0,
                    "pct_price_error": 10.5,
                    "directional_hit": 0,
                    "error_category": "DIRECTION_MISS",
                },
                new_status="SETTLED",
            )

        pipeline = SelfLearningPipeline(store=store, models_dir=models_dir, fetcher=_MockFetcher)
        skip_res = pipeline.run_gated_update(tickers=["AAPL"], min_settled=5, force=False)
        assert skip_res["status"] == "skipped_insufficient_settled"
        assert skip_res["promoted"] is False

        # Add 3 more clean misses + 1 contaminated miss
        for i in range(2, 5):
            pid = store.save_prediction(
                source="ticker",
                ticker="AAPL",
                interval="1d",
                anchor_date=train_anchor_dates[i],
                signal_target_date=train_anchor_dates[i],
                target_date=train_anchor_dates[i],
                observed_price=100.0,
                predicted_price=105.0,
                predicted_direction="UP",
                signal_class=4,
                signal_label="STRONG BUY",
                confidence_score=70.0,
                model_version="v4",
                feature_schema=FEATURE_SCHEMA_V4,
                predicted_trajectory=[105.0] * 14,
                contaminated=0,
            )
            store.record_outcome(
                pid,
                "signal_5bar",
                {
                    "actual_date": train_anchor_dates[i],
                    "actual_price": 95.0,
                    "actual_return_pct": -5.0,
                    "abs_price_error": 10.0,
                    "pct_price_error": 10.5,
                    "directional_hit": 0,
                    "error_category": "DIRECTION_MISS",
                },
                new_status="SETTLED",
            )
        pid_c = store.save_prediction(
            source="chart_image",
            ticker="AAPL",
            interval="1d",
            anchor_date=contam_date,
            signal_target_date=contam_date,
            target_date=contam_date,
            observed_price=100.0,
            predicted_price=105.0,
            predicted_direction="UP",
            signal_class=4,
            signal_label="STRONG BUY",
            confidence_score=70.0,
            model_version="v4",
            feature_schema=FEATURE_SCHEMA_V4,
            predicted_trajectory=[105.0] * 14,
            contaminated=1,
        )
        store.record_outcome(
            pid_c,
            "signal_5bar",
            {
                "actual_date": contam_date,
                "actual_price": 90.0,
                "actual_return_pct": -10.0,
                "abs_price_error": 15.0,
                "pct_price_error": 16.6,
                "directional_hit": 0,
                "error_category": "DIRECTION_MISS",
            },
            new_status="SETTLED",
        )

        # Verify anti-contamination weight builder
        train_slice = proc.iloc[:holdout_start]
        all_outcomes = store.get_settled_outcomes(non_contaminated_only=False)
        weights, matched = pipeline._build_train_error_weights(
            train_slice, ticker="AAPL", settled_outcomes=all_outcomes
        )
        assert matched == 5  # contaminated row excluded!
        assert weights[35] == 1.0
        assert np.max(weights) <= 1.25

        # 2. Initial promotion when no baseline exists yet
        with patch.object(PriceTrajectoryForecaster, "MAX_EPOCHS", 2):
            prom_res = pipeline.run_gated_update(
                tickers=["AAPL"], min_settled=5, device="cpu", wf_folds=2
            )
        assert prom_res["promoted"] is True
        assert (models_dir / "signal_classifier.pkl").is_file()
        assert (models_dir / "signal_classifier.pkl.sha256").is_file()
        assert (models_dir / "training_metrics.json").is_file()

        orig_clf_bytes = (models_dir / "signal_classifier.pkl").read_bytes()

        # 3. Regression rejection: force candidate evaluate_on_df worse -> rejected, checkpoints preserved
        orig_eval = SignalClassifier.evaluate_on_df

        def _fake_eval(self_clf, test_df, **kwargs):
            if ".staging" in str(self_clf.model_path):
                return {
                    "n_eval": len(test_df),
                    "n_labeled": len(test_df),
                    "oos_accuracy": 0.1,
                    "oos_balanced_accuracy": 0.1,
                    "directional_hit_rate_pct": 10.0,
                    "sharpe_ratio": -5.0,
                    "strategy_total_return_pct": -50.0,
                    "max_drawdown_pct": -50.0,
                    "profit_factor": 0.1,
                }
            return orig_eval(self_clf, test_df, **kwargs)

        with patch.object(SignalClassifier, "evaluate_on_df", _fake_eval), patch.object(
            PriceTrajectoryForecaster, "MAX_EPOCHS", 2
        ):
            rej_res = pipeline.run_gated_update(
                tickers=["AAPL"], min_settled=5, force=True, device="cpu", wf_folds=2
            )
        assert rej_res["promoted"] is False
        assert rej_res["status"] == "rejected_regression"
        assert (models_dir / "signal_classifier.pkl").read_bytes() == orig_clf_bytes

        # 4. Atomic .bak rollback when os.replace fails mid-swap
        call_count = {"n": 0}
        real_replace = os.replace

        def _flaky_replace(src, dst):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise OSError("Simulated disk failure mid-swap")
            return real_replace(src, dst)

        with patch("src.models.self_learning.os.replace", side_effect=_flaky_replace), patch.object(
            PriceTrajectoryForecaster, "MAX_EPOCHS", 2
        ):
            rb_res = pipeline.run_gated_update(
                tickers=["AAPL"], min_settled=5, force=True, device="cpu", wf_folds=2
            )
        assert rb_res["promoted"] is False
        assert rb_res["details"]["rollback_triggered"] is True
        assert (models_dir / "signal_classifier.pkl").read_bytes() == orig_clf_bytes


def test_evaluate_and_update_cli_and_benchmark_dry_run_and_gpu_gate(tmp_path):
    """Tests evaluate_and_update.py CLI, benchmark_models.py --dry-run, and GPU gate logic."""
    # 1. GPU decision gate unit checks
    cpu = {"hist_gb": {"mean_sharpe_across_tickers": 0.80, "mean_directional_hit_rate_pct": 52.0}}
    neural_fail_hit = {
        "gru": {"mean_sharpe_across_tickers": 1.10, "mean_directional_hit_rate_pct": 53.0}
    }
    g1 = benchmark_models.evaluate_gpu_decision_gate(cpu, neural_fail_hit)
    assert g1["gpu_gate_passed"] is False
    assert g1["decision"] == "KEEP_CPU_ONLY"

    neural_pass = {
        "gru": {"mean_sharpe_across_tickers": 1.00, "mean_directional_hit_rate_pct": 55.0}
    }
    g2 = benchmark_models.evaluate_gpu_decision_gate(cpu, neural_pass)
    assert g2["gpu_gate_passed"] is True
    assert g2["decision"] == "USE_GPU_NEURAL"

    # 2. benchmark_models.py --dry-run produces valid JSON report
    bench_out = tmp_path / "bench_report.json"
    report = benchmark_models.main(
        [
            "--dry-run",
            "--tickers",
            "BTC-USD,AAPL",
            "--folds",
            "2",
            "--device",
            "cpu",
            "--output",
            str(bench_out),
        ]
    )
    assert bench_out.is_file()
    parsed = json.loads(bench_out.read_text(encoding="utf-8"))
    assert "parity_run" in parsed and "multi_market_suite" in parsed
    assert parsed["multi_market_suite"]["gpu_decision_gate"]["decision"] in {
        "KEEP_CPU_ONLY",
        "USE_GPU_NEURAL",
    }
    assert "hist_gb" in report["multi_market_suite"]["cpu_tabular"]

    # 3. evaluate_and_update.py CLI offline check
    db_path = tmp_path / "cli_eval.db"
    cli_models = tmp_path / "cli_models"
    cli_json = tmp_path / "cli_out.json"
    raw = _make_ohlcv(start="2024-01-01", periods=280, freq="B", seed=77)
    with patch.object(evaluate_and_update.MarketDataFetcher, "fetch_full_history", return_value=raw):
        out = evaluate_and_update.main(
            [
                "--db",
                str(db_path),
                "--models-dir",
                str(cli_models),
                "--min-settled",
                "5",
                "--json-out",
                str(cli_json),
            ]
        )
    assert cli_json.is_file()
    assert out["update"]["status"] == "skipped_insufficient_settled"


def test_default_forecaster_loads_dl_forecaster_pkl_with_sha256_fail_closed(tmp_path, monkeypatch):
    """
    Verifies PriceTrajectoryForecaster(model_path=None) loads dl_forecaster.pkl
    written by train.py (model_path=MODELS_DIR / 'dl_forecaster.pth', backend='quantile_gb')
    and still fails closed when SHA-256 verification fails.
    """
    import src.models.forecaster as fc_mod

    raw = _make_ohlcv(start="2024-01-01", periods=280, freq="B", seed=91)
    proc = TechnicalIndicatorEngine.add_all_indicators(
        raw, interval="1d", ticker="AAPL", adaptive_warmup=True
    )

    saved_fc = PriceTrajectoryForecaster(
        forecast_horizon=7,
        model_path=tmp_path / "dl_forecaster.pth",
        feature_schema=FEATURE_SCHEMA_V4,
        backend="quantile_gb",
    )
    saved_fc.train(proc, ticker="AAPL", interval="1d", save=True)
    assert (tmp_path / "dl_forecaster.pkl").is_file()
    assert (tmp_path / "dl_forecaster.pkl.sha256").is_file()

    monkeypatch.setattr(fc_mod, "MODELS_DIR", tmp_path)
    default_fc = PriceTrajectoryForecaster()
    assert default_fc.load_model() is True
    assert default_fc._backend == "quantile_gb"
    assert default_fc.feature_schema == FEATURE_SCHEMA_V4

    # Tampering dl_forecaster.pkl.sha256 must fail closed
    (tmp_path / "dl_forecaster.pkl.sha256").write_text(("0" * 64) + "  dl_forecaster.pkl\n", encoding="utf-8")
    assert PriceTrajectoryForecaster().load_model() is False

    # Tampering price_forecaster.pkl.sha256 when it exists must fail closed without bypassing to dl_forecaster.pkl
    (tmp_path / "price_forecaster.pkl").write_bytes(b"corrupt")
    (tmp_path / "price_forecaster.pkl.sha256").write_text(("f" * 64) + "  price_forecaster.pkl\n", encoding="utf-8")
    assert PriceTrajectoryForecaster().load_model() is False

