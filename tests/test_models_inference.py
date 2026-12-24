"""Unit tests for SignalClassifier and PriceTrajectoryForecaster (isolated via tmp_path)."""

import numpy as np
import pandas as pd
import pytest

from src.config import SIGNAL_LABELS
from src.data.indicators import TechnicalIndicatorEngine
from src.models.forecaster import TORCH_AVAILABLE, PriceTrajectoryForecaster
from src.models.signal_classifier import SignalClassifier


@pytest.fixture
def engineered_data(mock_ohlcv_dataframe):
    return TechnicalIndicatorEngine.add_all_indicators(
        mock_ohlcv_dataframe, interval="1d", ticker="AAPL"
    )


def test_signal_classifier_probability_bounds_and_isolation(engineered_data, tmp_path):
    """Verifies probability normalization, class alignment, and temp checkpoint persistence."""
    model_path = tmp_path / "signal_classifier.pkl"
    classifier = SignalClassifier(model_path=model_path)
    metrics = classifier.train(engineered_data, ticker="AAPL", interval="1d")

    assert model_path.exists()
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["metadata"]["trained_ticker"] == "AAPL"
    assert "quantiles" in metrics["metadata"]

    reloaded = SignalClassifier(model_path=model_path)
    assert reloaded.load_model()

    result = reloaded.predict_signal(engineered_data)
    assert 0 <= result["signal_class"] <= 4
    assert 0.0 <= result["confidence_score"] <= 100.0
    assert set(result["class_probabilities"].keys()) == set(SIGNAL_LABELS.values())
    assert abs(sum(result["class_probabilities"].values()) - 100.0) < 0.5

    series = reloaded.predict_series(engineered_data)
    assert len(series) == len(engineered_data)
    assert series.index.equals(engineered_data.index)


def test_signal_classifier_handles_missing_classes(engineered_data, tmp_path):
    """Missing target classes (constant returns) should still map probabilities safely."""
    flat = engineered_data.copy()
    flat["Adj Close"] = 100.0
    clf = SignalClassifier(model_path=tmp_path / "flat_clf.pkl")
    clf.train(flat, save=False)
    res = clf.predict_signal(flat)
    assert set(res["class_probabilities"].keys()) == set(SIGNAL_LABELS.values())
    assert 0 <= res["signal_class"] <= 4


def test_trajectory_forecaster_horizon_dates_and_bounds(engineered_data, tmp_path):
    """Ensures forecast uses real data timestamps, horizon integrity, and isolated save path."""
    horizon = 14
    model_path = tmp_path / "dl_forecaster.pth"
    forecaster = PriceTrajectoryForecaster(forecast_horizon=horizon, model_path=model_path)
    forecaster.MAX_EPOCHS = 3  # keep CI fast while testing full training + checkpoint path
    forecaster.train(engineered_data, ticker="AAPL", interval="1d")

    if TORCH_AVAILABLE:
        assert model_path.exists()
        assert forecaster._backend == "dl"
    else:
        assert forecaster.sklearn_path.exists()

    reloaded = PriceTrajectoryForecaster(forecast_horizon=horizon, model_path=model_path)
    assert reloaded.load_model()

    forecast = reloaded.forecast_trajectory(engineered_data, interval="1d")
    assert len(forecast["forecast_dates"]) == horizon
    assert len(forecast["forecast_prices"]) == horizon
    assert len(forecast["upper_bounds"]) == horizon
    assert len(forecast["lower_bounds"]) == horizon
    assert all(u >= p for u, p in zip(forecast["upper_bounds"], forecast["forecast_prices"]))
    assert all(lo <= p for lo, p in zip(forecast["lower_bounds"], forecast["forecast_prices"]))

    # Forecast must start right after the last ACTUAL data timestamp (not today's wall clock)
    last_actual = engineered_data.index[-1]
    first_fc = pd.Timestamp(forecast["forecast_dates"][0])
    assert (first_fc - last_actual) == pd.Timedelta(days=1)


def test_forecaster_infers_intraday_step_interval():
    """Median time delta preserves 15-minute spacing for intraday charts."""
    idx = pd.date_range("2025-05-01 09:30", periods=10, freq="15min")
    delta = PriceTrajectoryForecaster._infer_time_delta(idx, interval="15m")
    assert delta == pd.Timedelta(minutes=15)


def test_forecaster_scaler_fitted_on_train_split_only(engineered_data, tmp_path):
    """Confirms StandardScaler mean matches training split, not full dataset."""
    if not TORCH_AVAILABLE:
        pytest.skip("PyTorch not installed")

    poisoned = engineered_data.copy()
    poisoned.iloc[-5:, poisoned.columns.get_loc("OBV")] = 1e15

    fc = PriceTrajectoryForecaster(forecast_horizon=14, model_path=tmp_path / "leak.pth")
    fc.MAX_EPOCHS = 2
    fc.train(poisoned, save=False)

    obv_idx = fc.feature_cols.index("OBV")
    assert np.isfinite(fc.scaler.mean_[obv_idx])
    assert abs(fc.scaler.mean_[obv_idx]) < 1e12


def test_forecaster_conformal_calibration_and_v2_weights_only_load(engineered_data, tmp_path):
    """New v2_stationary checkpoints load cleanly with weights_only=True and conformal scale."""
    from src.config import FEATURE_SCHEMA_V2
    from src.models.forecaster import compute_conformal_quantile

    scale = compute_conformal_quantile(
        y_true=np.array([[0.05, -0.04], [0.02, 0.01]]),
        y_pred_mean=np.zeros((2, 2)),
        y_pred_std=np.full((2, 2), 0.01),
        alpha=0.20,
        min_scale=1.5,
    )
    assert scale >= 1.5

    if not TORCH_AVAILABLE:
        pytest.skip("PyTorch not installed")

    import torch

    model_path = tmp_path / "v2_fc.pth"
    fc = PriceTrajectoryForecaster(
        forecast_horizon=14, model_path=model_path, feature_schema=FEATURE_SCHEMA_V2
    )
    fc.MAX_EPOCHS = 2
    metrics = fc.train(engineered_data, ticker="AAPL", interval="1d", save=True)
    assert "conformal_scale" in metrics

    # Confirm strict weights_only=True succeeds (no pickled sklearn object inside)
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    assert "scaler_stats" in payload
    assert payload["metadata"]["feature_schema"] == FEATURE_SCHEMA_V2

    reloaded = PriceTrajectoryForecaster(forecast_horizon=14, model_path=model_path)
    assert reloaded.load_model()
    assert reloaded.feature_schema == FEATURE_SCHEMA_V2


def test_forecaster_sklearn_fallback_roundtrip(engineered_data, tmp_path):
    """Exercises the MultiOutputRegressor fallback train, save, load, and forecast path."""
    model_path = tmp_path / "sk_fc.pth"
    fc = PriceTrajectoryForecaster(forecast_horizon=7, model_path=model_path)
    metrics = fc._train_sklearn_fallback(engineered_data, ticker="AAPL", interval="1d", save=True)
    assert metrics["backend"] == "sklearn"
    assert fc.sklearn_path.exists()

    reloaded = PriceTrajectoryForecaster(forecast_horizon=7, model_path=model_path)
    assert reloaded.load_model()
    assert reloaded._backend == "sklearn"
    traj = reloaded.forecast_trajectory(engineered_data, interval="1d")
    assert len(traj["forecast_prices"]) == 7


def test_empty_df_and_short_sklearn_fallback_guards(engineered_data, tmp_path):
    """Empty/None DataFrames and <2 post-target rows raise ValueError cleanly."""
    clf = SignalClassifier(model_path=tmp_path / "clf.pkl")
    fc = PriceTrajectoryForecaster(forecast_horizon=14, model_path=tmp_path / "fc.pth")

    for bad_df in (None, pd.DataFrame()):
        with pytest.raises(ValueError, match="empty"):
            clf.train(bad_df)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            clf.predict_signal(bad_df)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            clf.predict_series(bad_df)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            fc.train(bad_df)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            fc._train_sklearn_fallback(bad_df)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            fc.forecast_trajectory(bad_df)  # type: ignore[arg-type]

    # With horizon=14, 15 rows leaves only 1 row after create_multi_step_targets() (< 2)
    with pytest.raises(ValueError, match="Too few rows"):
        fc._train_sklearn_fallback(engineered_data.iloc[:15].copy(), save=False)

    # Missing feature columns and <20 labeled rows in SignalClassifier.train
    with pytest.raises(ValueError, match="Missing required feature columns"):
        clf.train(engineered_data.drop(columns=[clf.feature_cols[0]]), save=False)
    with pytest.raises(ValueError, match="Too few labeled rows"):
        clf.train(engineered_data.iloc[:20].copy(), forward_periods=5, save=False)

    labeled = clf.create_target_labels(engineered_data, forward_periods=5)
    assert "Target" in labeled.columns and set(labeled["Target"].unique()).issubset({0, 1, 2, 3, 4})


def test_emergency_autotrain_does_not_write_to_disk(engineered_data, tmp_path):
    """Emergency auto-train in predict_signal, predict_series, and forecast_trajectory uses save=False."""
    clf_path = tmp_path / "missing_clf.pkl"
    clf1 = SignalClassifier(model_path=clf_path)
    sig = clf1.predict_signal(engineered_data)
    assert 0 <= sig["signal_class"] <= 4
    assert not clf_path.exists()
    assert not (tmp_path / "missing_clf.pkl.sha256").exists()

    clf2 = SignalClassifier(model_path=clf_path)
    series = clf2.predict_series(engineered_data)
    assert len(series) == len(engineered_data)
    assert not clf_path.exists()

    fc_path = tmp_path / "missing_fc.pth"
    fc = PriceTrajectoryForecaster(forecast_horizon=7, model_path=fc_path)
    fc.MAX_EPOCHS = 2
    traj = fc.forecast_trajectory(engineered_data, interval="1d")
    assert len(traj["forecast_prices"]) == 7
    assert not fc_path.exists()
    assert not fc.sklearn_path.exists()
    assert not (tmp_path / "missing_fc.pth.sha256").exists()


def test_sha256_sidecars_fail_closed_and_legacy_load(engineered_data, tmp_path, caplog):
    """Validates .sha256 generation, fail-closed tamper rejection, and legacy no-sidecar load."""
    import re

    hex_line_re = re.compile(r"^[0-9a-f]{64}  .+\n$")

    # 1. SignalClassifier pickle + .sha256
    clf_path = tmp_path / "clf.pkl"
    clf = SignalClassifier(model_path=clf_path)
    clf.train(engineered_data, save=True)
    clf_sha = tmp_path / "clf.pkl.sha256"
    assert clf_sha.exists()
    assert hex_line_re.match(clf_sha.read_text(encoding="utf-8"))

    # Malformed sidecar -> fail closed
    orig_sha = clf_sha.read_text(encoding="utf-8")
    clf_sha.write_text("not-a-valid-sha256\n", encoding="utf-8")
    assert SignalClassifier(model_path=clf_path).load_model() is False

    # Tampered digest -> fail closed
    clf_sha.write_text(("0" * 64) + "  clf.pkl\n", encoding="utf-8")
    assert SignalClassifier(model_path=clf_path).load_model() is False

    # Tampered artifact bytes -> fail closed
    clf_sha.write_text(orig_sha, encoding="utf-8")
    raw_clf_bytes = clf_path.read_bytes()
    clf_path.write_bytes(raw_clf_bytes + b"tampered")
    assert SignalClassifier(model_path=clf_path).load_model() is False

    # Restore valid bytes and remove sidecar -> legacy load succeeds with warning
    clf_path.write_bytes(raw_clf_bytes)
    clf_sha.unlink()
    with caplog.at_level("WARNING"):
        assert SignalClassifier(model_path=clf_path).load_model() is True
    assert "No SHA-256 sidecar" in caplog.text

    # 2. PriceTrajectoryForecaster sklearn + .sha256
    sk_pth = tmp_path / "sk_only.pth"
    fc_sk = PriceTrajectoryForecaster(forecast_horizon=7, model_path=sk_pth)
    fc_sk._train_sklearn_fallback(engineered_data, save=True)
    sk_sha = tmp_path / "sk_only.pkl.sha256"
    assert sk_sha.exists()
    assert hex_line_re.match(sk_sha.read_text(encoding="utf-8"))

    sk_sha.write_text(("f" * 64) + "  sk_only.pkl\n", encoding="utf-8")
    assert PriceTrajectoryForecaster(forecast_horizon=7, model_path=sk_pth).load_model() is False

    # 3. PriceTrajectoryForecaster DL + .sha256 + legacy weights_only=False fallback
    if TORCH_AVAILABLE:
        import torch

        dl_path = tmp_path / "dl.pth"
        fc_dl = PriceTrajectoryForecaster(forecast_horizon=7, model_path=dl_path)
        fc_dl.MAX_EPOCHS = 2
        fc_dl.train(engineered_data, save=True)
        dl_sha = tmp_path / "dl.pth.sha256"
        assert dl_sha.exists()
        assert hex_line_re.match(dl_sha.read_text(encoding="utf-8"))

        dl_sha.write_text("bad\n", encoding="utf-8")
        assert PriceTrajectoryForecaster(forecast_horizon=7, model_path=dl_path).load_model() is False

        # Legacy checkpoint with pickled StandardScaler triggers weights_only=False fallback warning
        dl_sha.unlink()
        payload = torch.load(dl_path, map_location="cpu", weights_only=True)
        payload.pop("scaler_stats")
        payload["scaler"] = fc_dl.scaler
        torch.save(payload, dl_path)
        caplog.clear()
        with caplog.at_level("WARNING"):
            reloaded = PriceTrajectoryForecaster(forecast_horizon=7, model_path=dl_path)
            assert reloaded.load_model() is True
        assert "weights_only=False" in caplog.text


def test_warn_and_adopt_v1_schema_contract(engineered_data, tmp_path, caplog):
    """v2_stationary instances loading v1_raw checkpoints log a warning and adopt v1_raw."""
    from src.config import FEATURE_COLS, FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2

    clf_path = tmp_path / "v1_clf.pkl"
    clf_v1 = SignalClassifier(model_path=clf_path, feature_schema=FEATURE_SCHEMA_V1)
    clf_v1.train(engineered_data, save=True)

    clf_v2 = SignalClassifier(model_path=clf_path, feature_schema=FEATURE_SCHEMA_V2)
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert clf_v2.load_model() is True
    assert clf_v2.feature_schema == FEATURE_SCHEMA_V1
    assert clf_v2.feature_cols == FEATURE_COLS
    assert "adopting checkpoint schema" in caplog.text

    # Forecaster sklearn warn-and-adopt
    sk_path = tmp_path / "v1_sk.pth"
    fc_sk_v1 = PriceTrajectoryForecaster(
        forecast_horizon=7, model_path=sk_path, feature_schema=FEATURE_SCHEMA_V1
    )
    fc_sk_v1._train_sklearn_fallback(engineered_data, save=True)
    fc_sk_v2 = PriceTrajectoryForecaster(
        forecast_horizon=7, model_path=sk_path, feature_schema=FEATURE_SCHEMA_V2
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert fc_sk_v2.load_model() is True
    assert fc_sk_v2.feature_schema == FEATURE_SCHEMA_V1
    assert fc_sk_v2.feature_cols == FEATURE_COLS
    assert "adopting checkpoint schema" in caplog.text

    if TORCH_AVAILABLE:
        dl_path = tmp_path / "v1_dl.pth"
        fc_dl_v1 = PriceTrajectoryForecaster(
            forecast_horizon=7, model_path=dl_path, feature_schema=FEATURE_SCHEMA_V1
        )
        fc_dl_v1.MAX_EPOCHS = 2
        fc_dl_v1.train(engineered_data, save=True)

        fc_dl_v2 = PriceTrajectoryForecaster(
            forecast_horizon=7, model_path=dl_path, feature_schema=FEATURE_SCHEMA_V2
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert fc_dl_v2.load_model() is True
        assert fc_dl_v2.feature_schema == FEATURE_SCHEMA_V1
        assert fc_dl_v2.feature_cols == FEATURE_COLS
        assert "adopting checkpoint schema" in caplog.text


def test_forecaster_sub10_four_decimal_precision_and_date_fallbacks(mock_ohlcv_dataframe, tmp_path):
    """Sub-$10 prices preserve 4 decimal places; Date-column, no-index, and short-window DL pads work."""
    fx_raw = mock_ohlcv_dataframe.copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        fx_raw[col] = fx_raw[col] / 100.0 + 0.00123
    fx_eng = TechnicalIndicatorEngine.add_all_indicators(fx_raw, interval="1d", ticker="EURUSD=X")

    fc = PriceTrajectoryForecaster(forecast_horizon=7, model_path=tmp_path / "fx.pth")
    fc.MAX_EPOCHS = 2
    fc.train(fx_eng, ticker="EURUSD=X", interval="1d", save=False)

    traj = fc.forecast_trajectory(fx_eng, interval="1d")
    expected_last = round(float(fx_eng["Adj Close"].iloc[-1]), 4)
    assert traj["last_observed_price"] == expected_last
    # Check 4-decimal rounding (at least some predicted/bound values differ from 2-decimal rounding)
    all_vals = traj["forecast_prices"] + traj["upper_bounds"] + traj["lower_bounds"]
    assert any(round(v, 2) != v for v in all_vals)

    # Short window (< SEQ_LEN) + 'Date' column fallback
    with_date = fx_eng.iloc[-25:].reset_index().rename(columns={"index": "Date"})
    traj_date = fc.forecast_trajectory(with_date, interval="1d")
    assert len(traj_date["historical_dates"]) == 25
    assert len(traj_date["forecast_dates"]) == 7

    # No DatetimeIndex and no 'Date' column -> synthesized timestamps
    no_date = fx_eng.iloc[-25:].reset_index(drop=True)
    traj_nodate = fc.forecast_trajectory(no_date, interval="1d")
    assert len(traj_nodate["historical_dates"]) == 25
    assert len(traj_nodate["forecast_dates"]) == 7


def test_train_cli_end_to_end_and_json_sanitization(mock_ohlcv_dataframe, tmp_path, monkeypatch):
    """Offline end-to-end scripts/train.py CLI main() writes checkpoints, sha256 sidecars, and strict JSON."""
    import json
    from unittest.mock import patch

    from scripts import train as train_cli
    from src.config import FEATURE_SCHEMA_V2

    # Verify _sanitize_json converts numpy scalars and non-finite floats cleanly
    sanitized = train_cli._sanitize_json(
        {
            "pf": float("inf"),
            "nan_val": float("nan"),
            "np_float": np.float64(1.25),
            "nested": [float("-inf"), np.int64(3)],
        }
    )
    assert sanitized == {"pf": None, "nan_val": None, "np_float": 1.25, "nested": [None, 3]}
    json.dumps(sanitized, allow_nan=False)

    monkeypatch.setattr(PriceTrajectoryForecaster, "MAX_EPOCHS", 2)
    out_dir = tmp_path / "trained_out"

    with patch("scripts.train.MarketDataFetcher.fetch_data", return_value=mock_ohlcv_dataframe), patch(
        "sys.argv",
        [
            "train.py",
            "--ticker",
            "BTC-USD",
            "--period",
            "2y",
            "--interval",
            "1d",
            "--schema",
            FEATURE_SCHEMA_V2,
            "--folds",
            "2",
            "--output-dir",
            str(out_dir),
        ],
    ):
        train_cli.main()

    clf_pkl = out_dir / "signal_classifier.pkl"
    clf_sha = out_dir / "signal_classifier.pkl.sha256"
    metrics_json = out_dir / "training_metrics.json"
    assert clf_pkl.exists()
    assert clf_sha.exists()
    assert metrics_json.exists()

    if TORCH_AVAILABLE:
        import torch

        fc_pth = out_dir / "dl_forecaster.pth"
        fc_sha = out_dir / "dl_forecaster.pth.sha256"
        assert fc_pth.exists()
        assert fc_sha.exists()
        payload = torch.load(fc_pth, map_location="cpu", weights_only=True)
        assert payload["metadata"]["feature_schema"] == FEATURE_SCHEMA_V2
    else:
        assert (out_dir / "dl_forecaster.pkl").exists()
        assert (out_dir / "dl_forecaster.pkl.sha256").exists()

    report = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert "trained_at" in report and "T" in report["trained_at"]
    assert report["feature_schema"] == FEATURE_SCHEMA_V2
    assert report["walk_forward"]["n_splits"] == 2
