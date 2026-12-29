"""Unit tests for the ChartOCREngine and honest fallback backend."""

from unittest.mock import patch

import numpy as np
import pytest

from src.vision.ocr_engine import ChartOCREngine


@pytest.fixture
def ocr_engine_cpu():
    """Creates a ChartOCREngine without downloading EasyOCR weights during unit tests."""
    engine = ChartOCREngine(languages=["en"], gpu=False, auto_init=False)
    engine.use_easyocr = False
    return engine


def test_ticker_normalization_and_stopword_filtering(ocr_engine_cpu):
    """Verifies symbol normalization across crypto, stock, forex, commodities, and UI noise."""
    test_cases = [
        (["BTCUSD", "1D", "BITSTAMP", "64491.00"], "BTC-USD"),
        (["AAPL", "1H", "NASDAQ", "210.50"], "AAPL"),
        (["EURUSD", "15M", "FXCM", "1.0850"], "EURUSD=X"),
        (["XAU/USD", "1H", "2350.50"], "GC=F"),
        (["GOLD", "1D", "TVC", "O5,176.150", "C5,077.940"], "GC=F"),
        (["USOIL", "1D", "TVC", "C77.99"], "CL=F"),
        (["IBM", "1D", "NYSE", "Alert", "Replay", "Save", "C233.03"], "IBM"),
    ]
    for raw_tokens, expected_ticker in test_cases:
        ticker, conf = ocr_engine_cpu.parse_ticker(raw_tokens)
        assert ticker == expected_ticker
        assert conf >= 0.75


def test_ticker_ignores_toolbar_and_substring_collisions(ocr_engine_cpu):
    """Toolbar words (OPEN, SAVE, ALERT) and substrings (ETH inside METHOD) must not trigger."""
    ticker_open, conf_open = ocr_engine_cpu.parse_ticker(
        ["OPEN", "HIGH", "LOW", "CLOSE", "SAVE", "ALERT", "TRADE", "PUBLISH"]
    )
    assert conf_open == 0.0
    assert ticker_open == "BTC-USD"  # default fallback with 0.0 confidence

    ticker_sub, conf_sub = ocr_engine_cpu.parse_ticker(["METHOD", "WEATHER", "1D"])
    assert ticker_sub != "ETH-USD"
    assert conf_sub == 0.0


def test_price_extraction_prefers_ohlc_close_and_skips_volume_and_years(ocr_engine_cpu):
    """Ensures OHLC C-price wins and volume/dates/years are ignored."""
    assert ocr_engine_cpu.parse_price(["NVDA", "O221.53", "H223.63", "L217.31", "C218.11"])[0] == 218.11
    assert ocr_engine_cpu.parse_price(["GOLD", "O5,176.150", "C5,077.940"])[0] == 5077.94
    assert ocr_engine_cpu.parse_price(["BITCOIN", "64,491.50", "VOL", "100M"])[0] == 64491.50
    assert ocr_engine_cpu.parse_price(["BITCOIN", "64491.50", "VOL", "100M"])[0] == 64491.50
    assert ocr_engine_cpu.parse_price(["AAPL", "1D", "210.50", "Vol", "1500000"])[0] == 210.50
    assert ocr_engine_cpu.parse_price(["AAPL", "2026-08-06", "210.50"])[0] == 210.50


def test_timeframe_distinguishes_minute_vs_month(ocr_engine_cpu):
    """Lowercase '1m' is 1 minute; uppercase '1M' is 1 month on TradingView."""
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1m", "210.50"])[0] == "1m"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1M", "210.50"])[0] == "1mo"
    assert ocr_engine_cpu.parse_timeframe(["BTCUSD", "15m", "64000"])[0] == "15m"
    assert ocr_engine_cpu.parse_timeframe(["BTCUSD", "1D", "64000"])[0] == "1d"


def test_preprocess_crops_out_right_watchlist_and_converts_rgb(ocr_engine_cpu):
    """Desktop TradingView screenshots should exclude the right-hand watchlist sidebar."""
    desktop_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    desktop_img[:, :, 0] = 255  # R channel in RGB
    _, crop = ocr_engine_cpu.preprocess_image(desktop_img, input_is_rgb=True)

    assert crop.shape[0] == int(1080 * 0.18)
    assert crop.shape[1] == int(1920 * 0.72)
    # After RGB->BGR conversion, original R=255 lands in channel 2
    assert crop[0, 0, 2] == 255
    assert crop[0, 0, 0] == 0


def test_fallback_engine_is_honest_when_ocr_unavailable(ocr_engine_cpu):
    """When EasyOCR is unavailable, fallback must report empty tokens and 0 confidence."""
    mock_image = np.ones((100, 500, 3), dtype=np.uint8) * 255
    with patch.object(ocr_engine_cpu, "use_easyocr", False):
        metadata = ocr_engine_cpu.extract_metadata(mock_image)
        assert metadata["fallback_used"] is True
        assert metadata["raw_text"] == []
        assert metadata["observed_price"] is None
        assert metadata["confidence_score"] == 0.0


def test_extract_metadata_with_mocked_easyocr_reader(ocr_engine_cpu):
    """Tests full extract_metadata parsing flow with a mocked EasyOCR reader."""

    class FakeReader:
        def readtext(self, crop):
            _ = crop
            return [
                (None, "NVDA", 0.99),
                (None, "1D", 0.98),
                (None, "NASDAQ", 0.97),
                (None, "O221.53", 0.95),
                (None, "C218.11", 0.96),
            ]

    ocr_engine_cpu.reader = FakeReader()
    ocr_engine_cpu.use_easyocr = True
    ocr_engine_cpu._initialized = True
    img = np.ones((800, 1200, 3), dtype=np.uint8) * 255

    meta = ocr_engine_cpu.extract_metadata(img, input_is_rgb=True)
    assert meta["fallback_used"] is False
    assert meta["ticker"] == "NVDA"
    assert meta["timeframe"] == "1d"
    assert meta["observed_price"] == 218.11
    assert meta["confidence_score"] >= 0.85


def test_init_reader_gpu_to_cpu_to_disabled_fallback():
    """Verifies graceful GPU -> CPU -> disabled initialization fallback without downloads."""
    with patch("src.vision.ocr_engine.EASYOCR_AVAILABLE", True), patch(
        "src.vision.ocr_engine.easyocr.Reader", side_effect=[RuntimeError("no gpu"), object()]
    ) as mock_reader:
        eng = ChartOCREngine(gpu=True, auto_init=True)
        assert eng.use_easyocr is True
        assert mock_reader.call_count == 2

    with patch("src.vision.ocr_engine.EASYOCR_AVAILABLE", True), patch(
        "src.vision.ocr_engine.easyocr.Reader", side_effect=RuntimeError("blocked")
    ):
        eng2 = ChartOCREngine(gpu=True, auto_init=True)
        assert eng2.use_easyocr is False
        assert eng2.reader is None


def test_preprocess_invalid_inputs_and_integer_price_fallback(ocr_engine_cpu, tmp_path):
    with pytest.raises(FileNotFoundError):
        ocr_engine_cpu.preprocess_image(tmp_path / "does_not_exist.png")
    with pytest.raises(ValueError):
        ocr_engine_cpu.preprocess_image(12345)  # type: ignore[arg-type]

    assert ocr_engine_cpu.parse_price(["TSLA", "2026", "250"])[0] == 250.0
    assert ocr_engine_cpu.parse_price(["TSLA", "NO_PRICE_HERE"]) == (None, 0.0)


def test_preprocess_empty_corrupt_files_and_rgba_array(ocr_engine_cpu, tmp_path):
    """Existing 0-byte or corrupt image files and invalid arrays raise ValueError; RGBA converts cleanly."""
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        ocr_engine_cpu.preprocess_image(empty_file)

    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not-a-valid-png-payload")
    with pytest.raises(ValueError, match="decode"):
        ocr_engine_cpu.preprocess_image(corrupt_file)

    with pytest.raises(ValueError):
        ocr_engine_cpu.preprocess_image(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError):
        ocr_engine_cpu.preprocess_image(np.zeros((10,), dtype=np.uint8))

    rgba_img = np.zeros((100, 120, 4), dtype=np.uint8)
    rgba_img[:, :, 0] = 200  # R
    rgba_img[:, :, 1] = 100  # G
    rgba_img[:, :, 2] = 50   # B
    rgba_img[:, :, 3] = 255  # A
    full_bgr, crop_bgr = ocr_engine_cpu.preprocess_image(rgba_img, input_is_rgb=True)
    assert full_bgr.shape == (100, 120, 3)
    assert crop_bgr[0, 0].tolist() == [50, 100, 200]


def test_gpu_false_single_init_and_model_dir_forwarding(caplog):
    """gpu=False initializes once without GPU fallback warning and forwards storage/download flags."""
    with patch("src.vision.ocr_engine.EASYOCR_AVAILABLE", True), patch(
        "src.vision.ocr_engine.easyocr.Reader", side_effect=RuntimeError("no model")
    ) as mock_reader:
        with caplog.at_level("WARNING"):
            eng = ChartOCREngine(
                gpu=False,
                auto_init=True,
                model_storage_directory="/tmp/easyocr_models",
                download_enabled=False,
            )
        assert mock_reader.call_count == 1
        assert mock_reader.call_args.kwargs["gpu"] is False
        assert mock_reader.call_args.kwargs["model_storage_directory"] == "/tmp/easyocr_models"
        assert mock_reader.call_args.kwargs["download_enabled"] is False
        assert eng.use_easyocr is False
        assert eng.reader is None
        assert "GPU EasyOCR failed" not in caplog.text


def test_readtext_runtime_failure_degrades_gracefully(ocr_engine_cpu):
    """Runtime exception inside reader.readtext falls back honestly without crashing."""

    class FailingReader:
        def readtext(self, crop):
            _ = crop
            raise RuntimeError("CUDA OOM")

    ocr_engine_cpu.reader = FailingReader()
    ocr_engine_cpu.use_easyocr = True
    ocr_engine_cpu._initialized = True
    img = np.ones((200, 400, 3), dtype=np.uint8) * 255

    meta = ocr_engine_cpu.extract_metadata(img)
    assert meta["fallback_used"] is True
    assert meta["raw_text"] == []
    assert meta["observed_price"] is None
    assert meta["confidence_score"] == 0.0


def test_stopwords_and_glued_ohlc_close_price(ocr_engine_cpu):
    """Stops US/OZ/CFD tokens from masquerading as tickers and parses glued L...C... closes."""
    ticker, conf = ocr_engine_cpu.parse_ticker(["CFDS", "ON", "US", "OZ", "CFD", "PER", "DAY", "YTD"])
    assert conf == 0.0
    assert ticker == "BTC-USD"

    price, p_conf = ocr_engine_cpu.parse_price(["NVDA", "O221.53", "H223.63", "L217.31C218.11"])
    assert price == 218.11
    assert p_conf == 0.95


def test_eval_ocr_evaluate_charts_and_cli_flags(tmp_path, capsys):
    """Offline test of scripts/eval_ocr.py evaluate_charts() and CLI flags (--model-dir/--no-download)."""
    import cv2

    from scripts import eval_ocr
    from src.config import SAMPLE_CHARTS_DIR

    samples = eval_ocr.EXPECTED_SAMPLES
    sample_dir = SAMPLE_CHARTS_DIR
    all_present = all((sample_dir / name).is_file() for name in samples)
    if not all_present:
        sample_dir = tmp_path / "charts"
        sample_dir.mkdir()
        blank = np.full((200, 900, 3), 240, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", blank)
        assert ok
        for name in samples:
            (sample_dir / name).write_bytes(buf.tobytes())

    token_map = {
        "NVDA": [(None, "NVDA", 0.99), (None, "1D", 0.98), (None, "C218.11", 0.95)],
        "IBM": [(None, "IBM", 0.99), (None, "1D", 0.98), (None, "C233.03", 0.95)],
        "GC=F": [(None, "CFDs on Gold (US$ / OZ)", 0.95), (None, "1D", 0.97), (None, "C5,077.940", 0.95)],
        "AAPL": [(None, "AAPL", 0.99), (None, "1D", 0.98), (None, "C309.94", 0.95)],
        "CL=F": [(None, "USOIL", 0.99), (None, "1D", 0.98), (None, "C77.99", 0.95)],
    }
    ordered_tokens = [token_map[truth["ticker"]] for truth in samples.values()]

    class MockReader:
        def __init__(self, responses):
            self._responses = iter(responses)

        def readtext(self, crop):
            _ = crop
            return next(self._responses)

    eng = ChartOCREngine(gpu=False, auto_init=False)
    eng.reader = MockReader(ordered_tokens)
    eng.use_easyocr = True
    eng._initialized = True

    report = eval_ocr.evaluate_charts(sample_dir, eng)
    assert report["evaluated"] == 5
    assert report["exact_ticker_and_timeframe"] == 5
    assert report["accuracy_pct"] == 100.0
    assert all(r["status"] == "ok" for r in report["results"])

    # Also test main() CLI argument forwarding (--model-dir / --no-download / --output)
    out_json = tmp_path / "ocr_report.json"
    with patch("scripts.eval_ocr.ChartOCREngine") as mock_cls, patch(
        "scripts.eval_ocr.evaluate_charts", return_value=report
    ), patch(
        "sys.argv",
        [
            "eval_ocr.py",
            "--charts-dir",
            str(sample_dir),
            "--cpu",
            "--model-dir",
            str(tmp_path / "weights"),
            "--no-download",
            "--output",
            str(out_json),
        ],
    ):
        eval_ocr.main()

    mock_cls.assert_called_once_with(
        gpu=False,
        auto_init=True,
        model_storage_directory=str(tmp_path / "weights"),
        download_enabled=False,
    )
    assert out_json.exists()
    assert '"accuracy_pct": 100.0' in capsys.readouterr().out


def test_parse_timeframe_ignores_volume_tokens_and_preserves_bare_1m(ocr_engine_cpu):
    """Volume tokens like 'Vol 1M' or '51.08M' must not trigger '1mo', while bare '1M' still does."""
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1D", "Vol", "1M"])[0] == "1d"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1D", "Volume:1M"])[0] == "1d"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1D", "VOL=1.5M"])[0] == "1d"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1D", "51.08M"])[0] == "1d"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1D", "51.1M"])[0] == "1d"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1H", "100K"])[0] == "1h"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1D", "1,200M"])[0] == "1d"

    # Bare '1M' and '1m' remain accurately distinguished
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1M", "210.50"])[0] == "1mo"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1m", "210.50"])[0] == "1m"
    assert ocr_engine_cpu.parse_timeframe(["AAPL", "1M", "Vol", "51.08M"])[0] == "1mo"


def test_parse_ticker_strips_futures_suffix_and_price_parses_c_colon_equals(ocr_engine_cpu):
    """parse_ticker strips '=F' for futures fallback matching; parse_price accepts C: and C=."""
    ticker_gc, conf_gc = ocr_engine_cpu.parse_ticker(["GC", "1D", "5077.94"])
    assert ticker_gc == "GC=F"
    assert conf_gc == 0.90

    ticker_cl, conf_cl = ocr_engine_cpu.parse_ticker(["CL", "1D", "77.99"])
    assert ticker_cl == "CL=F"
    assert conf_cl == 0.90

    assert ocr_engine_cpu.parse_price(["NVDA", "O:221.53", "C:218.11"]) == (218.11, 0.95)
    assert ocr_engine_cpu.parse_price(["NVDA", "C: 218.11"]) == (218.11, 0.95)
    assert ocr_engine_cpu.parse_price(["NVDA", "C=218.11"]) == (218.11, 0.95)
    assert ocr_engine_cpu.parse_price(["NVDA", "C = 218.11"]) == (218.11, 0.95)
    assert ocr_engine_cpu.parse_price(["NVDA", "C$218.11"]) == (218.11, 0.95)


def test_preprocess_image_enforces_max_bytes_and_normalizes_dtypes(
    ocr_engine_cpu, tmp_path, monkeypatch
):
    """Enforces MAX_IMAGE_BYTES on file/byte inputs and normalizes float/uint16 arrays to uint8."""
    import cv2

    import src.vision.ocr_engine as ocr_mod

    monkeypatch.setattr(ocr_mod, "MAX_IMAGE_BYTES", 1024)
    oversized_file = tmp_path / "huge.png"
    oversized_file.write_bytes(b"x" * 2048)
    with pytest.raises(ValueError, match="MAX_IMAGE_BYTES"):
        ocr_engine_cpu.preprocess_image(oversized_file)

    with pytest.raises(ValueError, match="MAX_IMAGE_BYTES"):
        ocr_engine_cpu.preprocess_image(b"x" * 2048)

    with pytest.raises(ValueError, match="empty"):
        ocr_engine_cpu.preprocess_image(b"")

    # Valid bytes payload decodes cleanly
    sample_bgr = np.full((120, 200, 3), 200, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", sample_bgr)
    assert ok
    assert len(encoded.tobytes()) <= 1024
    decoded_full, decoded_crop = ocr_engine_cpu.preprocess_image(encoded.tobytes())
    assert decoded_full.dtype == np.uint8
    assert decoded_crop.shape[0] > 0

    # Float [0..1] normalization
    float_01 = np.zeros((100, 120, 3), dtype=np.float32)
    float_01[:, :, 0] = 1.0  # R in RGB -> B=0, G=0, R=255 after RGB->BGR
    float_01[:, :, 1] = 0.5
    full_01, crop_01 = ocr_engine_cpu.preprocess_image(float_01, input_is_rgb=True)
    assert full_01.dtype == np.uint8
    assert crop_01[0, 0].tolist() == [0, 128, 255]

    # Float [0..255] normalization
    float_255 = np.full((100, 120, 3), 200.0, dtype=np.float64)
    full_255, _ = ocr_engine_cpu.preprocess_image(float_255)
    assert full_255.dtype == np.uint8
    assert int(full_255[0, 0, 0]) == 200

    # uint16 normalization
    u16 = np.full((100, 120, 3), 65535, dtype=np.uint16)
    full_u16, _ = ocr_engine_cpu.preprocess_image(u16)
    assert full_u16.dtype == np.uint8
    assert int(full_u16[0, 0, 0]) == 255


def test_eval_ocr_summary_fields_and_min_accuracy_exit(tmp_path):
    """evaluate_charts reports detailed summary metrics and --min-accuracy exits 1 on failure."""
    import cv2

    from scripts import eval_ocr

    sample_dir = tmp_path / "charts"
    sample_dir.mkdir()
    blank = np.full((120, 400, 3), 240, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", blank)
    assert ok
    for name in ("a.png", "b.png", "c.png"):
        (sample_dir / name).write_bytes(buf.tobytes())

    expected = {
        "a.png": {"ticker": "NVDA", "timeframe": "1d", "price": 200.0},
        "b.png": {"ticker": "AAPL", "timeframe": "1h", "price": 100.0},
        "c.png": {"ticker": "IBM", "timeframe": "1d", "price": 250.0},
    }

    class FakeEngine:
        def __init__(self):
            self._preds = iter(
                [
                    {
                        "ticker": "NVDA",
                        "timeframe": "1d",
                        "observed_price": 201.0,  # 0.5% error -> within 1%
                        "confidence_score": 0.95,
                        "fallback_used": False,
                        "raw_text": ["NVDA", "1D", "C201.0"],
                    },
                    {
                        "ticker": "AAPL",
                        "timeframe": "1d",  # wrong timeframe
                        "observed_price": 105.0,  # 5.0% error -> outside 1%
                        "confidence_score": 0.80,
                        "fallback_used": False,
                        "raw_text": ["AAPL", "1D", "C105.0"],
                    },
                    {
                        "ticker": "BTC-USD",
                        "timeframe": "1d",
                        "observed_price": None,
                        "confidence_score": 0.0,
                        "fallback_used": True,
                        "raw_text": [],
                    },
                ]
            )

        def extract_metadata(self, path, input_is_rgb=False):
            _ = (path, input_is_rgb)
            return next(self._preds)

    report = eval_ocr.evaluate_charts(sample_dir, FakeEngine(), expected=expected)
    assert report["evaluated"] == 3
    assert report["exact_ticker_and_timeframe"] == 1
    assert report["accuracy_pct"] == 33.3
    assert report["fallback_count"] == 1
    assert report["ticker_accuracy_pct"] == 66.7
    assert report["timeframe_accuracy_pct"] == 66.7
    assert report["price_within_1pct"] == 1
    assert report["mean_price_error_pct"] == 2.75

    with patch("scripts.eval_ocr.ChartOCREngine"), patch(
        "scripts.eval_ocr.evaluate_charts", return_value=report
    ), patch("sys.argv", ["eval_ocr.py", "--cpu", "--no-download", "--min-accuracy", "50.0"]):
        with pytest.raises(SystemExit) as exc_info:
            eval_ocr.main()
        assert exc_info.value.code == 1

    with patch("scripts.eval_ocr.ChartOCREngine"), patch(
        "scripts.eval_ocr.evaluate_charts", return_value=report
    ), patch("sys.argv", ["eval_ocr.py", "--cpu", "--no-download", "--min-accuracy", "30.0"]):
        eval_ocr.main()


def test_parse_ticker_international_exchange_prefixes_and_alphanumeric_suffixes(ocr_engine_cpu):
    """Recognizes TradingView exchange prefixes and explicit international suffixes before generic US symbols."""
    prefix_cases = [
        (["NSE:RELIANCE", "1D", "2850.50"], "RELIANCE.NS"),
        (["BSE:TCS", "1D", "4100.00"], "TCS.BO"),
        (["LSE:AZN", "1D", "12000.00"], "AZN.L"),
        (["TSE:7203", "1D", "2950.00"], "7203.T"),
        (["XETR:SAP", "1D", "210.40"], "SAP.DE"),
        (["HKEX:0700", "1D", "390.20"], "0700.HK"),
        (["TSX:RY", "1D", "150.10"], "RY.TO"),
        (["ASX:BHP", "1D", "44.50"], "BHP.AX"),
        (["TSE: 7203", "1D"], "7203.T"),
    ]
    for tokens, expected in prefix_cases:
        ticker, conf = ocr_engine_cpu.parse_ticker(tokens)
        assert ticker == expected
        assert conf == pytest.approx(0.90)

    suffix_cases = [
        (["7203.T", "1D", "2950.00"], "7203.T"),
        (["0700.HK", "1D", "390.20"], "0700.HK"),
        (["RELIANCE.NS", "NSE", "1D", "2850.50"], "RELIANCE.NS"),
        (["AZN.L", "LSE", "1D", "12000.00"], "AZN.L"),
        (["SAP.DE", "XETR", "1D", "210.40"], "SAP.DE"),
        (["MC.PA", "1D", "720.00"], "MC.PA"),
        (["600519.SS", "1D", "1500.00"], "600519.SS"),
        (["005930.KS", "1D", "70000"], "005930.KS"),
    ]
    for tokens, expected in suffix_cases:
        ticker, conf = ocr_engine_cpu.parse_ticker(tokens)
        assert ticker == expected
        assert conf == pytest.approx(0.90)

    # Bare exchange names without symbol must not be parsed as tickers
    bare_ticker, bare_conf = ocr_engine_cpu.parse_ticker(["NSE", "BSE", "LSE", "TSE", "XETR", "HKEX", "TSX", "ASX"])
    assert bare_conf == 0.0
    assert bare_ticker == "BTC-USD"

