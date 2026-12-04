"""
Live / Paper Trading Engine
============================
Runs the strategy in real-time with a configurable broker.
Loops at a configurable interval, fetches latest data,
generates signals, computes orders, and executes.
"""

from __future__ import annotations

import signal
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Ensure project root is on sys.path so top-level packages (core, data, …)
# resolve when this file is invoked directly (e.g. from an ECS task command).
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import numpy as np
import pandas as pd

from core.portfolio import Portfolio
from data.feed import DataFeed
from execution.broker_base import BrokerBase, Order, OrderSide, OrderStatus, OrderType
from execution.state_store import StateStore, account_namespace
from execution.tradeable_universe import TradeableUniverse
from monitoring.alerting import AlertManager
from monitoring.anomaly_detector import AnomalyDetector
from risk.capital_manager import CapitalManager
from risk.manager import RiskManager
from strategy.short_overlay import (
    ShortingConfig,
    compute_short_targets,
    hard_stop_covers,
    is_bear_regime,
    merge_short_targets,
)
from strategy.signals import SignalGenerator
from utils.logger import get_logger
from version import __version__ as _bot_version

log = get_logger("LiveEngine")


def get_broker(config: dict) -> BrokerBase:
    """Factory: return the configured broker.

    Broker selection logic:
      paper mode  → AlpacaBroker (paper URL) if Alpaca keys are set
                  → PaperBroker (local sim) as fallback
      live mode   → AlpacaBroker if alpaca keys present
                  → IBKRBroker   if ibkr account set
                  → PaperBroker  fallback (safety net)
    """
    import os

    mode = config.get("system", {}).get("mode", "paper")
    brokers_cfg = config.get("brokers", {})

    # Check if Alpaca credentials are available
    alpaca_cfg = brokers_cfg.get("alpaca", {})
    alpaca_key = alpaca_cfg.get("api_key") or os.environ.get("ALPACA_API_KEY", "")
    alpaca_secret = alpaca_cfg.get("api_secret") or os.environ.get("ALPACA_API_SECRET", "")
    has_alpaca = bool(alpaca_key and alpaca_secret)

    if mode == "paper":
        if has_alpaca:
            from execution.alpaca_broker import AlpacaBroker

            log.info("Paper mode → using Alpaca broker (paper URL)")
            return AlpacaBroker(config)
        from execution.paper_broker import PaperBroker

        log.info("Paper mode → using local PaperBroker (no Alpaca keys found)")
        return PaperBroker(config)
    if mode == "live":
        if has_alpaca:
            from execution.alpaca_broker import AlpacaBroker

            log.info("Live mode → using Alpaca broker")
            return AlpacaBroker(config)
        # Fallback to IBKR for equities/futures
        ibkr_cfg = brokers_cfg.get("ibkr", {})
        if ibkr_cfg.get("account"):
            from execution.ibkr_broker import IBKRBroker

            log.info("Live mode → using IBKR broker")
            return IBKRBroker(config)
        from execution.paper_broker import PaperBroker

        log.warning("Live mode but no broker credentials — falling back to PaperBroker!")
        return PaperBroker(config)
    from execution.paper_broker import PaperBroker

    return PaperBroker(config)


class LiveEngine:
    def __init__(self, config: dict, dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run
        self.mode = config.get("system", {}).get("mode", "paper")
        self.broker = get_broker(config)
        self.feed = DataFeed(config)
        self.signal_gen = SignalGenerator(config)
        self.risk_mgr = RiskManager(config)
        self._capital_mgr = CapitalManager(
            hedge_reserve_pct=config.get("capital", {}).get("hedge_reserve_pct", 0.20),
            min_cash_pct=config.get("capital", {}).get("min_cash_pct", 0.05),
            max_single_order_pct=config.get("risk", {}).get("max_position_pct", 0.15),
        )

        # Vol-engine for per-symbol position sizing (priority: vol_engine > H2O > EWMA)
        self._vol_engine = None
        try:
            from volatility_prediction.vol_engine import VolatilityPredictionEngine

            self._vol_engine = VolatilityPredictionEngine()
            log.info("Vol-engine loaded (HAR+GBM ensemble) — priority vol forecaster")
        except Exception as _e:
            log.warning(f"Vol-engine unavailable ({_e}) — will fall back to H2O/EWMA")
        self._running = False
        self._rebalance_freq = config.get("strategy", {}).get("rebalance_frequency", "weekly")
        self._last_rebalance: datetime | None = None

        # ── Rebalance guards ─────────────────────────────────────────────
        _rbg = config.get("rebalance_guards", {})
        self._min_rebalance_interval_s: int = int(_rbg.get("min_rebalance_interval_seconds", 86400))
        self._min_order_delta_pct: float = float(_rbg.get("min_order_delta_pct_of_position", 0.02))
        self._min_order_delta_shares: float = float(_rbg.get("min_order_delta_shares", 1.0))

        # ── Daily turnover cap ────────────────────────────────────────────
        _rl = config.get("risk_limits", {})
        self._max_daily_turnover_x: float = float(_rl.get("max_daily_turnover_x", 2.0))
        self._persist_turnover: bool = bool(_rl.get("persist_turnover_state", True))
        self._daily_gross_traded_usd: float = 0.0
        self._turnover_date: str = ""  # UTC date string YYYY-MM-DD
        self._turnover_cap_hit: bool = False

        # ── Signal cache ──────────────────────────────────────────────────
        self._signal_cache_enabled: bool = bool(
            config.get("signals", {}).get("cache_per_session", True)
        )
        self._signal_cache: dict[str, float] = {}
        self._signal_cache_date: str = ""  # UTC date string YYYY-MM-DD
        self._signal_cache_ts: datetime | None = None

        # ── Re-entry ramp ─────────────────────────────────────────────────
        _rr = config.get("reentry_ramp", {})
        self._ramp_day_0_pct: float = float(_rr.get("day_0_pct", 0.50))
        self._ramp_day_1_pct: float = float(_rr.get("day_1_pct", 0.75))
        self._ramp_day_2_plus_pct: float = float(_rr.get("day_2_plus_pct", 1.00))
        self._reentry_start_date: str | None = None  # UTC date string

        # ── State persistence directory ───────────────────────────────────
        # Local files + S3 mirror (S3_DATA_BUCKET) so state survives Fargate restarts.
        self._state = StateStore(account_namespace(getattr(self.broker, "api_key", "") or ""))

        # Load persisted last-rebalance timestamp (survives ECS restarts)
        self._load_persisted_rebalance_ts()

        # Load persisted daily turnover
        self._load_persisted_turnover()

        # Load persisted re-entry start date
        self._load_persisted_reentry_date()

        # Seed _last_rebalance from the broker's last filled order so the
        # adaptive cadence survives ECS container restarts.
        # Only seed if persisted timestamp not already loaded (persistence wins).
        if self._last_rebalance is None and hasattr(self.broker, "get_last_filled_order_time"):
            try:
                last_fill = self.broker.get_last_filled_order_time()
                if last_fill is not None:
                    self._last_rebalance = last_fill
                    log.info(
                        f"Seeded _last_rebalance from Alpaca last fill: "
                        f"{last_fill.strftime('%Y-%m-%d %H:%M:%S')} UTC"
                    )
            except Exception as e:
                log.warning(f"Could not seed _last_rebalance from broker: {e}")

        # ── Instance guard: one bot per broker account ────────────────────
        # Acquire the account lock BEFORE touching orders, so a second bot on
        # the same Alpaca keys exits instead of cancelling the live bot's orders.
        if not dry_run and not self._state.acquire_lock():
            raise RuntimeError("Another bot instance holds the account lock")
        self._cleanup_stale_orders()

        # ── Recent-fills cooldown: skip first rebalance if prior instance
        #    already traded recently (prevents duplicate round-trips during
        #    overlapping ECS start/stop windows).
        self._startup_cooldown_active = False
        if hasattr(self.broker, "get_recent_fills"):
            try:
                recent = self.broker.get_recent_fills(lookback_minutes=10)
                if recent:
                    symbols = {f["symbol"] for f in recent}
                    log.warning(
                        f"[DEDUP GUARD] {len(recent)} fill(s) in last 10 min "
                        f"({', '.join(sorted(symbols))}) — "
                        f"skipping first rebalance cycle to avoid duplicates"
                    )
                    self._startup_cooldown_active = True
            except Exception as e:
                log.warning(f"[DEDUP GUARD] Recent-fills check failed: {e}")

        # ── Post-circuit-breaker re-entry guard ───────────────────────────
        # After a circuit breaker liquidation, the bot restarts from cash-only.
        # This guard gates the first re-entry rebalance to ensure safe conditions.
        reentry_cfg = config.get("reentry_guard", {})
        self._reentry_min_signal = reentry_cfg.get("min_signal_threshold", 0.05)
        self._reentry_max_deploy_pct = reentry_cfg.get("max_first_deploy_pct", 0.50)
        self._reentry_gate_active = False
        # Detection runs in start() after broker.connect() — broker isn't
        # connected yet during __init__.

        # ── Startup banner ────────────────────────────────────────────────
        import os

        build_ts = os.environ.get("BUILD_TIMESTAMP", "N/A")
        last_rb = (
            self._last_rebalance.strftime("%Y-%m-%d %H:%M:%S UTC")
            if self._last_rebalance
            else "never (first run)"
        )
        log.info("=" * 60)
        log.info("[STARTUP] Trading Bot")
        log.info(f"  Version:          {_bot_version}")
        log.info(f"  Built:            {build_ts}")
        log.info(f"  Mode:             {self.mode.upper()}")
        log.info(f"  Rebalance cadence: {self._rebalance_freq}")
        log.info(f"  Last rebalance:   {last_rb}")
        log.info("=" * 60)

        # Runtime anomaly detector + email alerting
        self._anomaly_detector = None
        self._alert_manager = None
        if config.get("monitoring", {}).get("enabled", True):
            try:
                self._anomaly_detector = AnomalyDetector(config)
                self._alert_manager = AlertManager(config)
                log.info("Runtime anomaly detector enabled (7 checks)")
            except Exception as e:
                log.warning(f"Anomaly detector failed to load: {e}")

        # Intraday Shock Detector
        self._isd = None
        if config.get("intraday_shock", {}).get("enabled", False):
            try:
                from core.intraday_shock import IntradayShockDetector

                self._isd = IntradayShockDetector(config)
                log.info("Intraday shock detector enabled")
            except Exception as e:
                log.warning(f"Intraday shock failed to load: {e}")

        # Early Warning System
        self._ews = None
        if config.get("ews", {}).get("enabled", False):
            try:
                from regime.ews import EarlyWarningSystem

                self._ews = EarlyWarningSystem(config)
                log.info("EWS enabled for live/paper trading")
            except Exception as e:
                log.warning(f"EWS failed to load: {e} — running without EWS")

        # Multi-source anomaly detection layer
        self._anomaly_layer = None
        if config.get("anomaly_layer", {}).get("enabled", True):
            try:
                from regime.anomaly_layer import AnomalyRegimeLayer

                self._anomaly_layer = AnomalyRegimeLayer(config)
                log.info("AnomalyRegimeLayer enabled — 4-source composite anomaly detection")
            except Exception as e:
                log.warning(f"AnomalyRegimeLayer failed to load: {e}")

        # Per-position anomaly scorer (asymmetric: crypto cut aggressively)
        self._pos_anomaly_scorer = None
        if config.get("position_anomaly", {}).get("enabled", True):
            try:
                from risk.position_anomaly import PositionAnomalyScorer

                self._pos_anomaly_scorer = PositionAnomalyScorer()
                log.info("PositionAnomalyScorer enabled — asymmetric per-symbol scaling")
            except Exception as e:
                log.warning(f"PositionAnomalyScorer failed to load: {e}")

        # Hourly Entry Timer (OOS: NO_EDGE, wired but non-critical)
        self._hourly_timer = None
        if config.get("execution", {}).get("hourly_timing_enabled", False):
            try:
                from execution.hourly_entry_timer import HourlyEntryTimer

                self._hourly_timer = HourlyEntryTimer(enabled=True)
                log.info("HourlyEntryTimer enabled")
            except Exception as e:
                log.warning(f"HourlyEntryTimer failed to load: {e}")

        # Dynamic Universe Scanner
        self._universe_scanner = None
        if config.get("execution", {}).get("dynamic_universe_enabled", False):
            try:
                import os

                from data.dynamic_universe_scanner import DynamicUniverseScanner

                alpaca_cfg = config.get("brokers", {}).get("alpaca", {})
                ak = alpaca_cfg.get("api_key") or os.environ.get("ALPACA_API_KEY", "")
                sk = alpaca_cfg.get("api_secret") or os.environ.get("ALPACA_API_SECRET", "")
                if ak and sk:
                    self._universe_scanner = DynamicUniverseScanner(api_key=ak, secret_key=sk)
                    log.info("DynamicUniverseScanner enabled")
            except Exception as e:
                log.warning(f"DynamicUniverseScanner failed to load: {e}")

        # Price data cache for live mode
        self._price_df_live: pd.DataFrame | None = None

        # ── Execution guards: tradeable-universe filter ───────────────────
        # Classifies every candidate symbol (equity/ETF, Alpaca crypto,
        # unsupported crypto, futures, unknown) and blocks anything Alpaca
        # cannot execute from reaching order generation. Futures/unsupported
        # crypto remain in the data feed for signal/regime generation.
        self._tradeable_guard: TradeableUniverse | None = None
        self._guards_enabled: bool = bool(config.get("execution_guards", {}).get("enabled", True))

        # ── Short selling: bear-regime short overlay (paper) ─────────────
        # When enabled, negative ranked momentum on liquid easy-to-borrow
        # equity ETFs becomes capped short exposure in bear regimes. Shorts
        # count toward portfolio heat and all existing risk guards (turnover,
        # re-entry ramp, daily loss, drawdown) apply unchanged.
        self._short_cfg = ShortingConfig.from_config(config)
        self._short_targets_active: set[str] = set()  # shorts targeted this cycle
        self._prev_bear_regime: bool | None = None  # regime-flip detection
        if self._short_cfg.enabled:
            log.warning(
                "SHORTING ENABLED (paper only) — universe="
                f"{self._short_cfg.universe} max_notional={self._short_cfg.max_short_notional_pct:.0%} "
                f"max_single={self._short_cfg.max_single_short_pct:.0%} "
                f"hard_stop={self._short_cfg.hard_stop_pct:.0%}"
            )

    def start(self, loop_interval_seconds: int = 60) -> None:
        """Main trading loop."""
        log.info(f"Starting {self.mode.upper()} trading engine")
        log.warning("=" * 60)
        log.warning("RISK WARNING: This system trades real financial markets.")
        log.warning("Paper-trade and backtest thoroughly before going live.")
        log.warning("=" * 60)

        if not self.broker.connect():
            log.error("Broker connection failed. Exiting.")
            return

        # ── PDT check — shorting involves frequent round-trips ────────────
        # Pattern-day-trader accounts with equity < $25k face day-trade
        # restrictions; covers/exits can be constrained. Warning only.
        if self._short_cfg.enabled:
            try:
                client = getattr(self.broker, "trading_client", None)
                if client is not None:
                    acct_raw = client.get_account()
                    if getattr(acct_raw, "pattern_day_trader", False):
                        log.warning(
                            "[SHORT] Account is flagged pattern_day_trader — if equity "
                            "drops below $25k, day-trading (incl. same-day short cover) "
                            "may be restricted. See docs/shorting_design.md."
                        )
            except Exception as _pdt_e:
                log.debug(f"PDT flag check failed: {_pdt_e}")

        # ── Detect cash-only re-entry state (needs broker connected) ──────
        self._detect_cash_only_reentry()

        self._running = True

        # Graceful shutdown on Ctrl+C
        def _shutdown(sig, frame):
            log.info("Shutdown signal received...")
            self._running = False

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        account = self.broker.get_account()
        self.risk_mgr.update_equity(account.equity)
        self.risk_mgr.reset_daily(account.equity, cash=account.cash)
        log.info(f"Account: equity=${account.equity:,.2f} cash=${account.cash:,.2f}")

        # Seed intraday shock detector with opening snapshot
        if self._isd is not None:
            try:
                import yfinance as yf

                vix_open = float(yf.Ticker("^VIX").history(period="2d")["Close"].iloc[-1])
                self._isd.reset_day(vix_open, account.equity, datetime.now(UTC).date())
            except Exception:
                pass

        while self._running:
            if not self._state.heartbeat():
                break
            try:
                self._trading_cycle()
            except Exception as exc:
                log.error(f"Trading cycle error: {exc}", exc_info=True)

            log.info(f"Sleeping {loop_interval_seconds}s...")
            time.sleep(loop_interval_seconds)

        self._state.release_lock()
        self.broker.disconnect()
        log.info("Trading engine stopped.")

    def _trading_cycle(self) -> None:
        now = datetime.now(UTC)

        # Check circuit breakers
        account = self.broker.get_account()

        # Record equity for anomaly detector (every cycle, even if skipped)
        if self._anomaly_detector is not None:
            self._anomaly_detector.record_equity(account.equity)

        # Snapshot capital at cycle start
        self._capital_mgr.begin_cycle(account)

        # ── Intraday shock check (every loop iteration) ───────────────────────
        isd_scale = 1.0
        if self._isd is not None:
            try:
                import yfinance as yf

                vix_now = float(
                    yf.Ticker("^VIX").history(period="1d", interval="5m")["Close"].iloc[-1]
                )
                isd_scale, isd_state, isd_reason = self._isd.check(vix_now, account.equity)
                if isd_scale < 1.0:
                    log.warning(f"ISD: {isd_state.value} | scale={isd_scale:.0%} | {isd_reason}")
            except Exception as e:
                log.debug(f"ISD VIX fetch failed: {e}")

        halt, reason = self.risk_mgr.check_halt(account.equity, cash=account.cash)
        if halt:
            log.critical(f"TRADING HALTED: {reason}")
            return

        self.risk_mgr.update_equity(account.equity)

        # ── Short hard stops — every cycle, before the rebalance gate ─────
        # A short that moves +hard_stop_pct against us is covered
        # immediately; this must not wait for the next scheduled rebalance.
        if self._short_cfg.enabled and not self.dry_run:
            try:
                self._check_short_hard_stops(account)
            except Exception as _hs_e:
                log.warning(f"Short hard-stop check failed: {_hs_e}")

        # Check if it's time to rebalance
        if not self._should_rebalance(now):
            log.debug("Skipping cycle — next rebalance not due yet")
            return

        log.info(f"=== Trading Cycle @ {now.strftime('%Y-%m-%d %H:%M:%S')} UTC ===")

        # Fetch latest data (lookback 1 year for signal computation)
        start_date = (now - timedelta(days=400)).strftime("%Y-%m-%d")
        end_date = now.strftime("%Y-%m-%d")
        all_data = self.feed.load_all(start=start_date, end=end_date)

        if not all_data:
            log.warning("No market data received — skipping cycle")
            return

        # Build price DataFrame and populate _price_df_live for adaptive rebalance
        price_data = pd.DataFrame(
            {sym: df["Close"] for sym, df in all_data.items() if "Close" in df.columns}
        )
        self._price_df_live = price_data

        # Get current choppy score for regime dispatch
        choppy_score = 0.0
        try:
            from regime.choppy_regime import ChoppyRegimeDetector

            _choppy_det = ChoppyRegimeDetector()
            _vix_s = None
            if "^VIX" in all_data:
                _vix_s = all_data["^VIX"]["Close"]
            elif "VIX" in price_data.columns:
                _vix_s = price_data["VIX"]
            if _vix_s is not None:
                choppy_score = _choppy_det.score_today(price_data, _vix_s)
        except Exception as _chop_e:
            log.debug(f"Choppy score computation failed: {_chop_e}")

        # Compute anomaly layer (multi-source: macro, sentiment, FX, isolation forest)
        anomaly_scale = 1.0
        anomaly_label = "NORMAL"
        if self._anomaly_layer is not None:
            try:
                anomaly_result = self._anomaly_layer.compute(price_data)
                anomaly_scale = anomaly_result.position_scale
                anomaly_label = anomaly_result.label
                choppy_scale_val, choppy_colour = (
                    ChoppyRegimeDetector.score_to_scale(choppy_score)
                    if choppy_score > 0
                    else (1.0, "GREEN")
                )
                combined_regime_scale = choppy_scale_val * anomaly_scale
                log.info(
                    f"[REGIME] Choppy={choppy_colour}({choppy_scale_val:.2f}) "
                    f"Anomaly={anomaly_label}({anomaly_scale:.2f}) "
                    f"Combined={combined_regime_scale:.2f}"
                )
            except Exception as _anom_e:
                log.debug(f"AnomalyRegimeLayer computation failed: {_anom_e}")

        # Get SPY price series for regime detection
        spy_prices = None
        if "SPY" in all_data:
            spy_prices = all_data["SPY"]["Close"]

        # ── P0-2: Signal cache — compute once per market session ─────────
        today_utc = now.strftime("%Y-%m-%d")
        if (
            self._signal_cache_enabled
            and self._signal_cache_date == today_utc
            and self._signal_cache
        ):
            signals = self._signal_cache
            log.info(
                f"[SIGNALS] Using cached signals from {self._signal_cache_ts}; "
                f"next refresh: {today_utc} +1d"
            )
        else:
            try:
                signals = self.signal_gen.generate_latest(
                    all_data, choppy_score=choppy_score, spy_prices=spy_prices
                )
            except Exception as sig_err:
                log.error(f"Signal generation failed: {sig_err}", exc_info=True)
                return
            if self._signal_cache_enabled:
                self._signal_cache = signals
                self._signal_cache_date = today_utc
                self._signal_cache_ts = now
                log.info(f"[SIGNALS] Computing fresh signals for session {today_utc}")
        log.info(f"Signals: { {k: f'{v:+.3f}' for k, v in signals.items() if abs(v) > 0.05} }")

        # Record signals for anomaly detector (flip-rate tracking)
        if self._anomaly_detector is not None:
            for sym, sig in signals.items():
                self._anomaly_detector.record_signal(sym, sig)

        # Get current prices
        prices = {}
        for sym, df in all_data.items():
            if not df.empty:
                prices[sym] = float(df["Close"].iloc[-1])

        # Build a temporary portfolio snapshot from broker
        curr_positions = account.positions
        equity = account.equity

        # Get EWS scale factor
        ews_scale = 1.0
        ews_colour = "GREEN"
        if self._ews is not None:
            try:
                price_df = pd.DataFrame({sym: df["Close"] for sym, df in all_data.items()})
                _, ews_scale, ews_colour = self._ews.score_today(price_df)

                # Vol-engine per-symbol scale (live path)
                self._sym_vol_scales_live: dict = {}
                if self._vol_engine is not None:
                    try:
                        for sym, df in all_data.items():
                            if len(df) < 30:
                                continue
                            ve_vol = self._vol_engine.predict_one(sym, df)
                            if ve_vol and 0.01 < ve_vol < 2.0:
                                target = 0.15
                                self._sym_vol_scales_live[sym] = float(
                                    np.clip(target / ve_vol, 0.2, 1.5)
                                )
                    except Exception as _vee:
                        log.debug(f"Live vol_engine scaling failed: {_vee}")
                log.info(f"EWS: {ews_colour} — position scale = {ews_scale:.0%}")
            except Exception as e:
                log.warning(f"EWS live scoring failed: {e}")

        # Compute target weights (scaled by EWS)
        max_pos = self.config.get("risk", {}).get("max_position_pct", 0.15)
        max_heat = self.config.get("capital", {}).get("max_portfolio_heat", 0.40)

        # v15b: Combined scale = min of independent layers (not multiplicative!)
        # Matches backtest engine logic. Floor at 50% to prevent going fully flat.
        # anomaly_scale from the multi-source anomaly layer is included alongside EWS + ISD
        combined_scale = max(min(ews_scale, isd_scale, anomaly_scale), 0.50)
        if combined_scale < 1.0:
            log.info(
                f"Combined scale: min(EWS={ews_scale:.0%}, ISD={isd_scale:.0%}, "
                f"Anomaly={anomaly_scale:.0%}) = {combined_scale:.0%}"
            )

        # Apply per-symbol vol-engine scaling to signals
        # High predicted vol → smaller signal → smaller position (same logic as backtest)
        if hasattr(self, "_sym_vol_scales_live") and self._sym_vol_scales_live:
            signals = {
                sym: sig * self._sym_vol_scales_live.get(sym, 1.0) for sym, sig in signals.items()
            }
            log.debug(f"Vol-engine signal scaling applied: {len(self._sym_vol_scales_live)} syms")

        # Apply per-symbol position anomaly scaling (asymmetric drawdown protection)
        # crypto: floor=10% (up to 90% cut), equity: floor=40%, hedges: always 1.0
        if self._pos_anomaly_scorer is not None:
            try:
                price_df_for_pos = pd.DataFrame(
                    {sym: df["Close"] for sym, df in all_data.items() if "Close" in df.columns}
                )
                # Use ChoppyRegimeDetector score as portfolio context
                from regime.choppy_regime import ChoppyRegimeDetector

                _vix_s = (
                    price_df_for_pos.get("VIX", pd.Series(dtype=float))
                    if hasattr(price_df_for_pos, "get")
                    else pd.Series(dtype=float)
                )
                if "VIX" in price_df_for_pos.columns:
                    _vix_s = price_df_for_pos["VIX"]
                elif "^VIX" in all_data:
                    _vix_s = all_data["^VIX"]["Close"]
                _port_score = ChoppyRegimeDetector().score_today(price_df_for_pos, _vix_s)
                _pos_scales = self._pos_anomaly_scorer.score_today(
                    price_df_for_pos, portfolio_score=_port_score
                )
                crypto_scales = {
                    s: round(v, 2)
                    for s, v in _pos_scales.items()
                    if any(c in s.upper() for c in ["BTC", "ETH", "SOL"])
                }
                if crypto_scales:
                    log.info(f"PosAnomaly live crypto scales: {crypto_scales}")
                signals = {sym: sig * _pos_scales.get(sym, 1.0) for sym, sig in signals.items()}
            except Exception as _pos_err:
                log.debug(f"PositionAnomalyScorer live failed: {_pos_err}")

        # Inject macro data for regime switching (VIX + SPY needed for bull/bear detection)
        try:
            import yfinance as _yf

            _macro_syms = ["^VIX", "SPY", "HYG", "LQD"]
            _macro_data = {}
            for _ms in _macro_syms:
                _mdf = _yf.download(
                    _ms, start=start_date, end=end_date, auto_adjust=True, progress=False
                )
                if not _mdf.empty:
                    if isinstance(_mdf.columns, pd.MultiIndex):
                        _mdf.columns = _mdf.columns.get_level_values(0)
                    _macro_data[_ms] = _mdf
            if _macro_data:
                self.signal_gen.set_macro_data(_macro_data)
        except Exception as _me:
            log.debug(f"Live macro data update failed: {_me}")

        # ── P1-2: Re-entry ramp — gradual capital deployment ─────────────
        effective_heat = max_heat * combined_scale
        if self._reentry_gate_active:
            reentry_ok, effective_heat, _reentry_reason = self._check_reentry_gates(
                ews_colour, signals, max_heat * combined_scale
            )
            if not reentry_ok:
                return
        # Apply ramp cap even after gate clears (day 0/1/2+ progression)
        ramp_cap = self._get_reentry_ramp_cap()
        if ramp_cap < 1.0:
            effective_heat = min(effective_heat, ramp_cap)
            log.info(
                f"[RE-ENTRY-RAMP] Day +{self._days_since_reentry()}, "
                f"max_deploy={ramp_cap:.0%}, "
                f"current_deploy={effective_heat:.0%}"
            )

        temp_portfolio = Portfolio(self.config)
        temp_portfolio.cash = account.cash
        target_weights = temp_portfolio.compute_target_weights(
            signals,
            max_position_pct=max_pos * combined_scale,
            max_portfolio_heat=effective_heat,
        )

        # ── Execution guards: block symbols Alpaca cannot trade ─────────
        # yfinance-style futures (ES=F, NQ=F, GC=F, CL=F, …), indices (^VIX)
        # and unsupported crypto (BNB-USD, ADA-USD, …) are used for signal
        # generation / regime detection but must never become orders.
        tradeable_weights = self._filter_tradeable_weights(target_weights)

        # ── Short overlay: bear-regime shorts on liquid equity ETFs ──────
        # Negative ranked momentum becomes capped negative target weights.
        # Runs AFTER the execution guards, so only Alpaca-executable names
        # can be shorted; shorts count toward portfolio heat via the
        # remaining-heat budget inside compute_short_targets.
        if self._short_cfg.enabled:
            guard = self._get_tradeable_guard()
            bear = is_bear_regime(spy_prices)
            if self._prev_bear_regime is True and not bear:
                n_shorts = sum(
                    1 for p in curr_positions.values() if float(p.get("quantity", 0)) < 0
                )
                log.info(
                    f"[SHORT] Regime improved (bear→non-bear) — covering {n_shorts} "
                    "short position(s) at this rebalance"
                )
            self._prev_bear_regime = bear

            long_gross = sum(w for w in tradeable_weights.values() if w > 0)
            short_targets = compute_short_targets(
                signals,
                all_data,
                cfg=self._short_cfg,
                bear_regime=bear,
                long_gross=long_gross,
                max_portfolio_heat=effective_heat,
                guard=guard,
            )
            if short_targets:
                log.info(
                    f"[SHORT] Overlay targets (bear={bear}): "
                    f"{ {s: f'{w:.2%}' for s, w in short_targets.items()} }"
                )
                tradeable_weights = merge_short_targets(tradeable_weights, short_targets)
            self._short_targets_active = set(short_targets)

            # Ensure held shorts get covered when they leave the overlay
            # (signal turned positive / regime improved / hard cap tightened):
            # give them an explicit zero target so the order loop buys to cover.
            for sym, pos in curr_positions.items():
                if float(pos.get("quantity", 0)) < 0 and sym not in tradeable_weights:
                    tradeable_weights[sym] = 0.0
                    log.info(f"[SHORT] {sym} no longer targeted — covering (target=0)")

        # ── P1-1: Reset daily turnover counter at UTC date change ────────
        today_utc_str = now.strftime("%Y-%m-%d")
        if self._turnover_date != today_utc_str:
            self._daily_gross_traded_usd = 0.0
            self._turnover_date = today_utc_str
            self._turnover_cap_hit = False

        # Compute orders (delta from current to target)
        for sym, target_w in tradeable_weights.items():
            if sym not in prices or prices[sym] <= 0:
                continue

            target_value = target_w * equity
            curr_pos = curr_positions.get(sym, {})
            curr_qty = float(curr_pos.get("quantity", 0))
            curr_value = curr_qty * prices[sym]
            delta_value = target_value - curr_value

            # P0-1: Raised delta threshold — suppress micro-rebalance noise.
            # Order must move >= max(min_order_delta_shares, 2% of position notional).
            min_delta_notional = max(
                self._min_order_delta_shares * prices[sym],
                self._min_order_delta_pct * abs(curr_value) if curr_value != 0 else 0,
            )
            if abs(delta_value) < min_delta_notional:
                continue

            qty_delta = delta_value / prices[sym]
            side = OrderSide.BUY if qty_delta > 0 else OrderSide.SELL
            qty_abs = abs(qty_delta)

            # ── Pre-trade safety guards ──────────────────────────────────
            max_shares = self.config.get("execution", {}).get("max_order_shares", 10000)
            min_price = self.config.get("execution", {}).get("min_price_sanity", 0.10)
            if prices[sym] < min_price:
                log.warning(
                    f"SKIP {sym}: price ${prices[sym]:.4f} below min_price_sanity ${min_price}"
                )
                continue
            if qty_abs > max_shares:
                log.warning(f"CLAMP {sym}: qty {qty_abs:.1f} → {max_shares} (max_order_shares)")
                qty_abs = max_shares

            # ── SELL qty cap: long-only sells never exceed holdings ─────
            # With shorting enabled, a SELL may go beyond current holdings
            # (open/extend a short) — but only for names targeted by the
            # short overlay this cycle and confirmed shortable on Alpaca.
            if side == OrderSide.SELL:
                held_qty = float(curr_pos.get("quantity", 0))
                short_sell_allowed = (
                    self._short_cfg.enabled
                    and sym in self._short_targets_active
                    and target_w < 0
                    and self._get_tradeable_guard().is_shortable(sym)
                )
                if held_qty <= 0 and not short_sell_allowed:
                    log.warning(f"SKIP SELL {sym}: no position held")
                    continue
                if not short_sell_allowed and qty_abs > held_qty:
                    log.info(
                        f"CAP SELL {sym}: qty {qty_abs:.4f} → {held_qty:.4f} (current holdings)"
                    )
                    qty_abs = held_qty
                if short_sell_allowed and qty_abs > held_qty:
                    log.info(
                        f"[SHORT] Opening/extending short {sym}: "
                        f"sell qty {qty_abs:.4f} vs holdings {held_qty:.4f} "
                        f"(target {target_w:+.2%})"
                    )

            # ── Capital management validation ───────────────────────────
            approved, adj_qty, cap_reason = self._capital_mgr.validate_order(
                sym, side.value, qty_abs, prices[sym]
            )
            if not approved:
                log.warning(f"CAPITAL SKIP → {sym}: {cap_reason}")
                continue
            if adj_qty != qty_abs:
                log.info(
                    f"CAPITAL ADJUST → {sym}: qty {qty_abs:.4f} → {adj_qty:.4f} ({cap_reason})"
                )
                qty_abs = adj_qty

            # ── P1-1: Daily turnover cap — skip order if cap hit ────────
            order_notional = qty_abs * prices[sym]
            turnover_allowed = self._max_daily_turnover_x * equity
            if self._daily_gross_traded_usd + order_notional > turnover_allowed:
                if not self._turnover_cap_hit:
                    log.warning(
                        f"[TURNOVER-CAP] Daily cap hit: "
                        f"${self._daily_gross_traded_usd:,.0f} traded vs "
                        f"${turnover_allowed:,.0f} allowed "
                        f"({self._max_daily_turnover_x:.1f}x equity). "
                        f"Suppressing remaining orders for today."
                    )
                    self._turnover_cap_hit = True
                continue

            order = Order(
                symbol=sym,
                side=side,
                quantity=qty_abs,
                order_type=OrderType.MARKET,
            )

            log.info(f"ORDER → {side.value.upper()} {sym} qty={qty_abs:.4f} @ ~${prices[sym]:.4f}")
            if self.dry_run:
                log.info(f"DRY_RUN → skipping order submission for {sym}")
                continue

            # ── Duplicate order guard (ECS crash-loop protection) ────────
            # Before placing any order, check for existing open/pending
            # orders for the same symbol+side. Prevents duplicate
            # submissions when overlapping ECS tasks run simultaneously.
            if hasattr(self.broker, "get_open_orders"):
                existing = self.broker.get_open_orders(sym)
                side_str = side.value.lower()
                same_side = [o for o in existing if o.get("side") == side_str]
                if same_side:
                    log.warning(
                        f"DEDUP SKIP → {sym} {side_str.upper()}: "
                        f"{len(same_side)} open order(s) already exist "
                        f"(order IDs: {[o['order_id'] for o in same_side]})"
                    )
                    continue

            # ── Wash-trade prevention ────────────────────────────────────
            # Cancel opposite-side open orders; skip if same-side duplicate.
            if hasattr(self.broker, "cancel_conflicting_orders"):
                has_duplicate = self.broker.cancel_conflicting_orders(sym, side)
                if has_duplicate:
                    log.info(f"SKIP → {sym} (same-side order already pending)")
                    continue

            filled = self.broker.place_order(order)
            if filled.status == OrderStatus.REJECTED:
                log.warning(f"REJECTED → {sym} (broker rejected order)")
                continue
            log.info(
                f"FILLED → {sym} avg_px=${filled.avg_fill_price:.4f} status={filled.status.value}"
            )

            # P1-1: Track gross turnover for daily cap
            fill_px = filled.avg_fill_price or prices.get(sym, 0)
            self._daily_gross_traded_usd += qty_abs * fill_px
            if self._persist_turnover:
                self._persist_daily_turnover()

            # Record order for anomaly detector
            if self._anomaly_detector is not None:
                self._anomaly_detector.record_order(
                    symbol=sym,
                    side=side.value,
                    qty=qty_abs,
                    price=filled.avg_fill_price or prices.get(sym, 0),
                )

        # ── Clear re-entry gate after successful first rebalance ─────────
        if self._reentry_gate_active:
            self._reentry_gate_active = False
            log.info("[RE-ENTRY] First re-entry rebalance complete — clearing gate")
        # P1-2: Clear ramp entirely once day_2_plus is reached
        if self._reentry_start_date is not None and self._days_since_reentry() >= 2:
            self._reentry_start_date = None
            self._persist_reentry_date()
            log.info("[RE-ENTRY-RAMP] Day +2 reached — ramp cleared")

        # Set stop losses for open positions
        updated_positions = self.broker.get_positions()
        for sym, pos in updated_positions.items():
            if sym in all_data and pos.get("quantity", 0) > 0:
                sl_dist = self.signal_gen.compute_stop_loss(all_data[sym])
                stop_price = prices.get(sym, 0) - sl_dist
                if stop_price > 0:
                    log.info(f"Stop-loss {sym}: ${stop_price:.4f}")

        # ── Runtime anomaly checks ─────────────────────────────────────
        if self._anomaly_detector is not None:
            try:
                # Build portfolio weights from current positions for HHI check
                portfolio_weights = {}
                if equity > 0:
                    for sym, pos in updated_positions.items():
                        pos_qty = float(pos.get("quantity", 0))
                        pos_price = prices.get(sym, 0)
                        if pos_qty > 0 and pos_price > 0:
                            portfolio_weights[sym] = (pos_qty * pos_price) / equity

                results = self._anomaly_detector.run_checks(
                    portfolio_weights=portfolio_weights,
                    portfolio_value=equity,
                    capital_health=self._capital_mgr.check_capital_health(),
                )

                failed = self._anomaly_detector.get_failed_checks(results)
                if failed:
                    log.warning(f"[ANOMALY] Failed checks: {failed}")
                    report = self._anomaly_detector.generate_report(
                        results,
                        account_snapshot={
                            "equity": account.equity,
                            "cash": account.cash,
                            "open_positions": len(updated_positions),
                        },
                    )
                    if self._alert_manager is not None:
                        self._alert_manager.process_report(report)
                elif self._alert_manager is not None:
                    # Check for recoveries even when all checks pass
                    report = self._anomaly_detector.generate_report(results)
                    self._alert_manager.process_report(report)
            except Exception as _anom_err:
                log.debug(f"Anomaly check failed: {_anom_err}")

        # Log capital status at end of cycle
        cap_status = self._capital_mgr.get_capital_status()
        log.info(
            f"[CAPITAL] deployed={cap_status['deployed_pct']:.1%} "
            f"committed=${cap_status['cycle_committed']:,.2f} "
            f"remaining=${cap_status['remaining_this_cycle']:,.2f}"
        )

        self._last_rebalance = now
        self._persist_rebalance_ts(now)
        log.info(f"Account equity after cycle: ${account.equity:,.2f}")

    # ── Execution guard helpers ──────────────────────────────────────────

    def _get_tradeable_guard(self) -> TradeableUniverse:
        """Lazy-build the guard so the Alpaca client can be attached after
        broker.connect() (broker isn't connected during __init__)."""
        if self._tradeable_guard is None:
            client = getattr(self.broker, "trading_client", None)
            self._tradeable_guard = TradeableUniverse(self.config, trading_client=client)
        return self._tradeable_guard

    def _guard_is_tradeable(self, symbol: str) -> bool:
        """Tradeable on Alpaca? Falls back to the legacy suffix filter if the
        guard itself fails, so a guard outage can never invent phantom orders."""
        try:
            return self._get_tradeable_guard().is_tradeable(symbol)
        except Exception as e:
            log.debug(f"[GUARD] classifier failed for {symbol}: {e}")
            return not symbol.endswith("=F") and not symbol.startswith("^")

    def _filter_tradeable_weights(self, target_weights: dict[str, float]) -> dict[str, float]:
        """Drop non-tradeable symbols from order generation with audit logs.

        Ranking/scoring upstream is unaffected — futures and unsupported
        crypto still contribute signals; they are only removed here, at the
        order boundary.
        """
        guard = self._get_tradeable_guard()
        out: dict[str, float] = {}
        for sym, w in target_weights.items():
            if guard.is_tradeable(sym):
                out[sym] = w
                continue
            if guard.enabled:
                _ok, reason = guard.check(sym)
            else:
                reason = "legacy suffix filter"
            log.info(f"[GUARD] Skipping {sym} — not tradeable on Alpaca ({reason})")
        return out

    def _check_short_hard_stops(self, account) -> None:
        """Cover any short that has moved +hard_stop_pct against entry.

        Runs every cycle (intraday loop), independent of the rebalance
        schedule. Submits market BUY-to-cover orders through the normal
        broker path; fills still count toward the daily turnover cap is
        intentionally NOT applied here — a hard-stop cover is a risk exit
        and must not be suppressed by the turnover guard.
        """
        positions = getattr(account, "positions", None) or {}
        short_syms = [s for s, p in positions.items() if float(p.get("quantity", 0)) < 0]
        if not short_syms:
            return

        # Current prices for the shorts only (small, targeted fetch)
        prices: dict[str, float] = {}
        try:
            if hasattr(self.broker, "get_latest_prices"):
                prices = self.broker.get_latest_prices(short_syms)
            else:
                for s in short_syms:
                    prices[s] = self.broker.get_latest_price(s)
        except Exception as e:
            log.debug(f"[SHORT-STOP] price fetch failed: {e}")
            return

        covers = hard_stop_covers(positions, prices, self._short_cfg.hard_stop_pct)
        for sym in covers:
            qty = abs(float(positions[sym].get("quantity", 0)))
            if qty <= 0:
                continue
            order = Order(symbol=sym, side=OrderSide.BUY, quantity=qty, order_type=OrderType.MARKET)
            filled = self.broker.place_order(order)
            if filled.status == OrderStatus.REJECTED:
                log.error(f"[SHORT-STOP] cover REJECTED for {sym}")
                continue
            fill_px = filled.avg_fill_price or prices.get(sym, 0)
            self._daily_gross_traded_usd += qty * fill_px
            if self._persist_turnover:
                self._persist_daily_turnover()
            log.warning(f"[SHORT-STOP] COVERED {sym} qty={qty:.4f} @ ~${fill_px:.2f}")

    def _detect_cash_only_reentry(self) -> None:
        """Detect cash-only state after a circuit breaker liquidation.

        Conditions: positions == 0 AND cash ≈ equity (within 1%).
        When detected, the first rebalance is gated by EWS regime, signal
        quality, and a 50% deployment cap.
        """
        try:
            account = self.broker.get_account()
            positions = self.broker.get_positions()
            has_positions = any(float(p.get("quantity", 0)) > 0 for p in positions.values())
            if has_positions:
                return

            # Cash ≈ equity check (within 1%)
            if account.equity <= 0:
                return
            cash_ratio = account.cash / account.equity
            if cash_ratio < 0.99:
                return

            # Cash-only state detected
            self._reentry_gate_active = True
            # P1-2: Set ramp start date for gradual capital deployment
            if self._reentry_start_date is None:
                self._reentry_start_date = datetime.now(UTC).strftime("%Y-%m-%d")
                self._persist_reentry_date()
            log.warning(
                f"[RE-ENTRY] Cash-only state detected — gating first rebalance "
                f"(equity=${account.equity:,.2f} cash=${account.cash:,.2f} "
                f"positions={len(positions)})"
            )
        except Exception as e:
            log.warning(f"[RE-ENTRY] Detection check failed: {e}")

    def _check_reentry_gates(
        self, ews_colour: str, signals: dict[str, float], max_heat: float
    ) -> tuple[bool, float, str]:
        """Check whether re-entry conditions are met after cash-only detection.

        Returns (allowed, effective_heat, reason).
        - allowed=False means skip this rebalance entirely.
        - effective_heat is capped at reentry_max_deploy_pct on first re-entry.
        """
        if not self._reentry_gate_active:
            return True, max_heat, ""

        # Gate 1: EWS regime must be GREEN or YELLOW
        if ews_colour in ("ORANGE", "RED", "CRITICAL"):
            reason = (
                f"[RE-ENTRY] BLOCKED — EWS regime is {ews_colour} "
                f"(require GREEN or YELLOW for re-entry)"
            )
            log.warning(reason)
            return False, 0.0, reason

        # Gate 2: At least one tradeable symbol with signal >= min_signal_threshold
        tradeable_positive = [
            (sym, sig)
            for sym, sig in signals.items()
            if sig >= self._reentry_min_signal and self._guard_is_tradeable(sym)
        ]
        if not tradeable_positive:
            reason = (
                f"[RE-ENTRY] BLOCKED — no tradeable symbol with signal >= "
                f"{self._reentry_min_signal:.2f} "
                f"(best: {max(signals.values(), default=0):.3f})"
            )
            log.warning(reason)
            return False, 0.0, reason

        # All gates passed — cap deployment at reentry_max_deploy_pct
        capped_heat = min(max_heat, self._reentry_max_deploy_pct)
        log.info(
            f"[RE-ENTRY] Gates passed — EWS={ews_colour}, "
            f"{len(tradeable_positive)} positive signal(s), "
            f"capping deployment at {self._reentry_max_deploy_pct:.0%} "
            f"(heat {max_heat:.0%} → {capped_heat:.0%})"
        )
        return True, capped_heat, ""

    def _cleanup_stale_orders(self) -> None:
        """Cancel all open/pending orders on startup (stale from crashed instances)."""
        if hasattr(self.broker, "cancel_all_open_orders"):
            try:
                count = self.broker.cancel_all_open_orders()
                if count:
                    log.warning(
                        f"[INSTANCE GUARD] Cleaned up {count} stale order(s) from previous instance"
                    )
            except Exception as exc:
                log.warning(f"[INSTANCE GUARD] Stale order cleanup failed: {exc}")

    def _should_rebalance(self, now: datetime) -> bool:
        """
        Determine whether to rebalance on this trading cycle.

        Supports "daily" | "weekly" | "biweekly" | "monthly" | "adaptive".

        Hard guard: regardless of cadence/regime/startup, at least
        min_rebalance_interval_seconds must have elapsed since last rebalance.
        """
        # Startup cooldown: skip the very first rebalance if a prior instance
        # already traded recently (prevents duplicate orders on restart).
        if self._startup_cooldown_active:
            log.info("[DEDUP GUARD] Skipping rebalance — startup cooldown active")
            self._startup_cooldown_active = False
            return False

        # ── Hard 24h minimum interval guard (P0-1) ───────────────────────
        # Runs regardless of startup state, regime, or cadence override.
        # Persisted timestamp survives ECS restarts.
        if self._last_rebalance is not None:
            elapsed = now - self._last_rebalance
            elapsed_s = elapsed.total_seconds()
            if elapsed_s < self._min_rebalance_interval_s:
                elapsed_h = elapsed_s / 3600
                log.info(
                    f"[REBAL] gated: 24h min interval "
                    f"(last_rebalance={self._last_rebalance.strftime('%Y-%m-%d %H:%M:%S')}, "
                    f"elapsed={elapsed_h:.1f}h)"
                )
                return False

        if self._last_rebalance is None:
            return True

        elapsed = now - self._last_rebalance

        if self._rebalance_freq == "daily":
            return elapsed >= timedelta(hours=20)

        if self._rebalance_freq == "weekly":
            return elapsed >= timedelta(days=5) and now.weekday() == 4  # Friday

        if self._rebalance_freq == "biweekly":
            return elapsed >= timedelta(days=14)

        if self._rebalance_freq == "monthly":
            return elapsed >= timedelta(days=25) and now.day <= 3

        if self._rebalance_freq == "adaptive":
            # Get ChoppyDetector score for today (uses latest available prices)
            choppy_score = 0.0
            thr = float(self.config.get("strategy", {}).get("adaptive_weekly_threshold", 0.17))
            try:
                from regime.choppy_regime import ChoppyRegimeDetector

                if hasattr(self, "_price_df_live") and self._price_df_live is not None:
                    vix_col = (
                        self._price_df_live.get("VIX", self._price_df_live.iloc[:, 0])
                        if hasattr(self._price_df_live, "get")
                        else None
                    )
                    if vix_col is not None:
                        choppy_score = ChoppyRegimeDetector().score_today(
                            self._price_df_live, vix_col
                        )
            except Exception as _e:
                log.debug(f"Adaptive schedule: ChoppyDetector failed ({_e}), defaulting to weekly")
                return elapsed >= timedelta(days=5) and now.weekday() == 4

            if choppy_score >= thr:
                # YELLOW/ORANGE/RED → weekly cadence
                log.debug(f"Adaptive: choppy={choppy_score:.3f} >= {thr} → weekly mode")
                return elapsed >= timedelta(days=5) and now.weekday() == 4
            # GREEN → biweekly cadence
            log.debug(f"Adaptive: choppy={choppy_score:.3f} < {thr} → biweekly mode")
            return elapsed >= timedelta(days=14)

        return elapsed >= timedelta(hours=24)

    # ── State persistence helpers ────────────────────────────────────────

    def _persist_rebalance_ts(self, ts: datetime) -> None:
        """Write last-rebalance timestamp to disk so it survives restarts."""
        try:
            self._state.write("last_rebalance.json", {"ts": ts.isoformat()})
        except Exception as e:
            log.debug(f"Failed to persist rebalance ts: {e}")

    def _load_persisted_rebalance_ts(self) -> None:
        """Load persisted last-rebalance timestamp from disk."""
        try:
            data = self._state.read("last_rebalance.json")
            if data:
                ts = datetime.fromisoformat(data["ts"])
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                self._last_rebalance = ts
                log.info(
                    f"Loaded persisted _last_rebalance: {ts.strftime('%Y-%m-%d %H:%M:%S')} UTC"
                )
        except Exception as e:
            log.debug(f"Failed to load persisted rebalance ts: {e}")

    def _persist_daily_turnover(self) -> None:
        """Persist daily turnover state to disk."""
        try:
            self._state.write(
                "daily_turnover.json",
                {
                    "date": self._turnover_date,
                    "gross_traded_usd": self._daily_gross_traded_usd,
                },
            )
        except Exception as e:
            log.debug(f"Failed to persist turnover: {e}")

    def _load_persisted_turnover(self) -> None:
        """Load persisted daily turnover from disk."""
        try:
            data = self._state.read("daily_turnover.json")
            if data:
                today_str = datetime.now(UTC).strftime("%Y-%m-%d")
                if data.get("date") == today_str:
                    self._daily_gross_traded_usd = float(data.get("gross_traded_usd", 0))
                    self._turnover_date = today_str
                    log.info(
                        f"Loaded persisted turnover: "
                        f"${self._daily_gross_traded_usd:,.0f} for {today_str}"
                    )
        except Exception as e:
            log.debug(f"Failed to load persisted turnover: {e}")

    def _persist_reentry_date(self) -> None:
        """Persist re-entry start date to disk."""
        try:
            self._state.write("reentry_start.json", {"date": self._reentry_start_date})
        except Exception as e:
            log.debug(f"Failed to persist reentry date: {e}")

    def _load_persisted_reentry_date(self) -> None:
        """Load persisted re-entry start date from disk."""
        try:
            data = self._state.read("reentry_start.json")
            if data:
                d = data.get("date")
                if d:
                    self._reentry_start_date = d
                    log.info(f"Loaded persisted reentry start: {d}")
        except Exception as e:
            log.debug(f"Failed to load persisted reentry date: {e}")

    def _days_since_reentry(self) -> int:
        """Return number of calendar days since re-entry started."""
        if self._reentry_start_date is None:
            return 999  # effectively no ramp
        try:
            start = datetime.strptime(self._reentry_start_date, "%Y-%m-%d").replace(tzinfo=UTC)
            return (datetime.now(UTC) - start).days
        except Exception:
            return 999

    def _get_reentry_ramp_cap(self) -> float:
        """Return the deployment cap based on days since re-entry."""
        days = self._days_since_reentry()
        if days == 0:
            return self._ramp_day_0_pct
        if days == 1:
            return self._ramp_day_1_pct
        return self._ramp_day_2_plus_pct


if __name__ == "__main__":
    import argparse
    import logging
    from pathlib import Path

    import yaml

    parser = argparse.ArgumentParser(description="Automated Trading Engine")
    parser.add_argument("--mode", choices=["paper", "live", "dry_run"], default="paper")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--loop-interval", type=int, default=60)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("live_engine.__main__")

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        raise SystemExit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    if "system" not in config:
        config["system"] = {}
    config["system"]["mode"] = args.mode
    dry_run = args.mode == "dry_run"

    logger.info("=" * 60)
    logger.info("  AUTOMATED TRADING ENGINE")
    logger.info(f"  Mode:      {args.mode.upper()}")
    logger.info(f"  Config:    {config_path}")
    logger.info(f"  Rebalance: {config.get('rebalance_frequency', 'adaptive')}")
    logger.info(f"  Universe:  {config.get('universe', [])}")
    logger.info(f"  Interval:  {args.loop_interval}s")
    logger.info("=" * 60)

    try:
        engine = LiveEngine(config=config, dry_run=dry_run)
        # Call whichever method actually starts the loop
        start_method = getattr(engine, "start", None) or getattr(engine, "run", None)
        if start_method is None:
            logger.error("LiveEngine has no start() or run() method")
            raise SystemExit(1)
        start_method(loop_interval_seconds=args.loop_interval)
    except KeyboardInterrupt:
        logger.info("Stopped by user (Ctrl+C)")
    except Exception as e:
        logger.critical(f"Engine crashed: {e}", exc_info=True)
        raise SystemExit(1) from e

# ── Options hedge integration (appended) ─────────────────────────────────────
# To activate: set options_hedge_enabled: true in config/settings.yaml


def _init_options_hedge(self):
    """Call from __init__ after other subsystems are ready."""
    try:
        from execution.options_hedge import ProtectivePutHedge

        enabled = self.config.get("options_hedge", {}).get("enabled", False)
        if enabled:
            self._hedge = ProtectivePutHedge(
                broker=self.broker if not self.dry_run else None,
                dry_run=self.dry_run,
            )
            log.info("[Hedge] ProtectivePutHedge initialized")
        else:
            self._hedge = None
    except Exception as e:
        log.warning(f"[Hedge] Could not initialize options hedge: {e}")
        self._hedge = None


def _run_hedge_check(self, choppy_score: float, spy_price: float):
    """Call from _trading_cycle after computing choppy_score."""
    if not hasattr(self, "_hedge") or self._hedge is None:
        return
    try:
        account = self.broker.get_account()
        equity = float(account.equity)
        # Get VIX if available
        vix = 20.0
        try:
            import yfinance as yf

            vix = float(yf.Ticker("^VIX").history(period="2d")["Close"].iloc[-1])
        except Exception:
            pass
        self._hedge.on_regime_change(
            new_score=choppy_score,
            spy_price=spy_price,
            portfolio_equity=equity,
            vix_level=vix,
        )
    except Exception as e:
        log.warning(f"[Hedge] Check failed: {e}")
