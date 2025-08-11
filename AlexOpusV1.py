import logging
import numpy as np
import pandas as pd
import warnings
from datetime import datetime
from typing import Optional, Any

import talib.abstract as ta
from scipy.signal import argrelextrema

import freqtrade.vendor.qtpylib.indicators as qtpylib
from freqtrade.strategy import IStrategy
from freqtrade.persistence import Trade

# Import our new modules
from strategy_constants import *
from strategy.helpers.market_analyzer import MarketAnalyzer
from strategy.helpers.signal_generator import SignalGenerator
from strategy.helpers.risk_manager import RiskManager
from strategy.helpers.performance_optimizer import PerformanceOptimizer
from trade_state_manager import TradeStateManager, TradeState
from mml_exit_system import MMLExitSystem

# Import indicator providers
from strategy.helpers.indicator_provider import IndicatorProvider


warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
logger = logging.getLogger(__name__)

class AlexOpusV1(IStrategy):
    """
    Refactored version of the AlexOpusV1 strategy with a focus on modularity and cleanliness.
    Indicator calculations and helper classes have been moved to separate files.
    Hyperparameters have been replaced with fixed values in strategy_constants.py.
    """
    
    # === STRATEGY CONFIGURATION ===
    timeframe = "15m"
    startup_candle_count: int = 100
    stoploss = -0.15
    trailing_stop = False
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.03
    trailing_only_offset_is_reached = True
    use_custom_stoploss = False
    stoploss_on_exchange = True
    stoploss_on_exchange_interval = STOPLOSS_CHECK_INTERVAL
    position_adjustment_enable = True
    can_short = False
    use_exit_signal = True
    ignore_roi_if_entry_signal = True
    process_only_new_candles = True
    
    # Simplified ROI
    minimal_roi = {
        "0": 100.0,
    }

    # === INITIALIZE COMPONENTS ===
    def __init__(self, config: dict) -> None:
        """
        Initialize all the strategy components and indicator providers.
        """
        super().__init__(config)
        bot_name = self.config["bot_name"]

        # Initialize helper components
        self.state_manager = TradeStateManager(bot_name=bot_name)
        self.market_analyzer = MarketAnalyzer()
        self.signal_generator = SignalGenerator()
        self.risk_manager = RiskManager()
        self.performance_optimizer = PerformanceOptimizer()
        self.mml_exit_system = MMLExitSystem(
            use_emergency_exits=USE_EMERGENCY_EXITS
        )

        # Initialize indicator provider
        self.indicator_provider = IndicatorProvider()

        if ("trading_mode" in self.config) and (self.config["trading_mode"] in ["futures", "margin"]):
            self.can_short = True
        
        # Cache for expensive calculations
        self._indicator_cache = {}
        self._cache_max_size = 100
        self._last_portfolio_check = None
        self._cached_risk_report = None
        
    def bot_start(self, **kwargs) -> None:
        """
        Called once by Freqtrade at the very start of the bot.
        This is the correct place to initialize data and sync states.
        """
        # The bot_start method is the ideal place for our one-time sync.
        self._resync_states_on_startup()
    
    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Populate the dataframe with all necessary indicators.
        This method orchestrates the indicator calculation pipeline, calling the
        various indicator providers in the correct order.
        """
        
        # Check cache
        cache_key = f"{metadata['pair']}_{len(dataframe)}_{dataframe.index[-1] if not dataframe.empty else '0'}"
        if cache_key in self._indicator_cache:
            cached_df = self._indicator_cache[cache_key]
            if not cached_df.empty and not dataframe.empty and (cached_df.index[-1] == dataframe.index[-1]):
                return cached_df
        
        # === BATCH CALCULATE BASIC INDICATORS ===
        dataframe = self.performance_optimizer.batch_calculate_indicators(
            dataframe, 
            ['sma', 'rsi', 'volume_profile']
        )
        
        # === CORE INDICATORS ===
        dataframe['ema50'] = ta.EMA(dataframe['close'], timeperiod=50)
        dataframe['ema100'] = ta.EMA(dataframe['close'], timeperiod=100)
        dataframe['atr'] = ta.ATR(dataframe['high'], dataframe['low'], dataframe['close'])
        
        dataframe['volatility'] = (dataframe['atr'] / dataframe['close']).fillna(0.0)
        
        # === MARKET STRUCTURE ===
        support, resistance = self.market_analyzer.calculate_support_resistance(dataframe)
        dataframe['support'] = support
        dataframe['resistance'] = resistance
        dataframe['trend_change'] = self.market_analyzer.detect_trend_change(dataframe)
        
        dataframe["avg_volume"] = dataframe["volume"].rolling(window=50).mean()
        
        # === TREND STRENGTH INDICATORS ===
        def calc_slope(series, period):
            """Calculate linear regression slope"""
            if len(series) < period:
                return 0
            x = np.arange(period)
            y = series.values
            if np.isnan(y).any():
                return 0
            try:
                slope = np.polyfit(x, y, 1)[0]
                return slope
            except:
                return 0

        dataframe['slope_5'] = dataframe['close'].rolling(5).apply(lambda x: calc_slope(x, 5), raw=False)
        dataframe['slope_10'] = dataframe['close'].rolling(10).apply(lambda x: calc_slope(x, 10), raw=False)
        dataframe['slope_20'] = dataframe['close'].rolling(20).apply(lambda x: calc_slope(x, 20), raw=False)

        dataframe['trend_strength_5'] = dataframe['slope_5'] / dataframe['close'] * 100
        dataframe['trend_strength_10'] = dataframe['slope_10'] / dataframe['close'] * 100
        dataframe['trend_strength_20'] = dataframe['slope_20'] / dataframe['close'] * 100

        dataframe['trend_strength'] = (dataframe['trend_strength_5'] + dataframe['trend_strength_10'] + dataframe['trend_strength_20']) / 3

        strong_threshold = 0.02
        dataframe['strong_uptrend'] = dataframe['trend_strength'] > strong_threshold
        dataframe['strong_downtrend'] = dataframe['trend_strength'] < -strong_threshold
        dataframe['ranging'] = dataframe['trend_strength'].abs() < (strong_threshold * 0.5)
        
        # === ADVANCED INDICATORS (Only if needed) ===
        if metadata['pair'] in DEBUG_PAIRS or self.dp.runmode.value in ['live', 'dry_run']:
            dataframe = self._calculate_advanced_indicators(dataframe, metadata)
        
        # Cache result
        self._update_cache(cache_key, dataframe)
        
        return dataframe

    def _calculate_advanced_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate all advanced indicators by calling the respective providers.
        The order of these calls is important as some indicators depend on others.
        """
        
        # === EXTREMA DETECTION (Optimized) ===
        dataframe = self.indicator_provider.populate_extrema_indicators(dataframe, metadata)
        
        # === MURREY MATH LEVELS (Cached) ===
        dataframe = self.indicator_provider.populate_mml_indicators(dataframe, metadata)
        
        # === ADVANCED MARKET ANALYSIS ===
        if CONFLUENCE_ENABLED:
            dataframe = self.indicator_provider.populate_confluence_indicators(dataframe, metadata)
        
        if VOLUME_ANALYSIS_ENABLED:
            dataframe = self.indicator_provider.populate_volume_indicators(dataframe, metadata)
        
        if MOMENTUM_ANALYSIS_ENABLED:
            dataframe = self.indicator_provider.populate_momentum_indicators(dataframe, metadata)
        
        if STRUCTURE_ANALYSIS_ENABLED:
            dataframe = self.indicator_provider.populate_market_structure_indicators(dataframe, metadata)
        
        # === REGIME DETECTION ===
        if REGIME_CHANGE_ENABLED:
            dataframe = self.indicator_provider.populate_regime_indicators(dataframe, metadata)
        
        # === ENTRY/EXIT SIGNALS ===
        dataframe = self.indicator_provider.populate_signal_indicators(dataframe, metadata)
        
        return dataframe
    
    def _update_cache(self, key: str, dataframe: pd.DataFrame):
        """Update cache with size limit"""
        if len(self._indicator_cache) >= self._cache_max_size:
            # Remove oldest entry
            oldest_key = next(iter(self._indicator_cache))
            del self._indicator_cache[oldest_key]
        
        self._indicator_cache[key] = dataframe.copy()

    def _calculate_entry_zones(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Improved entry zone calculation with better logic"""
        
        # Dynamic zone sizing based on volatility
        atr_pct = (dataframe['atr'] / dataframe['close']).clip(upper=0.05)
        base_zone = 0.005  # 0.5% base
        zone_size = base_zone + (atr_pct * 0.3)  # Scale with volatility
        
        # Long zones - use proper pandas operations
        near_support = (dataframe['close'] / dataframe['support'] - 1).abs() <= zone_size
        near_mml_02 = (dataframe['close'] / dataframe['[2/8]P'] - 1).abs() <= zone_size * 0.8
        near_mml_01 = (dataframe['close'] / dataframe['[1/8]P'] - 1).abs() <= zone_size * 0.5
        near_mml_00 = (dataframe['close'] / dataframe['[0/8]P'] - 1).abs() <= zone_size
        
        dataframe['long_zone_price'] = (near_support | near_mml_02 | near_mml_01 | near_mml_00)
        
        # Quality scoring with weights
        dataframe['long_zone_quality'] = (
            dataframe['long_zone_price'].astype(int) * 2 +  # Price location weight
            (dataframe['rsi'] < 35).astype(int) * 1.5 +
            (dataframe['volume_pressure'] > 0).astype(int) +
            (dataframe['structure_score'] > -1).astype(int) +
            (dataframe['momentum_acceleration'] >= 0).astype(int) * 0.5 +
            (dataframe['minima'] == 1).astype(int) * 2  # At actual bottom
        )
        
        # Zone thresholds
        dataframe['strong_long_zone'] = (dataframe['long_zone_quality'] >= 5).astype(int)
        dataframe['long_zone'] = (dataframe['long_zone_quality'] >= 3.5).astype(int)
        
        # Short zones (mirror logic)
        near_resistance = (dataframe['close'] / dataframe['resistance'] - 1).abs() <= zone_size
        near_mml_68 = (dataframe['close'] / dataframe['[6/8]P'] - 1).abs() <= zone_size * 0.8
        near_mml_78 = (dataframe['close'] / dataframe['[7/8]P'] - 1).abs() <= zone_size * 0.5
        near_mml_88 = (dataframe['close'] / dataframe['[8/8]P'] - 1).abs() <= zone_size
        
        dataframe['short_zone_price'] = (near_resistance | near_mml_68 | near_mml_78 | near_mml_88)
        
        dataframe['short_zone_quality'] = (
            dataframe['short_zone_price'].astype(int) * 2 +
            (dataframe['rsi'] > 65).astype(int) * 1.5 +
            (dataframe['volume_pressure'] < 0).astype(int) +
            (dataframe['structure_score'] < 1).astype(int) +
            (dataframe['momentum_acceleration'] <= 0).astype(int) * 0.5 +
            (dataframe['maxima'] == 1).astype(int) * 2
        )
        
        dataframe['strong_short_zone'] = (dataframe['short_zone_quality'] >= 5).astype(int)
        dataframe['short_zone'] = (dataframe['short_zone_quality'] >= 3.5).astype(int)
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """Comprehensive entry logic using zones with all filters and state management"""
        
        # Initialize entry columns
        dataframe['enter_long'] = 0
        dataframe['enter_short'] = 0
        dataframe['enter_tag'] = ''
        
        # State check - don't enter if not allowed
        if not self.state_manager.should_allow_entry(metadata['pair']):
            return dataframe
        
        # Portfolio risk check
        allow_trade, risk_report = self.check_portfolio_risk()
        if not allow_trade:
            logger.info(f"{metadata['pair']} Entries blocked by portfolio risk: {risk_report['reasons']}")
            return dataframe
        
        # Calculate entry zones
        dataframe = self._calculate_entry_zones(dataframe)
        
        # Get market conditions
        market_conditions = self.get_market_conditions(metadata['pair'], dataframe)
        
        # === LONG ENTRY CONDITIONS ===
        
        # High Quality Long Entry (using zones)
        high_quality_long = (
            # Must be in a zone
            (dataframe['strong_long_zone'] == 1) &  # Strong zone preferred
            # Core requirements
            (dataframe['ultimate_score'] > (ULTIMATE_SCORE_THRESHOLD / 5.0)) &
            (dataframe['signal_strength'] >= 5) &
            (dataframe['confluence_score'] >= CONFLUENCE_THRESHOLD) &
            # Volume and momentum
            (dataframe['volume_strength'] > VOLUME_THRESHOLD) &
            (dataframe['momentum_quality'] >= MOMENTUM_THRESHOLD) &
            (dataframe['volume_pressure'] > VOLUME_PRESSURE_THRESHOLD) &
            # Trend alignment
            (dataframe['close'] > dataframe['ema50']) &
            # Risk filters
            (dataframe['rsi'] > 25) & (dataframe['rsi'] < 65) &
            # Structure confirmation
            (dataframe['structure_score'] > STRUCTURE_SCORE_THRESHOLD) &
            # No regime change
            (~dataframe.get('regime_alert', False))
        )
        
        # Apply additional filters based on parameters
        if REQUIRE_VOLUME_CONFIRMATION:
            high_quality_long &= (dataframe['volume_trend'] == 1)
        
        if REQUIRE_MOMENTUM_CONFIRMATION:
            high_quality_long &= (dataframe['momentum_acceleration'] > 0)
        
        if REQUIRE_STRUCTURE_CONFIRMATION:
            high_quality_long &= (dataframe['structure_break_up'] == 1)
        
        # Medium Quality Long Entry (zones but relaxed conditions)
        medium_quality_long = (
            # Not already high quality
            ~high_quality_long &
            # Must be in a zone (regular zone ok)
            (dataframe['long_zone'] == 1) &
            # Relaxed core requirements
            (dataframe['ultimate_score'] > (ULTIMATE_SCORE_THRESHOLD / 5.0) * 0.7) &
            (dataframe['signal_strength'] >= 4) &
            (dataframe['confluence_score'] >= 2) &
            # Basic volume and momentum
            (dataframe['volume_strength'] > 1.0) &
            (dataframe['momentum_quality'] >= 2) &
            # Trend can be neutral
            (dataframe['close'] > dataframe['ema100']) &
            # Wider RSI range
            (dataframe['rsi'] > 20) & (dataframe['rsi'] < 70) &
            # Basic DI confirmation
            (dataframe['DI_catch'] == 0)
        )
        
        # Backup Long Entry (zone-based opportunistic)
        backup_long = (
            # Not already entered
            ~high_quality_long & ~medium_quality_long &
            # Strong zone is enough with basic confirmation
            (dataframe['strong_long_zone'] == 1) &
            # Minimal requirements
            (dataframe['ultimate_score'] > 0.5) &
            (dataframe['signal_strength'] >= 3) &
            # Oversold bounce
            (dataframe['rsi'] < 30) &
            (dataframe['minima'] == 1) &  # Actual bottom for backup
            # Volume spike (panic selling)
            (dataframe['volume'] > dataframe['avg_volume'] * 2.0) &
            # Not in strong downtrend
            (~dataframe.get('strong_downtrend', False))
        )
        
        # === SHORT ENTRY CONDITIONS (if enabled) ===
        
        if self.can_short:
            # High Quality Short Entry
            high_quality_short = (
                # Must be in a zone
                (dataframe['strong_short_zone'] == 1) &
                # Core requirements (inverted)
                (dataframe['ultimate_score'] < 0.5) &
                (dataframe['signal_strength'] <= 2) &
                (dataframe['confluence_score'] <= 1) &
                # Volume and momentum
                (dataframe['volume_pressure'] < -VOLUME_PRESSURE_THRESHOLD) &
                (dataframe['momentum_quality'] <= 1) &
                (dataframe['volume_strength'] > VOLUME_THRESHOLD) &
                # Trend alignment
                (dataframe['close'] < dataframe['ema50']) &
                # Risk filters
                (dataframe['rsi'] > 35) & (dataframe['rsi'] < 75) &
                # Structure confirmation
                (dataframe['structure_score'] < -STRUCTURE_SCORE_THRESHOLD) &
                # No regime change
                (~dataframe.get('regime_alert', False))
            )
            
            # Medium Quality Short Entry
            medium_quality_short = (
                ~high_quality_short &
                (dataframe['short_zone'] == 1) &
                (dataframe['ultimate_score'] < 0.7) &
                (dataframe['signal_strength'] <= 3) &
                (dataframe['volume_pressure'] < 0) &
                (dataframe['momentum_quality'] <= 2) &
                (dataframe['close'] < dataframe['ema100']) &
                (dataframe['rsi'] > 30) & (dataframe['rsi'] < 80) &
                (dataframe['DI_catch'] == 1)
            )
                
        # === AVOID PROBLEMATIC CONDITIONS ===
        
        # Don't enter during flash moves or high volatility
        avoid_entry = (
            dataframe.get('flash_move', False) |
            dataframe.get('regime_alert', False) |
            (dataframe.get('volatility', 0) > HIGH_VOLATILITY_THRESHOLD * 1.5)
        )
        
        high_quality_long &= ~avoid_entry
        medium_quality_long &= ~avoid_entry
        backup_long &= ~avoid_entry
        
        if self.can_short:
            high_quality_short &= ~avoid_entry
            medium_quality_short &= ~avoid_entry
        
        # === APPLY ENTRIES WITH PROPER TAGS ===
        
        # Long entries (priority: high > medium > backup)
        dataframe.loc[high_quality_long, 'enter_long'] = 1
        dataframe.loc[high_quality_long, 'enter_tag'] = f'HQ_zone'
        
        # Only apply medium if no high quality
        medium_long_mask = medium_quality_long & (dataframe['enter_long'] == 0)
        dataframe.loc[medium_long_mask, 'enter_long'] = 1
        dataframe.loc[medium_long_mask, 'enter_tag'] = f'MQ_zone'
        
        # Only apply backup if no other entry
        backup_long_mask = backup_long & (dataframe['enter_long'] == 0)
        dataframe.loc[backup_long_mask, 'enter_long'] = 1
        dataframe.loc[backup_long_mask, 'enter_tag'] = f'backup_zone'
        
        # Short entries
        if self.can_short:
            dataframe.loc[high_quality_short, 'enter_short'] = 1
            dataframe.loc[high_quality_short, 'enter_tag'] = f'HQ_short_zone'
            
            medium_short_mask = medium_quality_short & (dataframe['enter_short'] == 0)
            dataframe.loc[medium_short_mask, 'enter_short'] = 1
            dataframe.loc[medium_short_mask, 'enter_tag'] = f'MQ_short_zone'
        
        # === STATE MANAGEMENT UPDATES ===
        
        if dataframe['enter_long'].any():
            # Get the last signal details
            last_long_idx = dataframe[dataframe['enter_long'] == 1].index[-1]
            last_long = dataframe.loc[last_long_idx]
            
            # Determine quality from tag
            quality = 'high' if 'HQ' in last_long['enter_tag'] else 'medium' if 'MQ' in last_long['enter_tag'] else 'backup'
            
            # Comprehensive metadata
            entry_metadata = {
                'quality': quality,
                'score': float(last_long.get('ultimate_score', 0)),
                'confluence': int(last_long.get('confluence_score', 0)),
                'signal_strength': int(last_long.get('signal_strength', 0)),
                'momentum_quality': int(last_long.get('momentum_quality', 0)),
                'volume_pressure': float(last_long.get('volume_pressure', 0)),
                'structure_score': float(last_long.get('structure_score', 0)),
                'entry_type': 'long',
                'entry_zone': 'strong' if last_long.get('strong_long_zone', 0) == 1 else 'regular',
                'entry_price': float(last_long['close']),
                'entry_rsi': float(last_long['rsi']),
                'entry_time': datetime.now(),
                'market_health': market_conditions['market_health']
            }
            
            # self.state_manager.transition(
            #     metadata['pair'], 
            #     TradeState.ENTERING,
            #     entry_metadata
            # )
            
            # Log entry details for major pairs
            if metadata['pair'] in DEBUG_PAIRS:
                logger.info(f"{metadata['pair']} LONG Entry: {last_long['enter_tag']} | "
                        f"Score: {entry_metadata['score']:.2f} | "
                        f"Zone: {entry_metadata['entry_zone']} | "
                        f"Market Health: {entry_metadata['market_health']}/10")
        
        if self.can_short and dataframe['enter_short'].any():
            last_short_idx = dataframe[dataframe['enter_short'] == 1].index[-1]
            last_short = dataframe.loc[last_short_idx]
            
            quality = 'high' if 'HQ' in last_short['enter_tag'] else 'medium'
            
            entry_metadata = {
                'quality': quality,
                'score': float(last_short.get('ultimate_score', 0)),
                'confluence': int(last_short.get('confluence_score', 0)),
                'signal_strength': int(last_short.get('signal_strength', 0)),
                'momentum_quality': int(last_short.get('momentum_quality', 0)),
                'volume_pressure': float(last_short.get('volume_pressure', 0)),
                'structure_score': float(last_short.get('structure_score', 0)),
                'entry_type': 'short',
                'entry_zone': 'strong' if last_short.get('strong_short_zone', 0) == 1 else 'regular',
                'entry_price': float(last_short['close']),
                'entry_rsi': float(last_short['rsi']),
                'entry_time': datetime.now(),
                'market_health': market_conditions['market_health']
            }
            
            # self.state_manager.transition(
            #     metadata['pair'], 
            #     TradeState.ENTERING,
            #     entry_metadata
            # )
        
        # === PERFORMANCE LOGGING ===
        
        if metadata['pair'] in DEBUG_PAIRS and (dataframe['enter_long'].any() or dataframe['enter_short'].any()):
            zones_found = {
                'long_zones': dataframe['long_zone'].sum(),
                'strong_long_zones': dataframe['strong_long_zone'].sum(),
                'short_zones': dataframe['short_zone'].sum(),
                'strong_short_zones': dataframe['strong_short_zone'].sum()
            }
            logger.debug(f"{metadata['pair']} Zones in period: {zones_found}")
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """Enhanced exit logic with multiple exit systems"""
        
        # Skip exit logic if entry on current candle
        if (dataframe.iloc[-1]['enter_long'] == 1) or (dataframe.iloc[-1].get('enter_short', 0) == 1):
            logger.info(f"Entry signal on current candle for {metadata['pair']}. Skipping exit logic.")
            return dataframe
        
        # Initialize exit columns
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        dataframe['exit_tag'] = ''
        
        # Check for forced exits from state manager
        if self.state_manager.should_force_exit(metadata['pair']):
            dataframe.iloc[-1, dataframe.columns.get_loc('exit_long')] = 1
            if self.can_short:
                dataframe.iloc[-1, dataframe.columns.get_loc('exit_short')] = 1
            dataframe.iloc[-1, dataframe.columns.get_loc('exit_tag')] = 'forced_timeout'
            self.state_manager.transition(metadata['pair'], TradeState.EXITING)
            return dataframe
        
        # Choose exit system based on parameters
        if USE_MML_EXITS:
            dataframe = self.mml_exit_system.calculate_exits_with_state(
                dataframe, 
                self.state_manager,
                metadata['pair'],
                can_short=self.can_short
            )
            
            # Now log if exits were triggered
            if dataframe['exit_long'].any():
                idx = dataframe.index[dataframe['exit_long'] == 1][-1]
                logger.info(f"{metadata['pair']} MML Exit (long): {self.mml_exit_system.get_exit_reason(dataframe, idx, 'long')}")
            
            if self.can_short and dataframe['exit_short'].any():
                idx = dataframe.index[dataframe['exit_short'] == 1][-1]
                logger.info(f"{metadata['pair']} MML Exit (short): {self.mml_exit_system.get_exit_reason(dataframe, idx, 'short')}")
        
        elif USE_SIMPLE_EXITS:
            dataframe = self._apply_simple_exits(dataframe)
        
        else:
            # Hybrid approach
            mml_df = self.mml_exit_system.calculate_exits_with_state(
                dataframe.copy(), 
                self.state_manager,
                metadata['pair'],
                can_short=self.can_short
            )
            simple_df = self._apply_simple_exits(dataframe.copy())
            
            dataframe['exit_long'] = (mml_df['exit_long'] | simple_df['exit_long']).astype(int)
            if self.can_short:
                dataframe['exit_short'] = (mml_df['exit_short'] | simple_df['exit_short']).astype(int)
            
            dataframe['exit_tag'] = mml_df['exit_tag'].where(
                mml_df['exit_tag'] != '', 
                simple_df['exit_tag']
            )
        
        # Update state manager on exits
        if dataframe['exit_long'].any() or dataframe.get('exit_short', pd.Series()).any():
            last_exit_idx = dataframe[(dataframe['exit_long'] == 1) | (dataframe.get('exit_short', 0) == 1)].index[-1]
            exit_tag = dataframe.loc[last_exit_idx, 'exit_tag']
            
            if 'Emergency' in exit_tag:
                self.state_manager.transition(metadata['pair'], TradeState.EMERGENCY_EXIT)
            else:
                self.state_manager.transition(metadata['pair'], TradeState.EXITING)
        
        return dataframe
    
    def _apply_simple_exits(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Simple exit system as fallback"""
        
        # Exit on opposite signal
        if 'enter_short' in dataframe.columns:
            dataframe.loc[dataframe['enter_short'] == 1, 'exit_long'] = 1
            dataframe.loc[dataframe['enter_short'] == 1, 'exit_tag'] = 'opposite_signal'
        
        if 'enter_long' in dataframe.columns:
            dataframe.loc[dataframe['enter_long'] == 1, 'exit_short'] = 1
            dataframe.loc[dataframe['enter_long'] == 1, 'exit_tag'] = 'opposite_signal'
        
        return dataframe

    @property
    def protections(self):
        prot = [{"method": "CooldownPeriod", "stop_duration_candles": COOLDOWN_LOOKBACK}]
        if USE_STOP_PROTECTION:
            prot.append({
                "method": "StoplossGuard",
                "lookback_period_candles": 72,
                "trade_limit": 2,
                "stop_duration_candles": STOP_DURATION,
                "only_per_pair": False,
            })
        return prot
    
    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                        proposed_stake: float, min_stake: Optional[float], max_stake: float,
                        leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        """Improved stake calculation using risk manager"""
        
        try:
            portfolio_value = self.wallets.get_total_stake_amount()
        except:
            portfolio_value = 1000.0
        
        # Get dynamic stop loss
        dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        if not dataframe.empty:
            stop_loss_pct = self.risk_manager.calculate_dynamic_stop_loss(
                dataframe, 
                len(dataframe) - 1
            )
        else:
            stop_loss_pct = abs(self.stoploss)
        
        position_size = self.risk_manager.calculate_position_size(
            portfolio_value=portfolio_value,
            risk_per_trade=RISK_PER_TRADE,
            stop_loss_pct=stop_loss_pct,
            current_price=current_rate,  # Added this!
            max_position_pct=0.1
        )
        
        # Apply quality-based adjustments
        trade_quality = self.state_manager.get_trade_quality(pair)
        quality_multiplier = {'high': 1.2, 'medium': 1.0, 'backup': 0.8}.get(trade_quality, 0.8)
        position_size *= quality_multiplier
        
        # Ensure within limits
        position_size = max(min_stake or 0, min(position_size, max_stake))
        
        logger.info(f"{pair} Position: {position_size:.2f} USDT @ {current_rate:.4f} "
                f"(Quality: {trade_quality}, Stop: {stop_loss_pct:.2%})")
        
        return position_size
    
    def _check_time_based_dca(self, trade: Trade) -> bool:
        """Check if enough time has passed for DCA"""
        if trade.open_date_utc:
            time_open = (datetime.now() - trade.open_date_utc.replace(tzinfo=None)).total_seconds() / 3600
            # Allow DCA every 4 hours minimum
            min_hours_between_dca = 4 * max(1, trade.nr_of_successful_entries)
            return time_open >= min_hours_between_dca
        return False

    def should_dca(self, trade: Trade, current_profit: float, last_candle: pd.Series) -> tuple[bool, str]:
        """More flexible DCA logic with reason"""
        
        # Basic checks
        if current_profit >= INITIAL_SAFETY_ORDER_TRIGGER:
            return False, "profit_above_threshold"
        
        if trade.nr_of_successful_entries > MAX_SAFETY_ORDERS:
            return False, "max_orders_reached"
        
        if not self.state_manager.should_allow_dca(trade.pair):
            return False, "state_not_allowing"
        
        # Multiple DCA triggers with scores
        dca_triggers = {
            'support_bounce': {
                'condition': last_candle.get('near_support', 0) == 1,
                'score': 3,
                'reason': 'at_support'
            },
            'mml_support': {
                'condition': last_candle.get('near_mml', 0) >= 1,
                'score': 3,
                'reason': 'at_mml_level'
            },
            'oversold': {
                'condition': last_candle['rsi'] < 30,
                'score': 2,
                'reason': 'rsi_oversold'
            },
            'extreme_oversold': {
                'condition': last_candle['rsi'] < 20,
                'score': 4,
                'reason': 'rsi_extreme_oversold'
            },
            'volume_spike': {
                'condition': last_candle.get('volume_spike', 0) == 1 and last_candle['close'] < last_candle['open'],
                'score': 2,
                'reason': 'panic_selling'
            },
            'momentum_reversal': {
                'condition': last_candle.get('minima', 0) == 1 or last_candle.get('momentum_acceleration', 0) > 0,
                'score': 2,
                'reason': 'momentum_reversal'
            },
            'structure_support': {
                'condition': last_candle.get('structure_score', 0) > 0 and current_profit < -0.05,
                'score': 2,
                'reason': 'bullish_structure'
            },
            'time_based': {
                'condition': self._check_time_based_dca(trade) and current_profit < -0.03,
                'score': 1,
                'reason': 'time_based_dca'
            }
        }
        
        # Calculate total score and active triggers
        total_score = 0
        active_triggers = []
        
        for trigger_name, trigger_data in dca_triggers.items():
            if trigger_data['condition']:
                total_score += trigger_data['score']
                active_triggers.append(trigger_data['reason'])
        
        # Need minimum score of 4 (at least 2 meaningful triggers)
        min_score_required = 4
        
        # Adjust requirement based on number of existing DCAs
        if trade.nr_of_successful_entries >= 2:
            min_score_required = 6  # Higher requirement for 3rd+ DCA
        
        should_dca_now = total_score >= min_score_required
        reason = f"score_{total_score}_triggers_{'_'.join(active_triggers)}" if active_triggers else "no_triggers"
        
        return should_dca_now, reason

    def adjust_trade_position(self, trade: Trade, current_time: datetime, 
                            current_rate: float, current_profit: float,
                            min_stake: Optional[float], max_stake: float,
                            current_entry_rate: float, current_exit_rate: float,
                            current_entry_profit: float, current_exit_profit: float,
                            **kwargs) -> Optional[float]:
        """Optimized DCA with profit-taking"""
        
        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if dataframe.empty:
            return None
        
        last_candle = dataframe.iloc[-1]
        
        # Update state on first fill
        if self.state_manager.get_state(trade.pair) == TradeState.ENTERING:
            self.state_manager.transition(trade.pair, TradeState.MANAGING)
        
        # === PROFIT TAKING (New!) ===
        if current_profit > 0.02:  # 2% profit
            # Check for partial exit conditions
            should_take_profit = False
            profit_reason = ""
            
            # Multiple profit-taking triggers
            if current_profit > 0.05 and last_candle.get('maxima', 0) == 1:
                should_take_profit = True
                profit_reason = "5%_at_peak"
            elif current_profit > 0.08:
                should_take_profit = True
                profit_reason = "8%_target"
            elif current_profit > 0.03 and last_candle.get('exit_pressure', 0) > 4:
                should_take_profit = True
                profit_reason = "3%_exit_pressure"
            
            if should_take_profit:
                # Calculate amount to sell (25-50% of position)
                sell_percentage = 0.33 if current_profit < 0.05 else 0.5
                sell_amount = trade.amount * sell_percentage
                
                logger.info(f"{trade.pair} Profit taking: {profit_reason} | "
                        f"Profit: {current_profit:.2%} | Selling: {sell_percentage:.0%}")
                
                self.state_manager.transition(trade.pair, TradeState.SCALING_OUT)
                return -sell_amount  # Negative for selling
        
        # === DCA LOGIC ===
        should_dca_now, dca_reason = self.should_dca(trade, current_profit, last_candle)
        
        if should_dca_now:
            self.state_manager.transition(trade.pair, TradeState.SCALING_IN)
            
            order_num = trade.nr_of_successful_entries
            base_amount = min_stake or 10.0
            
            # Dynamic scaling based on conditions
            scale_factor = SAFETY_ORDER_VOLUME_SCALE ** order_num
            
            # Adjust for market conditions
            if last_candle.get('regime_alert', False):
                scale_factor *= 0.5  # Reduce DCA in regime change
            elif current_profit < -0.10:
                scale_factor *= 1.5  # Increase DCA in deep loss
            
            dca_amount = min(base_amount * scale_factor, max_stake)
            
            logger.info(f"{trade.pair} DCA #{order_num}: {dca_reason} | "
                    f"Loss: {current_profit:.2%} | Amount: {dca_amount:.2f}")
            
            return dca_amount
        
        return None
    
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                           rate: float, time_in_force: str, current_time: datetime,
                           entry_tag: Optional[str], side: str, **kwargs) -> bool:
        # Portfolio risk check
        allow_trade, risk_report = self.check_portfolio_risk()
        
        if not allow_trade:
            logger.warning(f"{pair} Entry blocked - Portfolio risk: {risk_report['risk_level']} "
                        f"Reasons: {', '.join(risk_report['reasons'])}")
            return False
        
        # Log portfolio state
        if risk_report['risk_level'] != 'low':
            logger.info(f"Portfolio risk level: {risk_report['risk_level']} - {risk_report}")
        
        # Additional pair-specific checks
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if not dataframe.empty:
            market_conditions = self.get_market_conditions(pair, dataframe)
            
            # Don't enter in extreme conditions
            if market_conditions['regime_change']:
                logger.warning(f"{pair} Entry blocked - Regime change detected")
                return False
            
            if market_conditions['market_health'] < 3:
                logger.warning(f"{pair} Entry blocked - Poor market health: {market_conditions['market_health']}")
                return False
        
        # Map entry_tag to a normalized quality
        tag = entry_tag or ''
        if 'HQ' in tag:
            quality = 'high'
        elif 'MQ' in tag:
            quality = 'medium'
        elif 'backup' in tag:
            quality = 'backup'
        else:
            quality = 'unknown'
        
        # Update state to managing after successful entry
        entry_metadata = {
            'quality': quality,
            'entry_type': side,
            'entry_price': rate,
            'entry_time': current_time,
            'entry_tag': tag
        }
        self.state_manager.transition(pair, TradeState.ENTERING, entry_metadata)
        
        return True
    
    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str,
                          amount: float, rate: float, time_in_force: str,
                          exit_reason: str, current_time: datetime, **kwargs) -> bool:
        """Enhanced exit confirmation with state management"""
        
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        
        if dataframe is not None and not dataframe.empty:
            last_idx = dataframe.index[-1]
            
            # Calculate exit quality
            exit_quality = self.mml_exit_system.calculate_exit_quality(
                df=dataframe,
                exit_row_idx=last_idx,
                entry_price=trade.open_rate,
                exit_type='long' if trade.is_long else 'short'
            )
            
            # Log the quality metrics
            logger.info(f"{pair} Exit Quality Score: {exit_quality['score']:.1f}/10 | "
                       f"PnL: {exit_quality['pnl_pct']:.2f}% | "
                       f"Reasons: {exit_quality['reasons']}")
            
            # You could also store this in trade metadata for analysis
            if hasattr(trade, 'custom_exit_quality'):
                trade.custom_exit_quality = exit_quality['score']
                
        # Always allow emergency exits
        if self.state_manager.get_state(pair) == TradeState.EMERGENCY_EXIT:
            self.state_manager.reset_state(pair)
            return True
        
        # Check exit reason
        always_allow = ['roi', 'stop_loss', 'stoploss', 'trailing_stop_loss']
        if exit_reason in always_allow:
            self.state_manager.reset_state(pair)
            return True
        
        # For partial exits, update state
        if amount < trade.amount:
            self.state_manager.transition(pair, TradeState.SCALING_OUT)
        else:
            self.state_manager.transition(pair, TradeState.EXITING)
        
        return True
    
    def get_market_conditions(self, pair: str, dataframe: pd.DataFrame) -> dict[str, Any]:
        """Analyze current market conditions"""
        
        # Get recent data
        recent_data = dataframe.tail(20)
        current = dataframe.iloc[-1]
        
        conditions = {
            # Trend Analysis
            'bullish': current['close'] > current['ema50'] and current['ema50'] > current['ema100'],
            'bearish': current['close'] < current['ema50'] and current['ema50'] < current['ema100'],
            'ranging': abs(current.get('trend_strength', 0)) < 0.01,
            
            # Trend Strength
            'strong_trend': abs(current.get('trend_strength', 0)) > TREND_STRENGTH_THRESHOLD,
            'trend_direction': 'up' if current.get('trend_strength', 0) > 0 else 'down',
            'trend_strength_value': current.get('trend_strength', 0),
            
            # Volatility
            'high_volatility': current.get('volatility', 0) > HIGH_VOLATILITY_THRESHOLD,
            'volatility_value': current.get('volatility', 0),
            'atr_percentage': (current['atr'] / current['close']) if current['close'] > 0 else 0,
            
            # Volume
            'high_volume': current['volume'] > current.get('avg_volume', current['volume']) * 1.5,
            'low_volume': current['volume'] < current.get('avg_volume', current['volume']) * 0.7,
            'volume_trend': 'increasing' if recent_data['volume'].is_monotonic_increasing else 'decreasing',
            
            # Momentum
            'strong_momentum': current.get('momentum_quality', 0) >= 4,
            'weak_momentum': current.get('momentum_quality', 0) <= 1,
            'momentum_shifting': current.get('momentum_acceleration', 0) != 0,
            
            # Market Structure
            'at_resistance': current.get('near_resistance', 0) == 1,
            'at_support': current.get('near_support', 0) == 1,
            'structure_bullish': current.get('structure_score', 0) > 2,
            'structure_bearish': current.get('structure_score', 0) < -2,
            
            # Risk Indicators
            'overbought': current['rsi'] > 70,
            'oversold': current['rsi'] < 30,
            'extreme_move': abs(recent_data['close'].pct_change().sum()) > 0.10,  # 10% move
            
            # Regime
            'regime_change': current.get('regime_alert', False),
            'flash_move': current.get('flash_move', False),
            
            # Overall Market Health Score (0-10)
            'market_health': 0  # Calculated below
        }
        
        # Calculate market health score
        health_score = 5  # Neutral start
        
        # Positive factors
        if conditions['bullish']: health_score += 1
        if conditions['strong_momentum']: health_score += 1
        if conditions['structure_bullish']: health_score += 1
        if not conditions['high_volatility']: health_score += 1
        
        # Negative factors
        if conditions['bearish']: health_score -= 1
        if conditions['weak_momentum']: health_score -= 1
        if conditions['structure_bearish']: health_score -= 1
        if conditions['regime_change']: health_score -= 2
        if conditions['extreme_move']: health_score -= 1
        
        conditions['market_health'] = max(0, min(10, health_score))
        
        return conditions
    
    def check_portfolio_risk(self) -> tuple[bool, dict[str, Any]]:
        
        current_time = datetime.now()
        # Only recalculate every 5 minutes
        if self._last_portfolio_check and (current_time - self._last_portfolio_check).seconds < 300:
            return True, self._cached_risk_report
        
        """Portfolio-wide risk checks"""
        try:
            open_trades = Trade.get_open_trades()
            
            risk_report = {
                'allow_new_trades': True,
                'risk_level': 'low',
                'reasons': [],
                'metrics': {}
            }
            
            if not open_trades:
                return True, risk_report
            
            # # 1. Maximum position check
            # max_open_trades = 6  # Adjust as needed
            # if len(open_trades) >= max_open_trades:
            #     risk_report['allow_new_trades'] = False
            #     risk_report['reasons'].append(f"max_positions_reached_{len(open_trades)}")
            
            # 2. Correlation and Concentration Risk
            open_pairs = [t.pair for t in open_trades]
            if len(open_pairs) > 1:
                # Call the corrected correlation check from the RiskManager
                correlation_report = self.risk_manager.check_correlation_risk(
                    pairs=open_pairs,
                    dp=self.dp,
                    timeframe=self.timeframe,
                    correlation_threshold=MAX_CORRELATION
                )
                if correlation_report['risk_level'] == 'high':
                    risk_report['allow_new_trades'] = False
                    # Add a descriptive reason about which pairs are correlated
                    reason_str = f"high_correlation_{correlation_report['high_correlation_pairs']}"
                    risk_report['reasons'].append(reason_str)
                    
            total_profit_loss = 0
            total_stake = 0
            total_loss_ratio = 0
            losing_trades_count = 0
            winning_trades_count = 0

            # Efficiently loop through trades ONCE to get all rate-dependent data
            for trade in open_trades:
                dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
                if dataframe.empty:
                    continue

                current_rate = dataframe.iloc[-1]['close']
                total_stake += trade.stake_amount

                # Calculate absolute profit
                total_profit_loss += trade.calc_profit(rate=current_rate)

                # Calculate profit ratio and categorize trades
                profit_ratio = trade.calc_profit_ratio(rate=current_rate)
                if profit_ratio < 0:
                    losing_trades_count += 1
                    total_loss_ratio += profit_ratio
                else:
                    winning_trades_count += 1 
                    
            # 3. Calculate current drawdown          
            if total_stake > 0:
                current_drawdown = abs(min(0, total_profit_loss / total_stake))
                risk_report['metrics']['drawdown_pct'] = current_drawdown
                
                if current_drawdown > 0.15:  # 15% drawdown
                    risk_report['allow_new_trades'] = False
                    risk_report['reasons'].append(f"high_drawdown_{current_drawdown:.1%}")
                    risk_report['risk_level'] = 'high'
            
            # 4. Check losing trades           
            risk_report['metrics']['losing_trades'] = losing_trades_count
            risk_report['metrics']['winning_trades'] = winning_trades_count
            
            if losing_trades_count > 3:
                risk_report['allow_new_trades'] = False
                risk_report['reasons'].append(f"too_many_losers_{losing_trades_count}")
                risk_report['risk_level'] = 'medium'
            
            # 5. Check average loss
            if losing_trades_count > 0:
                avg_loss = total_loss_ratio / losing_trades_count
                risk_report['metrics']['avg_loss'] = avg_loss
                
                if avg_loss < -0.05:  # Average loss > 5%
                    risk_report['allow_new_trades'] = False
                    risk_report['reasons'].append(f"high_avg_loss_{avg_loss:.1%}")
            
            # 6. Time exposure check
            oldest_trade = min(open_trades, key=lambda t: t.open_date_utc) if open_trades else None
            if oldest_trade:
                hours_open = (datetime.now() - oldest_trade.open_date_utc.replace(tzinfo=None)).total_seconds() / 3600
                if hours_open > 72:  # 3 days
                    risk_report['risk_level'] = 'medium'
                    risk_report['reasons'].append(f"old_positions_{hours_open:.0f}h")
            
            # 7. Volatility exposure
            high_volatility_trades = 0
            for trade in open_trades:
                df, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
                if not df.empty and df.iloc[-1].get('volatility', 0) > HIGH_VOLATILITY_THRESHOLD:
                    high_volatility_trades += 1
            
            if high_volatility_trades > 2:
                risk_report['allow_new_trades'] = False
                risk_report['reasons'].append(f"high_volatility_exposure_{high_volatility_trades}")
            
            # Determine overall risk level
            if not risk_report['allow_new_trades']:
                if len(risk_report['reasons']) > 2:
                    risk_report['risk_level'] = 'high'
                else:
                    risk_report['risk_level'] = 'medium'
            
            self._last_portfolio_check = current_time
            self._cached_risk_report = risk_report
            return risk_report['allow_new_trades'], risk_report
            
        except Exception as e:
            logger.error(f"Portfolio risk check failed: {e}")
            return True, {'allow_new_trades': True, 'risk_level': 'unknown', 'error': str(e)}
        
    def _resync_states_on_startup(self):
        """
        Checks for open trades at startup and forces the state manager to
        be in sync with the reality of the database.
        """
        # This check is crucial. We only want this to run ONCE.
        if hasattr(self, '_states_synced') and self._states_synced:
            return

        logger.info("Performing one-time state synchronization on startup...")

        try:
            # Use Freqtrade's official way to get all open trades
            open_trades = Trade.get_open_trades()

            for trade in open_trades:
                pair = trade.pair
                current_state = self.state_manager.get_state(pair)

                # If a trade is open but the state manager thinks it's IDLE, there's a mismatch.
                if current_state == TradeState.IDLE:
                    logger.warning(
                        f"State mismatch detected for {pair}. "
                        f"Trade is open, but state is IDLE. Forcing state to MANAGING."
                    )
                    # We don't have the original entry metadata, so we create a placeholder.
                    # This is better than having an invalid state.
                    placeholder_metadata = {
                        'quality': 'unknown_resynced',
                        'entry_type': 'long' if not trade.is_short else 'short',
                        'entry_reason': 'resynced_on_startup'
                    }
                    self.state_manager.transition(pair, TradeState.MANAGING, placeholder_metadata)

            self._states_synced = True
            logger.info("State synchronization complete.")

        except Exception as e:
            logger.error(f"Could not perform state synchronization on startup: {e}")
            # Mark as synced even on error to avoid retrying constantly.
            self._states_synced = True