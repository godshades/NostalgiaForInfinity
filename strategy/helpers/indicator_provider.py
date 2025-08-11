import numpy as np
import pandas as pd
import talib.abstract as ta
from strategy_constants import *

class IndicatorProvider:
    """
    Provides methods for calculating all technical indicators for the strategy.
    """

    def populate_extrema_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate extrema and related indicators.
        """
        dataframe = self._calculate_extrema_indicators(dataframe)
        return dataframe

    def populate_mml_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate Murrey Math Levels.
        """
        dataframe = self._calculate_mml_indicators(dataframe)
        return dataframe

    def populate_confluence_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate confluence indicators.
        """
        dataframe = self._calculate_confluence_indicators(dataframe)
        return dataframe

    def populate_volume_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate volume-based indicators.
        """
        dataframe = self._calculate_volume_indicators(dataframe)
        return dataframe

    def populate_momentum_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate momentum-based indicators.
        """
        dataframe = self._calculate_momentum_indicators(dataframe)
        return dataframe

    def populate_market_structure_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate market structure indicators.
        """
        dataframe = self._calculate_structure_indicators(dataframe)
        return dataframe

    def populate_regime_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate regime change detection indicators.
        """
        dataframe = self._calculate_regime_indicators(dataframe)
        return dataframe

    def populate_signal_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Calculate entry/exit signal indicators.
        """
        dataframe = self._calculate_signal_indicators(dataframe)
        dataframe = self._calculate_ultimate_score(dataframe)
        return dataframe

    def _calculate_extrema_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate extrema and related indicators (from your original code)"""

        # Basic extrema detection
        extrema_order = 8 # self.indicator_extrema_order.value

        # Vectorized extrema detection
        dataframe["maxima"] = (
            dataframe["close"] == dataframe["close"].shift(1).rolling(window=extrema_order).max()
        ).astype(np.int8)

        dataframe["minima"] = (
            dataframe["close"] == dataframe["close"].shift(1).rolling(window=extrema_order).min()
        ).astype(np.int8)

        # S_extrema indicator
        dataframe["s_extrema"] = 0
        dataframe.loc[dataframe["minima"] == 1, "s_extrema"] = -1
        dataframe.loc[dataframe["maxima"] == 1, "s_extrema"] = 1

        # Heikin-Ashi
        dataframe["ha_close"] = (
            dataframe["open"] + dataframe["high"] +
            dataframe["low"] + dataframe["close"]
        ) / 4

        # Rolling extrema (optimized version)
        dataframe = self._calculate_rolling_extrema_vectorized(dataframe)

        # DI indicators
        dataframe["plus_di"] = ta.PLUS_DI(dataframe)
        dataframe["minus_di"] = ta.MINUS_DI(dataframe)
        dataframe["DI_values"] = dataframe["plus_di"] - dataframe["minus_di"]
        dataframe["DI_cutoff"] = 0
        dataframe["DI_catch"] = np.where(
            dataframe["DI_values"] > dataframe["DI_cutoff"], 0, 1
        ).astype(np.int8)

        # Rolling thresholds
        rolling_window = 50 # self.indicator_rolling_window_threshold.value
        dataframe["minima_sort_threshold"] = dataframe["close"].rolling(
            window=rolling_window, min_periods=1
        ).min()

        dataframe["maxima_sort_threshold"] = dataframe["close"].rolling(
            window=rolling_window, min_periods=1
        ).max()

        # Extrema checks
        check_window = 10 # self.indicator_rolling_check_window.value
        dataframe["minima_check"] = (
            dataframe["minima"].rolling(window=check_window, min_periods=1).sum() == 0
        ).astype(np.int8)

        dataframe["maxima_check"] = (
            dataframe["maxima"].rolling(window=check_window, min_periods=1).sum() == 0
        ).astype(np.int8)

        return dataframe

    def _calculate_rolling_extrema_vectorized(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Optimized rolling extrema calculation"""

        # Pre-calculate all windows at once
        windows = {
            'h2': 40, # self.h2.value,
            'h1': 20, # self.h1.value,
            'h0': 10, # self.h0.value,
            'cp': 10  # self.cp.value
        }

        # Pre-compute ha_close rolling windows once
        ha_close = dataframe['ha_close']

        # Vectorized calculation for all windows
        for name, window in windows.items():
            # Use numba or direct numpy for speed
            rolling_min = ha_close.rolling(window=window, min_periods=1).min()
            rolling_max = ha_close.rolling(window=window, min_periods=1).max()

            # Vectorized comparison
            is_min = (ha_close == rolling_min) & (ha_close != ha_close.shift(1))
            is_max = (ha_close == rolling_max) & (ha_close != ha_close.shift(1))

            # Direct assignment (avoid np.where for speed)
            dataframe[f'min{name}'] = 0
            dataframe.loc[is_min, f'min{name}'] = -window

            dataframe[f'max{name}'] = 0
            dataframe.loc[is_max, f'max{name}'] = window

        return dataframe

    def _calculate_mml_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate Murrey Math Levels with caching"""

        # Use the optimized MML calculation
        mml_window = 50 # self.indicator_mml_window.value
        murrey_levels = self._calculate_rolling_murrey_math_levels_optimized(
            dataframe,
            window_size=mml_window
        )

        # Add all MML levels to dataframe
        for level_name in MML_LEVEL_NAMES:
            if level_name in murrey_levels:
                dataframe[level_name] = murrey_levels[level_name]
            else:
                dataframe[level_name] = dataframe["close"]

        # MML Oscillator
        mml_4_8 = dataframe.get("[4/8]P")
        mml_plus_3_8 = dataframe.get("[+3/8]P")
        mml_minus_3_8 = dataframe.get("[-3/8]P")

        if all(x is not None for x in [mml_4_8, mml_plus_3_8, mml_minus_3_8]):
            osc_denominator = (mml_plus_3_8 - mml_minus_3_8).replace(0, np.nan)
            dataframe["mmlextreme_oscillator"] = 100 * (
                (dataframe["close"] - mml_4_8) / osc_denominator
            )
        else:
            dataframe["mmlextreme_oscillator"] = 0

        return dataframe

    def _calculate_rolling_murrey_math_levels_optimized(self, df: pd.DataFrame, window_size: int) -> dict[str, pd.Series]:
        """
        OPTIMIZED Version - Calculate MML levels every 5 candles using only past data
        """
        murrey_levels_data: dict[str, list] = {key: [np.nan] * len(df) for key in MML_LEVEL_NAMES}
        mml_c1 = 1.0699 # self.mml_const1.value
        mml_c2 = 0.99875 # self.mml_const2.value

        calculation_step = 1

        for i in range(0, len(df), calculation_step):
            if i < window_size:
                continue

            # Use data up to the previous candle for the rolling window
            window_end = i - 1
            window_start = window_end - window_size + 1
            if window_start < 0:
                window_start = 0

            window_data = df.iloc[window_start:window_end]
            mn_period = window_data["low"].min()
            mx_period = window_data["high"].max()
            current_close = df["close"].iloc[window_end] if window_end > 0 else df["close"].iloc[0]

            if pd.isna(mn_period) or pd.isna(mx_period) or mn_period == mx_period:
                for key in MML_LEVEL_NAMES:
                    murrey_levels_data[key][window_end] = current_close
                continue

            levels = self._calculate_mml_core(mn_period, mx_period, mx_period, mn_period, mml_c1, mml_c2)

            for key in MML_LEVEL_NAMES:
                murrey_levels_data[key][window_end] = levels.get(key, current_close)

        # Interpolate using only past data up to each point
        for key in MML_LEVEL_NAMES:
            series = pd.Series(murrey_levels_data[key], index=df.index)
            # Interpolate forward only up to the current point, avoiding future data
            series = series.ffill() # Forward-fill the last known value
            murrey_levels_data[key] = series.tolist()

        return {key: pd.Series(data, index=df.index) for key, data in murrey_levels_data.items()}

    def _calculate_confluence_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate confluence score and related indicators"""

        # Support/Resistance Confluence
        dataframe['near_support'] = (
            (dataframe['close'] <= dataframe['minima_sort_threshold'] * 1.02) &
            (dataframe['close'] >= dataframe['minima_sort_threshold'] * 0.98)
        ).astype(np.int8)

        dataframe['near_resistance'] = (
            (dataframe['close'] <= dataframe['maxima_sort_threshold'] * 1.02) &
            (dataframe['close'] >= dataframe['maxima_sort_threshold'] * 0.98)
        ).astype(np.int8)

        # MML Level Confluence (vectorized)
        mml_levels = ['[0/8]P', '[2/8]P', '[4/8]P', '[6/8]P', '[8/8]P']
        near_mml_sum = np.zeros(len(dataframe), dtype=np.int8)

        for level in mml_levels:
            if level in dataframe.columns:
                level_values = dataframe[level].values
                near_level = (
                    (dataframe['close'].values <= level_values * 1.015) &
                    (dataframe['close'].values >= level_values * 0.985)
                )
                near_mml_sum += near_level.astype(np.int8)

        dataframe['near_mml'] = near_mml_sum

        # Volume Confluence
        dataframe['volume_spike'] = (
            dataframe['volume'] > dataframe['avg_volume'] * VOLUME_SPIKE_MULTIPLIER
        ).astype(np.int8)

        # RSI Confluence Zones
        dataframe['rsi_oversold'] = (dataframe['rsi'] < RSI_OVERSOLD).astype(np.int8)
        dataframe['rsi_overbought'] = (dataframe['rsi'] > RSI_OVERBOUGHT).astype(np.int8)
        dataframe['rsi_neutral'] = (
            (dataframe['rsi'] >= 40) & (dataframe['rsi'] <= 60)
        ).astype(np.int8)

        # EMA Confluence
        dataframe['above_ema'] = (dataframe['close'] > dataframe['ema50']).astype(np.int8)

        # CONFLUENCE SCORE (0-6)
        dataframe['confluence_score'] = (
            dataframe['near_support'] +
            dataframe['near_mml'].clip(0, 2) +
            dataframe['volume_spike'] +
            dataframe['rsi_oversold'] +
            dataframe['above_ema'] +
            (dataframe['trend_strength'] > 0.01).astype(np.int8)
        )

        return dataframe

    def _calculate_volume_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate smart volume indicators"""

        # Volume-Price Trend (VPT) - vectorized
        price_change_pct = dataframe['close'].pct_change()
        dataframe['vpt'] = (dataframe['volume'] * price_change_pct).fillna(0).cumsum()

        # Volume moving averages
        dataframe['volume_sma20'] = dataframe['volume'].rolling(20).mean()
        dataframe['volume_sma50'] = dataframe['volume'].rolling(50).mean()

        # Volume strength
        dataframe['volume_strength'] = dataframe['volume'] / dataframe['volume_sma20']

        # Smart money indicators (vectorized)
        green_candle = dataframe['close'] > dataframe['open']
        red_candle = ~green_candle
        high_volume = dataframe['volume'] > dataframe['volume_sma20'] * 1.2
        upper_half = dataframe['close'] > (dataframe['high'] + dataframe['low']) / 2
        lower_half = ~upper_half

        dataframe['accumulation'] = (
            green_candle & high_volume & upper_half
        ).astype(np.int8)

        dataframe['distribution'] = (
            red_candle & high_volume & lower_half
        ).astype(np.int8)

        # Buying/Selling pressure
        dataframe['buying_pressure'] = dataframe['accumulation'].rolling(5).sum()
        dataframe['selling_pressure'] = dataframe['distribution'].rolling(5).sum()

        # Net volume pressure
        dataframe['volume_pressure'] = dataframe['buying_pressure'] - dataframe['selling_pressure']

        # Volume trend
        dataframe['volume_trend'] = (
            dataframe['volume_sma20'] > dataframe['volume_sma50']
        ).astype(np.int8)

        # Money Flow Index (vectorized)
        typical_price = (dataframe['high'] + dataframe['low'] + dataframe['close']) / 3
        money_flow = typical_price * dataframe['volume']

        # Vectorized positive/negative flow
        price_up = typical_price > typical_price.shift(1)
        positive_flow = np.where(price_up, money_flow, 0)
        negative_flow = np.where(~price_up, money_flow, 0)

        positive_flow_sum = pd.Series(positive_flow).rolling(14).sum()
        negative_flow_sum = pd.Series(negative_flow).rolling(14).sum()

        dataframe['money_flow_ratio'] = positive_flow_sum / (negative_flow_sum + 1e-10)
        dataframe['money_flow_index'] = 100 - (100 / (1 + dataframe['money_flow_ratio']))

        return dataframe

    def _calculate_momentum_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate advanced momentum indicators"""

        # Multi-timeframe momentum
        for period, days in [(3, 6), (7, 14), (14, 28), (21, 21)]:
            dataframe[f'momentum_{period}'] = dataframe['close'].pct_change(period)

        # Momentum acceleration
        dataframe['momentum_acceleration'] = (
            dataframe['momentum_3'] - dataframe['momentum_3'].shift(3)
        )

        # Momentum consistency
        dataframe['momentum_consistency'] = (
            (dataframe['momentum_3'] > 0).astype(np.int8) +
            (dataframe['momentum_7'] > 0).astype(np.int8) +
            (dataframe['momentum_14'] > 0).astype(np.int8)
        )

        # Momentum divergence with volume
        dataframe['price_momentum_rank'] = dataframe['momentum_7'].rolling(20).rank(pct=True)
        dataframe['volume_momentum_rank'] = dataframe['volume_strength'].rolling(20).rank(pct=True)

        dataframe['momentum_divergence'] = (
            dataframe['price_momentum_rank'] - dataframe['volume_momentum_rank']
        ).abs()

        # Momentum strength
        dataframe['momentum_strength'] = (
            dataframe['momentum_3'].abs() +
            dataframe['momentum_7'].abs() +
            dataframe['momentum_14'].abs()
        ) / 3

        # Momentum quality score (0-5)
        dataframe['momentum_quality'] = (
            (dataframe['momentum_3'] > 0).astype(np.int8) +
            (dataframe['momentum_7'] > 0).astype(np.int8) +
            (dataframe['momentum_acceleration'] > 0).astype(np.int8) +
            (dataframe['volume_strength'] > 1.1).astype(np.int8) +
            (dataframe['momentum_divergence'] < 0.3).astype(np.int8)
        )

        # Rate of Change
        for period in [5, 10, 20]:
            dataframe[f'roc_{period}'] = dataframe['close'].pct_change(period) * 100

        # Momentum oscillator
        dataframe['momentum_oscillator'] = (
            dataframe['roc_5'] + dataframe['roc_10'] + dataframe['roc_20']
        ) / 3

        # Price momentum for other calculations
        dataframe['price_momentum'] = dataframe['close'].pct_change(3)
        dataframe['momentum_increasing'] = (
            dataframe['price_momentum'] > dataframe['price_momentum'].shift(1)
        )
        dataframe['momentum_decreasing'] = (
            dataframe['price_momentum'] < dataframe['price_momentum'].shift(1)
        )

        return dataframe

    def _calculate_structure_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate market structure indicators"""

        # Higher highs, higher lows detection (vectorized)
        high_1 = dataframe['high'].shift(1)
        high_2 = dataframe['high'].shift(2)
        low_1 = dataframe['low'].shift(1)
        low_2 = dataframe['low'].shift(2)

        dataframe['higher_high'] = (
            (dataframe['high'] > high_1) & (high_1 > high_2)
        ).astype(np.int8)

        dataframe['higher_low'] = (
            (dataframe['low'] > low_1) & (low_1 > low_2)
        ).astype(np.int8)

        dataframe['lower_high'] = (
            (dataframe['high'] < high_1) & (high_1 < high_2)
        ).astype(np.int8)

        dataframe['lower_low'] = (
            (dataframe['low'] < low_1) & (low_1 < low_2)
        ).astype(np.int8)

        # Market structure scores
        dataframe['bullish_structure'] = (
            dataframe['higher_high'].rolling(5).sum() +
            dataframe['higher_low'].rolling(5).sum()
        )

        dataframe['bearish_structure'] = (
            dataframe['lower_high'].rolling(5).sum() +
            dataframe['lower_low'].rolling(5).sum()
        )

        dataframe['structure_score'] = (
            dataframe['bullish_structure'] - dataframe['bearish_structure']
        )

        # Swing highs and lows
        dataframe['swing_high'] = (
            (dataframe['high'].shift(1) > dataframe['high'].shift(2)) &
            (dataframe['high'].shift(1) > dataframe['high'])
        ).astype(np.int8)

        dataframe['swing_low'] = (
            (dataframe['low'].shift(1) < dataframe['low'].shift(2)) &
            (dataframe['low'].shift(1) < dataframe['low'])
        ).astype(np.int8)

        # Market structure breaks
        swing_highs = dataframe['high'].where(dataframe['swing_high'] == 1)
        swing_lows = dataframe['low'].where(dataframe['swing_low'] == 1)

        # Structure break detection
        dataframe['structure_break_up'] = (
            dataframe['close'] > swing_highs.ffill()
        ).astype(np.int8)

        dataframe['structure_break_down'] = (
            dataframe['close'] < swing_lows.ffill()
        ).astype(np.int8)

        # Trend strength based on structure
        dataframe['structure_trend_strength'] = (
            dataframe['structure_score'] / 10
        ).clip(-1, 1)

        # Support and resistance strength
        dataframe['support_strength'] = dataframe['swing_low'].rolling(20).sum()
        dataframe['resistance_strength'] = dataframe['swing_high'].rolling(20).sum()

        return dataframe

    def _calculate_regime_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate regime change detection indicators"""

        flash_candles = 5 # self.flash_move_candles.value
        flash_threshold = 0.05 # self.flash_move_threshold.value

        # Flash move detection
        dataframe['price_change_fast'] = dataframe['close'].pct_change(flash_candles)
        dataframe['flash_pump'] = dataframe['price_change_fast'] > flash_threshold
        dataframe['flash_dump'] = dataframe['price_change_fast'] < -flash_threshold
        dataframe['flash_move'] = dataframe['flash_pump'] | dataframe['flash_dump']

        # Volume spike detection
        volume_ma20 = dataframe['volume'].rolling(20).mean()
        volume_multiplier = 3.0 # self.volume_spike_multiplier.value
        dataframe['volume_spike_regime'] = dataframe['volume'] > (volume_ma20 * volume_multiplier)

        # Volume + movement combined
        dataframe['volume_pump'] = dataframe['volume_spike_regime'] & dataframe['flash_pump']
        dataframe['volume_dump'] = dataframe['volume_spike_regime'] & dataframe['flash_dump']

        # Market sentiment (if available)
        if 'market_breadth' in dataframe.columns:
            dataframe['market_breadth_change'] = dataframe['market_breadth'].diff(3)
            sentiment_threshold = 0.3 # self.sentiment_shift_threshold.value
            dataframe['sentiment_shift_bull'] = dataframe['market_breadth_change'] > sentiment_threshold
            dataframe['sentiment_shift_bear'] = dataframe['market_breadth_change'] < -sentiment_threshold
        else:
            dataframe['sentiment_shift_bull'] = False
            dataframe['sentiment_shift_bear'] = False

        # BTC correlation monitoring (if available)
        if 'btc_close' in dataframe.columns:
            dataframe['btc_change_fast'] = dataframe['btc_close'].pct_change(flash_candles)
            dataframe['btc_flash_pump'] = dataframe['btc_change_fast'] > flash_threshold
            dataframe['btc_flash_dump'] = dataframe['btc_change_fast'] < -flash_threshold

            pair_movement = dataframe['price_change_fast'].abs()
            btc_movement = dataframe['btc_change_fast'].abs()
            dataframe['correlation_break'] = (
                (btc_movement > flash_threshold) &
                (pair_movement < flash_threshold * 0.4)
            )
        else:
            dataframe['btc_flash_pump'] = False
            dataframe['btc_flash_dump'] = False
            dataframe['correlation_break'] = False

        # Regime change score
        regime_signals = [
            'flash_move', 'volume_spike_regime',
            'sentiment_shift_bull', 'sentiment_shift_bear',
            'btc_flash_pump', 'btc_flash_dump', 'correlation_break'
        ]

        dataframe['regime_change_score'] = 0
        for signal in regime_signals:
            if signal in dataframe.columns:
                dataframe['regime_change_score'] += dataframe[signal].astype(int)

        # Normalize and alert
        max_signals = len(regime_signals)
        dataframe['regime_change_intensity'] = dataframe['regime_change_score'] / max_signals

        sensitivity = 0.5 # self.regime_change_sensitivity.value
        dataframe['regime_alert'] = dataframe['regime_change_intensity'] >= sensitivity

        return dataframe

    def _calculate_signal_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate entry/exit signal indicators"""

        # Multi-factor signal strength
        dataframe['signal_strength'] = 0

        # Confluence signals
        dataframe['confluence_signal'] = (
            dataframe['confluence_score'] >= 2.5 # self.confluence_threshold.value
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['confluence_signal'] * 2

        # Volume signals
        dataframe['volume_signal'] = (
            (dataframe['volume_pressure'] >= 2) &
            (dataframe['volume_strength'] > 1.2)
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['volume_signal'] * 2

        # Momentum signals
        dataframe['momentum_signal'] = (
            (dataframe['momentum_quality'] >= 3) &
            (dataframe['momentum_acceleration'] > 0)
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['momentum_signal'] * 2

        # Structure signals
        dataframe['structure_signal'] = (
            (dataframe['structure_score'] > 0) &
            (dataframe['structure_break_up'] == 1)
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['structure_signal'] * 1

        # RSI position signal
        dataframe['rsi_signal'] = (
            (dataframe['rsi'] > 30) & (dataframe['rsi'] < 70)
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['rsi_signal'] * 1

        # Trend alignment signal
        dataframe['trend_signal'] = (
            (dataframe['close'] > dataframe['ema50']) &
            (dataframe['trend_strength'] > 0)
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['trend_signal'] * 1

        # Money flow signal
        dataframe['money_flow_signal'] = (
            dataframe['money_flow_index'] > 50
        ).astype(np.int8)
        dataframe['signal_strength'] += dataframe['money_flow_signal'] * 1

        # Exit signals (from your original calculate_exit_signals)
        dataframe = self._calculate_exit_signal_indicators(dataframe)

        return dataframe

    def _calculate_exit_signal_indicators(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate exit signal indicators (from your original code)"""

        # Ensure these exist for exit logic (also computed later in _calculate_ultimate_score)
        if 'consecutive_green' not in dataframe.columns or 'consecutive_red' not in dataframe.columns:
            green_candle = (dataframe['close'] > dataframe['open']).astype(np.int8)
            red_candle = (dataframe['close'] < dataframe['open']).astype(np.int8)
            dataframe['consecutive_green'] = green_candle.rolling(3).sum()
            dataframe['consecutive_red'] = red_candle.rolling(3).sum()

        # Momentum deterioration
        dataframe['momentum_deteriorating'] = (
            (dataframe['momentum_quality'] < dataframe['momentum_quality'].shift(1)) &
            (dataframe['momentum_acceleration'] < 0) &
            (dataframe['price_momentum'] < dataframe['price_momentum'].shift(1))
        ).astype(np.int8)

        # Volume deterioration
        dataframe['volume_deteriorating'] = (
            (dataframe['volume_strength'] < 0.8) &
            (dataframe['selling_pressure'] > dataframe['buying_pressure']) &
            (dataframe['volume_pressure'] < 0)
        ).astype(np.int8)

        # Structure deterioration
        dataframe['structure_deteriorating'] = (
            (dataframe['structure_score'] < -1) &
            (dataframe['bearish_structure'] > dataframe['bullish_structure']) &
            (dataframe['structure_break_down'] == 1)
        ).astype(np.int8)

        # Confluence breakdown
        dataframe['confluence_breakdown'] = (
            (dataframe['confluence_score'] < 2) &
            (dataframe['near_resistance'] == 1) &
            (dataframe['volume_spike'] == 0)
        ).astype(np.int8)

        # Trend weakness
        dataframe['trend_weakening'] = (
            (dataframe['trend_strength'] < 0) &
            (dataframe['close'] < dataframe['ema50']) &
            (dataframe['strong_downtrend'] == 1)
        ).astype(np.int8)

        # Exit pressure score
        dataframe['exit_pressure'] = (
            dataframe['momentum_deteriorating'] * 2 +
            dataframe['volume_deteriorating'] * 2 +
            dataframe['structure_deteriorating'] * 2 +
            dataframe['confluence_breakdown'] * 1 +
            dataframe['trend_weakening'] * 1
        )

        # RSI overbought with divergence
        dataframe['rsi_exit_signal'] = (
            (dataframe['rsi'] > 75) &
            (
                (dataframe.get('rsi_divergence_bear', 0) == 1) |
                (
                    (dataframe['rsi'] > dataframe['rsi'].shift(1)) &
                    (dataframe['close'] < dataframe['close'].shift(1))
                )
            )
        ).astype(np.int8)

        # Volatility spike exit
        dataframe['volatility_spike'] = (
            dataframe['atr'] > dataframe['atr'].rolling(20).mean() * 1.5
        ).astype(np.int8)

        # Bullish exhaustion
        dataframe['bullish_exhaustion'] = (
            (dataframe.get('consecutive_green', 0) >= 4) &
            (dataframe['rsi'] > 70) &
            (dataframe['volume'] < dataframe['avg_volume'] * 0.8) &
            (dataframe['momentum_acceleration'] < 0)
        ).astype(np.int8)

        return dataframe

    def _calculate_ultimate_score(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Calculate ultimate market score"""

        # Ultimate market score (weighted combination)
        dataframe['ultimate_score'] = (
            dataframe['confluence_score'] * 0.25 +
            dataframe['volume_pressure'] * 0.2 +
            dataframe['momentum_quality'] * 0.2 +
            (dataframe['structure_score'] / 5) * 0.15 +
            (dataframe['signal_strength'] / 10) * 0.2
        )

        # Normalize to 0-1 range
        dataframe['ultimate_score'] = dataframe['ultimate_score'].clip(0, 5) / 5

        # High quality setup detection
        dataframe['high_quality_setup'] = (
            (dataframe['ultimate_score'] > (1.5 / 5.0)) & # self._ult_thr_norm()
            (dataframe['signal_strength'] >= 5) &
            (dataframe['volume_strength'] > 1.1) &
            (dataframe['rsi'] > 30) & (dataframe['rsi'] < 70)
        ).astype(np.int8)

        # Additional indicators from original
        dataframe['green_candle'] = (dataframe['close'] > dataframe['open']).astype(np.int8)
        dataframe['red_candle'] = (dataframe['close'] < dataframe['open']).astype(np.int8)
        dataframe['consecutive_green'] = dataframe['green_candle'].rolling(3).sum()
        dataframe['consecutive_red'] = dataframe['red_candle'].rolling(3).sum()

        dataframe['strong_up_momentum'] = (
            (dataframe['consecutive_green'] >= 3) &
            (dataframe['volume'] > dataframe['avg_volume']) &
            (dataframe['trend_strength'] > 0.02) # self.trend_strength_threshold.value
        ).astype(np.int8)

        dataframe['strong_down_momentum'] = (
            (dataframe['consecutive_red'] >= 3) &
            (dataframe['volume'] > dataframe['avg_volume']) &
            (dataframe['trend_strength'] < -0.02) # self.trend_strength_threshold.value
        ).astype(np.int8)

        # RSI divergence
        dataframe['rsi_divergence_bull'] = (
            (dataframe['close'] < dataframe['close'].shift(5)) &
            (dataframe['rsi'] > dataframe['rsi'].shift(5))
        ).astype(np.int8)

        dataframe['rsi_divergence_bear'] = (
            (dataframe['close'] > dataframe['close'].shift(5)) &
            (dataframe['rsi'] < dataframe['rsi'].shift(5))
        ).astype(np.int8)

        # Volume momentum
        dataframe['volume_momentum'] = (
            dataframe['volume'].rolling(3).mean() /
            dataframe['volume'].rolling(20).mean()
        )

        # Entry type placeholder
        dataframe['entry_type'] = 0

        return dataframe

    @staticmethod
    def _calculate_mml_core(mn: float, finalH: float, mx: float, finalL: float,
                            mml_c1: float, mml_c2: float) -> dict[str, float]:
>>>>>>> REPLACE
