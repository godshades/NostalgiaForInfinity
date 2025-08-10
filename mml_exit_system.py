# mml_exit_system.py (vectorized)
import pandas as pd
import numpy as np
import logging
from strategy_constants import *
from trade_state_manager import TradeState

logger = logging.getLogger(__name__)

class MMLExitSystem:
    """Vectorized Murrey Math Level based exit system (no per-row loops)."""

    REQUIRED_MML = ["[6/8]P", "[7/8]P", "[4/8]P", "[2/8]P", "[1/8]P", "[0/8]P", "[8/8]P"]

    def __init__(self, use_emergency_exits: bool = True):
        self.use_emergency_exits = use_emergency_exits

    @staticmethod
    def _s(df: pd.DataFrame, col: str, default=0):
        """Safe getter returning a Series aligned to df.index."""
        if col in df.columns:
            return df[col]
        if callable(default):
            return default(df)
        return pd.Series(default, index=df.index)

    def _validate_mml_columns(self, df: pd.DataFrame) -> bool:
        missing = [c for c in self.REQUIRED_MML if c not in df.columns]
        if missing:
            logger.warning(f"MMLExitSystem: Missing MML columns: {missing}. Exits will be disabled for this batch.")
            return False
        return True

    def calculate_exits(self, df: pd.DataFrame, can_short: bool = True) -> pd.DataFrame:
        """Main entry point for MML exit calculations (vectorized)."""
        if df is None or df.empty:
            return df

        # Initialize exit columns
        if "exit_long" not in df.columns:
            df["exit_long"] = 0
        else:
            df["exit_long"] = df["exit_long"].fillna(0)

        if "exit_short" not in df.columns:
            df["exit_short"] = 0
        else:
            df["exit_short"] = df["exit_short"].fillna(0)

        if "exit_tag" not in df.columns:
            df["exit_tag"] = ""
        else:
            df["exit_tag"] = df["exit_tag"].fillna("")

        # Precompute rolling volume means once (if not present)
        df = self._precompute_indicators(df)

        # If MML columns are missing, don't generate MML-based exits
        if not self._validate_mml_columns(df):
            return df

        # Calculate market structure masks
        mml_structure = self._calculate_mml_structure(df)

        # Calculate exits
        long_exits = self._calculate_long_exits(df, mml_structure)    
        long_exits = self._validate_exit_confluence(df, long_exits, 'long')
        
        if can_short:
            short_exits = self._calculate_short_exits(df, mml_structure)
            short_exits = self._validate_exit_confluence(df, short_exits, 'short')
        else:
            short_exits = pd.DataFrame(index=df.index)
            for c in ['support_profit', 'extreme_oversold', 'volume_exhaustion',
                      'structure_break_up', 'momentum_divergence', 'range_exit', 'emergency', 'any_exit']:
                short_exits[c] = False

        # Apply exits with vectorized priority/tagging
        df = self._apply_exits_with_priority(df, long_exits, short_exits)
        return df

    def calculate_exits_with_state(self, df: pd.DataFrame, state_manager, pair: str,
                                   can_short: bool = True) -> pd.DataFrame:
        """Calculate exits with state manager integration (vectorized)."""
        df = self.calculate_exits(df, can_short=can_short)

        # Force exit on last candle if state machine requests it
        try:
            current_state = state_manager.get_state(pair)
            if state_manager.should_force_exit(pair) or current_state == TradeState.EMERGENCY_EXIT:
                last_idx = df.index[-1]
                df.loc[last_idx, ["exit_long", "exit_short"]] = 1
                tag = "STATE_Emergency_Exit" if current_state == TradeState.EMERGENCY_EXIT else "STATE_Forced_Exit"
                df.loc[last_idx, "exit_tag"] = tag
                
            # Log why we're forcing exit
            if current_state == TradeState.EMERGENCY_EXIT:
                logger.warning(f"{pair}: Emergency exit triggered by state manager")
            else:
                metadata = state_manager.trade_metadata.get(pair, {})
                entry_time = metadata.get('entry_time')
                if entry_time:
                    hours_in_trade = (datetime.now() - entry_time).total_seconds() / 3600
                    logger.warning(f"{pair}: Forced exit after {hours_in_trade:.1f} hours")
        except Exception as e:
            logger.error(f"MMLExitSystem: State integration failed for {pair}: {e}")

        return df

    def _calculate_mml_structure(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        close = self._s(df, "close")
        high = self._s(df, "high")
        low = self._s(df, "low")
        p68 = self._s(df, "[6/8]P")
        p48 = self._s(df, "[4/8]P")
        p28 = self._s(df, "[2/8]P")

        # True cross detection
        cross_up_48 = (close > p48) & (close.shift(1) <= p48.shift(1))
        cross_dn_48 = (close < p48) & (close.shift(1) >= p48.shift(1))

        # Regime persistence (window 5)
        bullish_mml = (
            (close > p68) |
            cross_up_48.rolling(5).max().astype(bool)
        ).fillna(False)

        bearish_mml = (
            (close < p28) |
            cross_dn_48.rolling(5).max().astype(bool)
        ).fillna(False)

        at_resistance = (high >= p68).fillna(False)
        at_support = (low <= p28).fillna(False)

        return {
            'bullish_mml': bullish_mml,
            'bearish_mml': bearish_mml,
            'at_resistance': at_resistance,
            'at_support': at_support,
        }

    def _calculate_long_exits(self, df: pd.DataFrame, mml_structure: dict) -> pd.DataFrame:
        """Vectorized long exit conditions (ATR-aware)."""
        exits = pd.DataFrame(index=df.index)

        close = self._s(df, "close")
        open_ = self._s(df, "open")
        high = self._s(df, "high")
        low = self._s(df, "low")
        rsi = self._s(df, "rsi", 50)
        maxima = self._s(df, "maxima", 0)
        volume = self._s(df, "volume", 0)
        vol_ma10 = self._s(df, "vol_ma10", 0)
        vol_ma15 = self._s(df, "vol_ma15", 0)
        vol_ma20 = self._s(df, "vol_ma20", 0)
        momentum_quality = self._s(df, "momentum_quality", 0)

        p78 = self._s(df, "[7/8]P")
        p68 = self._s(df, "[6/8]P")
        p48 = self._s(df, "[4/8]P")
        p08 = self._s(df, "[0/8]P")
        p28 = self._s(df, "[2/8]P")

        atr = self._s(df, "atr", 0)
        close_safe = close.replace(0, np.nan)
        atr_pct = (atr / close_safe).fillna(0)  # normalized ATR (~volatility)
        # ATR buffer for structural breaks (ensure a minimum to avoid micro-noise)
        atr_buffer_break = pd.Series(np.maximum((atr * 0.5).to_numpy(), (close * 0.003).to_numpy()), index=df.index)

        # Volume features
        vol_safe = vol_ma20.replace(0, np.nan)
        vol_ratio = (volume / vol_safe).fillna(0)
        vol_valid = vol_ma20 > 0
        vol_dryup = vol_valid & (vol_ratio < VOLUME_EXHAUSTION_MULTIPLIER)             # e.g., < 0.6
        vol_climax = vol_valid & (vol_ratio > (VOLUME_SPIKE_MULTIPLIER * (1 + min(2 * atr_pct, 0.5))))

        bullish_prev = mml_structure['bullish_mml'].shift(1).fillna(False)

        # 1) Profit-taking exits (resistance touch + rejection or volume climax)
        exits['resistance_profit'] = (
            mml_structure['at_resistance'] &
            (rsi > 65) &
            (maxima == 1) &
            (
                vol_climax |
                (vol_dryup & (close < high) & (close <= open_))  # waning interest + rejection
            )
        )

        # 2) Extreme overbought blow-off
        exits['extreme_overbought'] = (
            (close > p78) &
            (rsi > (RSI_EXTREME_OVERBOUGHT - 5)) &
            (close < close.shift(1)) &
            (maxima == 1)
        )

        # 3) Volume exhaustion (either dry-up with rejection, or climax reversal)
        exits['volume_exhaustion'] = (
            mml_structure['at_resistance'] &
            (
                (vol_dryup & (rsi > 60) & (close < close.shift(1)) & (close < close.rolling(3).mean())) |
                (vol_climax & (rsi > RSI_OVERBOUGHT - 2) & (close <= close.shift(1)))
            )
        )

        # 4) Structure breakdown (ATR-aware)
        # Require a decisive break below [4/8]P by ATR buffer, with heavy volume and momentum degradation.
        exits['structure_breakdown'] = (
            (close < (p48 - atr_buffer_break)) &
            (close.shift(1) >= p48.shift(1)) &
            bullish_prev &
            (rsi < 45) &
            (volume > vol_ma15 * (1.5 + 5.0 * atr_pct)) &  # scale volume threshold with volatility
            (close < open_) &
            (low < low.shift(1)) &
            (close < close.rolling(3).mean()) &
            (momentum_quality < 1)
        )

        # 5) Momentum divergence (placeholder/simple)
        exits['momentum_divergence'] = (
            mml_structure['at_resistance'] &
            (rsi > 70) &
            (close < close.shift(1)) &
            (maxima == 1)
        )

        # 6) Range exit (rejection off upper band; ATR-adjusted rejection depth)
        rejection_factor = (1 - (0.2 * atr_pct.clip(upper=0.10)))  # deeper rejection when volatility is higher
        exits['range_exit'] = (
            (close >= p28) &
            (close <= p68) &
            (high >= p68) &
            (close < (p68 * rejection_factor)) &
            (rsi > 65) &
            (maxima == 1) &
            (volume > vol_ma10 * 1.2)
        )

        # 7) Emergency exit (ATR raises the bar for volume confirmation)
        if self.use_emergency_exits:
            exits['emergency'] = (
                (close < p08) &
                (rsi < RSI_EXTREME_OVERSOLD) &
                (volume > vol_ma20 * (2.0 + 5.0 * atr_pct)) &
                (close < close.shift(1)) &
                (close < close.shift(2)) &
                (close < open_)
            )
        else:
            exits['emergency'] = False

        # Combine
        exits['any_exit'] = exits[
            ['resistance_profit', 'extreme_overbought', 'volume_exhaustion',
            'structure_breakdown', 'momentum_divergence', 'range_exit', 'emergency']
        ].any(axis=1)

        return exits.fillna(False)

    def _calculate_short_exits(self, df: pd.DataFrame, mml_structure: dict) -> pd.DataFrame:
        """Vectorized short exit conditions (ATR-aware)."""
        exits = pd.DataFrame(index=df.index)

        close = self._s(df, "close")
        open_ = self._s(df, "open")
        high = self._s(df, "high")
        low = self._s(df, "low")
        rsi = self._s(df, "rsi", 50)
        minima = self._s(df, "minima", 0)
        volume = self._s(df, "volume", 0)
        vol_ma10 = self._s(df, "vol_ma10", 0)
        vol_ma15 = self._s(df, "vol_ma15", 0)
        vol_ma20 = self._s(df, "vol_ma20", 0)
        momentum_quality = self._s(df, "momentum_quality", 0)

        p68 = self._s(df, "[6/8]P")
        p28 = self._s(df, "[2/8]P")
        p18 = self._s(df, "[1/8]P")
        p88 = self._s(df, "[8/8]P")
        p48 = self._s(df, "[4/8]P")

        atr = self._s(df, "atr", 0)
        close_safe = close.replace(0, np.nan)
        atr_pct = (atr / close_safe).fillna(0)
        atr_buffer_break = pd.Series(np.maximum((atr * 0.5).to_numpy(), (close * 0.003).to_numpy()), index=df.index)

        vol_safe = vol_ma20.replace(0, np.nan)
        vol_ratio = (volume / vol_safe).fillna(0)
        vol_valid = vol_ma20 > 0
        vol_dryup = vol_valid & (vol_ratio < VOLUME_EXHAUSTION_MULTIPLIER)
        vol_climax = vol_valid & (vol_ratio > (VOLUME_SPIKE_MULTIPLIER * (1 + min(2 * atr_pct, 0.5))))

        bearish_prev = mml_structure['bearish_mml'].shift(1).fillna(False)

        # 1) Profit-taking exits (support touch + bounce or volume climax)
        exits['support_profit'] = (
            mml_structure['at_support'] &
            (rsi < 35) &
            (minima == 1) &
            (
                vol_climax |
                (vol_dryup & (close > low) & (close >= open_))  # waning sell pressure + bounce
            )
        )

        # 2) Extreme oversold
        exits['extreme_oversold'] = (
            (close < p18) &
            (rsi < 25) &
            (close > close.shift(1)) &
            (minima == 1)
        )

        # 3) Volume exhaustion (dry-up bounce or climax-driven reversal)
        exits['volume_exhaustion'] = (
            mml_structure['at_support'] &
            (
                (vol_dryup & (rsi < 40) & (close > close.shift(1)) & (close > close.rolling(3).mean())) |
                (vol_climax & (rsi < RSI_OVERSOLD + 5) & (close >= close.shift(1)))
            )
        )

        # 4) Structure breakout (ATR-aware)
        exits['structure_break_up'] = (
            (close > (p48 + atr_buffer_break)) &
            (close.shift(1) <= p48.shift(1)) &
            bearish_prev &
            (rsi > 55) &
            (volume > vol_ma15 * (1.5 + 5.0 * atr_pct)) &
            (close > open_) &
            (high > high.shift(1)) &
            (momentum_quality > 4)
        )

        # 5) Momentum divergence (placeholder/simple)
        exits['momentum_divergence'] = (
            mml_structure['at_support'] &
            (rsi < 30) &
            (close > close.shift(1)) &
            (minima == 1)
        )

        # 6) Range exit (bounce off lower band; ATR-adjusted bounce depth)
        bounce_factor = (1 + (0.2 * atr_pct.clip(upper=0.10)))
        exits['range_exit'] = (
            (close >= p28) &
            (close <= p68) &
            (low <= p28) &
            (close > (p28 * bounce_factor)) &
            (rsi < 35) &
            (minima == 1) &
            (volume > vol_ma10 * 1.2)
        )

        # 7) Emergency exit (ATR raises volume requirement)
        if self.use_emergency_exits:
            exits['emergency'] = (
                (close > p88) &
                (rsi > RSI_EXTREME_OVERBOUGHT) &
                (volume > vol_ma20 * (2.0 + 5.0 * atr_pct)) &
                (close > close.shift(1)) &
                (close > close.shift(2)) &
                (close > open_)
            )
        else:
            exits['emergency'] = False

        exits['any_exit'] = exits[
            ['support_profit', 'extreme_oversold', 'volume_exhaustion',
            'structure_break_up', 'momentum_divergence', 'range_exit', 'emergency']
        ].any(axis=1)

        return exits.fillna(False)

    def _apply_exits_with_priority(self, df: pd.DataFrame,
                                long_exits: pd.DataFrame,
                                short_exits: pd.DataFrame) -> pd.DataFrame:
        """Apply exits with proper priority handling"""
        
        # Priority order for exits (highest to lowest)
        LONG_EXIT_PRIORITY = [
            ('emergency', 'MML_Emergency_Long'),
            ('structure_breakdown', 'MML_Structure_Breakdown'),
            ('resistance_profit', 'MML_Resistance_Profit'),
            ('extreme_overbought', 'MML_Extreme_Overbought'),
            ('volume_exhaustion', 'MML_Volume_Exhaustion'),
            ('momentum_divergence', 'MML_Momentum_Divergence'),
            ('range_exit', 'MML_Range_Exit')
        ]
        
        SHORT_EXIT_PRIORITY = [
            ('emergency', 'MML_Emergency_Short'),
            ('structure_breakout', 'MML_Structure_Breakout'),
            ('support_profit', 'MML_Support_Profit'),
            ('extreme_oversold', 'MML_Extreme_Oversold'),
            ('volume_exhaustion', 'MML_Volume_Exhaustion_Short'),
            ('momentum_divergence', 'MML_Momentum_Divergence_Short'),
            ('range_exit', 'MML_Range_Exit_Short')
        ]
        
        # Process long exits
        for condition, tag in LONG_EXIT_PRIORITY:
            if condition not in long_exits.columns:
                continue
            mask = long_exits[condition] & (df['exit_tag'] == '')
            df.loc[mask, 'exit_long'] = 1
            df.loc[mask, 'exit_tag'] = tag
        
        # Process short exits
        for condition, tag in SHORT_EXIT_PRIORITY:
            if condition not in short_exits.columns:
                continue
            mask = short_exits[condition] & (df['exit_tag'] == '')
            df.loc[mask, 'exit_short'] = 1
            df.loc[mask, 'exit_tag'] = tag
        
        return df

    def get_exit_reason(self, df: pd.DataFrame, idx: int, side: str = 'long') -> str:
        """Get detailed exit reason for logging (supports both sides)."""
        reasons = []
        if side == 'long':
            if 'exit_long' in df.columns and df.loc[idx, 'exit_long'] == 1:
                tag = df.loc[idx, 'exit_tag']
                reasons.append(f"{tag}")
                if 'rsi' in df.columns:
                    reasons.append(f"RSI: {df.loc[idx, 'rsi']:.1f}")
                if 'close' in df.columns:
                    reasons.append(f"Close: {df.loc[idx, 'close']:.4f}")
                if 'Structure' in tag and '[4/8]P' in df.columns:
                    reasons.append(f"MML [4/8]P: {df.loc[idx, '[4/8]P']:.4f}")
                elif 'Resistance' in tag and '[6/8]P' in df.columns:
                    reasons.append(f"MML [6/8]P: {df.loc[idx, '[6/8]P']:.4f}")
        else:
            if 'exit_short' in df.columns and df.loc[idx, 'exit_short'] == 1:
                tag = df.loc[idx, 'exit_tag']
                reasons.append(f"{tag}")
                if 'rsi' in df.columns:
                    reasons.append(f"RSI: {df.loc[idx, 'rsi']:.1f}")
                if 'close' in df.columns:
                    reasons.append(f"Close: {df.loc[idx, 'close']:.4f}")
                if 'Structure' in tag and '[4/8]P' in df.columns:
                    reasons.append(f"MML [4/8]P: {df.loc[idx, '[4/8]P']:.4f}")
                elif 'Support' in tag and '[2/8]P' in df.columns:
                    reasons.append(f"MML [2/8]P: {df.loc[idx, '[2/8]P']:.4f}")
        return " | ".join(reasons)
    
    def _validate_exit_confluence(self, df: pd.DataFrame, exit_signals: pd.DataFrame, side: str = 'long') -> pd.DataFrame:
        """Validate exits with additional confluence checks - reduces false signals"""
        
        if side == 'long':
            # For long exits, check confluence of bearish signals
            confluence_cols = ['resistance_profit', 'extreme_overbought', 
                              'volume_exhaustion', 'momentum_divergence', 'range_exit']
        else:
            # For short exits, check confluence of bullish signals  
            confluence_cols = ['support_profit', 'extreme_oversold',
                              'volume_exhaustion', 'momentum_divergence', 'range_exit']
        
        # Count how many exit conditions are true
        valid_cols = [col for col in confluence_cols if col in exit_signals.columns]
        signal_count = exit_signals[valid_cols].sum(axis=1)
        
        # Emergency and structure breaks always valid (high priority)
        high_priority_exits = pd.Series(False, index=df.index)
        if 'emergency' in exit_signals.columns:
            high_priority_exits |= exit_signals['emergency']
        if side == 'long' and 'structure_breakdown' in exit_signals.columns:
            high_priority_exits |= exit_signals['structure_breakdown']
        elif side == 'short' and 'structure_breakout' in exit_signals.columns:
            high_priority_exits |= exit_signals['structure_breakout']
        
        # Regular exits need at least 2 signals for confluence
        regular_exits_validated = (signal_count >= 2)
        
        # Update 'any_exit' to respect confluence
        original_any_exit = exit_signals.get('any_exit', pd.Series(False, index=df.index))
        exit_signals['any_exit'] = high_priority_exits | (original_any_exit & regular_exits_validated)
        
        # Log when we filter out exits due to lack of confluence
        filtered_out = original_any_exit & ~exit_signals['any_exit']
        if filtered_out.any():
            logger.debug(f"Filtered {filtered_out.sum()} {side} exits due to lack of confluence")
        
        return exit_signals
    
    def _precompute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Precompute all indicators once"""
        # Check if already computed
        if 'indicators_computed' in df.attrs and df.attrs['indicators_computed']:
            return df
        
        # Volume MAs
        for period in [10, 15, 20]:
            col_name = f'vol_ma{period}'
            if col_name not in df.columns:
                df[col_name] = df['volume'].rolling(period).mean()
                
        # Add any other commonly used indicators here
        if 'atr' not in df.columns and 'high' in df.columns and 'low' in df.columns:
            # Simple ATR calculation if not provided
            high_low = df['high'] - df['low']
            high_close = (df['high'] - df['close'].shift()).abs()
            low_close = (df['low'] - df['close'].shift()).abs()
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
            df['atr'] = true_range.rolling(14).mean()
        
        # Mark as computed
        df.attrs['indicators_computed'] = True
        return df
    
    def calculate_exit_quality(self, df: pd.DataFrame, exit_row_idx: int, 
                              entry_price: float, exit_type: str = 'long') -> dict:
        """Calculate quality score for an exit (0-10) with detailed metrics"""
        
        if exit_row_idx < 0 or exit_row_idx >= len(df):
            return {'score': 0, 'reason': 'Invalid index'}
        
        row = df.iloc[exit_row_idx]
        score = 5.0  # Base score
        reasons = []
        
        # Profit/Loss impact
        exit_price = row['close']
        pnl_pct = ((exit_price - entry_price) / entry_price) * 100
        
        if exit_type == 'long':
            if pnl_pct > 0:
                score += min(pnl_pct / 5, 3)  # Max 3 points for 15%+ profit
                reasons.append(f"Profit: {pnl_pct:.2f}%")
            else:
                score += max(pnl_pct / 10, -2)  # Max -2 points for losses
                reasons.append(f"Loss: {pnl_pct:.2f}%")
        else:  # short
            if pnl_pct < 0:  # Negative pnl is profit for shorts
                score += min(abs(pnl_pct) / 5, 3)
                reasons.append(f"Profit: {abs(pnl_pct):.2f}%")
            else:
                score += max(-pnl_pct / 10, -2)
                reasons.append(f"Loss: {pnl_pct:.2f}%")
        
        # Timing quality - exiting at extremes
        if exit_type == 'long' and row.get('maxima', 0) == 1:
            score += 1
            reasons.append("Exit at local high")
        elif exit_type == 'short' and row.get('minima', 0) == 1:
            score += 1
            reasons.append("Exit at local low")
        
        # Volume confirmation
        if 'vol_ma20' in row and row['vol_ma20'] > 0:
            vol_ratio = row['volume'] / row['vol_ma20']
            if vol_ratio > 1.5:
                score += 0.5
                reasons.append(f"High volume: {vol_ratio:.2f}x")
        
        # Exit tag quality bonus
        exit_tag = row.get('exit_tag', '')
        if 'Emergency' in exit_tag:
            score -= 1  # Emergency exits are not ideal
            reasons.append("Emergency exit")
        elif 'Profit' in exit_tag:
            score += 0.5
            reasons.append("Profit target hit")
        
        final_score = min(max(score, 0), 10)
        
        return {
            'score': final_score,
            'pnl_pct': pnl_pct,
            'exit_price': exit_price,
            'entry_price': entry_price,
            'reasons': ', '.join(reasons),
            'exit_tag': exit_tag
        }