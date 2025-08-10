import numpy as np
import pandas as pd
from typing import Any
import logging
from strategy_constants import *

logger = logging.getLogger(__name__)

class MarketAnalyzer:
    """Reusable market analysis functions"""
    
    @staticmethod
    def calculate_support_resistance(df: pd.DataFrame, window: int = 20) -> tuple[pd.Series, pd.Series]:
        """Calculate dynamic support and resistance levels"""
        support = df['low'].rolling(window=window).min()
        resistance = df['high'].rolling(window=window).max()
        return support, resistance
    
    @staticmethod
    def detect_trend_change(df: pd.DataFrame, sensitivity: float = 0.02) -> pd.Series:
        ema_short = df['close'].ewm(span=10).mean()
        ema_long = df['close'].ewm(span=30).mean()
        rel_diff = (ema_short / ema_long) - 1
        cross = (
            ((rel_diff > 0) & (rel_diff.shift(1) <= 0)) |
            ((rel_diff < 0) & (rel_diff.shift(1) >= 0))
        )
        strong = rel_diff.abs() > sensitivity
        return (cross & strong).fillna(False)
    
    @staticmethod
    def calculate_volume_profile(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
        """Calculate volume profile for support/resistance identification"""
        price_range = df['high'] - df['low']
        price_bins = pd.cut(df['close'], bins=bins)
        volume_profile = df.groupby(price_bins)['volume'].sum()
        
        # Find high volume nodes (potential support/resistance)
        high_volume_threshold = volume_profile.quantile(0.7)
        high_volume_prices = volume_profile[volume_profile > high_volume_threshold]
        
        return high_volume_prices

class SignalGenerator:
    """Reusable signal generation logic"""
    
    @staticmethod
    def calculate_entry_score(df: pd.DataFrame, row_idx: int, 
                             weights: dict = None) -> float:
        """Calculate unified entry score for both long and short"""
        if weights is None:
            weights = {
                'momentum': 0.25,
                'volume': 0.20,
                'structure': 0.20,
                'confluence': 0.25,
                'risk': 0.10
            }
        
        row = df.iloc[row_idx]
        
        score = 0
        score += weights['momentum'] * row.get('momentum_quality', 0) / 5
        score += weights['volume'] * row.get('volume_pressure', 0) / 5
        score += weights['structure'] * row.get('structure_score', 0) / 10
        score += weights['confluence'] * row.get('confluence_score', 0) / 5
        score += weights['risk'] * (1 - row.get('atr', 0) / row.get('close', 1))
        
        return score
    
    @staticmethod
    def generate_exit_conditions(df: pd.DataFrame, trade_side: str = 'long') -> pd.DataFrame:
        exit_conditions = pd.DataFrame(index=df.index)
        vol_ma = df.get('avg_volume', df.get('volume_ma', df['volume'].rolling(20).mean()))

        near_resistance = df.get('near_resistance', pd.Series(False, index=df.index)).astype(bool)
        near_support = df.get('near_support', pd.Series(False, index=df.index)).astype(bool)

        # standardized structure flags
        struct_bd = df.get('structure_breakdown', pd.Series(False, index=df.index)).astype(bool)
        struct_bu = df.get('structure_break_up', pd.Series(False, index=df.index)).astype(bool)

        # dynamic fallback thresholds
        min_thr = df.get('minima_threshold', df['low'].rolling(10).min())
        max_thr = df.get('maxima_threshold', df['high'].rolling(10).max())

        if trade_side == 'long':
            exit_conditions['profit_target'] = (df['rsi'] > 70) & (df['close'] > df['open']) & near_resistance
            exit_conditions['stop_loss'] = (df['close'] < min_thr) & (df['rsi'] < 30)
            exit_conditions['trend_reversal'] = struct_bd & (df['volume'] > vol_ma * 1.5)
        else:
            exit_conditions['profit_target'] = (df['rsi'] < 30) & (df['close'] < df['open']) & near_support
            exit_conditions['stop_loss'] = (df['close'] > max_thr) & (df['rsi'] > 70)
            exit_conditions['trend_reversal'] = struct_bu & (df['volume'] > vol_ma * 1.5)

        exit_conditions['exit_signal'] = exit_conditions.any(axis=1)
        return exit_conditions

class RiskManager:
    """Risk management utilities"""
    
    @staticmethod
    def calculate_position_size(
        portfolio_value: float,
        risk_per_trade: float,
        stop_loss_pct: float,
        current_price: float,  # Add this parameter
        max_position_pct: float = 0.1
    ) -> float:
        sl = max(abs(stop_loss_pct), 0.001)
        risk_amount = portfolio_value * risk_per_trade
        
        # Calculate position size in base currency
        position_value = risk_amount / sl  # Value in quote currency
        position_size = position_value / current_price  # Convert to base currency
        
        # Apply maximum position limit
        max_position_value = portfolio_value * max_position_pct
        max_position_size = max_position_value / current_price
        
        return float(min(position_size, max_position_size))
    
    @staticmethod
    def calculate_dynamic_stop_loss(
        df: pd.DataFrame,
        row_idx: int,
        base_stop: float = 0.02,
        use_atr: bool = True
    ) -> float:
        """Calculate dynamic stop loss based on market conditions"""
        
        row = df.iloc[row_idx]
        
        if use_atr and 'atr' in df.columns:
            atr = max(row['atr'], 0.0)
            close = max(row['close'], 1e-9)
            atr_stop = min((atr / close) * 2.0, MAX_ATR_PERCENTAGE)  # use constant
            if 'volatility' in df.columns and row['volatility'] > HIGH_VOLATILITY_THRESHOLD:
                atr_stop = min(atr_stop * 1.5, MAX_ATR_PERCENTAGE)
            return atr_stop
        
        return base_stop
    
    @staticmethod
    def check_correlation_risk(pairs, dp, timeframe, correlation_threshold: float = 0.7):
        risk_report = {'high_correlation_pairs': [], 'risk_level': 'low'}
        if len(pairs) < 2:
            return risk_report

        all_pair_dfs = []
        for pair in pairs:
            try:
                df, _ = dp.get_analyzed_dataframe(pair, timeframe)
                if df is None or df.empty:
                    continue
                if 'date' in df.columns:
                    pair_df = df[['date', 'close']].copy()
                    pair_df.set_index('date', inplace=True)
                else:
                    # Assume index is the datetime
                    pair_df = df[['close']].copy()
                pair_df.rename(columns={'close': pair}, inplace=True)
                all_pair_dfs.append(pair_df)
            except Exception as e:
                logger.error(f"Correlation check failed for {pair}: {e}")

        if len(all_pair_dfs) < 2:
            return risk_report

        try:
            close_prices = pd.concat(all_pair_dfs, axis=1, join='inner').dropna()
        except Exception as e:
            logger.error(f"Failed to align dataframes for correlation check: {e}")
            return risk_report

        returns = close_prices.pct_change().dropna()
        if len(returns) < 2:
            logger.warning("Not enough overlapping data points for correlation.")
            return risk_report

        corr = returns.corr()

        correlated_pairs = set()
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c = corr.loc[cols[i], cols[j]]
                if c > correlation_threshold:  # positive correlation only
                    correlated_pairs.add(tuple(sorted((cols[i], cols[j]))))

        if correlated_pairs:
            risk_report['high_correlation_pairs'] = [list(p) for p in correlated_pairs]
            risk_report['risk_level'] = 'high'
            logger.warning(f"High positive correlation detected: {risk_report['high_correlation_pairs']}")
        return risk_report

class PerformanceOptimizer:
    """Performance optimization utilities"""
    
    @staticmethod
    def batch_calculate_indicators(df: pd.DataFrame, indicators: list) -> pd.DataFrame:
        """Batch calculate multiple indicators efficiently"""
                
        # Calculate all indicators in one pass
        for indicator in indicators:
            if indicator == 'sma':
                for period in [10, 20, 50]:
                    df[f'sma_{period}'] = df['close'].rolling(period).mean()
            
            elif indicator == 'rsi':
                delta = df['close'].diff()
                up = delta.clip(lower=0)
                down = -delta.clip(upper=0)
                roll = 14
                # Wilder's smoothing
                roll_up = up.ewm(alpha=1/roll, adjust=False).mean()
                roll_down = down.ewm(alpha=1/roll, adjust=False).mean().replace(0, 1e-9)
                rs = roll_up / roll_down
                df['rsi'] = 100 - (100 / (1 + rs))
            
            elif indicator == 'volume_profile':
                df['volume_ma'] = df['volume'].rolling(20).mean()
                df['volume_ratio'] = df['volume'] / df['volume_ma']
        
        return df