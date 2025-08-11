import numpy as np
import pandas as pd
from typing import Any
import logging

logger = logging.getLogger(__name__)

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
