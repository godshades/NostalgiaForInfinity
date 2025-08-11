import numpy as np
import pandas as pd
from typing import Any
import logging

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
