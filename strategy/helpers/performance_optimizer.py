import numpy as np
import pandas as pd
from typing import Any
import logging

logger = logging.getLogger(__name__)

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
