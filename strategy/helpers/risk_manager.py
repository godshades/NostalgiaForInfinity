import numpy as np
import pandas as pd
from typing import Any
import logging
from strategy_constants import *

logger = logging.getLogger(__name__)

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
