# AlexOpusV1 Strategy Documentation

## Overview
This document describes the refactored architecture of the AlexOpusV1 strategy. The primary goal of the refactoring was to improve modularity, cleanliness, and maintainability by breaking down the monolithic strategy into smaller, more focused components.

## Key Features
- **State Machine**: Tracks the lifecycle of each trade using a dedicated `TradeStateManager`.
- **Risk Management**: Handles dynamic position sizing, stop losses, and correlation risk via a `RiskManager`.
- **Performance Optimized**: Uses caching and batch calculations to improve performance.
- **Highly Modular Design**: The strategy is now composed of many small, reusable components, each with a single responsibility.

## Architecture

The strategy is organized into two main types of components:
1.  **Core Strategy (`AlexOpusV1.py`)**: The central orchestrator. It initializes all the components and defines the high-level trading logic (e.g., `populate_entry_trend`, `populate_exit_trend`). It does not contain any indicator calculation logic itself.
2.  **Helper Components (`strategy/helpers/`)**: A collection of classes that provide high-level services to the core strategy.

### Helper Components

The following helper components are located in the `strategy/helpers/` directory:

-   **`MarketAnalyzer`**: Performs high-level market analysis, such as identifying support/resistance levels and trend changes.
-   **`SignalGenerator`**: Generates entry scores and exit conditions based on the calculated indicators.
-   **`RiskManager`**: Manages all aspects of risk, including position sizing and dynamic stop losses.
-   **`PerformanceOptimizer`**: Provides tools for optimizing the performance of the strategy, such as batch indicator calculations.
-   **`IndicatorProvider`**: A consolidated provider that calculates all the technical indicators for the strategy.
-   **`TradeStateManager`**: A state machine that tracks the state of each trade (e.g., `IDLE`, `ENTERING`, `MANAGING`).
-   **`MMLExitSystem`**: A specialized component for calculating exit signals based on Murrey Math Levels.

## Configuration

All tunable hyperparameters have been removed from the strategy and replaced with fixed values. These values are defined as constants in the `strategy_constants.py` file. This approach simplifies the strategy and makes it easier to understand and maintain.

## Testing
Run unit tests:
```bash
python -m pytest tests/
```
