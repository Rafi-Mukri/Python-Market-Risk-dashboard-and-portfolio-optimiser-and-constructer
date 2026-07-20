from __future__ import annotations

DEFAULT_SCENARIOS: dict[str, float] = {
    "2008 Financial Crisis": -0.12,
    "COVID Crash": -0.09,
    "Interest Rates +2%": -0.04,
    "Interest Rates -2%": 0.03,
    "Oil +30%": -0.05,
    "Oil -30%": 0.06,
    "S&P500 falls 20%": -0.20,
    "Nasdaq falls 15%": -0.15,
    "Volatility doubles": -0.08,
    "USD appreciates 10%": 0.03,
}


def project_scenario_loss(base_return: float, scenario_shift: float) -> float:
    return base_return + scenario_shift
