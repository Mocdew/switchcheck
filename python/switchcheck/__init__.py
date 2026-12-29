"""Decide whether to switch models, from votes on your own questions.

A vote is the new model's score minus the old model's, between -1 and 1.
"""

from switchcheck._core import Forecast, Odds, Reading, Rule, forecast, odds, read

__all__ = ["Forecast", "Odds", "Reading", "Rule", "forecast", "odds", "read"]
