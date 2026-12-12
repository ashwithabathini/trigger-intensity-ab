"""Tiny rebuild of Amazon's trigger-intensity A/B precision method (simulation)."""
from .estimators import cuped, naive_dim, trigger_ols
from .simulate import SimConfig, run_simulation

__all__ = ["cuped", "naive_dim", "trigger_ols", "SimConfig", "run_simulation"]
