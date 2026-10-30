"""The paper's DP heuristics: DP-Stroll (Algo. 2) for TOP-1 and Algo. 3 for TOP."""

from .dp_stroll import StrollTable, dp_stroll
from .top_dp import top_dp

__all__ = ["StrollTable", "dp_stroll", "top_dp"]
