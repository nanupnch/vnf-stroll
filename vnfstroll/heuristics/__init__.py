"""The paper's heuristics: DP-Stroll (Algo. 2) for TOP-1, Algo. 3 for TOP and Algo. 5 for TOM."""

from .dp_stroll import StrollTable, dp_stroll
from .mpareto import mpareto
from .top_dp import top_dp

__all__ = ["StrollTable", "dp_stroll", "mpareto", "top_dp"]
