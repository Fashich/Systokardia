"""Validation harness: splits, overfitting checks and the validation report (FR-V)."""

from systokardia.validation.cpcv import (
    MAX_SPLITS,
    CpcvConfig,
    CpcvPlan,
    CpcvReport,
    CpcvSplit,
    cpcv,
    cpcv_report,
)
from systokardia.validation.labels import IntArray, LabeledObservations
from systokardia.validation.purged_kfold import (
    PurgedFold,
    PurgedKFoldConfig,
    PurgedKFoldReport,
    contiguous_groups,
    purge_and_embargo,
    purged_kfold,
    purged_kfold_report,
)
from systokardia.validation.splits import Split
from systokardia.validation.walk_forward import (
    FoldWindows,
    WalkForwardConfig,
    WalkForwardReport,
    walk_forward,
    walk_forward_report,
)

__all__ = [
    "MAX_SPLITS",
    "CpcvConfig",
    "CpcvPlan",
    "CpcvReport",
    "CpcvSplit",
    "FoldWindows",
    "IntArray",
    "LabeledObservations",
    "PurgedFold",
    "PurgedKFoldConfig",
    "PurgedKFoldReport",
    "Split",
    "WalkForwardConfig",
    "WalkForwardReport",
    "contiguous_groups",
    "cpcv",
    "cpcv_report",
    "purge_and_embargo",
    "purged_kfold",
    "purged_kfold_report",
    "walk_forward",
    "walk_forward_report",
]
