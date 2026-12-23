"""Validation harness: splits, overfitting checks and the validation report (FR-V)."""

from systokardia.validation.bootstrap import (
    STATISTICS,
    BootstrapConfig,
    BootstrapInterval,
    stationary_bootstrap,
    stationary_indices,
)
from systokardia.validation.cpcv import (
    MAX_SPLITS,
    CpcvConfig,
    CpcvPlan,
    CpcvReport,
    CpcvSplit,
    cpcv,
    cpcv_report,
)
from systokardia.validation.dsr import (
    EULER_GAMMA,
    DeflatedSharpe,
    DsrConfig,
    ReturnMoments,
    TrialCounts,
    deflated_sharpe,
    deflated_sharpe_for_run,
    expected_max_sharpe,
    ledger_trials,
    probabilistic_sharpe,
    return_moments,
)
from systokardia.validation.labels import IntArray, LabeledObservations
from systokardia.validation.multiple_testing import (
    CorrectedTest,
    CorrectionConfig,
    CorrectionReport,
    correct_p_values,
)
from systokardia.validation.pbo import MAX_BLOCKS, Degradation, PboConfig, PboReport, pbo
from systokardia.validation.purged_kfold import (
    PurgedFold,
    PurgedKFoldConfig,
    PurgedKFoldReport,
    contiguous_groups,
    purge_and_embargo,
    purged_kfold,
    purged_kfold_report,
)
from systokardia.validation.results import NotComputable
from systokardia.validation.splits import Split
from systokardia.validation.walk_forward import (
    FoldWindows,
    WalkForwardConfig,
    WalkForwardReport,
    walk_forward,
    walk_forward_report,
)

__all__ = [
    "EULER_GAMMA",
    "MAX_BLOCKS",
    "MAX_SPLITS",
    "STATISTICS",
    "BootstrapConfig",
    "BootstrapInterval",
    "CorrectedTest",
    "CorrectionConfig",
    "CorrectionReport",
    "CpcvConfig",
    "CpcvPlan",
    "CpcvReport",
    "CpcvSplit",
    "DeflatedSharpe",
    "Degradation",
    "DsrConfig",
    "FoldWindows",
    "IntArray",
    "LabeledObservations",
    "NotComputable",
    "PboConfig",
    "PboReport",
    "PurgedFold",
    "PurgedKFoldConfig",
    "PurgedKFoldReport",
    "ReturnMoments",
    "Split",
    "TrialCounts",
    "WalkForwardConfig",
    "WalkForwardReport",
    "contiguous_groups",
    "correct_p_values",
    "cpcv",
    "cpcv_report",
    "deflated_sharpe",
    "deflated_sharpe_for_run",
    "expected_max_sharpe",
    "ledger_trials",
    "pbo",
    "probabilistic_sharpe",
    "purge_and_embargo",
    "purged_kfold",
    "purged_kfold_report",
    "return_moments",
    "stationary_bootstrap",
    "stationary_indices",
    "walk_forward",
    "walk_forward_report",
]
