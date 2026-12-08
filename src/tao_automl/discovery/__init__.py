# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic closed-loop Discovery Mode building blocks."""

from tao_automl.discovery.adapter import (
    AdapterError,
    CheckpointArtifact,
    CheckpointCompatibility,
    CommandTrainerAdapter,
    DataclassDescription,
    DataclassFieldDescription,
    SourceFileDescription,
    TrainerAdapter,
    TrainerInspection,
)
from tao_automl.discovery.evidence import (
    ConfigEvidenceProvider,
    EvidenceError,
    EvidenceKind,
    EvidenceLeakageError,
    EvidenceProvider,
    EvidenceProvenance,
    EvidenceQuery,
    EvidenceRecord,
    EvidenceView,
    LeakagePolicy,
    MetricReportEvidenceProvider,
    PriorResultsEvidenceProvider,
    RecordedEvidenceRoute,
    ReportEvidenceProvider,
    RepositoryEvidenceProvider,
    RoutedRecordedEvidenceProvider,
    SearchEvidenceProvider,
    StaticEvidenceProvider,
    TrainerConfigEvidenceProvider,
    UserDocumentEvidenceProvider,
    collect_evidence,
    contains_test_information,
    evidence_provider_measured_query_cost,
    evidence_provider_query_cost_bound,
    filter_evidence,
    validate_evidence_provenance,
)
from tao_automl.discovery.evidence_cache import SQLiteEvidenceQueryCache
from tao_automl.discovery.schema import *  # noqa: F401,F403 - public schema surface
from tao_automl.discovery.schema import __all__ as _schema_exports
from tao_automl.discovery.dependency import *  # noqa: F401,F403 - public dependency surface
from tao_automl.discovery.dependency import __all__ as _dependency_exports
from tao_automl.discovery.execution import *  # noqa: F401,F403 - public execution surface
from tao_automl.discovery.execution import __all__ as _execution_exports
from tao_automl.discovery.slurm_execution import *  # noqa: F401,F403 - public SLURM surface
from tao_automl.discovery.slurm_execution import __all__ as _slurm_execution_exports
from tao_automl.discovery.research import *  # noqa: F401,F403 - public research surface
from tao_automl.discovery.research import __all__ as _research_exports
from tao_automl.discovery.research_hypotheses import (  # noqa: F401 - public hypothesis surface
    HypothesisCritiqueDecision,
    HypothesisRecord,
    HypothesisRequirement,
    HypothesisRequirementKind,
    HypothesisResolution,
    HypothesisResolutionDecision,
    HypothesisResolutionRecord,
    ResearchHypothesis,
)
from tao_automl.discovery.research_cache import (
    ResearchCallCacheError,
    SQLiteResearchCallCache,
)
from tao_automl.discovery.budget import *  # noqa: F401,F403 - public budget surface
from tao_automl.discovery.budget import __all__ as _budget_exports
from tao_automl.discovery.compatibility import *  # noqa: F401,F403 - public compatibility surface
from tao_automl.discovery.compatibility import __all__ as _compatibility_exports
from tao_automl.discovery.compiler import *  # noqa: F401,F403 - public compiler surface
from tao_automl.discovery.compiler import __all__ as _compiler_exports
from tao_automl.discovery.controller import *  # noqa: F401,F403 - public workflow surface
from tao_automl.discovery.controller import __all__ as _controller_exports
from tao_automl.discovery.gates import *  # noqa: F401,F403 - public gate surface
from tao_automl.discovery.gates import __all__ as _gate_exports
from tao_automl.discovery.hpo_bridge import *  # noqa: F401,F403 - public HPO bridge surface
from tao_automl.discovery.hpo_bridge import __all__ as _hpo_exports
from tao_automl.discovery.portfolio import *  # noqa: F401,F403 - public selection surface
from tao_automl.discovery.portfolio import __all__ as _portfolio_exports
from tao_automl.discovery.store import *  # noqa: F401,F403 - public state surface
from tao_automl.discovery.store import __all__ as _store_exports


__all__ = list(dict.fromkeys([
    *_schema_exports, *_dependency_exports, *_execution_exports,
    *_slurm_execution_exports,
    *_research_exports, *_budget_exports,
    "HypothesisCritiqueDecision", "HypothesisRecord", "HypothesisRequirement",
    "HypothesisRequirementKind", "HypothesisResolution", "HypothesisResolutionDecision", "HypothesisResolutionRecord",
    "ResearchHypothesis",
    *_compatibility_exports,
    *_compiler_exports, *_controller_exports, *_gate_exports, *_hpo_exports,
    *_portfolio_exports, *_store_exports,
])) + [
    "AdapterError", "CheckpointArtifact", "CheckpointCompatibility",
    "CommandTrainerAdapter", "ConfigEvidenceProvider", "DataclassDescription",
    "DataclassFieldDescription", "EvidenceError", "EvidenceKind",
    "EvidenceLeakageError", "EvidenceProvider", "EvidenceProvenance", "EvidenceQuery",
    "EvidenceRecord", "EvidenceView", "LeakagePolicy", "MetricReportEvidenceProvider",
    "PriorResultsEvidenceProvider", "ReportEvidenceProvider", "RepositoryEvidenceProvider",
    "RecordedEvidenceRoute", "RoutedRecordedEvidenceProvider", "SearchEvidenceProvider",
    "SourceFileDescription", "SQLiteEvidenceQueryCache", "StaticEvidenceProvider", "TrainerAdapter",
    "ResearchCallCacheError", "SQLiteResearchCallCache",
    "TrainerConfigEvidenceProvider",
    "TrainerInspection", "UserDocumentEvidenceProvider", "collect_evidence",
    "contains_test_information", "evidence_provider_measured_query_cost",
    "evidence_provider_query_cost_bound", "filter_evidence",
    "validate_evidence_provenance",
]
