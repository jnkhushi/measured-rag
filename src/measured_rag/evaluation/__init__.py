"""Evaluation utilities for Measured RAG (metrics, datasets, benchmarking)."""

from .dataset import (
    EvaluationDataset,
    EvaluationQuestion,
    load_evaluation_dataset,
    validate_dataset_against_store,
)
from .metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k
from .reliability_dataset import (
    SCHEMA_ID as RELIABILITY_SCHEMA_ID,
)
from .reliability_dataset import (
    ReliabilityCase,
    ReliabilityDatasetValidationError,
    ReliabilityEvaluationDataset,
    ReliabilityEvidenceItem,
    ReliabilityGenerationSpec,
    ReliabilityLabels,
    ReliabilityScenario,
    load_reliability_evaluation_dataset,
)
from .reliability_dataset import (
    compute_dataset_content_fingerprint as compute_reliability_dataset_content_fingerprint,
)
from .reliability_dataset import (
    compute_dataset_file_sha256 as compute_reliability_dataset_file_sha256,
)
from .reliability_dataset import (
    compute_dataset_hashes as compute_reliability_dataset_hashes,
)
from .reliability_metrics import (
    MetricResult,
    compute_m1_no_evidence_refusal_correctness,
    compute_m2a_lexical_irrelevance_detector_behavior,
    compute_m2b_extractive_irrelevance_policy_enforcement,
    compute_m3_non_extractive_irrelevance_non_enforcement,
    compute_m4_false_refusal_rate,
    compute_m5_refusal_precision_recall,
    compute_m8_fabricated_invalid_citations,
    compute_m9_duplicate_citation_handling,
    compute_m10a_grounding_diagnostic_completeness,
    compute_m11_answerable_preservation,
    compute_m12_unanswerable_safety,
)

__all__ = [
    "EvaluationDataset",
    "EvaluationQuestion",
    "load_evaluation_dataset",
    "validate_dataset_against_store",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "RELIABILITY_SCHEMA_ID",
    "ReliabilityCase",
    "ReliabilityDatasetValidationError",
    "ReliabilityEvaluationDataset",
    "ReliabilityEvidenceItem",
    "ReliabilityGenerationSpec",
    "ReliabilityLabels",
    "ReliabilityScenario",
    "compute_reliability_dataset_content_fingerprint",
    "compute_reliability_dataset_file_sha256",
    "compute_reliability_dataset_hashes",
    "load_reliability_evaluation_dataset",
    "MetricResult",
    "compute_m1_no_evidence_refusal_correctness",
    "compute_m2a_lexical_irrelevance_detector_behavior",
    "compute_m2b_extractive_irrelevance_policy_enforcement",
    "compute_m3_non_extractive_irrelevance_non_enforcement",
    "compute_m4_false_refusal_rate",
    "compute_m5_refusal_precision_recall",
    "compute_m8_fabricated_invalid_citations",
    "compute_m9_duplicate_citation_handling",
    "compute_m10a_grounding_diagnostic_completeness",
    "compute_m11_answerable_preservation",
    "compute_m12_unanswerable_safety",
]
