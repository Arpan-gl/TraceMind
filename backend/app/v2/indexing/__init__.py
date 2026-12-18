"""TraceMind v2 — AutoIndex representation and optimization package."""

from app.v2.indexing.autoindex_optimizer import (
    AutoIndexResult,
    FailureAnalysis,
    RetrievalMetrics,
    ValidationExample,
    evaluate_representation,
    run_autoindex_loop,
)
from app.v2.indexing.representation_program import (
    RepresentationConfig,
    RepresentationProgram,
    RepresentedChunk,
)

__all__ = [
    "AutoIndexResult",
    "FailureAnalysis",
    "RepresentationConfig",
    "RepresentationProgram",
    "RepresentedChunk",
    "RetrievalMetrics",
    "ValidationExample",
    "evaluate_representation",
    "run_autoindex_loop",
]
