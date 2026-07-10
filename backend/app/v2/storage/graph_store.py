"""
TraceMind v2 — GraphStore interface.

Every storage access to the knowledge graph MUST go through this interface.
Never call SQLite directly from agent code — the upgrade seam (§5 of
ARCHITECTURE.md) requires that swapping SQLite for Neo4j touches only the
implementation class, not the callers.

Graph schema (ARCHITECTURE.md §6 + AGENTS.md §7):
  Nodes: Topic, Entity, Concept, Claim, Paper, Company, Repository, Source,
         Technology, Person, Organization, Event
  Edges (graph schema): supports, contradicts, references, depends_on, similar_to, created_by
  Edges (processor extractions): RELATED_TO, PART_OF, CREATED_BY, CITED_BY, USED_IN, CONTRASTS_WITH
  Edge attrs: probability, evidence_count, freshness, confidence
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Domain types — shared by all implementations
# ---------------------------------------------------------------------------

# Valid node type labels (ARCHITECTURE.md §6 base types + Processor entity types)
# The Processor uses: Concept, Technology, Person, Organization, Paper, Event
# The graph schema base uses: Topic, Entity, Concept, Claim, Paper, Company, Repository, Source
NODE_TYPES = frozenset({
    # ARCHITECTURE.md §6 base types
    "Topic", "Entity", "Concept", "Claim", "Paper", "Company", "Repository", "Source",
    # Processor entity extraction types (AGENTS.md §7)
    "Technology", "Person", "Organization", "Event",
})

# Valid edge relationship labels
# Base graph schema + Processor relation types (AGENTS.md §7)
EDGE_TYPES = frozenset({
    # ARCHITECTURE.md §6 base edge types
    "supports", "contradicts", "references", "depends_on", "similar_to", "created_by",
    # Processor relation extraction types
    "RELATED_TO", "PART_OF", "CREATED_BY", "CITED_BY", "USED_IN", "CONTRASTS_WITH",
})


@dataclass
class Node:
    """A node in the knowledge graph."""

    node_id: str                       # stable UUID or slug
    node_type: str                     # one of NODE_TYPES
    label: str                         # human-readable name/title
    properties: dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    def __post_init__(self):
        if self.node_type not in NODE_TYPES:
            raise ValueError(
                f"Invalid node_type '{self.node_type}'. Must be one of {NODE_TYPES}."
            )


@dataclass
class Edge:
    """A directed edge between two nodes."""

    edge_id: str                       # stable UUID
    source_id: str                     # node_id of source node
    target_id: str                     # node_id of target node
    relation: str                      # one of EDGE_TYPES
    probability: float = 1.0           # 0..1  — how confident we are this edge is real
    evidence_count: int = 1            # number of sources supporting this edge
    freshness: Optional[datetime] = None   # when the underlying evidence was published
    confidence: float = 1.0            # 0..1  — combined score
    properties: dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None

    def __post_init__(self):
        if self.relation not in EDGE_TYPES:
            raise ValueError(
                f"Invalid relation '{self.relation}'. Must be one of {EDGE_TYPES}."
            )
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")


@dataclass
class GraphSearchResult:
    """Returned by graph search operations."""

    node: Node
    score: float = 1.0          # relevance score (0..1)
    hops: int = 0               # graph distance from the seed node


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class GraphStore(ABC):
    """
    Abstract graph store.  All graph operations in TraceMind v2 use this
    interface.  Concrete implementations: SQLiteGraphStore (v1), Neo4jGraphStore
    (Phase 3 upgrade in ROADMAP.md).
    """

    # ------ Node operations ------------------------------------------------

    @abstractmethod
    async def upsert_node(self, node: Node) -> Node:
        """
        Insert or update a node.  Match is on node_id.
        Returns the stored node (with timestamps filled in).
        """

    @abstractmethod
    async def get_node(self, node_id: str) -> Optional[Node]:
        """Return the node with the given id, or None if not found."""

    @abstractmethod
    async def delete_node(self, node_id: str) -> bool:
        """Delete a node and all its edges.  Returns True if deleted."""

    # ------ Edge operations ------------------------------------------------

    @abstractmethod
    async def upsert_edge(self, edge: Edge) -> Edge:
        """
        Insert or update an edge.  Match is on (source_id, target_id, relation).
        Returns the stored edge.
        """

    @abstractmethod
    async def get_edges(
        self,
        node_id: str,
        *,
        direction: str = "both",      # "out" | "in" | "both"
        relation: Optional[str] = None,
    ) -> list[Edge]:
        """
        Return edges connected to node_id.
        Optionally filter by direction and/or relation type.
        """

    # ------ Traversal / search --------------------------------------------

    @abstractmethod
    async def neighbors(
        self,
        node_id: str,
        *,
        hops: int = 1,
        relation: Optional[str] = None,
    ) -> list[GraphSearchResult]:
        """
        BFS/DFS up to `hops` from node_id.
        Returns all reachable nodes with hop count.
        """

    @abstractmethod
    async def search_nodes(
        self,
        query: str,
        *,
        node_type: Optional[str] = None,
        limit: int = 20,
    ) -> list[GraphSearchResult]:
        """
        Full-text search over node labels + properties.
        Returns up to `limit` results ranked by relevance.
        """

    # ------ Lifecycle ------------------------------------------------------

    @abstractmethod
    async def initialize(self) -> None:
        """
        Create schema / tables / indices if they don't exist.
        Call once on app startup.
        """

    @abstractmethod
    async def close(self) -> None:
        """Release any held connections/resources."""
