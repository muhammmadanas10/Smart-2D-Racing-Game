"""
Search Result and Algorithm Instrumentation Container
Standardized output format for BFS, DFS, Dijkstra, and A*.
Tracks execution counters required for gameplay, Algorithm Lab, and Experiment 2.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from src.models.graph import Edge


@dataclass
class SearchResult:
    """Standardized output for graph traversal and routing algorithms."""
    algorithm_name: str
    source_id: int
    target_id: Optional[int]
    found: bool
    path: List[int] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    
    # Cost & physical metrics
    total_cost: float = 0.0
    total_distance: float = 0.0
    total_time: float = 0.0
    total_fuel: float = 0.0
    
    # Performance & complexity counters (Sections 5.1, 5.2, 7)
    expanded_vertices: int = 0
    relaxed_edges: int = 0
    heap_operations: int = 0
    execution_time_ms: float = 0.0
    
    # Traversal order for visualization
    visited_order: List[int] = field(default_factory=list)
    
    # Optional step-by-step snapshots for Algorithm Lab playback
    steps: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm_name": self.algorithm_name,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "found": self.found,
            "path": self.path,
            "edge_count": self.edge_count,
            "total_cost": self.total_cost,
            "total_distance": self.total_distance,
            "total_time": self.total_time,
            "total_fuel": self.total_fuel,
            "expanded_vertices": self.expanded_vertices,
            "relaxed_edges": self.relaxed_edges,
            "heap_operations": self.heap_operations,
            "execution_time_ms": self.execution_time_ms,
            "visited_order": self.visited_order,
        }
