"""
Track Graph Data Model
Represents G = (V, E) using Adjacency Lists: O(V + E) memory and efficient neighbor traversal.
Supports dynamic blocking/unblocking, service activation, and overlapping edge effects.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any, Set
import math


class VertexType(str, Enum):
    START = "Start"
    FINISH = "Finish"
    CHECKPOINT = "Checkpoint"
    INTERSECTION = "Intersection"
    FUEL_STATION = "FuelStation"
    NITRO_PICKUP = "NitroPickup"
    DEAD_END = "DeadEnd"


class EdgeStatus(str, Enum):
    OPEN = "Open"
    BLOCKED = "Blocked"
    RESTRICTED = "Restricted"


@dataclass
class Vertex:
    id: int
    x: float
    y: float
    type: VertexType
    checkpoint_order: Optional[int] = None
    active: bool = True

    def __post_init__(self):
        if isinstance(self.type, str):
            self.type = VertexType(self.type)
        if self.type == VertexType.CHECKPOINT and self.checkpoint_order is None:
            raise ValueError(f"Checkpoint vertex {self.id} must have a positive checkpoint_order")

    def distance_to(self, other: Vertex) -> float:
        """Euclidean straight-line distance between two vertices."""
        return math.hypot(self.x - other.x, self.y - other.y)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "type": self.type.value,
            "checkpoint_order": self.checkpoint_order,
            "active": self.active,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Vertex:
        return cls(
            id=int(data["id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            type=VertexType(data["type"]),
            checkpoint_order=int(data["checkpoint_order"]) if data.get("checkpoint_order") is not None else None,
            active=bool(data.get("active", True)),
        )


@dataclass
class EdgeEffect:
    """Represents a temporary dynamic effect on an edge (e.g. oil spill, speed cap)."""
    effect_id: str
    effect_type: str
    difficulty_penalty: int = 0
    speed_cap: Optional[float] = None
    obstacle_penalty: float = 0.0
    expiry_time: float = float("inf")


@dataclass
class Edge:
    id: str
    from_node: int
    to_node: int
    distance: float
    base_time: float
    fuel_cost: float
    difficulty: int  # 1 (easy) to 5 (hard)
    status: EdgeStatus = EdgeStatus.OPEN
    is_shortcut: bool = False
    directed: bool = False
    
    # Dynamic active effects registry: effect_id -> EdgeEffect
    active_effects: Dict[str, EdgeEffect] = field(default_factory=dict)
    # Active road-blockage events on this edge (supports overlapping blockages; edge stays
    # BLOCKED while this set is non-empty, so one expiry cannot reopen a still-blocked road).
    active_blockages: Set[str] = field(default_factory=set)
    # Optional intermediate road-shape points (presentation only). The road runs
    # from_node -> shape[0] -> ... -> shape[-1] -> to_node. distance must be >= the
    # straight-line length between the endpoints so the A* heuristic stays admissible.
    shape: List[Tuple[float, float]] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.status, str):
            self.status = EdgeStatus(self.status)
        if not (1 <= self.difficulty <= 5):
            raise ValueError(f"Difficulty must be between 1 and 5, got {self.difficulty}")
        if self.distance < 0 or self.base_time < 0 or self.fuel_cost < 0:
            raise ValueError("Distance, base_time, and fuel_cost must be non-negative")

    @property
    def is_traversable(self) -> bool:
        """Blocked edges are strictly excluded from route searches."""
        return self.status != EdgeStatus.BLOCKED

    @property
    def effective_difficulty(self) -> int:
        """Effective difficulty accounting for active effects (capped at 5)."""
        extra = 0
        if self.active_effects:
            extra = max((eff.difficulty_penalty for eff in self.active_effects.values()), default=0)
        return min(5, self.difficulty + extra)

    @property
    def effective_time(self) -> float:
        """
        Effective travel time accounting for speed restrictions and road status.
        If speed is capped, time increases inversely proportional to speed ratio.
        """
        if self.status == EdgeStatus.RESTRICTED:
            # Baseline restriction penalty (e.g. 1.5x travel time)
            base_multiplier = 1.5
        else:
            base_multiplier = 1.0

        time = self.base_time * base_multiplier
        # Check active speed restrictions (strictest cap applies)
        caps = [eff.speed_cap for eff in self.active_effects.values() if eff.speed_cap is not None]
        if caps:
            strictest_cap = min(caps)
            # Assuming normal speed reference = 1.0; if capped at 0.5, time doubles
            if strictest_cap > 0:
                time = max(time, self.base_time / strictest_cap)
        return time

    @property
    def effective_fuel_cost(self) -> float:
        """
        Formula from PDF Section 4.3:
        Fuel per edge = fuelCost * (1.0 + 0.1 * (difficulty - 1))
        """
        multiplier = 1.0 + 0.1 * (self.effective_difficulty - 1)
        return self.fuel_cost * multiplier

    @property
    def effective_obstacle_penalty(self) -> float:
        """Sum or max of obstacle penalties from active hazards on this edge."""
        if not self.active_effects:
            return 0.0
        return max((eff.obstacle_penalty for eff in self.active_effects.values()), default=0.0)

    def add_effect(self, effect: EdgeEffect) -> None:
        """Store an effect independently with its own ID."""
        self.active_effects[effect.effect_id] = effect
        if self.status == EdgeStatus.OPEN:
            self.status = EdgeStatus.RESTRICTED

    def remove_effect(self, effect_id: str) -> None:
        """
        Remove an expired effect. If no more effects are active and edge wasn't blocked,
        return status to OPEN.
        """
        self.active_effects.pop(effect_id, None)
        if not self.active_effects and self.status == EdgeStatus.RESTRICTED:
            self.status = EdgeStatus.OPEN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "from_node": self.from_node,
            "to_node": self.to_node,
            "distance": self.distance,
            "base_time": self.base_time,
            "fuel_cost": self.fuel_cost,
            "difficulty": self.difficulty,
            "status": self.status.value,
            "is_shortcut": self.is_shortcut,
            "directed": self.directed,
            "shape": [list(p) for p in self.shape],
            "active_blockages": sorted(self.active_blockages),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Edge:
        return cls(
            id=str(data["id"]),
            from_node=int(data["from_node"]),
            to_node=int(data["to_node"]),
            distance=float(data["distance"]),
            base_time=float(data["base_time"]),
            fuel_cost=float(data["fuel_cost"]),
            difficulty=int(data["difficulty"]),
            status=EdgeStatus(data.get("status", "Open")),
            is_shortcut=bool(data.get("is_shortcut", False)),
            directed=bool(data.get("directed", False)),
            shape=[(float(p[0]), float(p[1])) for p in data.get("shape", [])],
            active_blockages=set(data.get("active_blockages", [])),
        )


class Graph:
    """
    Adjacency-List Graph Representation: G = (V, E).
    Memory: O(V + E) auxiliary space.
    Provides fast O(deg(v)) neighbor lookup and dynamic state updates.
    """

    def __init__(self):
        self.vertices: Dict[int, Vertex] = {}
        self.edges: Dict[str, Edge] = {}
        # Outgoing adjacency list: vertex_id -> list of (neighbor_id, edge)
        self.adj: Dict[int, List[Tuple[int, Edge]]] = {}
        # Incoming adjacency list for reverse lookups / dead-end analysis:
        self.rev_adj: Dict[int, List[Tuple[int, Edge]]] = {}

    def add_vertex(self, vertex: Vertex) -> None:
        if vertex.id in self.vertices:
            raise ValueError(f"Vertex with id {vertex.id} already exists")
        self.vertices[vertex.id] = vertex
        self.adj[vertex.id] = []
        self.rev_adj[vertex.id] = []

    def add_edge(self, edge: Edge) -> None:
        if edge.id in self.edges:
            raise ValueError(f"Edge with id {edge.id} already exists")
        if edge.from_node not in self.vertices or edge.to_node not in self.vertices:
            raise ValueError(f"Endpoints ({edge.from_node}, {edge.to_node}) must exist in graph")

        self.edges[edge.id] = edge
        self.adj[edge.from_node].append((edge.to_node, edge))
        self.rev_adj[edge.to_node].append((edge.from_node, edge))

        if not edge.directed:
            # Undirected road: traversable in both directions
            self.adj[edge.to_node].append((edge.from_node, edge))
            self.rev_adj[edge.from_node].append((edge.to_node, edge))

    def get_vertex(self, vertex_id: int) -> Optional[Vertex]:
        return self.vertices.get(vertex_id)

    def get_edge(self, edge_id: str) -> Optional[Edge]:
        return self.edges.get(edge_id)

    def get_neighbors(self, vertex_id: int, include_blocked: bool = False) -> List[Tuple[int, Edge]]:
        """Return outgoing neighbors. Excludes blocked edges unless include_blocked is True."""
        if vertex_id not in self.adj:
            return []
        if include_blocked:
            return list(self.adj[vertex_id])
        return [(neighbor, edge) for neighbor, edge in self.adj[vertex_id] if edge.is_traversable]

    def set_edge_status(self, edge_id: str, status: EdgeStatus) -> None:
        """Dynamic update: block, unblock, or restrict an edge without graph rebuilding."""
        edge = self.edges.get(edge_id)
        if not edge:
            raise KeyError(f"Edge {edge_id} does not exist")
        edge.status = status if isinstance(status, EdgeStatus) else EdgeStatus(status)

    def set_vertex_active(self, vertex_id: int, active: bool) -> None:
        """Dynamic update: activate or deactivate a service vertex."""
        v = self.vertices.get(vertex_id)
        if not v:
            raise KeyError(f"Vertex {vertex_id} does not exist")
        v.active = active

    def get_checkpoints(self) -> List[Vertex]:
        """Return all mandatory checkpoints sorted by their checkpoint_order."""
        cps = [v for v in self.vertices.values() if v.type == VertexType.CHECKPOINT and v.checkpoint_order is not None]
        cps.sort(key=lambda v: v.checkpoint_order)
        return cps

    def get_start_vertex(self) -> Optional[Vertex]:
        for v in self.vertices.values():
            if v.type == VertexType.START:
                return v
        return None

    def get_finish_vertex(self) -> Optional[Vertex]:
        for v in self.vertices.values():
            if v.type == VertexType.FINISH:
                return v
        return None

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vertices": [v.to_dict() for v in self.vertices.values()],
            "edges": [e.to_dict() for e in self.edges.values()],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Graph:
        g = cls()
        for v_data in data["vertices"]:
            g.add_vertex(Vertex.from_dict(v_data))
        for e_data in data["edges"]:
            g.add_edge(Edge.from_dict(e_data))
        return g
