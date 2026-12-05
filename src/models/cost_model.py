"""
Route Cost Normalization and Weight Presets
Implements Section 3.3 of the DAA Specification:
cost(e) = w_d * D(e) + w_t * T(e) + w_f * F(e) + w_r * R(e) + w_o * O(e)

Guarantees non-negative scalar edge costs for Dijkstra and admissible lower-bounds for A*.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Any
from src.models.graph import Edge


class CostPreset(str, Enum):
    BALANCED = "Balanced"
    SPEED = "Speed"
    ECONOMY = "Economy"
    SAFETY = "Safety"


@dataclass
class CostWeights:
    w_d: float  # Distance weight
    w_t: float  # Travel time weight
    w_f: float  # Fuel consumption weight
    w_r: float  # Road difficulty penalty weight
    w_o: float  # Obstacle penalty weight

    def __post_init__(self):
        for name, w in [("w_d", self.w_d), ("w_t", self.w_t), ("w_f", self.w_f), 
                        ("w_r", self.w_r), ("w_o", self.w_o)]:
            if w < 0:
                raise ValueError(f"Weight {name} must be non-negative, got {w}")


@dataclass
class NormalizationReferences:
    """Documented reference scales to normalize disparate physical units to [0, 1]."""
    d_ref: float = 100.0   # Reference distance (meters)
    t_ref: float = 10.0    # Reference travel time (seconds)
    f_ref: float = 20.0    # Reference fuel use (units)
    o_ref: float = 1.0     # Reference obstacle penalty


class CostModel:
    """
    Computes normalized, non-negative scalar edge traversal costs.
    Provides preset configurations (Balanced, Speed, Economy, Safety).
    """

    PRESETS: Dict[CostPreset, CostWeights] = {
        CostPreset.BALANCED: CostWeights(w_d=0.20, w_t=0.30, w_f=0.25, w_r=0.15, w_o=0.10),
        CostPreset.SPEED:    CostWeights(w_d=0.05, w_t=0.70, w_f=0.10, w_r=0.10, w_o=0.05),
        CostPreset.ECONOMY:  CostWeights(w_d=0.10, w_t=0.15, w_f=0.65, w_r=0.05, w_o=0.05),
        CostPreset.SAFETY:   CostWeights(w_d=0.05, w_t=0.10, w_f=0.10, w_r=0.45, w_o=0.30),
    }

    def __init__(self, preset: CostPreset = CostPreset.BALANCED, custom_weights: CostWeights = None,
                 references: NormalizationReferences = None):
        self.preset = preset
        self.weights = custom_weights if custom_weights else self.PRESETS[preset]
        self.refs = references if references else NormalizationReferences()

    def set_preset(self, preset: CostPreset) -> None:
        self.preset = preset
        self.weights = self.PRESETS[preset]

    def compute_edge_cost(self, edge: Edge) -> float:
        """
        Calculate scalar cost for an edge using normalized attributes:
        - D_norm = distance / d_ref
        - T_norm = effective_time / t_ref
        - F_norm = effective_fuel_cost / f_ref
        - R_norm = (effective_difficulty - 1) / 4.0  (maps 1..5 to 0..1)
        - O_norm = effective_obstacle_penalty / o_ref
        """
        d_norm = edge.distance / self.refs.d_ref
        t_norm = edge.effective_time / self.refs.t_ref
        f_norm = edge.effective_fuel_cost / self.refs.f_ref
        r_norm = (edge.effective_difficulty - 1) / 4.0
        o_norm = edge.effective_obstacle_penalty / self.refs.o_ref

        scalar_cost = (
            self.weights.w_d * d_norm +
            self.weights.w_t * t_norm +
            self.weights.w_f * f_norm +
            self.weights.w_r * r_norm +
            self.weights.w_o * o_norm
        )
        return max(0.0, scalar_cost)

    def get_breakdown(self, edge: Edge) -> Dict[str, Any]:
        """Provides transparency for UI and Algorithm Lab inspect panels."""
        d_norm = edge.distance / self.refs.d_ref
        t_norm = edge.effective_time / self.refs.t_ref
        f_norm = edge.effective_fuel_cost / self.refs.f_ref
        r_norm = (edge.effective_difficulty - 1) / 4.0
        o_norm = edge.effective_obstacle_penalty / self.refs.o_ref
        total = self.compute_edge_cost(edge)
        return {
            "distance_raw": edge.distance,
            "distance_norm": d_norm,
            "time_raw": edge.effective_time,
            "time_norm": t_norm,
            "fuel_raw": edge.effective_fuel_cost,
            "fuel_norm": f_norm,
            "difficulty_raw": edge.effective_difficulty,
            "difficulty_norm": r_norm,
            "obstacle_raw": edge.effective_obstacle_penalty,
            "obstacle_norm": o_norm,
            "weights": {
                "w_d": self.weights.w_d,
                "w_t": self.weights.w_t,
                "w_f": self.weights.w_f,
                "w_r": self.weights.w_r,
                "w_o": self.weights.w_o,
            },
            "total_scalar_cost": total,
        }
