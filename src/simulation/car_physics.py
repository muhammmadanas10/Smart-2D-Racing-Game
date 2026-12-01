"""
Car Physics and Resource Traversal Module
Implements Sections 4.2 & 4.3:
- Edge traversal physics, speed modifiers, and discrete travel time.
- Fuel consumption: fuelCost * (1.0 + 0.1 * (difficulty - 1)).
- Nitro effect (exact time window): one charge gives 1.5x speed for 4 s of race time and doubles
  fuel use only on the boosted part. A boost that outlasts the road carries onto the next road;
  time spent stopped (pit stop, waiting) burns it. Activating while boosting adds 4 s. Capacity 3.
- Fuel stations: up to 40 units per stop, fixed stop time (5.0s) for positive purchase.
- Out-of-fuel DNF handling.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional, Dict, Any
from src.models.graph import Graph, Edge, Vertex, VertexType, EdgeStatus
from src.models.records import Racer, StrategyType


class CarPhysics:
    """Simulates deterministic vehicle movement and resource consumption along graph edges."""

    NITRO_SPEED_MULTIPLIER = 1.5
    NITRO_FUEL_MULTIPLIER = 2.0
    NITRO_DURATION_SECONDS = 4.0
    MAX_NITRO_CHARGES = 3
    MAX_FUEL_CAPACITY = 100.0

    # ---- PLAYER-ONLY PRACTICE SETTINGS (affect only the car you drive) ----------------------
    # Section 4.3 requires the SAME rules for the player and the opponents, so every value
    # below MUST be 1.0 for the demo / submission / report / experiments.
    # tests/test_part11_gameplay_rules.py fails if any of them is not 1.0.
    PLAYER_SPEED = 1.0            # 1.2 = your car 20 % faster on every road
    PLAYER_FUEL_USE = 1.0         # 0.8 = your car burns 20 % less fuel
    PLAYER_NITRO_BOOST = 1.0      # multiplies the 1.5x nitro speed (1.2 -> 1.8x)
    PLAYER_NITRO_DURATION = 1.0   # multiplies the 4 s nitro window (1.5 -> 6 s)
    MAX_REFUEL_PER_STOP = 40.0
    FIXED_REFUEL_STOP_TIME = 5.0
    LOW_FUEL_THRESHOLD = 25.0  # 25% of 100 units

    @classmethod
    def traverse_edge(cls,
                      racer: Racer,
                      edge: Edge,
                      use_nitro: bool = False) -> Tuple[float, float, bool]:
        """
        Executes traversal of a single graph edge.
        Returns:
            - elapsed_time: Seconds taken to traverse edge.
            - fuel_consumed: Fuel units burned.
            - success: True if racer had enough fuel, False if DNF out of fuel.
        """
        racer.last_boost_seconds = 0.0
        activate = use_nitro and racer.nitro_charges > 0
        boost_left = racer.active_nitro_time_remaining + (cls.nitro_duration(racer) if activate else 0.0)
        base_time = edge.effective_time / cls.speed_factor(racer)
        base_fuel = edge.effective_fuel_cost * cls.fuel_factor(racer)
        boosted, time_taken, fuel_needed = cls.boost_split(base_time, base_fuel, boost_left, cls.nitro_speed(racer))

        # Check if enough fuel remains (a nitro that cannot be paid for is not consumed)
        if racer.fuel < fuel_needed:
            # DNF: Out of fuel
            racer.is_dnf = True
            racer.dnf_reason = f"Out of fuel attempting to traverse edge {edge.id}"
            return 0.0, 0.0, False

        if activate:
            racer.nitro_charges -= 1
        racer.active_nitro_time_remaining = max(0.0, boost_left - boosted)
        racer.last_boost_seconds = boosted
        racer.fuel -= fuel_needed
        racer.total_time += time_taken
        return time_taken, fuel_needed, True

    # ---- per-racer values (opponents always get the standard rules) ----
    @staticmethod
    def _is_player(racer: Racer) -> bool:
        return racer.strategy_type == StrategyType.HUMAN

    @classmethod
    def speed_factor(cls, racer: Racer) -> float:
        return cls.PLAYER_SPEED if cls._is_player(racer) else 1.0

    @classmethod
    def fuel_factor(cls, racer: Racer) -> float:
        return cls.PLAYER_FUEL_USE if cls._is_player(racer) else 1.0

    @classmethod
    def nitro_speed(cls, racer: Racer) -> float:
        return cls.NITRO_SPEED_MULTIPLIER * (cls.PLAYER_NITRO_BOOST if cls._is_player(racer) else 1.0)

    @classmethod
    def nitro_duration(cls, racer: Racer) -> float:
        return cls.NITRO_DURATION_SECONDS * (cls.PLAYER_NITRO_DURATION if cls._is_player(racer) else 1.0)

    @classmethod
    def boost_split(cls, normal_time: float, normal_fuel: float, boost_left: float,
                    speed: Optional[float] = None) -> Tuple[float, float, float]:
        """
        Exact Section 4.3 rule on one road. The first `boosted` seconds of the road are driven at
        1.5x speed, covering 1.5*boosted seconds' worth of road; fuel is doubled on that part only.
        Returns (boosted real seconds, travel time, fuel used).
        """
        if boost_left <= 0 or normal_time <= 0:
            return 0.0, normal_time, normal_fuel
        speed = cls.NITRO_SPEED_MULTIPLIER if speed is None else speed
        boosted = min(boost_left, normal_time / speed)
        covered = boosted * speed                                      # road-time covered while boosting
        time_taken = normal_time - covered + boosted
        fuel = normal_fuel * (1.0 + (cls.NITRO_FUEL_MULTIPLIER - 1.0) * covered / normal_time)
        return boosted, time_taken, fuel

    @classmethod
    def fuel_for_edge(cls, racer: Racer, edge: Edge, use_nitro: bool = False) -> float:
        """Exact fuel the next road will use for this racer (including a running or new boost)."""
        left = racer.active_nitro_time_remaining + (cls.nitro_duration(racer) if use_nitro and racer.nitro_charges > 0 else 0.0)
        return cls.boost_split(edge.effective_time / cls.speed_factor(racer),
                               edge.effective_fuel_cost * cls.fuel_factor(racer), left, cls.nitro_speed(racer))[2]

    @classmethod
    def burn_nitro(cls, racer: Racer, stationary_seconds: float) -> None:
        """The boost runs on the race clock: time spent stopped uses it up."""
        if stationary_seconds > 0:
            racer.active_nitro_time_remaining = max(0.0, racer.active_nitro_time_remaining - stationary_seconds)

    @classmethod
    def max_saving(cls) -> float:
        """Time one charge saves when at least 6 s of driving follows: 4 s * (1.5 - 1) = 2.0 s."""
        return cls.NITRO_DURATION_SECONDS * (cls.NITRO_SPEED_MULTIPLIER - 1.0)

    @classmethod
    def handle_service_vertex(cls,
                              graph: Graph,
                              racer: Racer,
                              vertex: Vertex,
                              wants_refuel: bool = False,
                              refuel_amount: Optional[float] = None) -> float:
        """
        Processes fuel stations or nitro pickups at the current vertex.
        Returns added stop time penalty (e.g. 5.0s if refueled).
        """
        stop_penalty = 0.0

        # Nitro Pickup collection
        if vertex.type == VertexType.NITRO_PICKUP and vertex.active:
            if racer.nitro_charges < cls.MAX_NITRO_CHARGES:
                racer.nitro_charges = min(cls.MAX_NITRO_CHARGES, racer.nitro_charges + 1)
                # Collected: unavailable to anyone else until a Nitro Booster event respawns it
                vertex.active = False

        # Fuel Station interaction
        elif vertex.type == VertexType.FUEL_STATION and vertex.active:
            if wants_refuel:
                available_capacity = cls.MAX_FUEL_CAPACITY - racer.fuel
                if available_capacity > 0:
                    buy = cls.MAX_REFUEL_PER_STOP
                    if refuel_amount is not None:
                        buy = min(refuel_amount, cls.MAX_REFUEL_PER_STOP)
                    actual_purchase = min(available_capacity, buy)

                    if actual_purchase > 0:
                        racer.fuel += actual_purchase
                        stop_penalty = cls.FIXED_REFUEL_STOP_TIME
                        racer.total_time += stop_penalty

        return stop_penalty
