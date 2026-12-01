"""
Dynamic Race Event Manager Module
Implements Section 4.5:
Lifecycle management, deterministic min-heap dispatch, overlapping edge hazard handling,
and scheduled deterministic expirations for all 6 event types.
"""

from __future__ import annotations
import time
from typing import Dict, List, Optional, Tuple, Any, Callable
from src.models.graph import Graph, EdgeStatus, VertexType, EdgeEffect
from src.models.records import Event, EventType
from src.simulation.event_heap import EventPriorityQueue


class EventManager:
    """
    Schedules, dispatches, and clears dynamic race events.
    Applies simultaneous events at the same timestamp in heap order before signaling reroutes.
    """

    def __init__(self, graph: Graph):
        self.graph = graph
        self.pq = EventPriorityQueue()
        self.event_log: List[Dict[str, Any]] = []
        self._next_sequence: int = 1
        # Race-control cancellations: (time, seq, event_id, reason), applied before events of that time
        self._pending_cancels: List[Tuple[float, int, str, str]] = []
        self.cancellations: List[Dict[str, Any]] = []      # what was cancelled, when and why (for the feed)

    def schedule_event(self,
                       event_type: EventType,
                       trigger_time: float,
                       target_id: str,
                       priority: Optional[int] = None,
                       duration: float = 0.0,
                       event_id: Optional[str] = None,
                       payload: Optional[Dict[str, Any]] = None) -> Event:
        """
        Schedules a race event into the priority queue.
        Assigns standard PDF priorities (1..6) if not specified.
        """
        priority_map = {
            EventType.ROAD_BLOCKAGE: 1,
            EventType.SHORTCUT_TOGGLE: 2,
            EventType.OIL_SPILL: 3,
            EventType.SPEED_RESTRICTION: 4,
            EventType.FUEL_STATION_TOGGLE: 5,
            EventType.NITRO_BOOSTER: 6,
        }
        if priority is None:
            priority = priority_map.get(event_type, 3)

        if event_id is None:
            event_id = f"evt_{event_type.value}_{self._next_sequence}"

        evt = Event(
            event_id=event_id,
            event_type=event_type,
            trigger_time=trigger_time,
            priority=priority,
            insertion_sequence=self._next_sequence,
            target_id=target_id,
            duration=duration,
            payload=payload if payload else {},
        )
        self._next_sequence += 1
        self.pq.push(evt)
        return evt

    def cancel_event(self, event_id: str, time: float = 0.0, reason: str = "") -> bool:
        """
        Lazy deletion of a scheduled event: it is only MARKED cancelled here (O(1) via the id
        registry); the heap discards it when it reaches the top. Logged for the race feed.
        """
        ok = self.pq.cancel(event_id)
        if ok:
            self.cancellations.append({"time": time, "event_id": event_id, "reason": reason})
            self.event_log.append({"time": time, "event_id": event_id, "type": "Cancel", "target": "",
                                   "status": "cancelled", "reason": reason, "is_expiry": False})
        return ok

    def schedule_cancellation(self, event_id: str, at_time: float, reason: str) -> None:
        """Race control will cancel `event_id` at `at_time` (if it has not fired by then)."""
        self._pending_cancels.append((at_time, len(self._pending_cancels), event_id, reason))
        self._pending_cancels.sort()

    def on_pickup_collected(self, vertex_id: int, time: float) -> List[str]:
        """
        Section 4.5: a booster lasts 'until collected or about 25 s'. When a car collects the pickup
        early, its pending NITRO_BOOSTER_EXPIRE event is now meaningless - and harmful if a later
        booster re-activates the pickup before it fires - so it is cancelled (lazy deletion).
        """
        out = []
        for ev in list(self.pq._heap):
            if (not ev.cancelled and str(ev.target_id) == str(vertex_id)
                    and ev.payload.get("action") == "NITRO_BOOSTER_EXPIRE"):
                if self.cancel_event(ev.event_id, time, "pickup collected before its booster expired"):
                    out.append(ev.event_id)
        return out

    def process_due_events(self, current_time: float) -> Tuple[List[Event], bool]:
        """
        Dispatches all events whose trigger_time <= current_time in heap order.
        Returns:
            - processed_events: List of Event objects executed.
            - graph_changed: True if any edge status or service vertex changed.
        """
        processed: List[Event] = []
        graph_changed = False

        while self._pending_cancels and self._pending_cancels[0][0] <= current_time:
            at, _, eid, reason = self._pending_cancels.pop(0)
            self.cancel_event(eid, at, reason)

        while not self.pq.is_empty():
            peeked = self.pq.peek()
            if not peeked or peeked.trigger_time > current_time:
                break

            event = self.pq.pop()
            if not event:
                break

            changed = self._apply_event(event)
            if changed:
                graph_changed = True
            processed.append(event)

            self.event_log.append({
                "time": event.trigger_time,
                "event_id": event.event_id,
                "type": event.event_type.value,
                "target": event.target_id,
                "is_expiry": bool(event.payload.get("is_expiry", False)),
                # Validation: an event whose target is missing/invalid in the current state is rejected
                "status": "applied" if changed else "rejected",
            })

        return processed, graph_changed

    def _apply_event(self, event: Event) -> bool:
        """
        Executes an event on the graph and schedules deterministic expiry if duration > 0.
        Returns True if graph connectivity/costs were altered.
        """
        target_str = str(event.target_id)
        etype = event.event_type

        # Expiry event handler: e.g. "EXPIRY_oil_1"
        if event.payload.get("is_expiry", False):
            return self._apply_expiry(event)

        # 1. Road Blockage (P1)
        if etype == EventType.ROAD_BLOCKAGE:
            edge = self.graph.get_edge(target_str)
            if edge:
                # Track each blockage independently so overlapping blockages do not
                # cancel each other out on expiry (Section 4.5).
                edge.active_blockages.add(event.event_id)
                edge.status = EdgeStatus.BLOCKED
                if event.duration > 0:
                    self._schedule_expiry(event, "ROAD_UNBLOCK")
                return True
            return False

        # 2. Shortcut Toggle (P2)
        elif etype == EventType.SHORTCUT_TOGGLE:
            edge = self.graph.get_edge(target_str)
            if edge:
                # Remember prior status so expiry restores it instead of guessing.
                event.payload["prev_status"] = edge.status.value
                edge.status = EdgeStatus.BLOCKED if edge.status == EdgeStatus.OPEN else EdgeStatus.OPEN
                if event.duration > 0:
                    self._schedule_expiry(event, "SHORTCUT_REVERSE")
                return True
            return False

        # 3. Oil Spill (P3)
        elif etype == EventType.OIL_SPILL:
            edge = self.graph.get_edge(target_str)
            if edge:
                diff_pen = event.payload.get("difficulty_penalty", 2)
                speed_cap = event.payload.get("speed_cap", 0.6)
                eff = EdgeEffect(
                    effect_id=event.event_id,
                    effect_type="OilSpill",
                    difficulty_penalty=diff_pen,
                    speed_cap=speed_cap,
                    obstacle_penalty=1.0,
                    expiry_time=event.trigger_time + event.duration if event.duration > 0 else float("inf"),
                )
                edge.add_effect(eff)
                if event.duration > 0:
                    self._schedule_expiry(event, "OIL_SPILL_CLEAR")
                return True
            return False

        # 4. Speed Restriction (P4)
        elif etype == EventType.SPEED_RESTRICTION:
            edge = self.graph.get_edge(target_str)
            if edge:
                speed_cap = event.payload.get("speed_cap", 0.5)
                eff = EdgeEffect(
                    effect_id=event.event_id,
                    effect_type="SpeedRestriction",
                    speed_cap=speed_cap,
                    obstacle_penalty=0.5,
                    expiry_time=event.trigger_time + event.duration if event.duration > 0 else float("inf"),
                )
                edge.add_effect(eff)
                if event.duration > 0:
                    self._schedule_expiry(event, "SPEED_RESTRICTION_CLEAR")
                return True
            return False

        # 5. Fuel Station Toggle (P5)
        elif etype == EventType.FUEL_STATION_TOGGLE:
            try:
                v_id = int(target_str)
                v = self.graph.get_vertex(v_id)
                if v and v.type == VertexType.FUEL_STATION:
                    # Remember prior availability so expiry restores it instead of forcing active.
                    event.payload["prev_active"] = v.active
                    v.active = bool(event.payload.get("active", not v.active))
                    if event.duration > 0:
                        self._schedule_expiry(event, "FUEL_STATION_RESTORE")
                    return True
            except ValueError:
                pass
            return False

        # 6. Nitro Booster (P6)
        elif etype == EventType.NITRO_BOOSTER:
            try:
                v_id = int(target_str)
                v = self.graph.get_vertex(v_id)
                if v and v.type == VertexType.NITRO_PICKUP:
                    if v.active:
                        return False  # Already available: nothing to activate
                    v.active = True
                    if event.duration > 0:
                        self._schedule_expiry(event, "NITRO_BOOSTER_EXPIRE")
                    return True
            except ValueError:
                pass
            return False

        return False

    def _schedule_expiry(self, parent_event: Event, expiry_action: str) -> None:
        """Schedules a deterministic restoration event at trigger_time + duration."""
        expiry_time = parent_event.trigger_time + parent_event.duration
        expiry_payload = {
            "is_expiry": True,
            "parent_id": parent_event.event_id,
            "action": expiry_action,
        }
        # Propagate remembered prior state so expiry restores (not guesses) the original value.
        for key in ("prev_active", "prev_status"):
            if key in parent_event.payload:
                expiry_payload[key] = parent_event.payload[key]
        expiry_evt = Event(
            event_id=f"exp_{parent_event.event_id}",
            event_type=parent_event.event_type,
            trigger_time=expiry_time,
            priority=parent_event.priority,
            insertion_sequence=self._next_sequence,
            target_id=parent_event.target_id,
            duration=0.0,
            payload=expiry_payload,
        )
        self._next_sequence += 1
        self.pq.push(expiry_evt)

    def _apply_expiry(self, event: Event) -> bool:
        """Cleans up expired effects without erasing other active overlapping effects."""
        parent_id = event.payload.get("parent_id", "")
        target_str = str(event.target_id)
        action = event.payload.get("action", "")

        edge = self.graph.get_edge(target_str)
        if edge:
            if action in ("OIL_SPILL_CLEAR", "SPEED_RESTRICTION_CLEAR"):
                edge.remove_effect(parent_id)
                return True
            elif action == "ROAD_UNBLOCK":
                # Only reopen when no other blockage is still active; otherwise keep BLOCKED.
                # Restore RESTRICTED (not OPEN) if other temporary effects are still active.
                edge.active_blockages.discard(parent_id)
                if edge.active_blockages:
                    edge.status = EdgeStatus.BLOCKED
                else:
                    edge.status = EdgeStatus.RESTRICTED if edge.active_effects else EdgeStatus.OPEN
                return True
            elif action == "SHORTCUT_REVERSE":
                prev = event.payload.get("prev_status")
                if prev is not None:
                    edge.status = EdgeStatus(prev)
                else:
                    if edge.status == EdgeStatus.BLOCKED:
                        edge.status = EdgeStatus.RESTRICTED if edge.active_effects else EdgeStatus.OPEN
                    else:
                        edge.status = EdgeStatus.BLOCKED
                # Keep restricted if any temporary effect is still active.
                if edge.active_effects and edge.status == EdgeStatus.OPEN:
                    edge.status = EdgeStatus.RESTRICTED
                return True

        try:
            v_id = int(target_str)
            v = self.graph.get_vertex(v_id)
            if v:
                if action == "FUEL_STATION_RESTORE":
                    v.active = bool(event.payload.get("prev_active", True))
                    return True
                elif action == "NITRO_BOOSTER_EXPIRE":
                    v.active = False
                    return True
        except ValueError:
            pass

        return False
