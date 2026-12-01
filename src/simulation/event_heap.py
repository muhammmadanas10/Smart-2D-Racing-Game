"""
Event Priority Queue Module
Implements Section 4.5 & Experiment 4:
Min-heap keyed strictly by (triggerTime, priority, insertionSequence).
Features:
- O(log n) insert and extract, O(1) peek.
- Lazy deletion for event cancellation (marks cancelled=True and skips at extraction).
- Complete determinism via insertion sequence tie-breaking.
- Detailed operation instrumentation (pushes, pops, lazy discards, timing).
"""

from __future__ import annotations
import heapq
import time
from typing import Dict, List, Optional, Tuple, Any
from src.models.records import Event


class EventPriorityQueue:
    """
    Min-heap priority queue for deterministic discrete-event simulation.
    Key: (trigger_time, priority, insertion_sequence)
    """

    def __init__(self):
        # Heap entries are Event objects (ordered by dataclass comparison)
        self._heap: List[Event] = []
        # Event lookup registry: event_id -> Event
        self._event_registry: Dict[str, Event] = {}
        self._insertion_counter: int = 0

        # Instrumentation counters (for Experiment 4)
        self.push_count: int = 0
        self.pop_count: int = 0
        self.lazy_discard_count: int = 0
        self.heap_operations: int = 0

    def push(self, event: Event) -> None:
        """Pushes an event into the min-heap."""
        self._insertion_counter += 1
        # Guarantee deterministic sequence number if not pre-set
        if event.insertion_sequence == 0:
            event.insertion_sequence = self._insertion_counter

        self._event_registry[event.event_id] = event
        heapq.heappush(self._heap, event)
        self.push_count += 1
        self.heap_operations += 1

    def cancel(self, event_id: str) -> bool:
        """
        Lazy deletion (Section 4.5):
        Marks event as cancelled in O(1).
        It will be silently discarded when it reaches the heap top.
        """
        event = self._event_registry.get(event_id)
        if event and not event.cancelled:
            event.cancelled = True
            return True
        return False

    def peek(self) -> Optional[Event]:
        """Returns the next active event without removing it (cleans cancelled top items)."""
        while self._heap and self._heap[0].cancelled:
            discarded = heapq.heappop(self._heap)
            self.lazy_discard_count += 1
            self.heap_operations += 1
            self._event_registry.pop(discarded.event_id, None)

        return self._heap[0] if self._heap else None

    def pop(self) -> Optional[Event]:
        """Pops and returns the next active non-cancelled event."""
        while self._heap:
            event = heapq.heappop(self._heap)
            self.pop_count += 1
            self.heap_operations += 1

            if event.cancelled:
                self.lazy_discard_count += 1
                self._event_registry.pop(event.event_id, None)
                continue

            self._event_registry.pop(event.event_id, None)
            return event
        return None

    def is_empty(self) -> bool:
        return self.peek() is None

    def __len__(self) -> int:
        return len(self._heap)

    def clear(self) -> None:
        self._heap.clear()
        self._event_registry.clear()
        self._insertion_counter = 0
        self.push_count = 0
        self.pop_count = 0
        self.lazy_discard_count = 0
        self.heap_operations = 0
