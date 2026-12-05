"""
Depth-First Search (DFS) Module
Implements Section 5.1 (Act 1): Traversal, Cycle Detection, Connected Components,
Dead-End Analysis, and Bounded Alternative Path Search.
Time Complexity: O(V + E) for traversal / analysis
Space Complexity: O(V) auxiliary space
"""

from __future__ import annotations
import time
from typing import Dict, List, Optional, Set, Tuple, Any
from src.models.graph import Graph, Edge, VertexType
from src.algorithms.search_result import SearchResult


class DepthFirstSearch:
    """Depth-First Search suite for topological inspection, cycles, dead ends, and alternative routes."""

    @staticmethod
    def traverse(graph: Graph, source_id: int, target_id: Optional[int] = None,
                 record_steps: bool = False) -> SearchResult:
        """
        Standard iterative DFS traversal from source_id using explicit stack.
        O(V + E) time, O(V) space.
        """
        start_time = time.perf_counter()

        if source_id not in graph.vertices:
            return SearchResult(
                algorithm_name="DFS",
                source_id=source_id,
                target_id=target_id,
                found=False,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        visited: Set[int] = set()
        visited_order: List[int] = []
        parent: Dict[int, Tuple[int, Edge]] = {}
        steps: List[Dict[str, Any]] = []

        stack: List[Tuple[int, Optional[Edge]]] = [(source_id, None)]
        expanded_count = 0
        examined_edges = 0
        found = False

        while stack:
            u, in_edge = stack.pop()
            if u in visited:
                continue

            visited.add(u)
            visited_order.append(u)
            expanded_count += 1

            if record_steps:
                steps.append({
                    "action": "visit",
                    "current": u,
                    "stack_depth": len(stack),
                    "visited": list(visited),
                })

            if target_id is not None and u == target_id:
                found = True
                break

            # Reverse neighbors to explore in predictable order
            neighbors = graph.get_neighbors(u, include_blocked=False)
            for v, edge in reversed(neighbors):
                examined_edges += 1
                if v not in visited:
                    parent[v] = (u, edge)
                    stack.append((v, edge))
                    if record_steps:
                        steps.append({
                            "action": "push",
                            "from": u,
                            "to": v,
                            "edge_id": edge.id,
                        })

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if target_id is not None:
            if not found:
                return SearchResult(
                    algorithm_name="DFS",
                    source_id=source_id,
                    target_id=target_id,
                    found=False,
                    expanded_vertices=expanded_count,
                    relaxed_edges=examined_edges,
                    visited_order=visited_order,
                    execution_time_ms=elapsed_ms,
                    steps=steps,
                )

            # Reconstruct DFS path
            path = []
            edges = []
            curr = target_id
            while curr in parent:
                p_node, edge = parent[curr]
                path.append(curr)
                edges.append(edge)
                curr = p_node
            path.append(source_id)
            path.reverse()
            edges.reverse()

            return SearchResult(
                algorithm_name="DFS",
                source_id=source_id,
                target_id=target_id,
                found=True,
                path=path,
                edges=edges,
                total_distance=sum(e.distance for e in edges),
                total_time=sum(e.effective_time for e in edges),
                total_fuel=sum(e.effective_fuel_cost for e in edges),
                expanded_vertices=expanded_count,
                relaxed_edges=examined_edges,
                visited_order=visited_order,
                execution_time_ms=elapsed_ms,
                steps=steps,
            )

        return SearchResult(
            algorithm_name="DFS",
            source_id=source_id,
            target_id=None,
            found=True,
            visited_order=visited_order,
            expanded_vertices=expanded_count,
            relaxed_edges=examined_edges,
            execution_time_ms=elapsed_ms,
            steps=steps,
        )

    @staticmethod
    def find_connected_components(graph: Graph) -> List[Set[int]]:
        """Identify connected components in O(V + E) time."""
        visited: Set[int] = set()
        components: List[Set[int]] = []

        for v_id in graph.vertices:
            if v_id not in visited:
                comp: Set[int] = set()
                stack = [v_id]
                while stack:
                    u = stack.pop()
                    if u not in comp:
                        comp.add(u)
                        visited.add(u)
                        for v, _ in graph.get_neighbors(u, include_blocked=False):
                            if v not in comp:
                                stack.append(v)
                components.append(comp)
        return components

    @staticmethod
    def detect_cycles(graph: Graph) -> Dict[str, Any]:
        """
        DFS cycle detection. Returns whether cycle exists and cycle trace if found.
        """
        visited: Set[int] = set()
        rec_stack: Set[int] = set()
        parent_map: Dict[int, Tuple[int, str]] = {}  # v -> (parent_u, edge_id)
        cycle_nodes: List[int] = []

        def dfs(u: int) -> bool:
            nonlocal cycle_nodes
            visited.add(u)
            rec_stack.add(u)

            for v, edge in graph.get_neighbors(u, include_blocked=False):
                # Avoid trivial immediate backtrack on undirected edge
                if u in parent_map and parent_map[u][0] == v and not edge.directed:
                    continue

                if v not in visited:
                    parent_map[v] = (u, edge.id)
                    if dfs(v):
                        return True
                elif v in rec_stack:
                    # Cycle found: reconstruct cycle loop
                    cycle_nodes = [v, u]
                    curr = u
                    while curr in parent_map and parent_map[curr][0] != v:
                        curr = parent_map[curr][0]
                        cycle_nodes.append(curr)
                    cycle_nodes.append(v)
                    cycle_nodes.reverse()
                    return True

            rec_stack.remove(u)
            return False

        has_cycle = False
        for node in graph.vertices:
            if node not in visited:
                if dfs(node):
                    has_cycle = True
                    break

        return {
            "has_cycle": has_cycle,
            "cycle_nodes": cycle_nodes,
        }

    @staticmethod
    def find_dead_ends(graph: Graph, finish_id: int) -> List[int]:
        """
        Dead-End Analysis (Section 5.1):
        A dead end is a non-mandatory vertex from which the finish cannot be reached without reversing.
        """
        dead_ends = []
        for v_id, v in graph.vertices.items():
            if v.type in (VertexType.CHECKPOINT, VertexType.START, VertexType.FINISH):
                continue
            
            # Run reachability check from v_id to finish_id (forward traversal only)
            visited = set()
            stack = [v_id]
            reaches_finish = False
            while stack:
                u = stack.pop()
                if u == finish_id:
                    reaches_finish = True
                    break
                if u not in visited:
                    visited.add(u)
                    # Forward-only reachability check:
                    for neighbor, edge in graph.get_neighbors(u, include_blocked=False):
                        if neighbor not in visited:
                            stack.append(neighbor)
            
            # If vertex has explicit type DEAD_END or degree <= 1 and cannot progress forward
            if not reaches_finish or v.type == VertexType.DEAD_END:
                dead_ends.append(v_id)

        return sorted(list(set(dead_ends)))

    @staticmethod
    def find_alternative_paths(graph: Graph, source_id: int, target_id: int,
                               main_path: Optional[List[int]] = None,
                               max_paths: int = 10, max_depth: int = 25) -> List[SearchResult]:
        """
        Bounded Alternative Path Search (Section 5.1).
        Uses bounded DFS backtracking to find simple paths from source to target.
        Enforces documented limits (max_paths, max_depth) to avoid exponential worst-case blow-up.
        """
        results: List[SearchResult] = []
        if source_id not in graph.vertices or target_id not in graph.vertices:
            return results

        current_path: List[int] = [source_id]
        current_edges: List[Edge] = []
        visited: Set[int] = {source_id}

        def backtrack(u: int, depth: int):
            if len(results) >= max_paths or depth > max_depth:
                return

            if u == target_id:
                # Differing from main route by at least one edge (Section 5.1)
                is_alternative = True
                if main_path and current_path == main_path:
                    is_alternative = False

                if is_alternative:
                    results.append(SearchResult(
                        algorithm_name="DFS_Alternative",
                        source_id=source_id,
                        target_id=target_id,
                        found=True,
                        path=list(current_path),
                        edges=list(current_edges),
                        total_distance=sum(e.distance for e in current_edges),
                        total_time=sum(e.effective_time for e in current_edges),
                        total_fuel=sum(e.effective_fuel_cost for e in current_edges),
                    ))
                return

            for v, edge in graph.get_neighbors(u, include_blocked=False):
                if v not in visited:
                    visited.add(v)
                    current_path.append(v)
                    current_edges.append(edge)

                    backtrack(v, depth + 1)

                    current_edges.pop()
                    current_path.pop()
                    visited.remove(v)

        backtrack(source_id, 0)
        return results
