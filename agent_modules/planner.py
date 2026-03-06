"""BFS planner that uses the synthesized world model to find action sequences."""

import time
import importlib
from copy import deepcopy
from collections import deque
from typing import Callable, Optional, Tuple, List


def grid_to_bytes(grid: list) -> bytes:
    """Fast hash for 2D grids using bytes conversion."""
    if not grid:
        return b""
    # Flatten and convert to bytes for fast hashing
    flat = []
    for row in grid:
        flat.extend(row)
    # Use signed byte packing (values can be -1 to ~15)
    return bytes((v + 2) & 0xFF for v in flat)


def state_to_hash(state: dict) -> bytes:
    """Create a compact hash of the state for deduplication.

    Focuses on the grid since that's the main changing component.
    """
    grid_hash = grid_to_bytes(state.get("grid", []))
    won = b"\x01" if state.get("won") else b"\x00"
    lost = b"\x01" if state.get("lost") else b"\x00"
    return grid_hash + won + lost


def enumerative_search(
    state0: dict,
    goal_check: Callable[[dict], bool],
    actions_set: List[str] = None,
    strategy: str = "bfs",
    max_iters: int = 100000,
    debug_callback: Optional[Callable] = None,
) -> Tuple[List[str], dict]:
    """BFS/DFS search using the synthesized world model.

    Args:
        state0: Initial state dictionary with 'grid' key
        goal_check: Function that returns True if state is a goal state
        actions_set: List of action strings (defaults to ACTION1-4)
        strategy: 'bfs' or 'dfs'
        max_iters: Maximum search iterations
        debug_callback: Called with (state, action) on transition_model errors

    Returns:
        (action_sequence, final_state) tuple
    """
    if actions_set is None:
        actions_set = ["ACTION1", "ACTION2", "ACTION3", "ACTION4"]

    start_time = time.time()

    # Load world model once, reload only on debug
    _load_world_model()

    start = []
    states = {tuple(start): deepcopy(state0)}
    queue = deque([start])
    visited = set()
    search_iters = 0
    last_node = start

    while queue:
        search_iters += 1

        if strategy == "bfs":
            node = queue.popleft()
        else:
            node = queue.pop()
        last_node = node

        current_state = states[tuple(node)]

        if goal_check(current_state):
            elapsed = time.time() - start_time
            print(f"[Planner] Goal reached in {elapsed:.2f}s, {search_iters} iterations")
            return list(node), current_state

        if search_iters > max_iters:
            elapsed = time.time() - start_time
            print(f"[Planner] Max iterations ({max_iters}) reached in {elapsed:.2f}s")
            return list(node), current_state

        sh = state_to_hash(current_state)
        if sh in visited:
            continue
        visited.add(sh)

        for a in actions_set:
            try:
                import worldmodel
                new_state = worldmodel.transition_model(deepcopy(current_state), a)

                if new_state and state_to_hash(new_state) not in visited:
                    new_node = node + [a]
                    states[tuple(new_node)] = new_state
                    queue.append(new_node)

                    if goal_check(new_state):
                        elapsed = time.time() - start_time
                        print(f"[Planner] Goal reached in {elapsed:.2f}s, {search_iters} iterations")
                        return list(new_node), new_state

            except Exception as e:
                print(f"[Planner] Exception: {e}")
                if debug_callback:
                    debug_callback(current_state, a)
                    _load_world_model()  # Reload after debug fix

    elapsed = time.time() - start_time
    print(f"[Planner] Search exhausted in {elapsed:.2f}s without finding goal.")
    return list(last_node), states.get(tuple(last_node), state0)


def _load_world_model():
    """Force reload the world model module."""
    import worldmodel
    importlib.reload(worldmodel)
