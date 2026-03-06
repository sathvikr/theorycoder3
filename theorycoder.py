"""TheoryCoder agent for ARC-AGI-3 games.

Iteratively synthesizes a world model (transition function) from observations,
then uses BFS planning to find action sequences that solve game levels.
"""

import os
import sys
import random
import importlib
from copy import deepcopy
from typing import List, Optional

from arc_env import ARCAGIEnv
from agent_modules.llm_handler import QueryClient
from agent_modules.experiment_logger import ExperimentLogger
from agent_modules.experience_manager import ExperienceManager
from agent_modules.modeling import WorldModelManager
from agent_modules.planner import enumerative_search
from agent_modules.io_manager import (
    extract_code_from_response,
    is_world_model_empty,
    overwrite_world_model,
    capture_world_model,
    save_level_summary,
    save_overall_summary,
)


class TheoryCoderAgent:
    """Main agent that learns game mechanics through LLM-guided program synthesis."""

    def __init__(
        self,
        game_id: str = "ls20",
        language_model: str = "gpt-4o",
        llm_mode: str = "openai",
        temperature: float = 0.7,
        episode_length: int = 20,
        do_revise_model: bool = True,
        observation_memory_size: int = 5,
        max_replans: int = 1,
        base_dir: str = ".",
        experiment_name: Optional[str] = None,
        render_mode: Optional[str] = None,
        worldmodel_path: str = "worldmodel.py",
    ):
        self.game_id = game_id
        self.episode_length = episode_length
        self.do_revise_model = do_revise_model
        self.observation_memory_size = observation_memory_size
        self.max_replans = max_replans
        self.worldmodel_path = os.path.abspath(worldmodel_path)

        # Initialize environment
        self.engine = ARCAGIEnv(game_id=game_id, render_mode=render_mode)

        # Initialize LLM client
        self.llm = QueryClient(mode=llm_mode, model=language_model, temperature=temperature)

        # Initialize logger
        self.logger = ExperimentLogger(base_dir=base_dir, experiment_name=experiment_name)

        # Runtime state
        self.runtime_vars = {
            "observations": [],
            "world_model_str": "",
            "error_msg_model": "",
            "exploratory_plans": [],
            "revise_plan": False,
        }

        # Replay buffer: list of (state0, action, state1) tuples
        self.replay_buffers: list = []

        # Statistics
        self.stats = {
            "attempts": 0,
            "revisions": 0,
            "debugs": 0,
            "status": "in_progress",
        }

        # World model manager
        self.world_model_mgr = WorldModelManager(
            runtime_vars=self.runtime_vars,
            engine=self.engine,
            logger=self.logger,
            query_lm=self._query_lm,
            extract_code=extract_code_from_response,
            overwrite_world_model=lambda code: overwrite_world_model(code, self.worldmodel_path),
        )

        # Experience manager (initialized after we have replay data)
        self.experience_mgr: Optional[ExperienceManager] = None

    def _query_lm(self, prompt: str):
        """Query the LLM and return (response, fingerprint)."""
        return self.llm.query(prompt)

    def _call_model_debug(self, state, action):
        """Try to run the transition model; on error, trigger debug.

        Returns None if no world model exists yet (before initialization).
        """
        try:
            import worldmodel
            importlib.reload(worldmodel)
            if not hasattr(worldmodel, "transition_model"):
                return None
            return worldmodel.transition_model(deepcopy(state), action)
        except Exception as e:
            self.stats["debugs"] += 1
            return self.world_model_mgr.debug_model(state, action)

    def _get_pred_errors(self, actual_state, predicted_state) -> str:
        """Compare actual vs predicted state and return error description."""
        if predicted_state is None:
            return "Prediction failed (returned None)"

        errors = []

        actual_grid = actual_state.get("grid", [])
        pred_grid = predicted_state.get("grid", [])

        if not actual_grid or not pred_grid:
            if actual_grid != pred_grid:
                errors.append("Grid mismatch: one is empty")
            return "\n".join(errors)

        if len(actual_grid) != len(pred_grid):
            errors.append(f"Grid height mismatch: actual={len(actual_grid)}, predicted={len(pred_grid)}")
            return "\n".join(errors)

        diff_cells = 0
        diff_details = []
        for r in range(len(actual_grid)):
            if len(actual_grid[r]) != len(pred_grid[r]):
                errors.append(f"Row {r} width mismatch")
                continue
            for c in range(len(actual_grid[r])):
                if actual_grid[r][c] != pred_grid[r][c]:
                    diff_cells += 1
                    if len(diff_details) < 10:
                        diff_details.append(
                            f"  ({r},{c}): actual={actual_grid[r][c]}, predicted={pred_grid[r][c]}"
                        )

        if diff_cells > 0:
            errors.append(f"Grid differs in {diff_cells} cells:")
            errors.extend(diff_details)
            if diff_cells > 10:
                errors.append(f"  ... and {diff_cells - 10} more differences")

        return "\n".join(errors)

    def execute_random_actions(self, num_actions: int) -> List[dict]:
        """Execute random actions and record transitions in the replay buffer."""
        observations = []
        state = self.engine.get_obs()

        for i in range(num_actions):
            action = random.choice(self.engine.actions_set)
            prev_state = deepcopy(state)

            state = self.engine.step(action)
            observations.append(deepcopy(state))

            # Record transition
            self.replay_buffers.append((prev_state, action, deepcopy(state)))

            if state.get("won") or state.get("lost"):
                if state.get("won"):
                    print(f"[Agent] Won during random exploration at step {i}!")
                elif state.get("lost"):
                    print(f"[Agent] Lost during random exploration at step {i}, resetting...")
                    self.engine.reset()
                    state = self.engine.get_obs()

        return observations

    def execute_actions(self, actions: List[str]) -> bool:
        """Execute a planned sequence of actions. Returns True if game won."""
        state = self.engine.get_obs()

        for i, action in enumerate(actions):
            prev_state = deepcopy(state)
            state = self.engine.step(action)
            self.replay_buffers.append((prev_state, action, deepcopy(state)))

            if state.get("won"):
                print(f"[Agent] Game WON at action {i} of planned sequence!")
                return True
            elif state.get("lost"):
                print(f"[Agent] Game OVER at action {i} of planned sequence.")
                self.engine.reset()
                return False

        return False

    def run(self, max_revisions: int = 5, max_attempts: int = 6, num_random_actions: int = 10) -> bool:
        """Main loop: explore, synthesize model, plan, execute, revise.

        Args:
            max_revisions: Maximum number of world model revisions
            max_attempts: Maximum number of plan-execute-revise cycles
            num_random_actions: Number of random actions for initial exploration

        Returns:
            True if the game was won, False otherwise
        """
        print(f"[Agent] Starting TheoryCoder for game '{self.game_id}'")
        print(f"[Agent] Config: max_revisions={max_revisions}, max_attempts={max_attempts}")

        # Step 1: Reset environment and get initial state
        initial_state = self.engine.reset()
        self.runtime_vars["observations"].append(deepcopy(initial_state))
        print(f"[Agent] Initial state grid size: {len(initial_state.get('grid', []))}x{len(initial_state['grid'][0]) if initial_state.get('grid') else 0}")

        # Step 2: Random exploration to gather transitions
        print(f"[Agent] Executing {num_random_actions} random actions for exploration...")
        obs_list = self.execute_random_actions(num_random_actions)
        self.runtime_vars["observations"].extend(obs_list)

        # Trim observation memory
        if len(self.runtime_vars["observations"]) > self.observation_memory_size:
            self.runtime_vars["observations"] = self.runtime_vars["observations"][-self.observation_memory_size:]

        print(f"[Agent] Collected {len(self.replay_buffers)} transitions")

        # Step 3: Initialize experience manager
        self.experience_mgr = ExperienceManager(
            replay_buffers=self.replay_buffers,
            call_model_debug=self._call_model_debug,
            get_pred_errors=self._get_pred_errors,
        )

        # Step 4: Synthesize initial world model
        if is_world_model_empty(self.worldmodel_path):
            print("[Agent] Initializing world model...")
            self.world_model_mgr.initialize_world_model(
                num_actions=num_random_actions,
                choose_synthesis_examples=self.experience_mgr.choose_synthesis_examples,
            )
        else:
            self.runtime_vars["world_model_str"] = capture_world_model(self.worldmodel_path)
            print("[Agent] Using existing world model.")

        # Step 5: Plan-Execute-Revise loop
        for attempt in range(max_attempts):
            self.stats["attempts"] = attempt + 1
            print(f"\n[Agent] === Attempt {attempt + 1}/{max_attempts} ===")

            # Reset environment for this attempt
            self.engine.reset()
            current_state = self.engine.get_obs()

            # Plan using BFS with the world model
            print("[Agent] Running BFS planner...")
            try:
                def goal_check(state):
                    # Check if all targets are solved (grid-based heuristic)
                    # The actual win is detected by the environment
                    return state.get("won", False)

                actions, final_state = enumerative_search(
                    state0=current_state,
                    goal_check=goal_check,
                    actions_set=self.engine.actions_set,
                    max_iters=50000,
                    debug_callback=self._call_model_debug,
                )
                print(f"[Agent] Planner found {len(actions)} actions")
            except Exception as e:
                print(f"[Agent] Planner failed: {e}")
                actions = []

            # If planner found actions, execute them
            if actions:
                won = self.execute_actions(actions)
                if won:
                    self.stats["status"] = "won"
                    print(f"[Agent] Game solved in attempt {attempt + 1}!")
                    self._save_results()
                    return True

            # Additional random exploration for more data
            print("[Agent] Gathering more transitions via random exploration...")
            self.engine.reset()
            more_obs = self.execute_random_actions(num_random_actions // 2 + 1)
            self.runtime_vars["observations"].extend(more_obs)

            # Update experience manager with new replay data
            self.experience_mgr = ExperienceManager(
                replay_buffers=self.replay_buffers,
                call_model_debug=self._call_model_debug,
                get_pred_errors=self._get_pred_errors,
            )

            # Revise world model
            if attempt < max_revisions:
                self.stats["revisions"] += 1
                self.world_model_mgr.revise_world_model(
                    choose_synthesis_examples=self.experience_mgr.choose_synthesis_examples,
                    do_revise_model=self.do_revise_model,
                )

        self.stats["status"] = "failed"
        print(f"[Agent] Failed to solve game after {max_attempts} attempts.")
        self._save_results()
        return False

    def _save_results(self):
        """Save experiment results."""
        save_level_summary(self.stats, self.game_id, self.logger.experiment_dir)
        self.logger.save_summary(
            f"Game: {self.game_id}\n"
            f"Status: {self.stats['status']}\n"
            f"Attempts: {self.stats['attempts']}\n"
            f"Revisions: {self.stats['revisions']}\n"
            f"Debugs: {self.stats['debugs']}\n"
        )
