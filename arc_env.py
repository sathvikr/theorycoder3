"""ARC-AGI-3 environment wrapper for TheoryCoder integration."""

import random
from copy import deepcopy
from typing import Optional

import numpy as np
import arc_agi
from arcengine import GameAction, GameState, FrameDataRaw


class ARCAGIEnv:
    """Wraps the ARC-AGI-3 environment to provide a TheoryCoder-compatible interface.

    State is represented as a 2D grid (list of lists) of color indices
    extracted from the rendered 64x64 frame.
    """

    ACTIONS = ["ACTION1", "ACTION2", "ACTION3", "ACTION4"]
    ACTION_MAP = {
        "ACTION1": GameAction.ACTION1,  # up
        "ACTION2": GameAction.ACTION2,  # down
        "ACTION3": GameAction.ACTION3,  # left
        "ACTION4": GameAction.ACTION4,  # right
    }

    def __init__(self, game_id: str = "ls20", render_mode: Optional[str] = None):
        self.game_id = game_id
        self.arcade = arc_agi.Arcade()
        self.env = self.arcade.make(game_id, render_mode=render_mode)
        if self.env is None:
            raise RuntimeError(f"Failed to create environment for {game_id}")

        self.actions_set = self.ACTIONS
        self.won = False
        self.lost = False
        self.turn_number = 0
        self._last_obs: Optional[FrameDataRaw] = None

    def reset(self) -> dict:
        """Reset the environment and return the initial state."""
        obs = self.env.reset()
        self._last_obs = obs
        self.won = False
        self.lost = False
        self.turn_number = 0
        return self._extract_state(obs)

    def step(self, action: str) -> dict:
        """Execute an action and return the new state.

        Args:
            action: One of "ACTION1", "ACTION2", "ACTION3", "ACTION4"

        Returns:
            State dictionary with 'grid', 'won', 'lost' keys.
        """
        game_action = self.ACTION_MAP[action]
        data = {}
        if game_action.is_complex():
            data = {"x": random.randint(0, 63), "y": random.randint(0, 63)}

        obs = self.env.step(game_action, data=data)
        self._last_obs = obs
        self.turn_number += 1

        if obs and obs.state == GameState.WIN:
            self.won = True
        elif obs and obs.state == GameState.GAME_OVER:
            self.lost = True

        return self._extract_state(obs)

    def get_obs(self) -> dict:
        """Return a copy of the current state."""
        return self._extract_state(self._last_obs)

    def _extract_state(self, obs: Optional[FrameDataRaw]) -> dict:
        """Convert a FrameDataRaw observation to a state dictionary.

        The state contains:
        - 'grid': 64x64 2D list of color indices from the rendered frame
        - 'won': bool
        - 'lost': bool
        - 'levels_completed': int
        - 'available_actions': list of action ids
        """
        if obs is None:
            return {"grid": [], "won": False, "lost": False,
                    "levels_completed": 0, "available_actions": []}

        grid = []
        if obs.frame:
            last_frame = obs.frame[-1]
            if isinstance(last_frame, np.ndarray):
                grid = last_frame.tolist()
            elif isinstance(last_frame, list):
                grid = last_frame

        return {
            "grid": grid,
            "won": obs.state == GameState.WIN,
            "lost": obs.state == GameState.GAME_OVER,
            "levels_completed": obs.levels_completed,
            "available_actions": obs.available_actions,
        }

    def get_scorecard(self):
        """Get the scorecard from the arcade."""
        return self.arcade.get_scorecard()

    def close(self):
        """Clean up."""
        pass
