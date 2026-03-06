"""Replay buffer and program-synthesis example generation."""

import random
from typing import Any, List, Tuple, Optional, Callable

Transition = Tuple[Any, Any, Any]  # (previous_state, action, next_state)


class ExperienceManager:
    """Manages the replay buffer and generates synthesis examples from past transitions."""

    def __init__(
        self,
        replay_buffers: List[Transition],
        call_model_debug: Callable[[Any, Any], Any],
        get_pred_errors: Callable[[Any, Any], str],
    ):
        self.replay_buffers = replay_buffers
        self._call_model_debug = call_model_debug
        self._get_pred_errors = get_pred_errors

    def make_observation_summaries(self, obs: Transition, errors: str) -> str:
        s0, a, s1 = obs
        return (
            f"Initial state: {self._compact_state(s0)}\n"
            f"Action: {a}\n"
            f"Next state: {self._compact_state(s1)}\n"
            f"\nYour prediction errors:\n{errors}\n"
        )

    def _compact_state(self, state: dict) -> str:
        """Create a compact string representation of the state for prompts.

        Truncates large grids to avoid overwhelming the LLM context.
        """
        if not isinstance(state, dict):
            return str(state)

        compact = {}
        for k, v in state.items():
            if k == "grid" and isinstance(v, list) and len(v) > 0:
                compact["grid"] = f"[{len(v)}x{len(v[0]) if v else 0} grid]"
                # Include first few rows for context
                compact["grid_sample"] = v[:8]
            else:
                compact[k] = v
        return str(compact)

    def choose_synthesis_examples(
        self, exploratory_plan: Optional[str] = None
    ) -> Tuple[List[str], int]:
        """Generate program synthesis examples from the replay buffer.

        Returns:
            (formatted_examples, error_count)
        """
        obs = list(self.replay_buffers)

        preds = [self._call_model_debug(s0, a) for (s0, a, s1) in obs]

        errors = [
            self._get_pred_errors(s1, pred)
            for (s0, a, s1), pred in zip(obs, preds)
        ]

        examples = [
            self.make_observation_summaries((s0, a, s1), e)
            for (s0, a, s1), e in zip(obs, errors)
        ]

        error_count = sum(1 for e in errors if e)

        if exploratory_plan:
            formatted_examples = [
                f"ERRORS FROM WORLD MODEL for EXPLORATORY PLAN {exploratory_plan}:\n\n"
                + "\n\n".join(examples)
            ]
        else:
            formatted_examples = examples

        return formatted_examples, error_count

    def sample_replay_buffer(self, k: int) -> List[Transition]:
        return random.sample(self.replay_buffers, min(k, len(self.replay_buffers)))

    def __len__(self) -> int:
        return len(self.replay_buffers)
