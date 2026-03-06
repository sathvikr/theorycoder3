"""World model manager - handles initialization, revision, and debugging of the transition model."""

import os
import importlib
from typing import Callable, Any, Tuple, List

from agent_modules.prompts import (
    initialize_world_model_prompt,
    revise_world_model_prompt,
    debug_model_prompt,
)


class WorldModelManager:
    def __init__(
        self,
        runtime_vars: dict,
        engine,
        logger,
        query_lm: Callable[[str], Tuple[str, Any]],
        extract_code: Callable[[str], str],
        overwrite_world_model: Callable[[str], None],
    ):
        self.runtime_vars = runtime_vars
        self.engine = engine
        self.logger = logger
        self.query_lm = query_lm
        self.extract_code = extract_code
        self.overwrite_world_model = overwrite_world_model

        self.init_prompt = initialize_world_model_prompt
        self.revise_prompt = revise_world_model_prompt
        self.debug_prompt = debug_model_prompt

    def _format_utils(self) -> str:
        return (
            "Action meanings: ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right\n"
            "State format: {'grid': [[int, ...], ...], 'won': bool, 'lost': bool, "
            "'levels_completed': int, 'available_actions': [int, ...]}"
        )

    def initialize_world_model(
        self,
        num_actions: int,
        choose_synthesis_examples: Callable[[], Tuple[List[str], int]],
    ):
        examples, error_count = choose_synthesis_examples()
        prompt = self.init_prompt.format(
            current_state=self.runtime_vars["observations"][-1] if self.runtime_vars["observations"] else "No observations yet",
            actions_set=str(self.engine.actions_set),
            num_random_actions=num_actions,
            errors_from_world_model="\n\n".join(examples),
            utils=self._format_utils(),
        )

        print(f"[WorldModelManager] Querying LLM for initial world model...")
        resp, fingerprint = self.query_lm(prompt)
        code = self.extract_code(resp)
        if code:
            self.runtime_vars["world_model_str"] = code
            self.overwrite_world_model(code)

            step = self.logger.create_step("initialize")
            self.logger.save_step_files(step, prompt, resp, code, "worldmodel.py")
            if fingerprint:
                with open(os.path.join(step, "fingerprint.txt"), "w") as f:
                    f.write(str(fingerprint))
            self.logger.add_to_tape(
                {"step": "initialize", "prompt": prompt, "response": resp}
            )
            print(f"[WorldModelManager] World model initialized successfully.")
        else:
            print(f"[WorldModelManager] WARNING: No code extracted from LLM response.")

    def revise_world_model(
        self,
        choose_synthesis_examples: Callable[[], Tuple[List[str], int]],
        do_revise_model: bool,
    ):
        if not do_revise_model:
            return

        examples, err = choose_synthesis_examples()
        if err <= 0:
            print(f"[WorldModelManager] No errors found, skipping revision.")
            return

        prompt = self.revise_prompt.format(
            actions_set=str(self.engine.actions_set),
            errors_from_world_model="\n\n".join(examples),
            world_model_str=self.runtime_vars["world_model_str"],
            utils=self._format_utils(),
        )

        print(f"[WorldModelManager] Querying LLM for world model revision ({err} errors)...")
        step = self.logger.create_step("revision")
        resp, fingerprint = self.query_lm(prompt)
        code = self.extract_code(resp)
        if code:
            self.logger.save_step_files(step, prompt, resp, code, "worldmodel.py")
            if fingerprint:
                with open(os.path.join(step, "fingerprint.txt"), "w") as f:
                    f.write(str(fingerprint))
            self.logger.add_to_tape(
                {"step": "revision", "prompt": prompt, "response": resp}
            )
            self.runtime_vars["world_model_str"] = code
            self.overwrite_world_model(code)
            print(f"[WorldModelManager] World model revised successfully.")
        else:
            print(f"[WorldModelManager] WARNING: No code extracted from revision response.")

    def debug_model(self, state, action, max_retries=3):
        for i in range(max_retries):
            try:
                import worldmodel
                importlib.reload(worldmodel)
                if not hasattr(worldmodel, "transition_model"):
                    return None
                return worldmodel.transition_model(state, action)
            except Exception as e:
                print(f"[WorldModelManager] Debug iteration {i}, error: {e}")
                prompt = self.debug_prompt.format(
                    actions_set=str(self.engine.actions_set),
                    world_model_str=self.runtime_vars["world_model_str"],
                    state=state,
                    action=action,
                    error=e,
                    utils=self._format_utils(),
                )
                step = self.logger.create_step("debug")
                resp, fingerprint = self.query_lm(prompt)
                code = self.extract_code(resp)
                if code:
                    self.logger.save_step_files(step, prompt, resp, code, "worldmodel.py")
                    if fingerprint:
                        with open(os.path.join(step, "fingerprint.txt"), "w") as f:
                            f.write(str(fingerprint))
                    self.logger.add_to_tape(
                        {"step": "debug", "prompt": prompt, "response": resp, "error": str(e)}
                    )
                    self.runtime_vars["world_model_str"] = code
                    self.overwrite_world_model(code)
        return None
