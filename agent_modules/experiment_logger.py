import os
import json
from time import strftime, gmtime
from typing import Dict, Any, Optional


class ExperimentLogger:
    def __init__(self, base_dir: str, experiment_name: Optional[str] = None):
        self.base_dir = base_dir
        self.experiment_name = experiment_name or f"experiment_{strftime('%Y%m%d_%H%M%S', gmtime())}"
        self.experiment_dir = os.path.join(base_dir, "runs", self.experiment_name)
        self.current_step = 0
        self.tape = []
        self._initialize_experiment_directory()

    def _initialize_experiment_directory(self):
        os.makedirs(os.path.join(self.experiment_dir, "tape"), exist_ok=True)

    def _get_next_step_number(self) -> str:
        self.current_step += 1
        return f"{self.current_step:02d}"

    def create_step(self, step_type: str) -> str:
        step_num = self._get_next_step_number()
        step_dir = os.path.join(self.experiment_dir, f"step_{step_num}_{step_type}")
        os.makedirs(step_dir, exist_ok=True)
        return step_dir

    def save_step_files(self, step_dir: str, prompt: str, response: str,
                        artifact_content: str = None, artifact_name: str = None):
        with open(os.path.join(step_dir, "prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt)
        with open(os.path.join(step_dir, "response.txt"), "w", encoding="utf-8") as f:
            f.write(response)
        if artifact_content and artifact_name:
            with open(os.path.join(step_dir, artifact_name), "w", encoding="utf-8") as f:
                f.write(artifact_content)

    def _get_timestamp(self) -> str:
        return strftime("%Y-%m-%dT%H:%M:%SZ", gmtime())

    def add_to_tape(self, entry: Dict[str, Any]):
        entry["timestamp"] = self._get_timestamp()
        self.tape.append(entry)
        self._save_tape()

    def _save_tape(self):
        tape_path = os.path.join(self.experiment_dir, "tape", "tape.json")
        with open(tape_path, "w", encoding="utf-8") as f:
            json.dump(self.tape, f, indent=2)

    def save_summary(self, summary: str):
        with open(os.path.join(self.experiment_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(summary)
