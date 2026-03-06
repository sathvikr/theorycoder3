"""File I/O and code extraction utilities."""

import json
import re
import importlib.util
from pathlib import Path


def extract_code_from_response(response: str) -> str | None:
    """Extract Python code from markdown triple-backtick blocks."""
    code_match = re.search(r'```python(.*?)```', response, re.DOTALL | re.IGNORECASE)
    if code_match:
        return code_match.group(1).strip()
    return None


def is_world_model_empty(path: str = "worldmodel.py") -> bool:
    """Check if worldmodel.py is empty or has no transition_model."""
    p = Path(path)
    if not p.exists():
        return True
    content = p.read_text()
    return "def transition_model" not in content


def load_world_model(module_path: str):
    """Dynamically load a Python module from file path."""
    path = Path(module_path)
    if not path.exists():
        raise FileNotFoundError(f"{module_path} not found")
    spec = importlib.util.spec_from_file_location(path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(file_path: str, default=None):
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON in {file_path}: {e}")


def save_json(data, file_path: str):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def read_text(file_path: str) -> str:
    try:
        return Path(file_path).read_text()
    except FileNotFoundError:
        return ""


def write_text(text: str, file_path: str):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def capture_world_model(path: str = "worldmodel.py") -> str:
    return read_text(path)


def overwrite_world_model(new_code: str, path: str = "worldmodel.py"):
    write_text(new_code, path)


def save_level_summary(stats: dict, level_key: str, experiment_dir: str):
    level_dir = Path(experiment_dir) / f"level_{level_key}"
    level_dir.mkdir(parents=True, exist_ok=True)
    summary = (
        f"Level: {level_key}\n"
        f"Status: {stats['status']}\n"
        f"Attempts: {stats['attempts']}\n"
        f"Revisions: {stats['revisions']}\n"
        f"Debugs: {stats['debugs']}\n"
    )
    write_text(summary, str(level_dir / "summary.txt"))
    save_json(stats, str(level_dir / "statistics.json"))


def save_overall_summary(results: dict, experiment_dir: str):
    summary = (
        f"Total Levels Attempted: {len(results['levels_completed']) + len(results['levels_failed'])}\n"
        f"Levels Completed: {len(results['levels_completed'])}\n"
        f"Levels Failed: {len(results['levels_failed'])}\n"
        f"Total Revisions: {results['total_revisions']}\n"
        f"Total Debugs: {results['total_debugs']}\n"
    )
    write_text(summary, str(Path(experiment_dir) / "summary.txt"))
    save_json(results, str(Path(experiment_dir) / "results.json"))
