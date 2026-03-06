"""Entry point for TheoryCoder ARC-AGI-3 agent."""

import argparse
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from theorycoder import TheoryCoderAgent


def main():
    parser = argparse.ArgumentParser(description="TheoryCoder agent for ARC-AGI-3 games")
    parser.add_argument("--game", type=str, default="ls20", help="Game ID (default: ls20)")
    parser.add_argument("--model", type=str, default="gpt-4o",
                        help="LLM model to use")
    parser.add_argument("--llm-mode", type=str, default="openai",
                        choices=["anthropic", "openai"],
                        help="LLM backend (default: openai)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="LLM temperature (default: 0.7)")
    parser.add_argument("--max-revisions", type=int, default=5,
                        help="Max world model revisions (default: 5)")
    parser.add_argument("--max-attempts", type=int, default=6,
                        help="Max plan-execute-revise cycles (default: 6)")
    parser.add_argument("--random-actions", type=int, default=10,
                        help="Number of random actions for initial exploration (default: 10)")
    parser.add_argument("--render", type=str, default=None,
                        choices=["terminal", None],
                        help="Render mode (default: None)")
    parser.add_argument("--experiment-name", type=str, default=None,
                        help="Name for the experiment run")
    args = parser.parse_args()

    agent = TheoryCoderAgent(
        game_id=args.game,
        language_model=args.model,
        llm_mode=args.llm_mode,
        temperature=args.temperature,
        max_replans=1,
        base_dir=".",
        experiment_name=args.experiment_name,
        render_mode=args.render,
    )

    won = agent.run(
        max_revisions=args.max_revisions,
        max_attempts=args.max_attempts,
        num_random_actions=args.random_actions,
    )

    scorecard = agent.engine.get_scorecard()
    if scorecard:
        print(f"\nFinal Score: {scorecard.score}")

    sys.exit(0 if won else 1)


if __name__ == "__main__":
    main()
