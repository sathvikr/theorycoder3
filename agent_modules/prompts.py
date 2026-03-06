"""LLM prompt templates for TheoryCoder adapted for ARC-AGI-3 games."""

initialize_world_model_prompt = \
"""You are an AI agent that must come up with a transition model of the game you are playing.

A BFS low-level planner will use your synthesized transition model to find the low-level actions that achieve the goal.

You are given state transitions after executing random actions that will help you understand the game mechanics.
Note that if there is no change in the grid after an action, it means that movement was prevented (e.g., by a wall or boundary).

GAME CONTEXT:

This is an ARC-AGI-3 puzzle game. The state is a 2D grid of color indices where:
- Each cell contains an integer representing a color (0=black, 1=blue, 2=red, 3=green, 4=yellow, 5=grey, 6=magenta, 7=orange, 8=cyan, 9=brown, 10=white, 11=maroon)
- -1 represents transparent/empty pixels
- The grid is rendered from sprites on a game level

The available actions move a cursor/avatar on the grid. The game has multiple levels and goals that need to be discovered from observation.

CURRENT STATE:

{current_state}

ACTION SPACE:

{actions_set}

Action meanings: ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right

Replay Buffer (last {num_random_actions} transitions):

{errors_from_world_model}

UTILS:

{utils}


INSTRUCTIONS:

1. Analyze the state transitions to understand how the grid changes in response to each action.
2. Identify which cells represent the player/avatar (the entity that moves).
3. Identify walls, goals, collectibles, and other game elements by their colors and behavior.
4. Write a transition_model function that predicts the next grid state given current state and action.

IMPORTANT:
- Use .get() for safe dictionary access to avoid KeyErrors.
- Use deepcopy to avoid mutating the input state.
- The function receives a state dict with 'grid' (2D list), 'won' (bool), 'lost' (bool) keys.
- Return the full state dict with the updated grid.
- Focus on modeling movement, collisions, and any observable game mechanics.
- Make the model general - don't hardcode specific coordinates.

RESPONSE FORMAT:

```python
from copy import deepcopy

def transition_model(state, action):
    new_state = deepcopy(state)
    grid = new_state['grid']

    # Your game logic here

    return new_state
```
"""

revise_world_model_prompt = \
"""You are an AI agent that must revise your model of the game you are playing. This model is a Python program
that captures the logic and mechanics of the game. Your current model has errors that need to be fixed.

Below is your current world model, the action space, and state transitions where your model made wrong predictions.
Each transition shows (initial state, action, actual next state) followed by your prediction errors.
If the prediction errors section is blank, your model correctly predicted that transition.

ACTION SPACE:

{actions_set}

Action meanings: ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right

CURRENT WORLD MODEL:

{world_model_str}

ERRORS FROM WORLD MODEL:

{errors_from_world_model}

UTILS:

{utils}


INSTRUCTIONS:

1. Carefully analyze each prediction error.
2. Identify what game mechanics your model is missing or getting wrong.
3. Fix the transition_model to correctly handle these cases.
4. Make sure the model generalizes - don't hardcode specific states.

IMPORTANT:
- Return the complete updated transition_model function.
- Use deepcopy to avoid mutating input state.
- Use .get() for safe dictionary access.
- Do NOT modify 'won' or 'lost' directly - those are set by the environment.

RESPONSE FORMAT:

```python
from copy import deepcopy

def transition_model(state, action):
    new_state = deepcopy(state)
    grid = new_state['grid']

    # Your corrected game logic here

    return new_state
```
"""

debug_model_prompt = \
"""You are an AI agent that must fix an execution error in your game world model.

The world model is a Python program that captures game mechanics. There has been a runtime error.
Please fix the code so the error is resolved.

ACTION SPACE:

{actions_set}

Action meanings: ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right

UTILS:

{utils}

CURRENT WORLD MODEL:

{world_model_str}

DEBUG:

state = {state}
model(state, {action})

ERROR:

{error}

INSTRUCTIONS:

Fix the execution error while keeping the game logic intact. Make the model robust to edge cases.

RESPONSE FORMAT:

```python
from copy import deepcopy

def transition_model(state, action):
    new_state = deepcopy(state)
    grid = new_state['grid']

    # Your fixed game logic here

    return new_state
```
"""

prune_exploration_prompt = \
"""You are an AI agent learning to play an ARC-AGI-3 puzzle game by building a world model.

Your current world model has errors. You need to choose an exploratory plan that will help you
understand what mechanics your model is missing.

Think about what types of interactions you haven't observed yet. Consider:
- Moving into different types of colored cells
- Boundary behaviors
- Interactions between game elements
- Level completion conditions

SUGGESTED EXPLORATORY PLANS:

{suggested_exploratory_plans}

CURRENT STATE:

{current_state}

CURRENT WORLD MODEL:

{world_model_str}

RESPONSE FORMAT:

Choose the most promising exploratory plan and explain why.

```python
# Selected plan
{{"plan": "description of chosen plan"}}
```

Explanation: Why this plan will help uncover model errors.
"""

execute_exploratory_plan_prompt = \
"""You are an AI agent learning an ARC-AGI-3 puzzle game. You need to convert high-level exploratory goals
into executable action sequences.

The available actions are: ["ACTION1", "ACTION2", "ACTION3", "ACTION4"]
(ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right)

SUGGESTED EXPLORATORY PLANS:

{suggested_exploratory_plans}

CURRENT STATE:

{current_state}

CURRENT WORLD MODEL (NOT CORRECT):

{world_model_str}

RESPONSE FORMAT:

```python
# exploratory plan 1: move to colored region
["ACTION4", "ACTION4", "ACTION2", "ACTION2"]

# exploratory plan 2: test boundary collision
["ACTION1", "ACTION1", "ACTION1", "ACTION1"]
```

Explanation: Why these action sequences test the desired game mechanics.
"""
