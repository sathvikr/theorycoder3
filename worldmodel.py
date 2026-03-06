from copy import deepcopy

def transition_model(state, action):
    new_state = deepcopy(state)
    grid = new_state['grid']

    # Determine the dimensions of the grid
    num_rows = len(grid)
    num_cols = len(grid[0])

    # Identify the player/avatar position
    player_position = None
    for row in range(num_rows):
        for col in range(num_cols):
            if grid[row][col] == 1:  # Assuming '1' represents the player
                player_position = (row, col)
                break
        if player_position:
            break

    if not player_position:
        # If no player is found, return the state as is
        return new_state

    # Determine the player's new position based on the action
    current_row, current_col = player_position
    if action == 1:  # Up
        new_row, new_col = current_row - 1, current_col
    elif action == 2:  # Down
        new_row, new_col = current_row + 1, current_col
    elif action == 3:  # Left
        new_row, new_col = current_row, current_col - 1
    elif action == 4:  # Right
        new_row, new_col = current_row, current_col + 1
    else:
        # Invalid action
        return new_state

    # Check if the new position is within bounds
    if 0 <= new_row < num_rows and 0 <= new_col < num_cols:
        # Handle the specific grid value interactions
        target_cell_value = grid[new_row][new_col]
        
        # Check if the position is not a wall (assuming wall is '5')
        if target_cell_value != 5:
            # Swap player position
            grid[current_row][current_col], grid[new_row][new_col] = grid[new_row][new_col], grid[current_row][current_col]
            current_row, current_col = new_row, new_col
            
            # Handle special interactions: Consider '3' as ice and '12' as mud
            if target_cell_value == 3:
                # Ice: Slide in the same direction until hitting a non-slideable tile
                while 0 <= current_row < num_rows and 0 <= current_col < num_cols:
                    if action == 1:
                        next_row, next_col = current_row - 1, current_col
                    elif action == 2:
                        next_row, next_col = current_row + 1, current_col
                    elif action == 3:
                        next_row, next_col = current_row, current_col - 1
                    elif action == 4:
                        next_row, next_col = current_row, current_col + 1

                    if not (0 <= next_row < num_rows and 0 <= next_col < num_cols) or grid[next_row][next_col] in [5, 12]:
                        break
                    
                    # Move player to the next slidable position
                    grid[current_row][current_col], grid[next_row][next_col] = grid[next_row][next_col], grid[current_row][current_col]
                    current_row, current_col = next_row, next_col
            elif target_cell_value == 12:
                # Mud: Slow down, do not slide further
                pass

    return new_state