import numpy as np
import random

size = 10

# Create a simple size*size grid world
# S = Start, . = Frozen (safe), H = Hole (game over), G = Goal

grid = []
for i in range(size):
    grid.append(['.']*size)
for i in range(size*2):
    grid[random.randrange(size)][random.randrange(size)] = 'H'
grid[0][0] = 'S'
grid[size-1][size-2] = 'G'

# dump grid
for r in range(size):
    for c in range(size):
        print(grid[r][c],end='')
    print()

# Parameters
learning_rate = 0.1
discount_factor = 0.9
exploration_rate = 1.0
max_exploration_rate = 1.0
min_exploration_rate = 0.01
exploration_decay_rate = 0.001

# Initialize Q-table (n^2 states, 4 actions)
q_table = np.zeros((size*size, 4))

# Actions: 0=Up, 1=Right, 2=Down, 3=Left
actions = [0, 1, 2, 3]

def get_state(row, col):
    """Convert grid position to state number"""
    return row * size + col

def take_action(state, action):
    """Take an action and return new state and reward"""
    row = state // size
    col = state % size
    
    # Move based on action
    if action == 0:  # Up
        row = max(0, row - 1)
    elif action == 1:  # Right
        col = min(size-1, col + 1)
    elif action == 2:  # Down
        row = min(size-1, row + 1)
    elif action == 3:  # Left
        col = max(0, col - 1)
    
    new_state = get_state(row, col)
    
    # Calculate reward
    cell = grid[row][col]
    if cell == 'H':  # Fell in hole
        reward = -2*size-1
        done = True
    elif cell == 'G':  # Reached goal
        reward = 2*size
        done = True
    else:  # On frozen surface
        reward = -1
        done = False
    
    return new_state, reward, done

# Training the agent
episodes = 3000

for episode in range(episodes):
    # Start at position S (state 0)
    while True:
        state = random.randrange(size*size)
        row = state // size
        col = state % size
        if grid[row][col] in ('S','.'):
            break
    #state = 0
    
    done = False
    
    while not done:
        # Exploration vs Exploitation
        if random.uniform(0, 1) < exploration_rate:
            # Explore: random action
            action = random.choice(actions)
        else:
            # Exploit: best known action
            # ie best direction from state
            action = np.argmax(q_table[state])
        
        # Take action
        new_state, reward, done = take_action(state, action)
        
        # Update Q-table using Q-learning formula
        q_table[state, action] += learning_rate * (
            reward + discount_factor * np.max(q_table[new_state]) - q_table[state, action]
            )
        
        state = new_state
    
    # Decay exploration rate
    exploration_rate = min_exploration_rate + (
        max_exploration_rate - min_exploration_rate
    ) * np.exp(-exploration_decay_rate * episode)
    
    if episode % 100 == 0:
        print(f"Episode {episode}, Exploration Rate: {exploration_rate:.3f}")

# Test the trained agent
print("\n=== Testing Trained Agent ===")
state = 0
done = False
total_reward = 0
path = [(0,0)]

while not done:
    action = np.argmax(q_table[state])  # Always choose best action
    state, reward, done = take_action(state, action)
    total_reward += reward
    
    # Convert state back to grid position for display
    row = state // size
    col = state % size
    p = (row,col)
    if p in path:
        print("Did not find a path: ",path)
        exit(0)
    path.append(p)

print(f"Path taken: {path}")
for r in range(size):
    for c in range(size):
        x = grid[r][c]
        if (r,c) in path and x=='.':
            x = '*'
        print(x,end='')
    print()
print(f"Total reward: {total_reward}")
print(f"Sample Q-values for start state: {q_table[0]}")
