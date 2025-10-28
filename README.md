# Q-Learning Grid World

A Python implementation of Q-learning, a model-free reinforcement learning algorithm, applied to a grid world navigation problem.

## Overview

This project demonstrates Q-learning in action, where an agent learns to navigate a grid world from a start position to a goal while avoiding holes. The agent learns optimal navigation policies through trial and error, using temporal difference learning.

## What is Q-Learning?

Q-learning is a value-based reinforcement learning algorithm that learns the quality (Q-value) of taking specific actions in specific states. The agent builds a Q-table that maps state-action pairs to expected cumulative rewards, enabling it to make optimal decisions.

### The Q-Learning Formula

```
Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
```

Where:
- `Q(s,a)` = Current Q-value for state s and action a
- `α` = Learning rate (0.1)
- `r` = Reward received
- `γ` = Discount factor (0.9)
- `max(Q(s',a'))` = Maximum Q-value for next state s'

## Grid World Environment

The environment is a size × size grid (default 10×10) with four types of cells:

- **S** - Start position (0,0)
- **.** - Frozen surface (safe to walk on)
- **H** - Hole (game over, negative reward)
- **G** - Goal (success, positive reward)

### Actions

The agent can take four discrete actions:
- 0: Up
- 1: Right
- 2: Down
- 3: Left

### Rewards

- Reaching the goal: `+2 × size` (default +20)
- Falling in a hole: `-2 × size - 1` (default -21)
- Each step on frozen surface: `-1` (encourages shorter paths)

## Implementation Details

### Q-Table

The Q-table has dimensions `[size² × 4]`, storing Q-values for all state-action pairs:
- **States**: `size²` cells in the grid
- **Actions**: 4 possible directions

### Exploration vs Exploitation

The algorithm uses an epsilon-greedy strategy:

```python
if random.uniform(0, 1) < exploration_rate:
    action = random.choice(actions)  # Explore
else:
    action = np.argmax(q_table[state])  # Exploit
```

The exploration rate decays exponentially over episodes:

```python
exploration_rate = min_rate + (max_rate - min_rate) × exp(-decay_rate × episode)
```

### Training Process

1. Agent starts from a random safe position
2. For each episode:
   - Choose action using epsilon-greedy policy
   - Execute action and observe reward and next state
   - Update Q-table using Q-learning formula
   - Continue until reaching goal or falling in hole
3. Decay exploration rate after each episode

## Parameters

```python
learning_rate = 0.1           # α: How quickly the agent learns
discount_factor = 0.9         # γ: Importance of future rewards
exploration_rate = 1.0        # Starting exploration probability
max_exploration_rate = 1.0    # Maximum exploration probability
min_exploration_rate = 0.01   # Minimum exploration probability
exploration_decay_rate = 0.001 # How fast exploration decreases
episodes = 3000               # Number of training episodes
```

## Usage

Run the script to train and test the agent:

```bash
python q_learning.py
```

### Output

1. **Grid Visualization**: Shows the randomly generated grid
2. **Training Progress**: Displays exploration rate every 100 episodes
3. **Learned Path**: After training, shows the optimal path from start to goal
4. **Path Visualization**: Grid with the path marked with `*`
5. **Performance Metrics**: Total reward and sample Q-values

## Requirements

- Python 3.x
- NumPy

Install dependencies:
```bash
pip install numpy
```

## How It Works

1. **Initialization**: Random holes are placed on the grid, Q-table initialized to zeros
2. **Training**: Agent explores the environment over 3000 episodes, updating Q-values based on received rewards
3. **Learning**: Q-values converge to represent expected cumulative rewards for each state-action pair
4. **Testing**: Trained agent follows the optimal policy (highest Q-values) to navigate from start to goal

## Key Concepts

### Temporal Difference Learning
The agent updates its Q-values immediately after each action, learning from the difference between expected and actual rewards.

### Epsilon Decay
Early in training, the agent explores randomly (high ε). As training progresses, it increasingly exploits learned knowledge (low ε).

### Convergence
With sufficient training episodes and appropriate parameters, the Q-table converges to optimal values, enabling the agent to consistently find the best path.

## Customization

Modify the grid size:
```python
size = 10  # Change to desired grid size
```

Adjust training episodes:
```python
episodes = 3000  # Increase for more complex environments
```

Tune hyperparameters to experiment with learning speed and stability.

## License

MIT

## References

- [Watkins, C.J.C.H. (1989). Learning from Delayed Rewards](http://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf)
- [Sutton & Barto - Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book.html)
