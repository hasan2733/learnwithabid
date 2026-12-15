---
title: "From Q-Learning to DQN: How Agents Learn by Trial and Error"
date: 2026-12-11
updated: 2026-12-11
author: "Abid Hasan"
badge: "Reinforcement Learning"
excerpt: "A Q-table on a 4x4 grid teaches the core reinforcement-learning loop; DQN replaces the table with a neural network for states too large to enumerate."
seo_title: "Q-Learning to DQN: Reinforcement Learning — LearnWithAbid"
seo_description: "Reinforcement learning from tabular Q-learning on a grid to Deep Q-Networks on CartPole: rewards, discount factor, epsilon-greedy exploration, and code."
tags: "Reinforcement Learning, Q-Learning, DQN, Deep Learning, CartPole"
cover: "/assets/images/q-learning-to-dqn-cover.webp"
cover_credit: "LearnDataSci via Wikimedia Commons"
cover_source_url: "https://commons.wikimedia.org/wiki/File:Q-Learning_Matrix_Initialized_and_After_Training.png"
cover_license: "CC BY-SA 4.0"
cover_alt: "Q-learning to DQN cover illustration showing an agent path through a grid"
cover_alt_bn: "Q-learning থেকে DQN-এর কভার ছবি: গ্রিডের মধ্য দিয়ে এজেন্টের পথ"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "Q-Learning থেকে DQN: ট্রায়াল-অ্যান্ড-এররে এজেন্টের শেখা"
excerpt_bn: "4x4 গ্রিডে Q-table দিয়ে reinforcement learning-এর মূল লুপ, তারপর বড় state space-এর জন্য neural network দিয়ে DQN।"
series: "Deep Learning"
series_order: 2
---
Supervised learning needs labelled answers. **Reinforcement learning** needs only a reward signal: an agent acts in an environment, receives rewards, and learns which actions lead to more reward over time. The cleanest way to understand it is to build the smallest possible agent — a Q-table on a 4×4 grid — then see why real problems replace the table with a neural network. Both steps are in my Artificial Intelligence repo ([Q-learning](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/Q_Learning.ipynb), [DQN](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/DQN.ipynb)).

## Tabular Q-learning on a grid

The agent sits on one of 16 cells and can move left, right, up or down. Reaching cell 15 gives reward 1; everything else gives 0. The Q-table stores, for every state-action pair, the expected future reward of taking that action:

```python
import numpy as np

n_states, n_actions, goal_state = 16, 4, 15
Q = np.zeros((n_states, n_actions))
learning_rate, discount, epsilon = 0.8, 0.95, 0.2

for episode in range(1000):
    state = np.random.randint(n_states)
    while state != goal_state:
        if np.random.rand() < epsilon:          # explore
            action = np.random.randint(n_actions)
        else:                                   # exploit
            action = np.argmax(Q[state])
        next_state = step(state, action)        # grid movement
        reward = 1 if next_state == goal_state else 0
        Q[state, action] += learning_rate * (
            reward + discount * Q[next_state].max() - Q[state, action])
        state = next_state
```

Three hyperparameters run the show. The **learning rate** (α) decides how fast new experience overwrites old estimates. The **discount factor** (γ) values future reward: at 0.95, reward ten steps away is worth about 0.6 of immediate reward, which is why cells near the goal end up with the highest Q-values. **Epsilon-greedy exploration** (ε) takes a random action 20% of the time, because an agent that never explores never discovers the goal.

## Watch Q-learning learn the grid

Press Play and watch the Q-values grow: the agent starts knowing nothing, then the arrows slowly point toward the goal and away from the pit.

{{sim:qlearning}}

## Why tables break, and what DQN does

CartPole — balancing a pole on a cart — has a continuous state: cart position, velocity, pole angle, angular velocity. You cannot enumerate infinitely many states in a table. **Deep Q-Networks (DQN)** replace the table with a neural network that *approximates* Q-values:

```python
import gymnasium as gym
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

env = gym.make("CartPole-v1")
state_size = env.observation_space.shape[0]   # 4
action_size = env.action_space.n              # 2

model = Sequential([
    Dense(24, activation="relu", input_shape=(state_size,)),
    Dense(action_size, activation="linear"),
])
model.compile(optimizer="adam", loss="mse")
```

Training follows the same Bellman update as the table version — target = reward + γ · max Q(next state) — with epsilon decaying from 1.0 toward 0.01 so the agent explores early and exploits late. Production DQN adds two stabilizers worth knowing by name: **experience replay** (train on shuffled past transitions to break correlation) and a **target network** (a slowly-updated copy for computing targets). The notebook version is deliberately minimal; adding those two pieces is the natural next experiment.


![Diagram showing a Q-table grid-world path scaling up to a DQN neural network that approximates Q-values](/assets/figures/q-learning-dqn.svg)

*Figure: A Q-table stores exact values for a small grid, but it cannot scale to large state spaces. DQN replaces the table with a neural network that approximates Q-values.*

## The thread through this series

Notice the pattern across these posts: [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html) optimizes, [regularization](/posts/ridge-vs-lasso-regularization.html) restrains, [cross-validation](/posts/cross-validation-and-gridsearch.html) keeps evaluation honest, [DBSCAN](/posts/dbscan-vs-kmeans-clustering.html) finds structure without labels — and reinforcement learning closes the loop by learning from consequences. That is the arc of the [Artificial Intelligence learning path](https://github.com/hasan2733/artificial-intelligence), and of this blog.

## Worked example: one Q update

If `Q[state, action] = 0.2`, reward is `0`, the best next-state value is `0.9`, learning rate `0.8` and discount `0.95`, the target is `0 + 0.95*0.9 = 0.855`. The new value is `0.2 + 0.8*(0.855-0.2) = 0.724`. Value has propagated one step backward from the goal — repeated thousands of times, this fills the whole grid with a path to reward.
