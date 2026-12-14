---
title: "From Q-Learning to DQN: How Agents Learn by Trial and Error"
date: 2026-12-11
updated: 2026-12-15
author: "Abid Hasan"
badge: "Reinforcement Learning"
category: "Machine Learning"
series: "Machine Learning"
excerpt: "MDPs, the Bellman equation, SARSA and Double Q on a 4x4 grid — then DQN replaces the Q-table with a neural network."
seo_title: "Q-Learning to DQN Explained: MDP, Bellman, SARSA — LearnWithAbid"
seo_description: "Reinforcement learning from scratch: MDPs, Bellman equation, Q-learning, SARSA, Expected SARSA, Double Q and DQN, with code."
tags: "Reinforcement Learning, Q-Learning, DQN, SARSA, Bellman Equation, Machine Learning"
cover: "/assets/images/q-learning-to-dqn-cover.webp"
cover_credit: "Image: LearnDataSci, CC BY-SA 4.0, via Wikimedia Commons (resized on a white background)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:Q-Learning_Matrix_Initialized_and_After_Training.png"
cover_license: "CC BY-SA 4.0"
cover_alt: "Q-learning matrix before and after training: a table of states and actions filling with learned Q-values"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "Q-Learning থেকে DQN: ট্রায়াল-অ্যান্ড-এররে এজেন্টের শেখা"
excerpt_bn: "MDP, Bellman, SARSA ও Double Q সহ 4x4 গ্রিডে Q-table, তারপর neural network দিয়ে DQN।"
---
Supervised learning needs labelled answers. **Reinforcement learning (RL)** needs only reward: an agent acts, receives rewards, and learns which actions pay off over time. Nobody tells it the correct move — it learns by trial and error, like learning a game by playing it badly first. We start with the smallest agent, a Q-table on a 4×4 grid, meet SARSA, Expected SARSA and Double Q-learning, and end with **Deep Q-Networks (DQN)**, where a neural network replaces the table. Runnable versions are in my Artificial Intelligence repo ([Q-learning](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/Q_Learning.ipynb), [DQN](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/DQN.ipynb)).

## Framing the problem: the Markov Decision Process

Almost every RL problem is a **Markov Decision Process (MDP)**: **states** (which grid cell; a pole's position and angle), **actions** (move left, right, up, down), **transitions** (where an action leads, possibly randomly — a slippery grid may slide you sideways), **rewards** (the environment's numbers, the only teaching signal), and the **discount factor** γ (0 to 1), how much a later reward is worth versus the same reward now.

*Markov* is the key assumption: next state and reward depend only on the current state and action, not history. If the state captures everything relevant — the full chess board, not the last move — no memory is needed. When it doesn't, enrich the state; hence Atari DQN agents see a stack of recent frames, not one.

The agent's behaviour is its **policy**; its goal is maximising the **return**, discounted future reward `r + γ·r' + γ²·r'' + …`. Discounting prefers sooner rewards and keeps returns finite in never-ending tasks. γ = 0 is short-sighted, γ near 1 plans far ahead; practical values are 0.9–0.99.

## Value functions and the Bellman equation

The **state-value** V(s) is the expected return from s under your policy; the **action-value** Q(s, a) is the expected return after first taking a. Q is the useful one: know it everywhere and acting is trivial — pick the highest-Q action. Learning Q is the whole game.

The engine is the **Bellman equation**: a state's value equals immediate reward plus discounted value of where you land next. For optimal Q, acting greedily thereafter:

```
Q*(s, a) = E[ r + γ · max_a' Q*(s', a') ]
```

The unknown appears on both sides — circular, but that circularity enables learning. If Q(s, a) disagrees with the right-hand side computed from other estimates, nudge it toward that target. Repeat across all state-action pairs and estimates converge to the true optimal values. Every algorithm below varies this one idea.

## Tabular Q-learning on a grid

The agent occupies one of 16 cells, moving in four directions. Cell 15 gives reward 1; elsewhere 0. The Q-table stores expected future reward per state-action pair:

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
        next_state = step(state, action)
        reward = 1 if next_state == goal_state else 0
        Q[state, action] += learning_rate * (
            reward + discount * Q[next_state].max() - Q[state, action])
        state = next_state
```

The bracket is the **temporal-difference (TD) error**: what happened — reward plus discounted best next value — minus the table's prediction. Three hyperparameters matter. **Learning rate** α: how fast new experience overwrites old estimates. **Discount factor** γ: at 0.95, reward ten steps away is worth ~0.6 of immediate reward, so Q-values peak near the goal and fade with distance. **Epsilon-greedy exploration** ε: random actions 20% of the time, because an agent that never explores never finds the goal — initially the table is all zeros and pure greed walks in circles.

**Worked example.** If `Q[state, action] = 0.2`, reward is `0`, the best next value is `0.9`, α is `0.8` and γ is `0.95`, the target is `0 + 0.95 × 0.9 = 0.855` and the new value is `0.2 + 0.8 × (0.855 − 0.2) = 0.724`. Value has propagated one step backward from the goal; repeated thousands of times, the grid fills with a gradient toward reward, and following the largest Q traces a shortest path. Try changing ε, γ and the goal yourself:

{{sim:qlearning}}

Exploration has a cost: fixed ε = 0.2 still blunders one step in five once the way is known, so training usually **decays ε** — explore early, exploit late.

## SARSA and Expected SARSA: on-policy or off?

Q-learning's target uses `max Q[next_state]`, the *best* next action, taken or not — learning about the greedy policy while behaving exploratorily: **off-policy**. **SARSA** (from State, Action, Reward, State, Action) is **on-policy**: its target uses the action *actually chosen next*. **Expected SARSA** instead averages over next actions, weighted by policy probabilities:

```
Q-learning:      target = r + γ · max_a' Q(s', a')
SARSA:           target = r + γ · Q(s', a')        # a' = action really taken next
Expected SARSA:  target = r + γ · Σ_a' π(a'|s') · Q(s', a')
```

This matters with a cliff: the shortest path hugs the edge, and one exploratory step means falling. Q-learning finds that risky path; SARSA keeps a safe distance and earns more while training. Neither is wrong — Q-learning asks "optimal if I act perfectly?", SARSA "optimal given how I actually behave?". Expected SARSA removes the luck of the sampled action, so updates are smoother and learning often faster. Under ε-greedy, the greedy action's weight is `1 − ε + ε/n_actions`, each other action `ε/n_actions`.

## Double Q-learning: fixing optimism

A flaw hides in that `max`: the maximum of noisy estimates preferentially picks lucky ones — **maximisation bias**. Values inflate and propagate backward. **Double Q-learning** keeps *two* tables, Q_A and Q_B: updating Q_A, let Q_A *choose* the best next action but Q_B *evaluate* it:

```
a* = argmax_a' Q_A(s', a')
target = r + γ · Q_B(s', a*)
```

The evaluator didn't choose, so a lucky overestimate can't inflate its own target. Tables alternate updates; the agent acts on their average. This trick returns as Double DQN.

## Why tables break, and what DQN does

CartPole's state is continuous: cart position, velocity, pole angle, angular velocity. Infinite states can't fill a table, and coarse discretisation explodes — 10 bins per dimension is already 10,000 states; Atari screens have more states than atoms in the universe. **DQN** replaces the table with a network that *approximates* Q-values, generalising to similar unseen states:

```python
import gymnasium as gym
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

env = gym.make("CartPole-v1")
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

model = Sequential([
    Dense(24, activation="relu", input_shape=(state_size,)),
    Dense(action_size, activation="linear"),
])
model.compile(optimizer="adam", loss="mse")
```

The network outputs one Q-value per action; training is the same Bellman update as a regression loss, ε decaying 1.0 → 0.01. [Backpropagation](/posts/backpropagation.html) and [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html) move the weights so predictions match Bellman targets.

Naively this is unstable: targets move with the weights, and consecutive samples are correlated. Production DQN adds **experience replay** (train on random minibatches of stored transitions, breaking correlation and reusing experience) and a **target network** (a slowly-updated copy computing targets, keeping goalposts still). Adding Double Q gives **Double DQN**. The notebook is deliberately minimal; replay plus target network is the next experiment.

![Diagram showing a Q-table grid-world path scaling up to a DQN neural network that approximates Q-values](/assets/images/q-learning-to-dqn-diagram.svg)

*Figure: Exact Q-tables don't scale; DQN approximates Q-values with a neural network.*

## Pitfalls, and the series thread

**Reward design is the real programming**: a loophole — spinning in circles to farm a shaping reward — will be exploited; you get what you reward, not what you meant. **Scale rewards sensibly** or TD errors explode (Atari DQN clipped rewards to their sign). **Watch Q-values**, not just score: inflating Q signals maximisation bias or divergence. **Average seeded runs** — RL is high-variance; one lucky run proves little, as with [cross-validation](/posts/cross-validation-and-gridsearch.html).

This threads through the Machine Learning series: [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html) optimises, [regularization](/posts/ridge-vs-lasso-regularization.html) restrains, [cross-validation](/posts/cross-validation-and-gridsearch.html) keeps evaluation honest, [DBSCAN](/posts/dbscan-vs-kmeans-clustering.html) finds structure without labels, [logistic regression](/posts/logistic-regression.html) and [backpropagation](/posts/backpropagation.html) build networks — RL closes the loop, learning from consequences: the arc of the [Artificial Intelligence learning path](https://github.com/hasan2733/artificial-intelligence) and this blog.

## FAQ

### What is the difference between Q-learning and SARSA?
Q-learning is off-policy: target uses the best next action (`max Q`), learning the optimal policy while exploring. SARSA is on-policy: target uses the action actually taken, exploration included — often safer near cliffs.

### What does the discount factor γ do?
It weights future versus immediate reward in `r + γ·r' + γ²·r'' + …`. γ = 0 is short-sighted; γ near 1 plans far ahead and keeps returns finite. Typical: 0.9–0.99.

### Why does Q-learning overestimate, and how does Double Q-learning help?
The `max` over noisy estimates selects lucky overestimates — maximisation bias. Double Q-learning's two tables split selecting from evaluating, so overestimates can't inflate their own target. Double DQN does this with networks.

### When should I use a table, and when DQN?
Table for few discrete states: exact, fast, debuggable. DQN for huge/continuous spaces, trading approximation error for generalisation.

### What are experience replay and a target network for?
Both stabilise DQN: replay shuffles past transitions to break correlation; a target network computes targets from a slowly-updated copy, so they don't shift every update.
