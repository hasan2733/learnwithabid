---
title: "Q-Learning থেকে DQN: ট্রায়াল-অ্যান্ড-এররে এজেন্টের শেখা"
excerpt: "MDP, Bellman, SARSA ও Double Q সহ 4x4 গ্রিডে Q-table, তারপর neural network দিয়ে DQN।"
badge: "Reinforcement Learning"
category: "Machine Learning"
series: "Machine Learning"
---
Supervised learning-এ labelled উত্তর লাগে। **Reinforcement learning (RL)**-এ লাগে শুধু reward: এজেন্ট কাজ করে, reward পায়, শেখে কোন কাজ দীর্ঘমেয়াদে লাভজনক। কেউ সঠিক চাল বলে দেয় না — ভুল করতে করতেই শিখতে হয়, নতুন গেমের মতো। শুরু সবচেয়ে ছোট এজেন্টে, 4×4 গ্রিডে Q-table, তারপর SARSA, Expected SARSA ও Double Q-learning, শেষে **Deep Q-Network (DQN)**, যেখানে table-এর বদলে neural network। চালানো যায় এমন সংস্করণ আমার Artificial Intelligence রিপোতে আছে ([Q-learning](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/Q_Learning.ipynb), [DQN](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/DQN.ipynb))।

## সমস্যার কাঠামো: Markov Decision Process

প্রায় সব RL সমস্যাই **Markov Decision Process (MDP)**: **state** (গ্রিডের কোন cell; খুঁটির অবস্থান ও কোণ), **action** (চারদিকে যাওয়া), **transition** (action কোথায় নিয়ে যায়, কখনো এলোমেলোভাবে — পিচ্ছিল গ্রিডে পাশে স্লাইড হতে পারে), **reward** (environment-এর সংখ্যা, একমাত্র শিক্ষক), আর **discount factor** γ (0–1), পরে পাওয়া reward এখনকার তুলনায় কতটা মূল্যবান।

*Markov*-ই মূল অনুমান: পরের state ও reward শুধু বর্তমান state-action-এর ওপর নির্ভর করে, ইতিহাসের ওপর নয়। State সব প্রাসঙ্গিক তথ্য ধরলে — দাবায় পুরো বোর্ড, শেষ চাল নয় — স্মৃতি লাগে না। না ধরলে state সমৃদ্ধ করুন; তাই Atari DQN সাম্প্রতিক frame-এর স্তূপ দেখে।

এজেন্টের আচরণই **policy**; লক্ষ্য **return** সর্বোচ্চ করা — discounted ভবিষ্যৎ reward `r + γ·r' + γ²·r'' + …`। Discounting কাছের reward-কে প্রাধান্য দেয়, return সসীম রাখে। γ = 0 স্বল্পদৃষ্টি, γ 1-এর কাছে দূর পরিকল্পনা; বাস্তব মান 0.9–0.99।

## Value function আর Bellman equation

**State-value** V(s) হলো s থেকে policy মেনে প্রত্যাশিত return; **action-value** Q(s, a) হলো প্রথমে a নেওয়ার পর প্রত্যাশিত return। কাজেরটি Q: জানা থাকলে সবচেয়ে বড় Q-ওয়ালা action নিলেই হয়। Q শেখাই পুরো খেলা।

ইঞ্জিনটি **Bellman equation**: কোনো state-এর value সমান তাৎক্ষণিক reward যোগ যেখানে পৌঁছালে তার discounted value। Optimal Q-function-এর জন্য, পরের state থেকে greedy আচরণ ধরে নিলে:

```
Q*(s, a) = E[ r + γ · max_a' Q*(s', a') ]
```

অজানা রাশি দুই পাশেই — বৃত্তাকার, কিন্তু এটাই শেখা সম্ভব করে। Q(s, a) ডানপাশের হিসাবের সঙ্গে না মিললে target-এর দিকে ঠেলে দিন; সব জোড়ায় বারবার করলে অনুমান optimal value-তে পৌঁছায়। নিচের সব algorithm এই ধারণার রকমফের।

## গ্রিডে tabular Q-learning

এজেন্ট ১৬টি cell-এর একটিতে থাকে, চারদিকে নড়তে পারে। ১৫ নম্বর cell-এ পৌঁছালে reward 1, বাকি সব 0। Q-table প্রতিটি state-action জোড়ার প্রত্যাশিত ভবিষ্যৎ reward রাখে:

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

বন্ধনীর অংশটি **temporal-difference (TD) error**: যা সত্যিই ঘটল — reward যোগ discounted সেরা next value — বিয়োগ table-এর ভবিষ্যদ্বাণী। তিনটি hyperparameter খেলা চালায়। **Learning rate** α ঠিক করে নতুন অভিজ্ঞতা কত দ্রুত পুরোনো অনুমান বদলাবে। **Discount factor** γ ভবিষ্যৎ reward-এর মূল্য দেয়: 0.95 হলে দশ ধাপ দূরের reward তাৎক্ষণিকের প্রায় 0.6 গুণ, তাই goal-এর কাছের cell-এর Q-value সবচেয়ে বেশি, দূরত্বে মসৃণভাবে কমে। **Epsilon-greedy exploration** ε মানে 20% সময় random action, কারণ explore না করলে এজেন্ট goal খুঁজেই পাবে না — শুরুতে table পুরো শূন্য, খাঁটি greed গোল গোল ঘোরায়।

**হাতে-কলমে উদাহরণ।** `Q[state, action] = 0.2`, reward `0`, সেরা next value `0.9`, α `0.8`, γ `0.95` হলে target `0 + 0.95 × 0.9 = 0.855`, নতুন value `0.2 + 0.8 × (0.855 − 0.2) = 0.724`। Value goal থেকে এক ধাপ পিছিয়ে ছড়াল; হাজার হাজার বার এমন হলে গ্রিড ভরে ওঠে reward-এর দিকে নির্দেশ করা ঢালে, আর প্রতিটি cell-এ সবচেয়ে বড় Q অনুসরণ করলেই সবচেয়ে ছোট পথ। ε, γ আর goal-এর অবস্থান নিজে বদলে দেখুন:

{{sim:qlearning}}

Exploration-এর খরচ খেয়াল করুন: ε 0.2-তে স্থির থাকলে পথ জানার পরও এজেন্ট পাঁচ ধাপে এক ধাপ ভুল করে, তাই বাস্তব training-এ ε সাধারণত **ধীরে ধীরে কমানো** হয় — শুরুতে সাহসী exploration, শেষে আত্মবিশ্বাসী exploitation।

## SARSA ও Expected SARSA: on-policy নাকি off?

Q-learning-এর target ব্যবহার করে `max Q[next_state]` — *সেরা* পরের action, এজেন্ট তা নেবে কি না নির্বিশেষে। সে exploratory আচরণ করে greedy policy সম্পর্কে শেখে: এটি **off-policy**। তার ভাই **SARSA** — নাম এসেছে যে পঞ্চক (State, Action, Reward, State, Action) থেকে সে update করে — **on-policy**: target-এ থাকে *সত্যিই নেওয়া* পরের action, exploration সহ। **Expected SARSA** একটি action নমুনা না নিয়ে সব পরের action-এর ওপর policy-র সম্ভাবনা দিয়ে ওজন করে গড় নেয়:

```
Q-learning:      target = r + γ · max_a' Q(s', a')
SARSA:           target = r + γ · Q(s', a')        # a' = সত্যিই নেওয়া পরের action
Expected SARSA:  target = r + γ · Σ_a' π(a'|s') · Q(s', a')
```

খাদ (cliff) থাকলে পার্থক্য গুরুত্বপূর্ণ: ছোট পথ কিনারা ঘেঁষে, একটি exploratory ধাপেই পতন। Q-learning ঝুঁকিপূর্ণ পথই পায়; SARSA নিরাপদ দূরত্ব রেখে training-এ বেশি reward পায়। কোনোটাই ভুল নয় — Q-learning: "নিখুঁত খেললে optimal কী?", SARSA: "আমার প্রকৃত আচরণে optimal কী?"। Expected SARSA ভাগ্যের ব্যাপার দূর করে, update মসৃণ, শেখা প্রায়ই দ্রুত। ε-greedy-তে greedy action-এর ওজন `1 − ε + ε/n_actions`, বাকিদের `ε/n_actions`।

## Double Q-learning: অতিরিক্ত আশাবাদ ঠিক করা

ওই `max`-এ ত্রুটি লুকিয়ে: Q-value নয়েজযুক্ত অনুমান, আর তাদের maximum ভাগ্যবানগুলোকেই বেছে নেয়। ফল **maximisation bias** — value বাড়িয়ে অনুমান হয়, আর তা Bellman update বেয়ে পেছনে ছড়ায়। **Double Q-learning** *দুটি* table রাখে, Q_A আর Q_B। Q_A update-এ সেরা পরের action *বেছে নিতে* Q_A, কিন্তু *মূল্যায়নে* Q_B:

```
a* = argmax_a' Q_A(s', a')
target = r + γ · Q_B(s', a*)
```

মূল্যায়নকারী table বেছে নেয়নি বলে ভাগ্যবান বাড়তি অনুমান নিজের target ফোলাতে পারে না। Table দুটি পালা করে update হয়, এজেন্ট তাদের গড়ে আচরণ করে। কৌশলটি মনে রাখুন — neural network পরে এটি ফিরবে Double DQN নামে।

## Table কেন ভাঙে, আর DQN কী করে

CartPole — গাড়ির ওপর খুঁটি ভারসাম্যে রাখা — এর state continuous: গাড়ির অবস্থান, বেগ, খুঁটির কোণ, কৌণিক বেগ। অসীম state table-এ যায় না, মোটা ভাগেও বিস্ফোরণ: প্রতি মাত্রায় 10 ভাগ মানেই 10,000 state; Atari screen-এর সম্ভাব্য state মহাবিশ্বের পরমাণুর চেয়েও বেশি। **DQN** table-এর বদলে neural network বসায়, যা Q-value *অনুমান* করে — দেখা state থেকে একই রকম না-দেখা state-এ সাধারণীকরণ করে:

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

Network state নিয়ে প্রতি action-এর জন্য একটি Q-value দেয়। Training সেই একই Bellman update — target = reward + γ · max Q(next state) — regression loss আকারে, ε 1.0 থেকে 0.01-এর দিকে কমে। এখানেই ফিরে আসে [backpropagation](/bn/posts/backpropagation.html) আর [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html): Bellman target-এর সঙ্গে Q-ভবিষ্যদ্বাণী মেলাতে weight এভাবেই নড়ে।

সরলভাবে এটি অস্থিতিশীল: weight নড়লেই target নড়ে, পরপর নমুনা অত্যন্ত সম্পর্কযুক্ত। Production DQN-এ দুটি stabiliser থাকে। **Experience replay** অতীত transition জমিয়ে random minibatch-এ train করে — correlation ভাঙে, অভিজ্ঞতা পুনর্ব্যবহৃত হয়। **Target network** ধীরে update হওয়া কপি, শুধু target হিসাবে ব্যবহৃত, যাতে গোলপোস্ট কিছুক্ষণ স্থির থাকে। Double Q কৌশল যোগ করলে **Double DQN**, যা `max` থেকে পাওয়া বাড়তি অনুমান কমায়। Notebook-টি ইচ্ছে করেই ন্যূনতম; replay আর target network-ই স্বাভাবিক পরের পরীক্ষা।

![Diagram showing a Q-table grid-world path scaling up to a DQN neural network that approximates Q-values](/assets/images/q-learning-to-dqn-diagram.svg)

*চিত্র: সঠিক Q-table বড় state space-এ চলে না; DQN neural network দিয়ে Q-value অনুমান করে।*

## ফাঁদ, আর সিরিজের সূত্র

**Reward design-ই আসল programming**: ফাঁক দিলে — shaping reward কুড়োতে গোল গোল ঘোরা — এজেন্ট তার সুযোগ নেবেই, কারণ যা reward দেন তাই পান, যা ভেবেছিলেন তা নয়। **Reward-এর মাপ যুক্তিসংগত রাখুন**, নইলে TD error বিস্ফোরিত হয়ে training বিচ্যুত হয়; Atari DQN reward-কে চিহ্নে ছেঁটে দিত। শুধু score নয়, **Q-value দেখুন**: ক্রমাগত ফুলতে থাকা Q maximisation bias বা বিচ্যুত target-এর ছাপ। আর **seed করা একাধিক run-এর গড় নিন** — RL উচ্চ-variance, একটি ভাগ্যবান run তেমন কিছু প্রমাণ করে না; [cross-validation](/bn/posts/cross-validation-and-gridsearch.html)-এর সততার শিক্ষাই এখানে।

সেই শিক্ষাই এই Machine Learning সিরিজের সূত্র: [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html) optimize করে, [regularization](/bn/posts/ridge-vs-lasso-regularization.html) সংযত রাখে, [cross-validation](/bn/posts/cross-validation-and-gridsearch.html) মূল্যায়ন সৎ রাখে, [DBSCAN](/bn/posts/dbscan-vs-kmeans-clustering.html) label ছাড়া গঠন খুঁজে পায়, [logistic regression](/bn/posts/logistic-regression.html) আর [backpropagation](/bn/posts/backpropagation.html) network গড়ে — আর reinforcement learning পরিণতি থেকে শিখে লুপ সম্পূর্ণ করে, যা [Artificial Intelligence learning path](https://github.com/hasan2733/artificial-intelligence) ও এই ব্লগের বাঁক।

## সাধারণ প্রশ্ন (FAQ)

### Q-learning আর SARSA-র মধ্যে পার্থক্য কী?
Q-learning off-policy: target-এ সেরা সম্ভাব্য পরের action (`max Q`), তাই explore করতে করতেই optimal policy শেখে। SARSA on-policy: target-এ সত্যিই নেওয়া পরের action, exploration সহ, তাই প্রকৃত আচরণের value শেখে — খাদের মতো বিপদের কাছে প্রায়ই নিরাপদ।

### Discount factor γ কী করে?
Return `r + γ·r' + γ²·r'' + …`-এ ভবিষ্যৎ বনাম তাৎক্ষণিক reward-এর ওজন ঠিক করে। γ = 0 পুরোপুরি স্বল্পদৃষ্টি; γ 1-এর কাছাকাছি হলে দূর পরিকল্পনা। কখনো শেষ না হওয়া কাজে return সসীমও রাখে। সাধারণ মান 0.9 থেকে 0.99।

### Q-learning কেন বেশি অনুমান করে, Double Q-learning কীভাবে সাহায্য করে?
নয়েজযুক্ত অনুমানের `max` ভাগ্যবান বাড়তি অনুমান বেছে নেয়, target ফোলে — maximisation bias। Double Q-learning-এ দুটি table: একটি সেরা পরের action বেছে নেয়, অন্যটি মূল্যায়ন করে, তাই বাড়তি অনুমান নিজের target ফোলাতে পারে না। Double DQN একই কাজ network দিয়ে করে।

### কখন table, কখন DQN?
State কম ও discrete হলে table: সঠিক, দ্রুত, debug সহজ। State space বিশাল বা continuous হলে DQN; না-দেখা state-এ সাধারণীকরণের বিনিময়ে approximation error ও অস্থিতিশীলতা মেনে নিতে হয়।

### Experience replay আর target network কীসের জন্য?
দুটোই DQN স্থিতিশীল করে। Replay মেশানো অতীত transition-এ train করে পরপর নমুনার correlation ভাঙে; target network ধীরে update হওয়া কপি হিসেবে Bellman target হিসাব করে, যাতে প্রতি weight update-এ target না সরে।
