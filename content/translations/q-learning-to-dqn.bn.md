---
title: "Q-Learning থেকে DQN: ট্রায়াল-অ্যান্ড-এররে এজেন্টের শেখা"
excerpt: "4x4 গ্রিডে Q-table দিয়ে reinforcement learning-এর মূল লুপ, তারপর বড় state space-এর জন্য neural network দিয়ে DQN।"
badge: "Reinforcement Learning"
---
Supervised learning-এ labelled উত্তর লাগে। **Reinforcement learning**-এ লাগে শুধু reward: এজেন্ট environment-এ কাজ করে, reward পায়, আর শেখে কোন কাজে দীর্ঘমেয়াদে বেশি reward আসে। সবচেয়ে ছোট এজেন্ট — 4×4 গ্রিডে Q-table — দিয়ে শুরু করে দেখা যাক কেন বাস্তব সমস্যায় table-এর বদলে neural network লাগে। দুটোই আমার রিপোতে আছে ([Q-learning](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/Q_Learning.ipynb), [DQN](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Reinforcement_Learning/DQN.ipynb))।

## গ্রিডে tabular Q-learning

এজেন্ট ১৬টি cell-এর একটিতে থাকে, চারদিকে নড়তে পারে। ১৫ নম্বর cell-এ পৌঁছালে reward 1, বাকি সব 0। Q-table প্রতিটি state-action জোড়ার প্রত্যাশিত ভবিষ্যৎ reward রাখে:

```python
Q[state, action] += learning_rate * (
    reward + discount * Q[next_state].max() - Q[state, action])
```

তিনটি hyperparameter: **learning rate** (α) নতুন অভিজ্ঞতা কত দ্রুত পুরোনোকে বদলাবে, **discount factor** (γ) ভবিষ্যৎ reward-এর মূল্য, আর **epsilon-greedy exploration** (ε) মাঝে মাঝে random action — explore না করলে এজেন্ট goal খুঁজেই পাবে না।

## DQN কেন

CartPole-এর state continuous — অসীম state table-এ রাখা যায় না। **Deep Q-Network** table-এর বদলে neural network দিয়ে Q-value অনুমান করে:

```python
model = Sequential([
    Dense(24, activation="relu", input_shape=(state_size,)),
    Dense(action_size, activation="linear"),
])
model.compile(optimizer="adam", loss="mse")
```

Training একই Bellman update, epsilon ধীরে ধীরে কমে। Production DQN-এ আরও দুটি stabilizer থাকে: **experience replay** ও **target network** — পরের পরীক্ষার জন্য এগুলোই স্বাভাবিক ধাপ।

## এই সিরিজের সূত্র

[Gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html) optimize করে, [regularization](/bn/posts/ridge-vs-lasso-regularization.html) সংযত রাখে, [cross-validation](/bn/posts/cross-validation-and-gridsearch.html) মূল্যায়ন সৎ রাখে, [DBSCAN](/bn/posts/dbscan-vs-kmeans-clustering.html) label ছাড়া গঠন খুঁজে পায় — আর reinforcement learning পরিণতি থেকে শিখে লুপটি সম্পূর্ণ করে।

## হাতে-কলমে উদাহরণ

`Q=0.2`, reward `0`, সেরা next value `0.9`, α `0.8`, γ `0.95` হলে target `0.855`, নতুন Q `0.724`। এভাবে value goal থেকে এক ধাপ পিছিয়ে ছড়ায়।
