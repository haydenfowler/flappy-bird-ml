# flappy-bird-ml

A learning project: a Flappy Bird clone in pygame, played by a Deep Q-Network agent written from scratch in PyTorch.

Every RL component — replay buffer, target network, ε-greedy exploration, Bellman update, training loop — is hand-written in roughly 200 lines. No `stable-baselines3`, no `Gymnasium`, no abstractions hiding the algorithm. The point is to understand the pipeline end to end, not to ship a state-of-the-art agent.

## Status

Early. Design spec lives at [`docs/superpowers/specs/2026-04-25-flappy-bird-ml-design.md`](docs/superpowers/specs/2026-04-25-flappy-bird-ml-design.md). Implementation hasn't started yet.

## What it will do

- `python play.py` — play the game yourself with the spacebar.
- `python train.py` — headless DQN training. Logs one CSV row per episode to stdout.
- `python train.py --watch` — same training, rendered in real time so you can watch the agent learn.
- `python train.py --play checkpoints/latest.pt` — load a trained model and watch it play.

## Approach in one paragraph

The agent observes a 5-element vector (bird y, bird velocity, distance to next pipe, vertical offset to next pipe gap, vertical offset to the *following* pipe gap). It picks one of two actions: flap or do nothing. A small MLP (5 → 64 → 64 → 2) predicts Q-values for each action; we train it with classic DQN — uniform replay buffer, periodically-synced target network, linear ε decay, Adam optimizer, MSE on the Bellman target. Done = mean score over 10 greedy evaluation episodes exceeds 10 pipes for 3 consecutive evaluations.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt    # pygame, torch, numpy
```

Python 3.11+. No GPU required — for a network this small, CPU is faster than GPU because of kernel-launch overhead.

## Why this exists

I'm using this project to learn reinforcement learning by building the full stack myself rather than calling `model.learn()` on a library. Flappy Bird is a good first RL problem: small state space, sparse reward shaped by clear physics, fast to train, and visually obvious when it works.
