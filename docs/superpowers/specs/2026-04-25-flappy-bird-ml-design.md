# Flappy Bird ML — Design

## Overview

A learning project: build a Flappy Bird clone in Python and train a Deep Q-Network (DQN) agent from scratch with PyTorch to play it. The goal is end-to-end understanding of a small reinforcement-learning pipeline — every component is hand-written and readable.

## Goals & non-goals

### Goals

- Build a real, playable Flappy Bird clone — a human can play it with the spacebar.
- Implement DQN from scratch in PyTorch (~200 lines): replay buffer, target network, ε-greedy exploration, Bellman update.
- Train an agent that reliably passes 10+ pipes (mean score > 10 over 10 greedy evaluation episodes, sustained for 3 consecutive evaluations).
- Reproducible runs — same seed produces the same learning curve.

### Non-goals

- No comparison of algorithms or hyperparameter sweeps beyond what's needed to hit the success criterion.
- No TypeScript / browser implementation.
- No pixel-based observations or CNN.
- No use of RL libraries (stable-baselines3, CleanRL, Gymnasium, etc.). We build the equivalent ourselves.
- No TensorBoard / Weights & Biases — stdout CSV is sufficient.

## Architecture

### Modules

```
flappy_bird_ml/
├── game.py         # Pure game state + physics. No I/O.
├── renderer.py     # Pygame rendering. Takes a state, draws it.
├── env.py          # Gym-style RL wrapper around game.
├── agent.py        # DQN: network, replay buffer, learning step.
├── train.py        # Training orchestrator. Modes: headless, --watch, --play.
└── play.py         # Human plays with spacebar. No agent involved.
```

Plus `checkpoints/` for saved models and `requirements.txt`.

### Why this split

`game.py` has no I/O — pure functions on state. That makes it fast to run headless during training, easy to test, and forces a clean separation between game logic and rendering. `env.py` wraps the game in a Gymnasium-style interface so the agent never touches game internals — same pattern the real Gymnasium uses, so the habit transfers. The same `game.py` powers both human play (`play.py`) and AI training (`train.py`).

### Data flow per training step

1. `env.step(action)` calls `game.tick(action)` and returns `(next_obs, reward, done)`.
2. Agent stores `(obs, action, reward, next_obs, done)` in the replay buffer.
3. After buffer warmup, agent samples a batch and does one gradient update per environment step.
4. Every `TARGET_SYNC_STEPS` global steps, target network weights are copied from the online network.

## Game (`game.py`)

Standard Flappy Bird mechanics:

- **World:** 288×512 (classic dimensions). Constant horizontal scroll.
- **Bird:** point or small rect with `y` and `velocity_y`. Each tick: `velocity_y += GRAVITY`, `y += velocity_y`. Action `flap` sets `velocity_y = FLAP_IMPULSE` (negative, since up is `-y` in screen coords).
- **Pipes:** pairs of top/bottom rectangles with a fixed-size gap at a random y. Spawn every `PIPE_SPAWN_INTERVAL` ticks, scroll left at `SCROLL_SPEED`, despawn off-screen.
- **Death:** bird hits top, bottom, or any pipe → `done=True`.
- **Scoring:** +1 each time a pipe's x crosses the bird (passed through the gap).

**Determinism:** given a seed, the pipe sequence is fixed.

**Tunables** as constants at the top of the file: `GRAVITY`, `FLAP_IMPULSE`, `PIPE_GAP`, `PIPE_SPAWN_INTERVAL`, `SCROLL_SPEED`, `SCREEN_WIDTH`, `SCREEN_HEIGHT`, `BIRD_X`, `MAX_VELOCITY` (terminal velocity, used both to clamp falling speed and to normalize the observation). Expect to tune these to make the game "fair" for a learning agent — too hard and it can't bootstrap; too easy and there's nothing to learn.

**API:**

```python
class Game:
    def __init__(self, seed: int | None = None): ...
    def reset(self) -> State: ...
    def tick(self, action: int) -> tuple[State, bool]:  # (state, done)
    @property
    def score(self) -> int: ...
```

`State` is a small dataclass exposing everything the renderer and observation builder need: bird position/velocity, pipe list, score.

## Renderer (`renderer.py`)

Pygame draws a `State`. Pure function of state → screen. Used by `play.py` and the optional `--watch`/`--play` modes of `train.py`. **Not imported during headless training** — keeps the training loop free of pygame's overhead.

## Environment (`env.py`)

Gym-style wrapper:

```python
env = FlappyEnv(seed=42)
obs = env.reset()
next_obs, reward, done = env.step(action)
```

### Observation

5-element float vector, normalized to roughly [-1, 1]:

1. `bird_y / SCREEN_HEIGHT` — vertical position
2. `bird_velocity / MAX_VELOCITY` — vertical velocity
3. `(next_pipe_x - BIRD_X) / SCREEN_WIDTH` — horizontal distance to next pipe
4. `(next_pipe_gap_center_y - bird_y) / SCREEN_HEIGHT` — vertical offset to next pipe gap (negative = aim up)
5. `(next_next_pipe_gap_center_y - bird_y) / SCREEN_HEIGHT` — same, but one pipe further (lookahead)

If there is no "next-next" pipe yet, fill index 5 with `0.0`.

Five features is small on purpose — an MLP can learn this fast. Pixels would need a CNN and hours.

### Action space

Discrete, 2 actions: `0 = no-op`, `1 = flap`.

### Reward

- `+0.1` per tick alive — bootstrap signal so the agent gets reward before it can pass any pipes.
- `+1.0` per pipe passed — the real goal.
- `-1.0` on death — terminal penalty.

These are starting numbers. Reward shaping is the most finicky part of RL; tuning is expected.

### Episode termination

`done=True` on death. No time limit (an immortal agent would be a nice "problem" to have).

## Agent (`agent.py`)

### Network (PyTorch MLP)

```
Input: 5 features
  → Linear(5, 64) → ReLU
  → Linear(64, 64) → ReLU
  → Linear(64, 2)         # Q-values for [no-flap, flap]
```

Action selection: `argmax` over output (greedy) or random (exploration).

### Components

- **Replay buffer.** Deque of `(obs, action, reward, next_obs, done)` tuples, capacity 50,000. Sample uniformly at random. *Why:* breaks temporal correlation in the data — consecutive frames are nearly identical and would make SGD unstable.

- **Target network.** Second copy of the MLP, used for computing the Bellman target. Weights copied from the online net every `TARGET_SYNC_STEPS` (~1000). *Why:* if you bootstrap Q-values from a network that's changing every step, training oscillates or diverges.

- **ε-greedy exploration.** ε starts at 1.0 (fully random), decays linearly to 0.05 over the first 50,000 environment steps, stays at 0.05 thereafter. *Why:* the agent has to try actions to learn they're bad. Greedy-only from the start means it'll never discover that flapping helps.

- **Bellman update (loss):**
  ```
  target = reward + γ · max(Q_target(next_obs))    # zero second term if done
  loss   = MSE(Q_online(obs)[action], target)
  ```
  γ = 0.99 — future rewards matter almost as much as immediate.

- **Optimizer.** Adam, lr = 1e-3.

### Hyperparameters

A `@dataclass` at the top of `agent.py`:

| Name | Value |
|---|---|
| `BUFFER_SIZE` | 50,000 |
| `BATCH_SIZE` | 64 |
| `GAMMA` | 0.99 |
| `LEARNING_RATE` | 1e-3 |
| `EPSILON_START` | 1.0 |
| `EPSILON_END` | 0.05 |
| `EPSILON_DECAY_STEPS` | 50,000 |
| `TARGET_SYNC_STEPS` | 1,000 |
| `WARMUP_STEPS` | 1,000 |

## Training (`train.py`)

### Loop

```python
for episode in range(MAX_EPISODES):
    obs = env.reset()
    done = False
    while not done:
        action = agent.select_action(obs, epsilon)
        next_obs, reward, done = env.step(action)
        agent.buffer.push(obs, action, reward, next_obs, done)
        if len(agent.buffer) > WARMUP_STEPS:
            agent.learn()
        obs = next_obs
        global_step += 1
        if global_step % TARGET_SYNC_STEPS == 0:
            agent.sync_target()
    log_metrics(episode, env.score, episode_length, epsilon, avg_loss)
    if episode % CHECKPOINT_EVERY == 0:
        save_model(f"checkpoints/ep{episode}.pt")
    if episode % EVAL_EVERY == 0:
        run_eval_and_check_done()
```

### Modes (CLI flags)

- `python train.py` — headless training. Fast.
- `python train.py --watch` — renders training in real time. Slow but lets you *see* the agent get better. Use for the first few minutes to confirm something's happening.
- `python train.py --play checkpoints/latest.pt` — load a model and watch it play, no training. The "show it off" mode.

### Constants (top of `train.py`)

| Name | Value |
|---|---|
| `MAX_EPISODES` | 10,000 (a ceiling — eval criterion usually trips first) |
| `CHECKPOINT_EVERY` | 100 episodes |
| `EVAL_EVERY` | 50 episodes |
| `EVAL_EPISODES` | 10 (greedy episodes per evaluation) |
| `EVAL_SUCCESS_SCORE` | 10 (mean pipes-passed threshold) |
| `EVAL_SUCCESS_STREAK` | 3 (consecutive evals above threshold to declare done) |

### Logging

Per-episode stdout line, CSV-friendly:

```
episode,score,length,epsilon,avg_loss
```

Plotting later is 10 lines of matplotlib if wanted. Out of scope for MVP.

## Human play (`play.py`)

`python play.py` — play with the spacebar. Uses `game.py` + `renderer.py`. No agent involved. Confirms the game is real and fun before we worry about the AI.

## Evaluation & "done"

Every `EVAL_EVERY = 50` episodes:

1. Run 10 episodes with ε=0 (fully greedy).
2. Log mean and max score.

The project is **done** when the mean score exceeds 10 pipes over 3 consecutive evaluations. Expected to land somewhere between 500 and 5,000 episodes depending on hyperparameter luck.

## Reproducibility

Seed `random`, `numpy`, `torch`, and the `Game`. Two runs with the same seed should produce identical learning curves. Invaluable for debugging — if behavior changes, it's the code, not the dice.

## Project setup

- Python 3.11+
- Dependencies (in `requirements.txt`): `pygame`, `torch`, `numpy`.
- No GPU required. For a 5-input / 64-hidden MLP, CPU is faster than GPU because kernel-launch overhead dominates.

## Risks / things that will probably go wrong first

- **Reward shaping is too generous.** Agent learns to hover and never approaches pipes. Mitigation: reduce per-tick reward, increase pipe-pass reward.
- **ε decay too fast.** Agent commits to a bad early policy. Mitigation: extend `EPSILON_DECAY_STEPS`.
- **Game is too hard.** Even a perfect policy can't pass pipes (gap too small, gravity too strong). Mitigation: tune game constants; verify a human can play it comfortably first.
- **Loss diverges.** Usually means target net is syncing too often or learning rate is too high.

These are expected — debugging them is part of the learning.
