"""
DQN Backward-Chaining Replay Experiment
========================================
Hypothesis: If we sample (s', a', s'') for a training batch, also including
the predecessor transition (s, a, s') in the next batch should propagate
Bellman backups through the state chain faster, improving convergence speed.

We test multiple "backward-chain ratios" — the fraction of each batch that
consists of predecessor transitions from the previous batch's samples.
"""

import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from http.server import HTTPServer, SimpleHTTPRequestHandler
import os

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
ENV_NAME = "CartPole-v1"
NUM_SEEDS = 5
NUM_EPISODES = 300
BATCH_SIZE = 64
BUFFER_SIZE = 10_000
GAMMA = 0.99
LR = 1e-3
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 500  # steps
TARGET_UPDATE = 10  # episodes
HIDDEN = 128
TRAIN_EVERY = 4  # train every N env steps (standard DQN practice)

BACKWARD_RATIOS = [0.0, 0.25, 0.5, 0.75, 1.0]

device = torch.device("cpu")

# ---------------------------------------------------------------------------
# Q-Network
# ---------------------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, act_dim),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay Buffer with predecessor tracking
# ---------------------------------------------------------------------------
Transition = collections.namedtuple("Transition", "s a r s_next done ep_id step_id")


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buf = [None] * capacity
        self.size = 0
        self.pos = 0
        # Map (ep_id, step_id) -> circular buffer position
        self.index_map = {}

    def push(self, s, a, r, s_next, done, ep_id, step_id):
        old = self.buf[self.pos]
        if old is not None:
            self.index_map.pop((old.ep_id, old.step_id), None)
        t = Transition(s, a, r, s_next, done, ep_id, step_id)
        self.buf[self.pos] = t
        self.index_map[(ep_id, step_id)] = self.pos
        self.pos = (self.pos + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample_with_backward(self, batch_size, prev_sampled_indices, backward_ratio):
        n_backward = int(batch_size * backward_ratio)
        n_random = batch_size - n_backward

        backward_indices = []

        if n_backward > 0 and prev_sampled_indices:
            candidates = []
            for idx in prev_sampled_indices:
                if idx < 0 or idx >= self.capacity:
                    continue
                t = self.buf[idx]
                if t is None:
                    continue
                pred_key = (t.ep_id, t.step_id - 1)
                pred_idx = self.index_map.get(pred_key)
                if pred_idx is not None and self.buf[pred_idx] is not None:
                    # Verify the index_map entry is still correct
                    actual = self.buf[pred_idx]
                    if actual.ep_id == pred_key[0] and actual.step_id == pred_key[1]:
                        candidates.append(pred_idx)

            if candidates:
                backward_indices = random.choices(candidates, k=n_backward)
            else:
                n_random += n_backward

        # Random sampling — only from filled positions
        if self.size < self.capacity:
            valid = range(self.size)
        else:
            valid = range(self.capacity)
        random_indices = random.sample(valid, min(n_random, len(valid)))

        all_indices = backward_indices + random_indices
        all_transitions = [self.buf[i] for i in all_indices]
        # Filter out any None (shouldn't happen but safety)
        filtered = [(t, i) for t, i in zip(all_transitions, all_indices) if t is not None]
        if not filtered:
            # Fallback: pure random
            random_indices = random.sample(valid, min(batch_size, len(valid)))
            return [self.buf[i] for i in random_indices], random_indices
        all_transitions, all_indices = zip(*filtered)
        return list(all_transitions), list(all_indices)

    def __len__(self):
        return self.size


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, obs_dim, act_dim, backward_ratio, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.act_dim = act_dim
        self.backward_ratio = backward_ratio
        self.q = QNet(obs_dim, act_dim).to(device)
        self.q_target = QNet(obs_dim, act_dim).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = optim.Adam(self.q.parameters(), lr=LR)
        self.buffer = ReplayBuffer(BUFFER_SIZE)
        self.steps = 0
        self.prev_indices = []

    def select_action(self, state):
        eps = EPS_END + (EPS_START - EPS_END) * np.exp(-self.steps / EPS_DECAY)
        self.steps += 1
        if random.random() < eps:
            return random.randrange(self.act_dim)
        with torch.no_grad():
            return self.q(torch.FloatTensor(state).unsqueeze(0)).argmax(1).item()

    def train_step(self):
        if len(self.buffer) < BATCH_SIZE:
            return
        if self.steps % TRAIN_EVERY != 0:
            return

        transitions, indices = self.buffer.sample_with_backward(
            BATCH_SIZE, self.prev_indices, self.backward_ratio
        )
        self.prev_indices = indices

        s = torch.FloatTensor(np.array([t.s for t in transitions]))
        a = torch.LongTensor([t.a for t in transitions]).unsqueeze(1)
        r = torch.FloatTensor([t.r for t in transitions]).unsqueeze(1)
        s_next = torch.FloatTensor(np.array([t.s_next for t in transitions]))
        done = torch.FloatTensor([t.done for t in transitions]).unsqueeze(1)

        q_val = self.q(s).gather(1, a)
        with torch.no_grad():
            q_next = self.q_target(s_next).max(1, keepdim=True)[0]
            target = r + GAMMA * q_next * (1 - done)

        loss = nn.MSELoss()(q_val, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        self.q_target.load_state_dict(self.q.state_dict())


# ---------------------------------------------------------------------------
# Run one experiment
# ---------------------------------------------------------------------------
def run_experiment(backward_ratio, seed):
    env = gym.make(ENV_NAME)
    env.reset(seed=seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    agent = DQNAgent(obs_dim, act_dim, backward_ratio, seed)
    rewards = []

    for ep in range(NUM_EPISODES):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        step = 0
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.buffer.push(state, action, reward, next_state, float(done), ep, step)
            agent.train_step()
            state = next_state
            ep_reward += reward
            step += 1

        if ep % TARGET_UPDATE == 0:
            agent.update_target()
        rewards.append(ep_reward)

    env.close()
    return rewards


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def smooth(data, window=20):
    return np.convolve(data, np.ones(window) / window, mode="valid")


def main():
    results = {}

    total_runs = len(BACKWARD_RATIOS) * NUM_SEEDS
    run_idx = 0

    for ratio in BACKWARD_RATIOS:
        curves = []
        for seed in range(NUM_SEEDS):
            run_idx += 1
            print(f"[{run_idx}/{total_runs}] ratio={ratio:.0%}  seed={seed}", flush=True)
            rewards = run_experiment(ratio, seed)
            curves.append(rewards)
        results[ratio] = curves

    # --- Plotting ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(BACKWARD_RATIOS)))
    for ratio, color in zip(BACKWARD_RATIOS, colors):
        all_curves = np.array(results[ratio])
        mean = all_curves.mean(axis=0)
        std = all_curves.std(axis=0)
        sm_mean = smooth(mean)
        sm_std = smooth(std)
        x = np.arange(len(sm_mean))
        label = f"{ratio:.0%} backward"
        ax.plot(x, sm_mean, label=label, color=color, linewidth=2)
        ax.fill_between(x, sm_mean - sm_std, sm_mean + sm_std, alpha=0.15, color=color)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward (smoothed)")
    ax.set_title(f"DQN on {ENV_NAME}: Effect of Backward-Chain Replay Ratio")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    threshold = 195
    window = 20
    means_at_threshold = []
    stds_at_threshold = []
    for ratio in BACKWARD_RATIOS:
        episodes_to_solve = []
        for curve in results[ratio]:
            sm = smooth(np.array(curve), window)
            solved_idx = np.where(sm >= threshold)[0]
            if len(solved_idx) > 0:
                episodes_to_solve.append(solved_idx[0] + window)
            else:
                episodes_to_solve.append(NUM_EPISODES)
        means_at_threshold.append(np.mean(episodes_to_solve))
        stds_at_threshold.append(np.std(episodes_to_solve))

    x_pos = np.arange(len(BACKWARD_RATIOS))
    ax2.bar(x_pos, means_at_threshold, yerr=stds_at_threshold,
            color=colors, capsize=5, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{r:.0%}" for r in BACKWARD_RATIOS])
    ax2.set_xlabel("Backward-Chain Ratio")
    ax2.set_ylabel(f"Episodes to Reach {threshold} Reward (smoothed)")
    ax2.set_title("Convergence Speed vs. Backward-Chain Ratio")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dqn_backward_chain_results.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")

    # --- Serve on localhost ---
    html = f"""<!DOCTYPE html>
<html>
<head><title>DQN Backward-Chain Replay Experiment</title></head>
<body style="margin:0;background:#1a1a2e;display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh;">
<h1 style="color:#e0e0e0;font-family:sans-serif;">DQN Backward-Chain Replay Experiment</h1>
<p style="color:#aaa;font-family:sans-serif;max-width:800px;text-align:center;">
Hypothesis: including predecessor transitions (s,a,s') when (s',a',s'') was sampled
propagates Bellman backups faster. Ratios tested: {', '.join(f'{r:.0%}' for r in BACKWARD_RATIOS)}.
{NUM_SEEDS} seeds each, {NUM_EPISODES} episodes on {ENV_NAME}.
</p>
<img src="dqn_backward_chain_results.png" style="max-width:95%;border-radius:8px;box-shadow:0 4px 20px rgba(0,0,0,0.5);">
</body>
</html>"""

    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(html_path, "w") as f:
        f.write(html)

    PORT = 8765
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

    server = HTTPServer(("", PORT), QuietHandler)
    print(f"\nServing results at http://localhost:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
