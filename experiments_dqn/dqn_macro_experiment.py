"""
DQN Macro Action Experiment
=============================
Test whether adding macro actions (compressed action sequences) speeds up
learning in discrete RL environments.

Two macro discovery methods:
  1. BPE (Byte Pair Encoding): iteratively merge the most common action bigrams
  2. Brute force: enumerate all action sequences up to length L, keep frequent ones

Decision criterion for keeping a macro:
  (L-1) * P(workflow) * P(correct_args) > complexity_penalty

In RL with discrete actions, P(correct_args)=1 (no continuous params), so:
  (L-1) * P(workflow) > penalty

We sweep the penalty threshold to find the best tradeoff.

Environments: FrozenLake-v1 8x8 (deterministic), Taxi-v3
"""

import random
import collections
import itertools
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
import time
import copy

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENVS = {
    "FrozenLake-v1 (8x8)": {
        "make_kwargs": {"id": "FrozenLake-v1", "map_name": "8x8", "is_slippery": False},
        "num_episodes": 1500,
        "threshold": 0.5,
        "threshold_label": "50% success",
        "smooth_window": 80,
        "warmup_episodes": 300,  # episodes of random play to discover macros
    },
    "Taxi-v3": {
        "make_kwargs": {"id": "Taxi-v3"},
        "num_episodes": 1500,
        "threshold": 6.0,
        "threshold_label": "avg reward > 6",
        "smooth_window": 80,
        "warmup_episodes": 300,
    },
}

NUM_SEEDS = 3
GAMMA = 0.99
LR = 1e-3
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 2000
BATCH_SIZE = 64
BUFFER_SIZE = 20_000
HIDDEN = 128
TRAIN_EVERY = 4
TARGET_UPDATE = 20

# Macro discovery params
MAX_MACRO_LEN = 4        # max primitive actions in a macro
BPE_MERGES = 8           # number of BPE merge operations
BRUTE_MAX_LEN = 3        # max length for brute force enumeration
# Penalty thresholds to sweep: (L-1)*P(workflow) > penalty
PENALTY_THRESHOLDS = [0.0, 0.01, 0.05, 0.1]

device = torch.device("cpu")


# ---------------------------------------------------------------------------
# Macro discovery
# ---------------------------------------------------------------------------
def collect_trajectories(env_kwargs, n_episodes, seed):
    """Collect action sequences from random policy."""
    env = gym.make(**env_kwargs)
    trajectories = []
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        actions = []
        done = False
        while not done:
            a = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(a)
            actions.append(a)
            done = terminated or truncated
        trajectories.append(actions)
    env.close()
    return trajectories


def compute_bigram_counts(sequences):
    """Count consecutive action pairs."""
    counts = collections.Counter()
    for seq in sequences:
        for i in range(len(seq) - 1):
            counts[(seq[i], seq[i + 1])] += 1
    return counts


def bpe_discover_macros(trajectories, n_merges, n_actions):
    """
    BPE-style macro discovery.
    Each merge creates a new 'token' representing an action sequence.
    Returns list of macros (each is a tuple of primitive actions).
    """
    # Work with lists of "tokens" — initially each token is a primitive action
    sequences = [list(t) for t in trajectories]
    macros = []
    next_id = n_actions  # new token IDs start after primitive actions

    # Map token -> primitive action sequence
    token_map = {a: (a,) for a in range(n_actions)}

    for merge_round in range(n_merges):
        counts = compute_bigram_counts(sequences)
        if not counts:
            break
        # Find most common bigram
        (t1, t2), freq = counts.most_common(1)[0]
        if freq < 3:  # minimum frequency
            break

        # Create new macro
        new_macro = token_map[t1] + token_map[t2]
        if len(new_macro) > MAX_MACRO_LEN:
            # Skip if too long, try next most common
            continue
        token_map[next_id] = new_macro
        macros.append(new_macro)

        # Replace all occurrences in sequences
        new_sequences = []
        for seq in sequences:
            new_seq = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == t1 and seq[i + 1] == t2:
                    new_seq.append(next_id)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            new_sequences.append(new_seq)
        sequences = new_sequences
        next_id += 1

    return macros


def brute_force_discover_macros(trajectories, n_actions, max_len):
    """
    Enumerate all action sequences up to max_len, count occurrences,
    return frequent ones.
    """
    # Count n-grams for each length
    ngram_counts = collections.Counter()
    total_steps = sum(len(t) for t in trajectories)

    for length in range(2, max_len + 1):
        for traj in trajectories:
            for i in range(len(traj) - length + 1):
                ngram = tuple(traj[i:i + length])
                ngram_counts[ngram] += 1

    # Return all n-grams with their frequencies
    macros_with_freq = []
    for ngram, count in ngram_counts.items():
        freq = count / max(total_steps, 1)
        macros_with_freq.append((ngram, freq, count))

    return macros_with_freq


def filter_macros_by_criterion(macros_with_freq, penalty_threshold):
    """
    Apply decision criterion: keep macro if (L-1) * P(workflow) > penalty
    In discrete RL, P(correct_args) = 1 (no continuous params).
    """
    kept = []
    for macro, freq, count in macros_with_freq:
        L = len(macro)
        benefit = (L - 1) * freq  # P(workflow) ≈ freq
        if benefit > penalty_threshold:
            kept.append(macro)
    return kept


# ---------------------------------------------------------------------------
# Macro Environment Wrapper
# ---------------------------------------------------------------------------
class MacroActionEnv:
    """Wraps a gym env to add macro actions to the action space."""

    def __init__(self, env, macros):
        self.env = env
        self.macros = macros  # list of tuples of primitive actions
        self.n_primitive = env.action_space.n
        self.n_actions = self.n_primitive + len(macros)
        self.obs_n = env.observation_space.n

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        """Execute action. If macro, execute full sequence."""
        if action < self.n_primitive:
            return self.env.step(action)
        else:
            macro_idx = action - self.n_primitive
            macro = self.macros[macro_idx]
            total_reward = 0
            obs = None
            terminated = False
            truncated = False
            info = {}
            for prim_a in macro:
                obs, reward, terminated, truncated, info = self.env.step(prim_a)
                total_reward += reward
                if terminated or truncated:
                    break
            return obs, total_reward, terminated, truncated, info

    def close(self):
        self.env.close()


# ---------------------------------------------------------------------------
# Q-Network & Replay Buffer (same as before)
# ---------------------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, act_dim),
        )

    def forward(self, x):
        return self.net(x)


Transition = collections.namedtuple("Transition", "s a r s_next done")


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = collections.deque(maxlen=capacity)

    def push(self, *args):
        self.buf.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.buf, batch_size)

    def __len__(self):
        return len(self.buf)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, obs_dim, act_dim, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.q = QNet(obs_dim, act_dim)
        self.q_target = QNet(obs_dim, act_dim)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = optim.Adam(self.q.parameters(), lr=LR)
        self.buffer = ReplayBuffer(BUFFER_SIZE)
        self.steps = 0

    def encode(self, state):
        oh = np.zeros(self.obs_dim, dtype=np.float32)
        oh[state] = 1.0
        return oh

    def select_action(self, state_enc):
        eps = EPS_END + (EPS_START - EPS_END) * np.exp(-self.steps / EPS_DECAY)
        self.steps += 1
        if random.random() < eps:
            return random.randrange(self.act_dim)
        with torch.no_grad():
            return self.q(torch.FloatTensor(state_enc).unsqueeze(0)).argmax(1).item()

    def train_step(self):
        if len(self.buffer) < BATCH_SIZE or self.steps % TRAIN_EVERY != 0:
            return
        batch = self.buffer.sample(BATCH_SIZE)
        s = torch.FloatTensor(np.array([t.s for t in batch]))
        a = torch.LongTensor([t.a for t in batch]).unsqueeze(1)
        r = torch.FloatTensor([t.r for t in batch]).unsqueeze(1)
        sn = torch.FloatTensor(np.array([t.s_next for t in batch]))
        d = torch.FloatTensor([t.done for t in batch]).unsqueeze(1)

        q_val = self.q(s).gather(1, a)
        with torch.no_grad():
            target = r + GAMMA * self.q_target(sn).max(1, keepdim=True)[0] * (1 - d)
        loss = nn.MSELoss()(q_val, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        self.q_target.load_state_dict(self.q.state_dict())


# ---------------------------------------------------------------------------
# Run one experiment
# ---------------------------------------------------------------------------
def run_experiment(env_kwargs, macros, cfg, seed):
    """Train DQN with optional macro actions."""
    base_env = gym.make(**env_kwargs)
    obs_n = base_env.observation_space.n
    if macros:
        env = MacroActionEnv(base_env, macros)
        act_dim = env.n_actions
    else:
        env = base_env
        act_dim = base_env.action_space.n

    agent = DQNAgent(obs_n, act_dim, seed)
    rewards = []

    for ep in range(cfg["num_episodes"]):
        if macros:
            state, _ = env.reset(seed=seed + ep * 1000)
        else:
            state, _ = env.reset(seed=seed + ep * 1000)
        state_enc = agent.encode(state)
        ep_reward = 0
        done = False
        while not done:
            action = agent.select_action(state_enc)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_enc = agent.encode(next_state)
            agent.buffer.push(state_enc, action, reward, next_enc, float(done))
            agent.train_step()
            state_enc = next_enc
            ep_reward += reward

        if ep % TARGET_UPDATE == 0:
            agent.update_target()
        rewards.append(ep_reward)

    env.close()
    return rewards


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def smooth(data, window):
    return np.convolve(data, np.ones(window) / window, mode="valid")


def main():
    all_results = {}  # env -> list of (label, curves)

    total_configs = 0
    for env_name, cfg in ENVS.items():
        # Configs: baseline + BPE + brute_force * penalty_thresholds
        # baseline=1, bpe=1, brute_force * penalties = len(PENALTY_THRESHOLDS)
        total_configs += (2 + len(PENALTY_THRESHOLDS)) * NUM_SEEDS

    run_idx = 0

    for env_name, cfg in ENVS.items():
        print(f"\n{'='*60}")
        print(f"Environment: {env_name}")
        print(f"{'='*60}")

        env_kwargs = cfg["make_kwargs"]
        base_env = gym.make(**env_kwargs)
        n_actions = base_env.action_space.n
        base_env.close()

        # Collect warmup trajectories for macro discovery
        print(f"Collecting {cfg['warmup_episodes']} warmup trajectories...", flush=True)
        warmup_trajs = collect_trajectories(env_kwargs, cfg["warmup_episodes"], seed=42)
        total_steps = sum(len(t) for t in warmup_trajs)
        print(f"  Total steps: {total_steps}")

        # === BPE macro discovery ===
        bpe_macros = bpe_discover_macros(warmup_trajs, BPE_MERGES, n_actions)
        print(f"\nBPE macros ({len(bpe_macros)}):")
        for m in bpe_macros:
            print(f"  {m}")

        # === Brute force macro discovery ===
        bf_macros_with_freq = brute_force_discover_macros(warmup_trajs, n_actions, BRUTE_MAX_LEN)
        print(f"\nBrute force: {len(bf_macros_with_freq)} candidate n-grams found")

        # Show top candidates
        bf_sorted = sorted(bf_macros_with_freq, key=lambda x: (len(x[0]) - 1) * x[1], reverse=True)
        print("Top 10 by (L-1)*freq:")
        for macro, freq, count in bf_sorted[:10]:
            benefit = (len(macro) - 1) * freq
            print(f"  {macro}  freq={freq:.4f}  count={count}  benefit={benefit:.4f}")

        results_for_env = []

        # --- Baseline (no macros) ---
        curves = []
        for seed in range(NUM_SEEDS):
            run_idx += 1
            print(f"\n[{run_idx}] {env_name} | baseline | seed={seed}", flush=True)
            t0 = time.time()
            r = run_experiment(env_kwargs, [], cfg, seed)
            print(f"    {time.time()-t0:.1f}s", flush=True)
            curves.append(r)
        results_for_env.append(("No macros (baseline)", curves))

        # --- BPE macros ---
        curves = []
        for seed in range(NUM_SEEDS):
            run_idx += 1
            print(f"\n[{run_idx}] {env_name} | BPE ({len(bpe_macros)} macros) | seed={seed}", flush=True)
            t0 = time.time()
            r = run_experiment(env_kwargs, bpe_macros, cfg, seed)
            print(f"    {time.time()-t0:.1f}s", flush=True)
            curves.append(r)
        results_for_env.append((f"BPE ({len(bpe_macros)} macros)", curves))

        # --- Brute force with different penalty thresholds ---
        for penalty in PENALTY_THRESHOLDS:
            kept = filter_macros_by_criterion(bf_macros_with_freq, penalty)
            # Cap at 20 macros to avoid explosion
            if len(kept) > 20:
                # Sort by benefit, keep top 20
                scored = [(m, (len(m)-1) * next(f for mg, f, c in bf_macros_with_freq if mg == m))
                          for m in kept]
                scored.sort(key=lambda x: x[1], reverse=True)
                kept = [m for m, _ in scored[:20]]

            label = f"BF penalty={penalty} ({len(kept)} macros)"
            curves = []
            for seed in range(NUM_SEEDS):
                run_idx += 1
                print(f"\n[{run_idx}] {env_name} | {label} | seed={seed}", flush=True)
                t0 = time.time()
                r = run_experiment(env_kwargs, kept, cfg, seed)
                print(f"    {time.time()-t0:.1f}s", flush=True)
                curves.append(r)
            results_for_env.append((label, curves))

        all_results[env_name] = (results_for_env, cfg)

    # --- Plotting ---
    n_envs = len(ENVS)
    fig, axes = plt.subplots(n_envs, 2, figsize=(18, 7 * n_envs))
    if n_envs == 1:
        axes = axes[np.newaxis, :]

    for row, (env_name, (results_for_env, cfg)) in enumerate(all_results.items()):
        window = cfg["smooth_window"]
        threshold = cfg["threshold"]
        n_configs = len(results_for_env)
        colors = plt.cm.tab10(np.linspace(0, 1, min(n_configs, 10)))

        # Left: reward curves
        ax = axes[row, 0]
        for i, (label, curves_list) in enumerate(results_for_env):
            arr = np.array(curves_list)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            sm_mean = smooth(mean, window)
            sm_std = smooth(std, window)
            x = np.arange(len(sm_mean))
            ax.plot(x, sm_mean, label=label, color=colors[i % len(colors)], linewidth=2)
            ax.fill_between(x, sm_mean - sm_std, sm_mean + sm_std, alpha=0.12, color=colors[i % len(colors)])

        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward (smoothed)")
        ax.set_title(f"{env_name}: Macro Action Effect")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, alpha=0.3)

        # Right: convergence speed
        ax2 = axes[row, 1]
        labels = []
        means_list = []
        stds_list = []
        for label, curves_list in results_for_env:
            eps_to_solve = []
            for curve in curves_list:
                sm = smooth(np.array(curve), window)
                solved = np.where(sm >= threshold)[0]
                eps_to_solve.append((solved[0] + window) if len(solved) > 0 else cfg["num_episodes"])
            labels.append(label)
            means_list.append(np.mean(eps_to_solve))
            stds_list.append(np.std(eps_to_solve))

        x_pos = np.arange(len(labels))
        bar_colors = [colors[i % len(colors)] for i in range(len(labels))]
        ax2.bar(x_pos, means_list, yerr=stds_list, color=bar_colors,
                capsize=4, edgecolor="black", linewidth=0.5)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax2.set_ylabel(f"Episodes to {cfg['threshold_label']}")
        ax2.set_title(f"{env_name}: Convergence Speed")
        ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    base = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base, "dqn_macro_results.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {out_path}")

    # --- HTML ---
    html = """<!DOCTYPE html>
<html>
<head><title>DQN Macro Action Experiment</title></head>
<body style="margin:0;background:#1a1a2e;display:flex;flex-direction:column;align-items:center;padding:30px 0;">
<h1 style="color:#e0e0e0;font-family:sans-serif;">DQN Macro Action Experiment</h1>
<p style="color:#aaa;font-family:sans-serif;max-width:800px;text-align:center;">
Decision criterion: add macro if (L-1) * P(workflow) > penalty.<br>
Macro discovery via BPE (common bigram merging) and brute force (n-gram enumeration).<br>
Tested on FrozenLake 8x8 and Taxi-v3 with different penalty thresholds.
</p>
<img src="dqn_macro_results.png" style="max-width:95%;border-radius:8px;box-shadow:0 4px 20px rgba(0,0,0,0.5);">
</body>
</html>"""

    html_path = os.path.join(base, "macro_index.html")
    with open(html_path, "w") as f:
        f.write(html)

    PORT = 8766
    os.chdir(base)

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/" or self.path == "":
                self.path = "/macro_index.html"
            return super().do_GET()

    server = HTTPServer(("", PORT), QuietHandler)
    print(f"\nServing at http://localhost:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
