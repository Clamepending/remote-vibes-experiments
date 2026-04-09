"""
Combined DQN Experiment: Backward-Chain Replay + Macro Actions
===============================================================
Two experiments on sparse-reward discrete environments:

Experiment 1: Backward-chain replay sampling
  - When we sample (s',a',s''), also include predecessor (s,a,s') in next batch
  - Test ratios: 0%, 25%, 50%, 75%

Experiment 2: Macro action abstraction
  - BPE and brute-force macro discovery from warmup trajectories
  - Decision criterion: add macro if (L-1)*P(workflow) > penalty
  - Test penalty thresholds: 0.0, 0.01, 0.05

Environments: FrozenLake 8x8 (deterministic), Taxi-v3
"""

import random, collections, itertools, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from http.server import HTTPServer, SimpleHTTPRequestHandler

# Critical: avoid PyTorch thread contention
torch.set_num_threads(1)

# ---------------------------------------------------------------------------
# Shared hyperparams
# ---------------------------------------------------------------------------
GAMMA = 0.99
LR = 1e-3
EPS_START = 1.0
EPS_END = 0.05
HIDDEN = 64  # smaller net = faster
BATCH_SIZE = 32
BUFFER_SIZE = 10_000
TRAIN_EVERY = 8
TARGET_UPDATE = 20
NUM_SEEDS = 3

ENVS = {
    "FrozenLake 8x8": {
        "make_kwargs": {"id": "FrozenLake-v1", "map_name": "8x8", "is_slippery": False},
        "num_episodes": 800,
        "eps_decay": 1500,
        "threshold": 0.5,
        "threshold_label": "50% success",
        "smooth_window": 50,
    },
    "Taxi-v3": {
        "make_kwargs": {"id": "Taxi-v3"},
        "num_episodes": 800,
        "eps_decay": 2000,
        "threshold": 6.0,
        "threshold_label": "avg reward > 6",
        "smooth_window": 50,
    },
}

# Backward-chain ratios
BC_RATIOS = [0.0, 0.25, 0.5, 0.75]

# Macro penalty thresholds
MACRO_PENALTIES = [0.0, 0.01, 0.05]

device = torch.device("cpu")

# ---------------------------------------------------------------------------
# Q-Network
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

# ---------------------------------------------------------------------------
# Replay Buffer with backward-chain support
# ---------------------------------------------------------------------------
Transition = collections.namedtuple("Transition", "s a r s_next done ep_id step_id")

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buf = [None] * capacity
        self.size = 0
        self.pos = 0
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

    def sample(self, batch_size, prev_indices=None, backward_ratio=0.0):
        n_back = int(batch_size * backward_ratio)
        n_rand = batch_size - n_back
        back_idx = []

        if n_back > 0 and prev_indices:
            cands = []
            for idx in prev_indices:
                if idx < 0 or idx >= self.capacity:
                    continue
                t = self.buf[idx]
                if t is None:
                    continue
                pk = (t.ep_id, t.step_id - 1)
                pi = self.index_map.get(pk)
                if pi is not None:
                    a = self.buf[pi]
                    if a is not None and a.ep_id == pk[0] and a.step_id == pk[1]:
                        cands.append(pi)
            if cands:
                back_idx = random.choices(cands, k=n_back)
            else:
                n_rand += n_back

        rand_idx = random.sample(range(self.size), min(n_rand, self.size))
        all_idx = back_idx + rand_idx
        transitions = [self.buf[i] for i in all_idx]
        # Safety filter
        filtered = [(t, i) for t, i in zip(transitions, all_idx) if t is not None]
        if not filtered:
            rand_idx = random.sample(range(self.size), min(batch_size, self.size))
            return [self.buf[i] for i in rand_idx], rand_idx
        ts, idxs = zip(*filtered)
        return list(ts), list(idxs)

    def __len__(self):
        return self.size

# ---------------------------------------------------------------------------
# Macro env wrapper
# ---------------------------------------------------------------------------
class MacroEnv:
    def __init__(self, env, macros):
        self.env = env
        self.macros = macros
        self.n_prim = env.action_space.n
        self.n_actions = self.n_prim + len(macros)
        self.obs_n = env.observation_space.n

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, action):
        if action < self.n_prim:
            return self.env.step(action)
        macro = self.macros[action - self.n_prim]
        total_r = 0
        for a in macro:
            obs, r, term, trunc, info = self.env.step(a)
            total_r += r
            if term or trunc:
                return obs, total_r, term, trunc, info
        return obs, total_r, term, trunc, info

    def close(self):
        self.env.close()

# ---------------------------------------------------------------------------
# Macro discovery
# ---------------------------------------------------------------------------
def collect_random_trajs(env_kwargs, n_eps, seed):
    env = gym.make(**env_kwargs)
    trajs = []
    for ep in range(n_eps):
        env.reset(seed=seed + ep)
        acts = []
        done = False
        while not done:
            a = env.action_space.sample()
            _, _, t, tr, _ = env.step(a)
            acts.append(a)
            done = t or tr
        trajs.append(acts)
    env.close()
    return trajs

def bpe_macros(trajs, n_merges, n_actions, max_len=4):
    seqs = [list(t) for t in trajs]
    macros = []
    tok_map = {a: (a,) for a in range(n_actions)}
    nid = n_actions
    for _ in range(n_merges):
        counts = collections.Counter()
        for s in seqs:
            for i in range(len(s)-1):
                counts[(s[i], s[i+1])] += 1
        if not counts:
            break
        (t1, t2), freq = counts.most_common(1)[0]
        if freq < 3:
            break
        nm = tok_map.get(t1, (t1,)) + tok_map.get(t2, (t2,))
        if len(nm) > max_len:
            continue
        tok_map[nid] = nm
        macros.append(nm)
        new_seqs = []
        for s in seqs:
            ns = []
            i = 0
            while i < len(s):
                if i < len(s)-1 and s[i] == t1 and s[i+1] == t2:
                    ns.append(nid)
                    i += 2
                else:
                    ns.append(s[i])
                    i += 1
            new_seqs.append(ns)
        seqs = new_seqs
        nid += 1
    return macros

def brute_force_macros(trajs, n_actions, max_len=3):
    counts = collections.Counter()
    total = sum(len(t) for t in trajs)
    for L in range(2, max_len+1):
        for t in trajs:
            for i in range(len(t)-L+1):
                counts[tuple(t[i:i+L])] += 1
    return [(ng, c/max(total,1), c) for ng, c in counts.items()]

def filter_macros(mwf, penalty):
    return [m for m, f, c in mwf if (len(m)-1)*f > penalty]

# ---------------------------------------------------------------------------
# DQN training
# ---------------------------------------------------------------------------
def one_hot(state, n):
    oh = np.zeros(n, dtype=np.float32)
    oh[state] = 1.0
    return oh

def train_dqn(env_kwargs, cfg, seed, backward_ratio=0.0, macros=None):
    base_env = gym.make(**env_kwargs)
    obs_n = base_env.observation_space.n
    if macros:
        env = MacroEnv(base_env, macros)
        act_n = env.n_actions
    else:
        env = base_env
        act_n = base_env.action_space.n

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    q = QNet(obs_n, act_n)
    qt = QNet(obs_n, act_n)
    qt.load_state_dict(q.state_dict())
    opt = optim.Adam(q.parameters(), lr=LR)
    buf = ReplayBuffer(BUFFER_SIZE)
    eps_decay = cfg["eps_decay"]
    prev_idx = []
    steps = 0
    rewards = []

    for ep in range(cfg["num_episodes"]):
        state, _ = env.reset(seed=seed + ep * 1000)
        s_enc = one_hot(state, obs_n)
        ep_r = 0
        done = False
        step = 0
        while not done:
            eps = EPS_END + (EPS_START - EPS_END) * np.exp(-steps / eps_decay)
            steps += 1
            if random.random() < eps:
                action = random.randrange(act_n)
            else:
                with torch.no_grad():
                    action = q(torch.FloatTensor(s_enc).unsqueeze(0)).argmax(1).item()

            ns, r, term, trunc, _ = env.step(action)
            done = term or trunc
            ns_enc = one_hot(ns, obs_n)
            buf.push(s_enc, action, r, ns_enc, float(done), ep, step)

            # Train
            if len(buf) >= BATCH_SIZE and steps % TRAIN_EVERY == 0:
                batch, idxs = buf.sample(BATCH_SIZE, prev_idx, backward_ratio)
                prev_idx = idxs
                s_b = torch.FloatTensor(np.array([t.s for t in batch]))
                a_b = torch.LongTensor([t.a for t in batch]).unsqueeze(1)
                r_b = torch.FloatTensor([t.r for t in batch]).unsqueeze(1)
                sn_b = torch.FloatTensor(np.array([t.s_next for t in batch]))
                d_b = torch.FloatTensor([t.done for t in batch]).unsqueeze(1)
                qv = q(s_b).gather(1, a_b)
                with torch.no_grad():
                    tgt = r_b + GAMMA * qt(sn_b).max(1, keepdim=True)[0] * (1 - d_b)
                loss = nn.MSELoss()(qv, tgt)
                opt.zero_grad()
                loss.backward()
                opt.step()

            s_enc = ns_enc
            ep_r += r
            step += 1

        if ep % TARGET_UPDATE == 0:
            qt.load_state_dict(q.state_dict())
        rewards.append(ep_r)

    env.close()
    return rewards

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def smooth(data, w):
    return np.convolve(data, np.ones(w)/w, mode="valid")

def main():
    # Results structure: env -> {"bc": {ratio: [curves]}, "macro": [(label, [curves])]}
    all_res = {}

    for env_name, cfg in ENVS.items():
        print(f"\n{'='*60}\n{env_name}\n{'='*60}", flush=True)
        env_kw = cfg["make_kwargs"]
        base = gym.make(**env_kw)
        n_act = base.action_space.n
        base.close()

        # Macro discovery
        print("Discovering macros...", flush=True)
        trajs = collect_random_trajs(env_kw, 200, seed=42)
        bpe_m = bpe_macros(trajs, 6, n_act)
        bf_mwf = brute_force_macros(trajs, n_act, 3)
        print(f"  BPE: {len(bpe_m)} macros: {bpe_m}")
        bf_sorted = sorted(bf_mwf, key=lambda x: (len(x[0])-1)*x[1], reverse=True)
        print(f"  BF: {len(bf_mwf)} candidates, top 5: {[(m, f'{f:.3f}') for m,f,c in bf_sorted[:5]]}")

        bc_results = {}
        macro_results = []

        # --- Backward-chain experiments ---
        for ratio in BC_RATIOS:
            curves = []
            for seed in range(NUM_SEEDS):
                t0 = time.time()
                r = train_dqn(env_kw, cfg, seed, backward_ratio=ratio)
                dt = time.time() - t0
                print(f"  BC {ratio:.0%} seed={seed}: {dt:.1f}s", flush=True)
                curves.append(r)
            bc_results[ratio] = curves

        # --- Macro experiments ---
        # Baseline already in bc_results[0.0]
        # BPE
        curves = []
        for seed in range(NUM_SEEDS):
            t0 = time.time()
            r = train_dqn(env_kw, cfg, seed, macros=bpe_m)
            dt = time.time() - t0
            print(f"  BPE ({len(bpe_m)}m) seed={seed}: {dt:.1f}s", flush=True)
            curves.append(r)
        macro_results.append((f"BPE ({len(bpe_m)}m)", curves))

        # Brute force with penalty thresholds
        for pen in MACRO_PENALTIES:
            kept = filter_macros(bf_mwf, pen)
            if len(kept) > 15:
                scored = sorted(kept, key=lambda m: (len(m)-1) *
                    next(f for mg, f, c in bf_mwf if mg == m), reverse=True)
                kept = scored[:15]
            label = f"BF p={pen} ({len(kept)}m)"
            curves = []
            for seed in range(NUM_SEEDS):
                t0 = time.time()
                r = train_dqn(env_kw, cfg, seed, macros=kept)
                dt = time.time() - t0
                print(f"  {label} seed={seed}: {dt:.1f}s", flush=True)
                curves.append(r)
            macro_results.append((label, curves))

        all_res[env_name] = {"bc": bc_results, "macro": macro_results, "cfg": cfg}

    # ======================== PLOTTING ========================
    n_envs = len(ENVS)
    fig, axes = plt.subplots(n_envs, 4, figsize=(28, 7 * n_envs))
    if n_envs == 1:
        axes = axes[np.newaxis, :]

    for row, (env_name, data) in enumerate(all_res.items()):
        cfg = data["cfg"]
        w = cfg["smooth_window"]
        thr = cfg["threshold"]

        # Col 0: BC reward curves
        ax = axes[row, 0]
        colors_bc = plt.cm.viridis(np.linspace(0, 1, len(BC_RATIOS)))
        for ratio, color in zip(BC_RATIOS, colors_bc):
            arr = np.array(data["bc"][ratio])
            m = smooth(arr.mean(0), w)
            s = smooth(arr.std(0), w)
            x = np.arange(len(m))
            ax.plot(x, m, label=f"{ratio:.0%} BC", color=color, lw=2)
            ax.fill_between(x, m-s, m+s, alpha=0.12, color=color)
        ax.set_title(f"{env_name}: Backward-Chain Replay")
        ax.set_xlabel("Episode"); ax.set_ylabel("Reward (smoothed)")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        # Col 1: BC convergence bars
        ax2 = axes[row, 1]
        bc_means, bc_stds = [], []
        for ratio in BC_RATIOS:
            eps_list = []
            for curve in data["bc"][ratio]:
                sm = smooth(np.array(curve), w)
                idx = np.where(sm >= thr)[0]
                eps_list.append((idx[0]+w) if len(idx) > 0 else cfg["num_episodes"])
            bc_means.append(np.mean(eps_list))
            bc_stds.append(np.std(eps_list))
        xp = np.arange(len(BC_RATIOS))
        ax2.bar(xp, bc_means, yerr=bc_stds, color=colors_bc, capsize=4, edgecolor="black", lw=0.5)
        ax2.set_xticks(xp); ax2.set_xticklabels([f"{r:.0%}" for r in BC_RATIOS])
        ax2.set_xlabel("BC Ratio"); ax2.set_ylabel(f"Eps to {cfg['threshold_label']}")
        ax2.set_title(f"{env_name}: BC Convergence"); ax2.grid(True, alpha=0.3, axis="y")

        # Col 2: Macro reward curves
        ax3 = axes[row, 2]
        all_macro = [("Baseline", data["bc"][0.0])] + data["macro"]
        colors_m = plt.cm.tab10(np.linspace(0, 1, min(len(all_macro), 10)))
        for i, (label, curves) in enumerate(all_macro):
            arr = np.array(curves)
            m = smooth(arr.mean(0), w)
            s = smooth(arr.std(0), w)
            x = np.arange(len(m))
            ax3.plot(x, m, label=label, color=colors_m[i], lw=2)
            ax3.fill_between(x, m-s, m+s, alpha=0.12, color=colors_m[i])
        ax3.set_title(f"{env_name}: Macro Actions")
        ax3.set_xlabel("Episode"); ax3.set_ylabel("Reward (smoothed)")
        ax3.legend(fontsize=6); ax3.grid(True, alpha=0.3)

        # Col 3: Macro convergence bars
        ax4 = axes[row, 3]
        m_labels, m_means, m_stds = [], [], []
        for label, curves in all_macro:
            eps_list = []
            for curve in curves:
                sm = smooth(np.array(curve), w)
                idx = np.where(sm >= thr)[0]
                eps_list.append((idx[0]+w) if len(idx) > 0 else cfg["num_episodes"])
            m_labels.append(label)
            m_means.append(np.mean(eps_list))
            m_stds.append(np.std(eps_list))
        xp = np.arange(len(m_labels))
        ax4.bar(xp, m_means, yerr=m_stds, color=colors_m[:len(m_labels)],
                capsize=4, edgecolor="black", lw=0.5)
        ax4.set_xticks(xp); ax4.set_xticklabels(m_labels, rotation=25, ha="right", fontsize=6)
        ax4.set_ylabel(f"Eps to {cfg['threshold_label']}")
        ax4.set_title(f"{env_name}: Macro Convergence"); ax4.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(base_dir, "combined_results.png")
    fig.savefig(img_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {img_path}")

    html = """<!DOCTYPE html>
<html>
<head><title>DQN Backward-Chain + Macro Actions</title></head>
<body style="margin:0;background:#1a1a2e;display:flex;flex-direction:column;align-items:center;padding:30px 0;">
<h1 style="color:#e0e0e0;font-family:sans-serif;">DQN: Backward-Chain Replay + Macro Actions</h1>
<p style="color:#aaa;font-family:sans-serif;max-width:900px;text-align:center;line-height:1.6;">
<b>Left pair:</b> Backward-chain replay ratios (0-75%) — does sampling predecessor transitions speed up Bellman backup propagation?<br>
<b>Right pair:</b> Macro actions via BPE and brute-force discovery — does compressing common action sequences into macros help?<br>
Decision criterion: add macro if (L-1) &times; P(workflow) &gt; penalty.<br>
Tested on FrozenLake 8&times;8 (sparse reward) and Taxi-v3. 3 seeds each.
</p>
<img src="combined_results.png" style="max-width:98%;border-radius:8px;box-shadow:0 4px 20px rgba(0,0,0,0.5);">
</body>
</html>"""

    with open(os.path.join(base_dir, "combined_index.html"), "w") as f:
        f.write(html)

    PORT = 8765
    os.chdir(base_dir)
    class H(SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path in ("/", ""):
                self.path = "/combined_index.html"
            return super().do_GET()

    srv = HTTPServer(("", PORT), H)
    print(f"\nhttp://localhost:{PORT}")
    print("Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()

if __name__ == "__main__":
    main()
