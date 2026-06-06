"""
MountainCar Reinforcement Learning Lab - GUI Edition
=====================================================

A Tkinter desktop application that implements the four learning methods from
`RL_MountainCar_Step_by_Step_Student_Lab_UPDATED.ipynb` on a single
`MountainCar-v0` environment:

    1. Behavioural Cloning / Imitation Learning
    2. Q-Learning
    3. REINFORCE
    4. A2C / Actor-Critic

Features
--------
* Train any algorithm live from the GUI (runs in a background thread so the
  window never freezes).
* Watch the trained car drive up the hill in an embedded live animation.
* Reward / loss curves drawn with matplotlib inside the window.
* A final comparison tab with average-reward and success-rate bar charts.

Run with:  python mountaincar_gui.py
"""

import os
# Avoid the Windows "libiomp5md.dll already initialized" crash caused by NumPy
# (MKL) and PyTorch each linking their own OpenMP runtime. Must be set before
# torch is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random
import threading
import queue
import tkinter as tk
from tkinter import ttk

import numpy as np
import gymnasium as gym

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Torch is only needed for the neural-network methods (BC, REINFORCE, A2C).
# Q-Learning works without it, so we import lazily and degrade gracefully.
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    TORCH_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
if TORCH_AVAILABLE:
    torch.manual_seed(SEED)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = "cpu"


# --------------------------------------------------------------------------- #
# Helper functions (ported directly from the notebook)
# --------------------------------------------------------------------------- #
OBS_LOW = np.array([-1.2, -0.07], dtype=np.float32)
OBS_HIGH = np.array([0.6, 0.07], dtype=np.float32)


def make_env(render_mode=None):
    """Create MountainCar with the current Gymnasium API."""
    return gym.make("MountainCar-v0", render_mode=render_mode)


def scale_obs(obs):
    """Scale MountainCar observations to roughly [-1, 1] for neural networks."""
    obs = np.asarray(obs, dtype=np.float32)
    return 2.0 * (obs - OBS_LOW) / (OBS_HIGH - OBS_LOW) - 1.0


def shaped_reward(obs, reward, terminated=False):
    """Training-only reward shaping. Evaluation still uses the raw reward."""
    position, velocity = obs
    progress_bonus = 5.0 * (position + 0.5)
    speed_bonus = 50.0 * abs(velocity)
    goal_bonus = 100.0 if terminated else 0.0
    return reward + progress_bonus + speed_bonus + goal_bonus


def moving_average(values, window=20):
    values = np.asarray(values, dtype=np.float32)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def evaluate_agent(agent_function, episodes=20, start_seed=10_000):
    """Evaluate a policy using original rewards only."""
    test_env = make_env()
    rewards, steps, successes = [], [], []
    for ep in range(episodes):
        obs, info = test_env.reset(seed=start_seed + ep)
        total_reward, step_count = 0.0, 0
        while True:
            action = int(agent_function(obs))
            obs, reward, terminated, truncated, info = test_env.step(action)
            total_reward += reward
            step_count += 1
            if terminated or truncated:
                rewards.append(total_reward)
                steps.append(step_count)
                successes.append(bool(terminated))
                break
    test_env.close()
    return {
        "avg_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "avg_steps": float(np.mean(steps)),
        "rewards": rewards,
        "steps": steps,
        "successes": successes,
    }


# --------------------------------------------------------------------------- #
# Expert policy (for Behavioural Cloning)
# --------------------------------------------------------------------------- #
def expert_policy(obs):
    """Hand-coded teacher: push in the direction of velocity to build momentum."""
    position, velocity = obs
    return 2 if velocity >= 0 else 0


def collect_expert_data(episodes=120):
    env = make_env()
    env.action_space.seed(SEED)
    states, actions = [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=SEED + ep)
        while True:
            action = expert_policy(obs)
            states.append(scale_obs(obs))
            actions.append(action)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    env.close()
    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Neural networks (only defined when torch is available)
# --------------------------------------------------------------------------- #
if TORCH_AVAILABLE:

    class BehaviourCloningNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(2, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
                nn.Linear(64, 3),  # raw logits
            )

        def forward(self, x):
            return self.model(x)

    class PolicyNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(2, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
                nn.Linear(64, 3),  # logits
            )

        def forward(self, x):
            return self.model(x)

    class ActorCriticNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(2, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
            )
            self.actor = nn.Linear(64, 3)
            self.critic = nn.Linear(64, 1)

        def forward(self, x):
            features = self.shared(x)
            return self.actor(features), self.critic(features).squeeze(-1)


# --------------------------------------------------------------------------- #
# Trainers - each yields progress messages through a callback `log(...)` and
# returns a callable agent(obs) -> action plus training history for plotting.
# Each accepts a `should_stop()` predicate so the GUI can cancel a run.
# --------------------------------------------------------------------------- #
class Trainers:
    """Holds trained models/tables so they persist between Train and Evaluate."""

    def __init__(self):
        self.agents = {}        # name -> agent function
        self.histories = {}     # name -> dict of curves for plotting
        self.evals = {}         # name -> evaluation dict

    # ---- Behavioural Cloning ------------------------------------------- #
    def train_bc(self, epochs, lr, log, progress, should_stop):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for Behavioural Cloning.")
        log("Collecting expert demonstrations...")
        states, actions = collect_expert_data(episodes=120)
        log(f"Collected {len(states)} (state, action) pairs.")

        model = BehaviourCloningNet().to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        X = torch.tensor(states, dtype=torch.float32)
        y = torch.tensor(actions, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X, y), batch_size=256, shuffle=True,
            generator=torch.Generator().manual_seed(SEED),
        )

        losses = []
        for epoch in range(epochs):
            if should_stop():
                log("Training stopped by user.")
                break
            epoch_losses = []
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
            losses.append(float(np.mean(epoch_losses)))
            progress((epoch + 1) / epochs)
            if (epoch + 1) % max(1, epochs // 10) == 0:
                log(f"Epoch {epoch+1}/{epochs}  loss={losses[-1]:.4f}")

        def agent(obs):
            model.eval()
            with torch.no_grad():
                t = torch.tensor(scale_obs(obs), dtype=torch.float32,
                                 device=DEVICE).unsqueeze(0)
                return int(torch.argmax(model(t), dim=1).item())

        self.agents["Behavioural Cloning"] = agent
        self.histories["Behavioural Cloning"] = {"loss": losses}
        return agent

    # ---- Q-Learning ----------------------------------------------------- #
    def train_q(self, episodes, lr, log, progress, should_stop,
                bins=(20, 20), gamma=0.99):
        log("Setting up discretized Q-table...")
        n_actions = 3
        q_table = np.zeros(bins + (n_actions,), dtype=np.float32)

        def discretize(obs):
            ratios = (np.asarray(obs) - OBS_LOW) / (OBS_HIGH - OBS_LOW)
            idx = (ratios * np.array(bins)).astype(int)
            return tuple(np.clip(idx, 0, np.array(bins) - 1))

        env = make_env()
        env.action_space.seed(SEED)
        epsilon, eps_min, eps_decay = 1.0, 0.01, 0.995
        rewards_hist, success_hist = [], []

        for ep in range(episodes):
            if should_stop():
                log("Training stopped by user.")
                break
            obs, info = env.reset(seed=SEED + ep)
            state = discretize(obs)
            total_reward, terminated = 0.0, False
            while True:
                if random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    action = int(np.argmax(q_table[state]))
                next_obs, reward, terminated, truncated, info = env.step(action)
                train_r = shaped_reward(next_obs, reward, terminated)
                next_state = discretize(next_obs)
                best_next = np.max(q_table[next_state])
                td_target = train_r + (0.0 if (terminated or truncated)
                                       else gamma * best_next)
                q_table[state + (action,)] += lr * (
                    td_target - q_table[state + (action,)])
                state = next_state
                total_reward += reward
                if terminated or truncated:
                    break
            epsilon = max(eps_min, epsilon * eps_decay)
            rewards_hist.append(total_reward)
            success_hist.append(float(terminated))
            progress((ep + 1) / episodes)
            if (ep + 1) % max(1, episodes // 10) == 0:
                recent = np.mean(success_hist[-100:]) * 100
                log(f"Episode {ep+1}/{episodes}  "
                    f"avg_reward(100)={np.mean(rewards_hist[-100:]):.1f}  "
                    f"success(100)={recent:.0f}%  eps={epsilon:.2f}")
        env.close()

        def agent(obs):
            return int(np.argmax(q_table[discretize(obs)]))

        self.agents["Q-Learning"] = agent
        self.histories["Q-Learning"] = {"reward": rewards_hist}
        return agent

    # ---- REINFORCE ------------------------------------------------------ #
    def train_reinforce(self, episodes, lr, log, progress, should_stop,
                        gamma=0.99):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for REINFORCE.")
        model = PolicyNetwork().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        env = make_env()
        env.action_space.seed(SEED)
        rewards_hist, success_hist = [], []

        for ep in range(episodes):
            if should_stop():
                log("Training stopped by user.")
                break
            obs, info = env.reset(seed=SEED + ep)
            log_probs, rewards_shaped = [], []
            total_reward, terminated = 0.0, False
            while True:
                t = torch.tensor(scale_obs(obs), dtype=torch.float32,
                                 device=DEVICE).unsqueeze(0)
                dist = Categorical(logits=model(t))
                action = dist.sample()
                next_obs, reward, terminated, truncated, info = env.step(
                    action.item())
                log_probs.append(dist.log_prob(action))
                rewards_shaped.append(shaped_reward(next_obs, reward, terminated))
                total_reward += reward
                obs = next_obs
                if terminated or truncated:
                    break

            # Discounted returns
            returns, G = [], 0.0
            for r in reversed(rewards_shaped):
                G = r + gamma * G
                returns.insert(0, G)
            returns = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
            if len(returns) > 1:
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            loss = torch.stack([-lp * G for lp, G in zip(log_probs, returns)]).sum()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            rewards_hist.append(total_reward)
            success_hist.append(float(terminated))
            progress((ep + 1) / episodes)
            if (ep + 1) % max(1, episodes // 10) == 0:
                recent = np.mean(success_hist[-100:]) * 100
                log(f"Episode {ep+1}/{episodes}  "
                    f"avg_reward(100)={np.mean(rewards_hist[-100:]):.1f}  "
                    f"success(100)={recent:.0f}%")
        env.close()

        def agent(obs):
            model.eval()
            with torch.no_grad():
                t = torch.tensor(scale_obs(obs), dtype=torch.float32,
                                 device=DEVICE).unsqueeze(0)
                return int(torch.argmax(model(t), dim=1).item())

        self.agents["REINFORCE"] = agent
        self.histories["REINFORCE"] = {"reward": rewards_hist}
        return agent

    # ---- A2C / Actor-Critic -------------------------------------------- #
    def train_a2c(self, episodes, lr, log, progress, should_stop, gamma=0.99):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for A2C.")
        model = ActorCriticNetwork().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        env = make_env()
        env.action_space.seed(SEED)
        rewards_hist, success_hist = [], []

        for ep in range(episodes):
            if should_stop():
                log("Training stopped by user.")
                break
            obs, info = env.reset(seed=SEED + ep)
            total_reward, terminated = 0.0, False
            while True:
                t = torch.tensor(scale_obs(obs), dtype=torch.float32,
                                 device=DEVICE).unsqueeze(0)
                logits, value = model(t)
                dist = Categorical(logits=logits)
                action = dist.sample()
                next_obs, reward, terminated, truncated, info = env.step(
                    action.item())
                train_r = shaped_reward(next_obs, reward, terminated)
                done = terminated or truncated

                nt = torch.tensor(scale_obs(next_obs), dtype=torch.float32,
                                  device=DEVICE).unsqueeze(0)
                with torch.no_grad():
                    _, next_value = model(nt)
                    bootstrap = 0.0 if done else gamma * next_value.item()
                    target = torch.tensor([train_r + bootstrap],
                                          dtype=torch.float32, device=DEVICE)
                advantage = target - value
                actor_loss = -dist.log_prob(action) * advantage.detach()
                critic_loss = advantage.pow(2)
                entropy_loss = -0.01 * dist.entropy()
                loss = (actor_loss + 0.5 * critic_loss + entropy_loss).mean()

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_reward += reward
                obs = next_obs
                if done:
                    break

            rewards_hist.append(total_reward)
            success_hist.append(float(terminated))
            progress((ep + 1) / episodes)
            if (ep + 1) % max(1, episodes // 10) == 0:
                recent = np.mean(success_hist[-100:]) * 100
                log(f"Episode {ep+1}/{episodes}  "
                    f"avg_reward(100)={np.mean(rewards_hist[-100:]):.1f}  "
                    f"success(100)={recent:.0f}%")
        env.close()

        def agent(obs):
            model.eval()
            with torch.no_grad():
                t = torch.tensor(scale_obs(obs), dtype=torch.float32,
                                 device=DEVICE).unsqueeze(0)
                logits, _ = model(t)
                return int(torch.argmax(logits, dim=1).item())

        self.agents["A2C"] = agent
        self.histories["A2C"] = {"reward": rewards_hist}
        return agent


# --------------------------------------------------------------------------- #
# GUI Application
# --------------------------------------------------------------------------- #
ALGORITHMS = ["Behavioural Cloning", "Q-Learning", "REINFORCE", "A2C"]

DEFAULT_EPISODES = {
    "Behavioural Cloning": 150,   # epochs
    "Q-Learning": 3000,
    "REINFORCE": 600,
    "A2C": 800,
}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MountainCar RL Lab — GUI Edition")
        self.geometry("1180x720")
        self.minsize(1000, 640)

        self.trainers = Trainers()
        self.msg_queue = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self.anim_running = False

        self._build_widgets()
        self.after(80, self._drain_queue)

    # ----- layout ------------------------------------------------------- #
    def _build_widgets(self):
        # Top control bar
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Algorithm:").pack(side=tk.LEFT)
        self.algo_var = tk.StringVar(value=ALGORITHMS[1])
        algo_box = ttk.Combobox(top, textvariable=self.algo_var,
                                values=ALGORITHMS, state="readonly", width=20)
        algo_box.pack(side=tk.LEFT, padx=(4, 12))
        algo_box.bind("<<ComboboxSelected>>", self._on_algo_change)

        ttk.Label(top, text="Episodes/Epochs:").pack(side=tk.LEFT)
        self.episodes_var = tk.StringVar(value=str(DEFAULT_EPISODES[ALGORITHMS[1]]))
        ttk.Entry(top, textvariable=self.episodes_var, width=8).pack(
            side=tk.LEFT, padx=(4, 12))

        ttk.Label(top, text="Learning rate:").pack(side=tk.LEFT)
        self.lr_var = tk.StringVar(value="0.1")
        ttk.Entry(top, textvariable=self.lr_var, width=8).pack(
            side=tk.LEFT, padx=(4, 12))

        self.train_btn = ttk.Button(top, text="Train", command=self.on_train)
        self.train_btn.pack(side=tk.LEFT, padx=2)
        self.eval_btn = ttk.Button(top, text="Evaluate", command=self.on_evaluate)
        self.eval_btn.pack(side=tk.LEFT, padx=2)
        self.anim_btn = ttk.Button(top, text="Watch Car", command=self.on_animate)
        self.anim_btn.pack(side=tk.LEFT, padx=2)
        self.stop_btn = ttk.Button(top, text="Stop", command=self.on_stop,
                                   state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=2)

        # Progress bar
        self.progress = ttk.Progressbar(self, mode="determinate", maximum=1.0)
        self.progress.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(0, 4))

        # Notebook with tabs
        self.nb = ttk.Notebook(self)
        self.nb.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        self._build_train_tab()
        self._build_anim_tab()
        self._build_compare_tab()

        # Status bar
        self.status_var = tk.StringVar(value=self._initial_status())
        ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor=tk.W, padding=4).pack(side=tk.BOTTOM, fill=tk.X)

    def _initial_status(self):
        backend = f"torch {torch.__version__}" if TORCH_AVAILABLE else \
                  "PyTorch NOT installed (only Q-Learning available)"
        return f"Ready · device={DEVICE} · {backend}"

    def _build_train_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Training")

        # Left: log; Right: plot
        left = ttk.Frame(tab)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        ttk.Label(left, text="Log").pack(anchor=tk.W)
        self.log_text = tk.Text(left, width=46, height=30, wrap=tk.WORD,
                                font=("Consolas", 9))
        self.log_text.pack(side=tk.LEFT, fill=tk.Y)
        sb = ttk.Scrollbar(left, command=self.log_text.yview)
        sb.pack(side=tk.LEFT, fill=tk.Y)
        self.log_text["yscrollcommand"] = sb.set

        right = ttk.Frame(tab)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.train_fig = Figure(figsize=(6, 4.5), dpi=100)
        self.train_ax = self.train_fig.add_subplot(111)
        self.train_ax.set_title("Train an algorithm to see its curve")
        self.train_ax.grid(True)
        self.train_canvas = FigureCanvasTkAgg(self.train_fig, master=right)
        self.train_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_anim_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Watch Car")
        self.anim_fig = Figure(figsize=(6, 4.5), dpi=100)
        self.anim_ax = self.anim_fig.add_subplot(111)
        self.anim_ax.axis("off")
        self.anim_ax.set_title("Press 'Watch Car' to animate the trained agent")
        self.anim_canvas = FigureCanvasTkAgg(self.anim_fig, master=tab)
        self.anim_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.anim_im = None

    def _build_compare_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Comparison")
        bar = ttk.Frame(tab)
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="Refresh comparison",
                   command=self.refresh_comparison).pack(side=tk.LEFT, pady=4)
        self.cmp_fig = Figure(figsize=(8, 4.5), dpi=100)
        self.cmp_ax1 = self.cmp_fig.add_subplot(121)
        self.cmp_ax2 = self.cmp_fig.add_subplot(122)
        self.cmp_canvas = FigureCanvasTkAgg(self.cmp_fig, master=tab)
        self.cmp_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ----- helpers ------------------------------------------------------ #
    def _on_algo_change(self, _event=None):
        algo = self.algo_var.get()
        self.episodes_var.set(str(DEFAULT_EPISODES[algo]))
        # Sensible default learning rate per method
        self.lr_var.set("0.1" if algo == "Q-Learning" else "0.001")

    def log(self, text):
        self.msg_queue.put(("log", text))

    def set_progress(self, frac):
        self.msg_queue.put(("progress", frac))

    def set_status(self, text):
        self.msg_queue.put(("status", text))

    def _drain_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self.log_text.insert(tk.END, payload + "\n")
                    self.log_text.see(tk.END)
                elif kind == "progress":
                    self.progress["value"] = payload
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "plot_train":
                    self._draw_train_plot(payload)
                elif kind == "done":
                    self._on_worker_done(payload)
                elif kind == "frame":
                    self._show_frame(payload)
        except queue.Empty:
            pass
        self.after(80, self._drain_queue)

    def _busy(self, busy):
        state = tk.DISABLED if busy else tk.NORMAL
        for b in (self.train_btn, self.eval_btn, self.anim_btn):
            b["state"] = state
        self.stop_btn["state"] = tk.NORMAL if busy else tk.DISABLED

    # ----- actions ------------------------------------------------------ #
    def on_train(self):
        if self.worker and self.worker.is_alive():
            return
        algo = self.algo_var.get()
        try:
            episodes = int(self.episodes_var.get())
            lr = float(self.lr_var.get())
        except ValueError:
            self.set_status("Invalid episodes or learning rate.")
            return
        if not TORCH_AVAILABLE and algo != "Q-Learning":
            self.set_status(f"{algo} needs PyTorch. Install it or use Q-Learning.")
            return

        self.stop_flag.clear()
        self._busy(True)
        self.log_text.delete("1.0", tk.END)
        self.log(f"=== Training {algo} ===")
        self.set_status(f"Training {algo}...")

        def run():
            try:
                kwargs = dict(
                    log=self.log,
                    progress=self.set_progress,
                    should_stop=self.stop_flag.is_set,
                    lr=lr,
                )
                if algo == "Behavioural Cloning":
                    self.trainers.train_bc(epochs=episodes, **kwargs)
                elif algo == "Q-Learning":
                    self.trainers.train_q(episodes=episodes, **kwargs)
                elif algo == "REINFORCE":
                    self.trainers.train_reinforce(episodes=episodes, **kwargs)
                elif algo == "A2C":
                    self.trainers.train_a2c(episodes=episodes, **kwargs)
                self.msg_queue.put(("plot_train", algo))
                self.log(f"Training of {algo} complete.")
                self.msg_queue.put(("done", ("train", algo)))
            except Exception as exc:  # surface errors to the GUI
                self.log(f"ERROR: {exc}")
                self.msg_queue.put(("done", ("error", str(exc))))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def on_evaluate(self):
        if self.worker and self.worker.is_alive():
            return
        algo = self.algo_var.get()
        agent = self.trainers.agents.get(algo)
        if agent is None:
            self.set_status(f"Train {algo} first, then evaluate.")
            return
        self._busy(True)
        self.set_status(f"Evaluating {algo} over 20 episodes...")
        self.log(f"--- Evaluating {algo} ---")

        def run():
            try:
                ev = evaluate_agent(agent, episodes=20)
                self.trainers.evals[algo] = ev
                self.log(f"{algo} avg reward : {ev['avg_reward']:.2f}")
                self.log(f"{algo} success    : {ev['success_rate']*100:.1f}%")
                self.log(f"{algo} avg steps   : {ev['avg_steps']:.1f}")
                self.msg_queue.put(("done", ("eval", algo)))
            except Exception as exc:
                self.log(f"ERROR: {exc}")
                self.msg_queue.put(("done", ("error", str(exc))))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def on_animate(self):
        if self.anim_running:
            return
        algo = self.algo_var.get()
        agent = self.trainers.agents.get(algo)
        if agent is None:
            self.set_status(f"Train {algo} first to watch it drive.")
            return
        self.nb.select(1)  # switch to Watch Car tab
        self.anim_running = True
        self._busy(True)
        self.set_status(f"Animating {algo}...")

        def run():
            env = make_env(render_mode="rgb_array")
            obs, info = env.reset(seed=20_240)
            steps = 0
            try:
                while self.anim_running and steps < 200:
                    frame = env.render()
                    self.msg_queue.put(("frame", frame))
                    action = int(agent(obs))
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    threading.Event().wait(0.02)
                    if terminated or truncated:
                        self.log(f"Episode finished in {steps} steps "
                                 f"({'reached flag' if terminated else 'time limit'}).")
                        break
            finally:
                env.close()
                self.anim_running = False
                self.msg_queue.put(("done", ("anim", algo)))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def on_stop(self):
        self.stop_flag.set()
        self.anim_running = False
        self.set_status("Stopping...")

    # ----- rendering ---------------------------------------------------- #
    def _show_frame(self, frame):
        if self.anim_im is None:
            self.anim_ax.clear()
            self.anim_ax.axis("off")
            self.anim_im = self.anim_ax.imshow(frame)
        else:
            self.anim_im.set_data(frame)
        self.anim_canvas.draw_idle()

    def _draw_train_plot(self, algo):
        hist = self.trainers.histories.get(algo, {})
        self.train_ax.clear()
        self.train_ax.grid(True)
        if "reward" in hist:
            rewards = hist["reward"]
            self.train_ax.plot(rewards, color="#9ecae1", label="Episode reward")
            if len(rewards) >= 20:
                ma = moving_average(rewards, 20)
                self.train_ax.plot(range(19, len(rewards)), ma,
                                   color="#08519c", label="20-ep moving avg")
            self.train_ax.set_xlabel("Episode")
            self.train_ax.set_ylabel("Original reward")
            self.train_ax.set_title(f"{algo} — training rewards")
            self.train_ax.legend()
        elif "loss" in hist:
            self.train_ax.plot(hist["loss"], color="#08519c")
            self.train_ax.set_xlabel("Epoch")
            self.train_ax.set_ylabel("Cross-entropy loss")
            self.train_ax.set_title(f"{algo} — training loss")
        self.train_canvas.draw_idle()

    def refresh_comparison(self):
        evals = self.trainers.evals
        if not evals:
            self.set_status("Evaluate at least one trained algorithm first.")
            return
        names = list(evals.keys())
        avg_rewards = [evals[n]["avg_reward"] for n in names]
        success = [evals[n]["success_rate"] * 100 for n in names]

        self.cmp_ax1.clear()
        self.cmp_ax1.bar(names, avg_rewards, color="#3182bd")
        self.cmp_ax1.set_title("Average reward")
        self.cmp_ax1.set_ylabel("Avg original reward")
        self.cmp_ax1.tick_params(axis="x", rotation=20)
        self.cmp_ax1.grid(axis="y")

        self.cmp_ax2.clear()
        self.cmp_ax2.bar(names, success, color="#31a354")
        self.cmp_ax2.set_title("Success rate")
        self.cmp_ax2.set_ylabel("Success (%)")
        self.cmp_ax2.set_ylim(0, 100)
        self.cmp_ax2.tick_params(axis="x", rotation=20)
        self.cmp_ax2.grid(axis="y")

        self.cmp_fig.tight_layout()
        self.cmp_canvas.draw_idle()
        self.set_status("Comparison updated.")

    # ----- worker completion ------------------------------------------- #
    def _on_worker_done(self, payload):
        kind, info = payload
        self._busy(False)
        self.set_progress(0.0 if kind != "train" else 1.0)
        if kind == "train":
            self.set_status(f"{info} trained. Now click Evaluate or Watch Car.")
        elif kind == "eval":
            ev = self.trainers.evals[info]
            self.set_status(
                f"{info}: avg reward {ev['avg_reward']:.1f}, "
                f"success {ev['success_rate']*100:.0f}%")
            self.refresh_comparison()
        elif kind == "anim":
            self.set_status(f"Animation of {info} finished.")
        elif kind == "error":
            self.set_status(f"Error: {info}")


if __name__ == "__main__":
    App().mainloop()
