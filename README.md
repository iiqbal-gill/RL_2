# MountainCar RL Lab — GUI Edition

A Tkinter desktop application that implements the four reinforcement-learning
methods from `RL_MountainCar_Step_by_Step_Student_Lab_UPDATED.ipynb` on a single
[`MountainCar-v0`](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
environment — with **live training, an animated car, and side-by-side comparison charts**, all inside one window.

> The goal of the lab: solve the *same* problem with different RL algorithms and
> watch how their learning styles and results differ.

---

## ✨ Features

- **Four algorithms in one GUI**
  1. **Behavioural Cloning** — learns by copying a hand-coded expert
  2. **Q-Learning** — tabular learning over a discretized state space
  3. **REINFORCE** — direct policy-gradient learning
  4. **A2C / Actor-Critic** — actor chooses, critic evaluates
- **Train live** from the window — runs in a background thread, so the UI never freezes
- **Watch the car drive** — embedded live animation of the trained agent
- **Reward / loss curves** drawn with matplotlib as training progresses
- **Comparison tab** — average-reward and success-rate bar charts across algorithms
- Faithful to the notebook: same reward shaping, observation scaling, logits-based
  policies, expert heuristic, and the current Gymnasium `reset`/`step` API

---

## 📦 Requirements

- **Python 3.9+** (tested on 3.13)
- Packages:
  - `gymnasium[classic-control]`
  - `torch`
  - `numpy`
  - `matplotlib`
  - `tkinter` (ships with standard Python on Windows/macOS; on Linux install `python3-tk`)

> PyTorch is only needed for Behavioural Cloning, REINFORCE, and A2C.
> Q-Learning runs without it.

---

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Optional) create a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install "gymnasium[classic-control]" numpy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## ▶️ Usage

```bash
python mountaincar_gui.py
```

### Suggested demo flow

1. Pick **Q-Learning** → **Train** → **Evaluate** → **Watch Car**
2. Switch to **Behavioural Cloning** and repeat
3. Open the **Comparison** tab to see the bar charts

### Controls

| Control | What it does |
|---|---|
| **Algorithm** | Choose which method to train/run |
| **Episodes/Epochs** | Training length (auto-fills a sensible default per algorithm) |
| **Learning rate** | Optimizer / Q-update step size |
| **Train** | Trains the selected algorithm live (progress bar + log) |
| **Evaluate** | Runs 20 episodes; reports avg reward, success rate, avg steps |
| **Watch Car** | Animates the trained agent driving up the hill |
| **Stop** | Cancels a running train/animation |

### Tabs

- **Training** — log panel + reward (or loss) curve
- **Watch Car** — live MountainCar render
- **Comparison** — average-reward and success-rate bar charts

---

## 🧠 About MountainCar

A car is stuck in a valley between two hills. Its engine is too weak to climb the
right hill directly, so it must rock back and forth to build momentum and reach the flag.

- **State:** `position`, `velocity`
- **Actions:** `0` push left · `1` do nothing · `2` push right
- **Reward:** `-1` per step until the flag is reached (so fewer steps = higher reward).
  `-100` is better than `-200`.

---

## 📝 Notes

- A Windows OpenMP DLL clash (`libiomp5md.dll already initialized`) is handled
  automatically by setting `KMP_DUPLICATE_LIB_OK=TRUE` before importing torch.
- **Q-Learning** and **Behavioural Cloning** train fastest and give the clearest
  classroom comparison. **REINFORCE** and **A2C** need more episodes/tuning to
  perform well on this environment.
- Results vary between runs because RL involves randomness.

---

## 📂 Project structure

```
.
├── mountaincar_gui.py                                  # The GUI application
├── RL_MountainCar_Step_by_Step_Student_Lab_UPDATED.ipynb  # Original lab notebook
└── README.md
```

---

## 📜 License

Released for educational use. Add your preferred license here (e.g. MIT).
