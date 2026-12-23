# Experiments, Checkpoints, Plots & Reproduction Guide

A complete inventory and diagnostic analysis of all **12 committed model checkpoints** and **9 committed training plots** across PPO and MADDPG, followed by exact reproduction commands.

---

## 1. Saved Checkpoints Inventory

All 12 checkpoints are PyTorch `state_dict` ZIP archives committed in commit `963cbbe` (Nov 29, 2024). Every tensor was verified to contain **0 NaNs** and **0 Infs**.

### 1.1 PPO Checkpoints (`Algorithms/PPO/checkpoints/`)

| Checkpoint Path | Size (B) | Network | Layers (`state_dict` keys) | Float32 Params | Weight Min | Weight Max |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `Algorithms/PPO/checkpoints/P1/actor_torch_ppo` | 37,088 | `PPO.ActorNetwork` | `conv1`, `fc1`, `fc2`, `pi` (8 tensors) | 8,445 | `-3.8761` | `+3.8480` |
| `Algorithms/PPO/checkpoints/P1/critic_torch_ppo` | 30,892 | `PPO.CriticNetwork` | `conv1`, `fc1`, `fc2`, `q` (8 tensors) | 6,885 | `-6.1280` | `+443.0668` |
| `Algorithms/PPO/checkpoints/P2/actor_torch_ppo` | 37,088 | `PPO.ActorNetwork` | `conv1`, `fc1`, `fc2`, `pi` (8 tensors) | 8,445 | `-2.7484` | `+3.3805` |
| `Algorithms/PPO/checkpoints/P2/critic_torch_ppo` | 30,892 | `PPO.CriticNetwork` | `conv1`, `fc1`, `fc2`, `q` (8 tensors) | 6,885 | `-18.1852` | `+151.0459` |

**Diagnostic notes:**
- Both `P1` and `P2` actors and critics moved substantially away from initialization, confirming active PPO gradient updates.
- The large positive critic weights (`+443.07` for P1, `+151.05` for P2) reflect the high terminal reward magnitude (`±1000`) combined with the aggressive Adam learning rate (`alpha = 0.5` in `PPO/train.py`).

### 1.2 MADDPG Checkpoints (`Algorithms/MADDPG/checkpoints/`)

| Checkpoint Path | Size (B) | Network | Layers (`state_dict` keys) | Float32 Params | Weight Min | Weight Max | Online vs. Target Max $\lvert\Delta w\rvert$ |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `Algorithms/MADDPG/checkpoints/P0_actor` | 19,794 | `MADDPG.ActorNetwork` | `conv1`, `fc1`, `pi` (6 tensors) | 4,285 | `-0.1665` | `+0.1665` | `0.00000015` |
| `Algorithms/MADDPG/checkpoints/P0_target_actor` | 19,864 | `MADDPG.ActorNetwork` | `conv1`, `fc1`, `pi` (6 tensors) | 4,285 | `-0.1665` | `+0.1665` | *(pair above)* |
| `Algorithms/MADDPG/checkpoints/P1_actor` | 19,794 | `MADDPG.ActorNetwork` | `conv1`, `fc1`, `pi` (6 tensors) | 4,285 | `-0.1665` | `+0.1664` | `0.00000015` |
| `Algorithms/MADDPG/checkpoints/P1_target_actor` | 19,864 | `MADDPG.ActorNetwork` | `conv1`, `fc1`, `pi` (6 tensors) | 4,285 | `-0.1665` | `+0.1664` | *(pair above)* |
| `Algorithms/MADDPG/checkpoints/P0_critic` | 30,744 | `MADDPG.CriticNetwork` | `conv1`, `fc1`, `fc2`, `q` (8 tensors) | 6,885 | `-1.4099` | `+2.3410` | `0.10442519` |
| `Algorithms/MADDPG/checkpoints/P0_target_critic` | 30,892 | `MADDPG.CriticNetwork` | `conv1`, `fc1`, `fc2`, `q` (8 tensors) | 6,885 | `-1.3748` | `+2.3010` | *(pair above)* |
| `Algorithms/MADDPG/checkpoints/P1_critic` | 30,744 | `MADDPG.CriticNetwork` | `conv1`, `fc1`, `fc2`, `q` (8 tensors) | 6,885 | `-0.8365` | `+2.2138` | `0.07699972` |
| `Algorithms/MADDPG/checkpoints/P1_target_critic` | 30,892 | `MADDPG.CriticNetwork` | `conv1`, `fc1`, `fc2`, `q` (8 tensors) | 6,885 | `-0.8105` | `+2.1667` | *(pair above)* |

**Diagnostic notes:**
- `P0_critic` and `P1_critic` clearly updated during training and trail their Polyak target networks by `~0.08–0.10`.
- `P0_actor` and `P1_actor` sit strictly within PyTorch's default `Linear(36, 64)` uniform initialization bound $\pm 1/\sqrt{36} \approx \pm 0.1667$ and match their target actors to `1.5e-7`, empirically confirming that `CriticNetwork.forward(state, action)` ignoring `action` prevented gradients from flowing into either actor (see [`algorithms.md`](algorithms.md#36-critical-implementation-gaps-discovered-in-maddpg)).

---

## 2. PPO Experimental Runs & Plot Analysis (`Algorithms/PPO/plots/`)

The 7 saved PPO PNGs capture **three distinct experiment configurations**.

> **Important visual note on all score plots below:** Because `Algorithms/PPO/utils.py` does not call `plt.figure()` or `plt.clf()` between calls, each subsequent `plot_learning_curve` call draws onto the **same axes** as the preceding plot. Thus, `agent1_*.png` overlays the orange score curve on top of the compressed blue steps curve (`x ∈ [0, 1000]` or `[0, 3000]`), and `agent2_ppo.png` adds a third green curve on top of both!

### 2.1 Experiment A — Standard 1,000-Episode Run (Matches Committed `PPO/train.py`)

| Plot File | Size (B) | Series Plotted |
| :--- | :---: | :--- |
| `Algorithms/PPO/plots/agent_steps_ppo.png` | 44,835 | Steps to complete each game across 1,000 episodes |
| `Algorithms/PPO/plots/agent1_ppo.png` | 26,617 | 100-step running avg score for P1 (~70,000 P1 steps) + overlaid blue steps |
| `Algorithms/PPO/plots/agent2_ppo.png` | 33,436 | 100-step running avg score for P2 (~70,000 P2 steps) + overlaid steps & P1 |

![PPO Steps per Episode (1000 episodes)](../Algorithms/PPO/plots/agent_steps_ppo.png)

![PPO Agent 1 Running Avg Score](../Algorithms/PPO/plots/agent1_ppo.png)

![PPO Agent 2 Running Avg Score](../Algorithms/PPO/plots/agent2_ppo.png)

**Observations:**
- **Game duration (`agent_steps_ppo.png`):** Episodes typically complete in **100–200 steps** (peaks up to `~458` steps), with occasional rapid **~4-step wins** (occurring right after the `num_steps > 2` grace period when an agent wastes early turns on illegal moves). Across 1,000 episodes, total alternating turns reach `~140,000` (`~70,000` steps per player).
- **Score curves (`agent1_ppo.png`, `agent2_ppo.png`):** Trailing 100-step cumulative scores remain positive (`~0–50`, spiking up to `~124`), closely overlapping between P1 (orange) and P2 (green) because `PPO/train.py` accumulates both players' rewards into a single shared `score` variable before logging.

---

### 2.2 Experiment B — Extended Multi-Thousand-Episode Run (`*ppo5000.png`)

| Plot File | Size (B) | Series Plotted |
| :--- | :---: | :--- |
| `Algorithms/PPO/plots/agent_steps_ppo5000.png` | 32,108 | Steps to complete each game across **3,000 episodes** (saved under `ppo5000` label) |
| `Algorithms/PPO/plots/agent1_ppo5000.png` | 26,023 | 100-step running avg score (~910,000 P1 steps, strictly negative) + overlaid blue steps |

![PPO Extended Run Steps](../Algorithms/PPO/plots/agent_steps_ppo5000.png)

![PPO Extended Run Agent 1 Score](../Algorithms/PPO/plots/agent1_ppo5000.png)

**Observations:**
- **Episode count & game length:** Despite the `5000` filename suffix, the x-axis spans **3,000 episodes** (`0..3000`), with games averaging **500–800 steps** and peaking near **2,700 steps** (nearly 4× longer than Experiment A).
- **Strictly negative scores (`0` down to `-1,080`):** Unlike Experiment A (where intermediate capture rewards are non-negative), scores stay below zero throughout ~910,000 steps. This points to an earlier environment/reward iteration (e.g., negative illegal-move or per-step penalties, or a larger board tested around Nov 21–24 before the final Nov 29 upload).

---

### 2.3 Experiment C — Periodic Random-Move Schedule Ablation (`*ppo_random_moves.png`)

| Plot File | Size (B) | Series Plotted |
| :--- | :---: | :--- |
| `Algorithms/PPO/plots/agent_steps_ppo_random_moves.png` | 51,727 | Steps to complete each game across 1,000 episodes under `i % 10` random-move injection |
| `Algorithms/PPO/plots/agent1_ppo_random_moves.png` | 31,108 | 100-step running avg score (~345,000 steps) + overlaid blue steps |

![PPO Random Moves Steps](../Algorithms/PPO/plots/agent_steps_ppo_random_moves.png)

![PPO Random Moves Agent 1 Score](../Algorithms/PPO/plots/agent1_ppo_random_moves.png)

**Observations:**
- **Periodic comb pattern at 1,800 steps:** Every 10th episode (`i = 10, 20, 30, ..., 990` — plus `2,000` on episode `0`) hits an exact step ceiling of **1,800 steps**, whereas the 9 intervening random-move episodes finish in **~400–750 steps**.
- **Root cause:** This directly visualizes the `if i % 10:` schedule in `train.py`. On episodes where `i % 10 == 0`, the PPO policy plays without random overrides; without action masking, the policy repeatedly selects illegal opponent-owned tiles (which silently `pass`), stalling until the experiment's step cap (1,800) triggers — producing synchronized `-800` downward troughs in `agent1_ppo_random_moves.png`.

---

## 3. MADDPG Experimental Runs & Plot Analysis (`Algorithms/MADDPG/plots/`)

| Plot File | Size (B) | Series Plotted |
| :--- | :---: | :--- |
| `Algorithms/MADDPG/plots/random_baseline.png` | 41,745 | Pure random-play baseline over 100 episodes (`0..100`) |
| `Algorithms/MADDPG/plots/plots.png` | 19,573 | MADDPG steps per episode over 1,000 episodes (`0..1000`) |

### 3.1 Random Baseline (`random_baseline.png`)

![MADDPG Random Baseline](../Algorithms/MADDPG/plots/random_baseline.png)

- Across 100 episodes of uniform random play, games finish in **~350–580 steps** on average, with an opening outlier at `~1,050` steps and occasional spikes to `~720–890` steps. This provides the baseline game length expected when neither agent avoids illegal opponent tiles.

### 3.2 MADDPG Training Run (`plots.png`)

![MADDPG Training Steps](../Algorithms/MADDPG/plots/plots.png)

- **Episodes `0..99`:** Steps oscillate between **~70 and ~237**, with every 10th episode (`0, 10, 20, ..., 90`) landing on **exactly 175 steps** (when random moves were off).
- **Episodes `100..1000`:** The curve flattens into a **perfectly horizontal line at exactly 175 steps** for 900 consecutive episodes!
- **Root cause (confirmed by code + checkpoint forensics):**
  1. Random-move injection stopped at episode 100 in that run.
  2. `CriticNetwork.forward(state, action)` ignores `action`, so `P0_actor` and `P1_actor` stayed frozen at their initial weights.
  3. `Agent.choose_action` adds scalar `T.rand(1)` before `argmax`, which produces **zero stochasticity**.
  4. Two deterministic, frozen actors playing on a deterministic board replay the exact same 175-turn game every single episode.

---

## 4. Reproduction & Execution Guide

### 4.1 Environment Installation

```bash
pip install -r requirements.txt
pip install matplotlib   # Imported by PPO/utils.py & MADDPG/utils.py (not listed in requirements.txt)
```

> **CUDA note:** `requirements.txt` points PyTorch to `--index-url https://download.pytorch.org/whl/cu118`. For CPU-only machines, install standard PyTorch (`pip install torch`) alongside `pettingzoo==1.24.3`, `pygame==2.6.1`, and `matplotlib`.

### 4.2 Run the 2-Player Human Demo

From the repository root:

```bash
python Algorithms/game_demo.py
```

- Opens an `800×800` Pygame window. Players alternate clicking any empty or friendly tile (`P1` = blue digits, `P2` = green digits).

### 4.3 Train PPO Agents

Because `Algorithms/PPO/train.py` resolves `checkpoints/` and `plots/` relative to the current working directory, run it from inside `Algorithms/PPO/`:

```bash
cd Algorithms/PPO
python train.py
```

- Runs `1,000` episodes (`N = 50`, `batch_size = 64`, `n_epochs = 4`, `alpha = 0.5`).
- Overwrites `checkpoints/P{1,2}/{actor,critic}_torch_ppo` every 100 episodes (`i % 100 == 0`).
- Writes `plots/agent_steps_ppo.png`, `plots/agent1_ppo.png`, and `plots/agent2_ppo.png` upon completion.

### 4.4 Run / Train MADDPG Agents

Run from inside `Algorithms/MADDPG/`:

```bash
cd Algorithms/MADDPG
python train.py
```

> **Important before running:** As committed, `Algorithms/MADDPG/train.py` has `evaluate = True` (line 44) and `render_mode = None` (line 7), which **skips `maddpg_agents.learn(memory)`** and runs 10,000 evaluation episodes while printing Gymnasium render warnings. To actually run training updates, set `evaluate = False` on line 44 locally before launching.

### 4.5 Play Human (`P1`) vs. Trained Agent (`P2`)

Run from inside `Algorithms/` so relative checkpoint paths resolve:

```bash
cd Algorithms
python main.py
```

- **Default (`var = 0`):** Loads `MADDPG\checkpoints\P0_actor` for `P2` (`P1` is human-controlled via mouse clicks). Note: because `_render_gui()` waits for a mouse click on every turn, click once during `P2`'s turn to trigger the AI's move.
- **Switching to PPO (`var != 0`):** In addition to setting `var = 1`, note that `main.py` as committed still imports `MADDPG.networks.ActorNetwork` (line 5) and calls `np.argmax(action)` directly on `model.forward(observation)` (line 65); testing `PPO\checkpoints\P2\actor_torch_ppo` requires uncommenting line 4 (`from PPO.network import ActorNetwork`), commenting line 5, and extracting `action.probs.detach().cpu().numpy()` before `np.argmax`.
