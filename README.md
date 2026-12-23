# Reinforcement Learning for Chain Reaction Game

A custom **PettingZoo (`AECEnv`)** multi-agent reinforcement learning environment for the two-player strategic board game **Chain Reaction**, paired with **PyTorch** implementations of **Independent PPO** and **MADDPG**, pre-trained checkpoints, training diagnostics, and an interactive **Pygame** UI.

![Chain Reaction Gameplay](chain_react.gif)

---

## Project Overview

In **Chain Reaction**, two players (`P1` and `P2`) alternate placing orbs onto a **5 × 5** grid. When a cell reaches its critical mass (4 orbs in this environment), it explodes — resetting to empty, sending one orb to each orthogonal neighbor, converting opponent-owned neighbors to the active player's color, and triggering cascading chain reactions. The game ends when one player eliminates all of the opponent's orbs from the board.

This repository contains:
- A turn-based **PettingZoo `AECEnv`** (`ChainReaction_v0`) with a 5×5×8 binary state tensor, iterative chain-explosion engine, and interactive 800×800 Pygame renderer.
- **Independent PPO (`Algorithms/PPO/`)**: Dual CNN-MLP actor–critic agents (`P1`, `P2`) trained on-policy with GAE and clipped surrogate updates.
- **MADDPG (`Algorithms/MADDPG/`)**: Dual online + target CNN-MLP actor–critic agents (`P0`, `P1`) with a shared off-policy `MultiAgentReplayBuffer`.
- **Interactive Play**: 2-player human demo (`Algorithms/game_demo.py`) and human-vs-AI arena (`Algorithms/main.py`).
- **Pre-trained Artifacts**: 12 PyTorch checkpoint files and 9 Matplotlib training/baseline plots across multiple runs.

---

## System & RL Architecture

```mermaid
flowchart TB
    ENV["ChainReactionEnvironment — PettingZoo AECEnv (5x5 grid, 8-ch board, critical mass = 4, rewards +-1000 / +captures)"]

    subgraph PPO["Independent PPO (Algorithms/PPO/)"]
        P_BUF["PPOMemory x2 (on-policy rollouts, N=50)"]
        P_NET["Actor (8,445 params) & Critic (6,885 params) — Conv2d(8->4, 3x3) -> FC(36->64->64)"]
        P_OPT["GAE (gamma=0.99, lambda=0.95) + Clipped Surrogate (eps=0.2) + 0.5*MSE"]
        P_CKPT[("PPO Checkpoints (P1 & P2 actor/critic)")]
        P_BUF --> P_OPT --> P_NET --> P_CKPT
    end

    subgraph MADDPG["MADDPG (Algorithms/MADDPG/)"]
        M_BUF["MultiAgentReplayBuffer (off-policy, 100k cap, batch=1024)"]
        M_NET["Online & Target Actors (4,285) + Critics (6,885) — Conv2d(8->4, 3x3) -> FC"]
        M_OPT["Critic MSE + Actor -mean(Q) + Polyak Soft Sync (tau=0.01)"]
        M_CKPT[("MADDPG Checkpoints (P0 & P1 online/target)")]
        M_BUF --> M_OPT --> M_NET --> M_CKPT
    end

    subgraph PLAY["Interactive Pygame UI (Algorithms/)"]
        DEMO["game_demo.py (Human P1 vs Human P2)"]
        ARENA["main.py (Human P1 vs Trained AI P2)"]
    end

    ENV <-->|"env.board (5x5x8) / action (0..24)"| PPO
    ENV <-->|"env.board (5x5x8) / action (0..24)"| MADDPG
    ENV <-->|"800x800 Pygame + mouse clicks"| PLAY
    M_CKPT -.->|"var=0 default: P0_actor"| ARENA
    P_CKPT -.->|"var!=0: P2/actor_torch_ppo"| ARENA
```

---

## Implemented Algorithms: PPO vs. MADDPG

All specifications below are verified directly against the source code and committed checkpoint weights (see [`docs/algorithms.md`](docs/algorithms.md) for full derivations and forensic notes).

| Dimension | PPO (`Algorithms/PPO/`) | MADDPG (`Algorithms/MADDPG/`) |
| :--- | :--- | :--- |
| **RL Paradigm** | On-policy Independent PPO (IPPO) — separate actor/critic per player (`P1`, `P2`) | Off-policy Multi-Agent DDPG — online + target actor/critic per agent (`P0`, `P1`) |
| **State Input** | Direct `env.board` of shape `(5, 5, 8)` → permuted to `(B, 8, 5, 5)` *(bypasses `observe()` & `action_mask`)* | Direct `env.board` of shape `(5, 5, 8)` → permuted to `(B, 8, 5, 5)` *(bypasses `observe()` & `action_mask`)* |
| **Action Space** | `Discrete(25)` sampled from `Categorical(Softmax)` | `Discrete(25)` via `argmax(Softmax + T.rand(1))` |
| **Actor Architecture** | `Conv2d(8→4, 3×3) → Flat(36) → FC(64) → ReLU → FC(64) → ReLU → FC(25) → Softmax` (**8,445 params**) | `Conv2d(8→4, 3×3) → Flat(36) → FC(64) → ReLU → FC(25) → Softmax` (**4,285 params**) |
| **Critic Architecture** | `Conv2d(8→4, 3×3) → Flat(36) → FC(64) → ReLU → FC(64) → ReLU → FC(1)` (**6,885 params**) | `Conv2d(8→4, 3×3) → Flat(36) → FC(64) → ReLU → FC(64) → ReLU → FC(1)` (**6,885 params**) |
| **Memory / Buffer** | 2 × `PPOMemory` (on-policy, `batch_size=64`, cleared after learn) | 1 × `MultiAgentReplayBuffer` (`max_size=100,000`, `batch_size=1024`) |
| **Update Mechanics** | GAE (`gamma=0.99`, `lambda=0.95`), clipped surrogate (`clip=0.2`), `total_loss = actor + 0.5*critic` (no entropy bonus) | Critic MSE (batch-mean reward), Actor `-mean(Q)`, Polyak soft sync (`tau=0.01`, effective `gamma=0.95`) |
| **Training Setup (`train.py`)** | `1,000` episodes, `alpha=0.5`, `n_epochs=4`, `N=50` step trigger, `i % 10` random-move schedule | `10,000` episodes (`MAX_STEPS=10,000`), `alpha=beta=0.01`, learn every 100 steps *(note: committed with `evaluate=True`)* |
| **Saved Checkpoints** | 4 files in `Algorithms/PPO/checkpoints/P{1,2}/{actor,critic}_torch_ppo` | 8 files in `Algorithms/MADDPG/checkpoints/P{0,1}_{actor,critic,target_actor,target_critic}` |
| **Implementation Note** | Active actor & critic updates (`alpha=0.5` yields large critic weights up to `443.07`) | `CriticNetwork.forward` ignores `action`, leaving actor weights at random init (`±0.1665`); see [`docs/algorithms.md`](docs/algorithms.md#36-critical-implementation-gaps-discovered-in-maddpg) |

---

## Key Training Plots & Diagnostics

### PPO — 1,000-Episode Training & Random-Move Ablation

| PPO Steps per Episode (`agent_steps_ppo.png`) | PPO Periodic Random-Move Schedule (`agent_steps_ppo_random_moves.png`) |
| :---: | :---: |
| ![PPO Steps per Episode](Algorithms/PPO/plots/agent_steps_ppo.png) | ![PPO Random Moves Steps](Algorithms/PPO/plots/agent_steps_ppo_random_moves.png) |
| Games complete in ~100–200 steps (peaks to ~458) across 1,000 episodes. | Periodic 1,800-step spikes on every 10th episode (`i % 10 == 0`) when random-move overrides pause and unmasked policies repeat illegal moves. |

### MADDPG — Random Baseline vs. Training Run

| Random-Play Baseline (`random_baseline.png`) | MADDPG Steps per Episode (`plots.png`) |
| :---: | :---: |
| ![MADDPG Random Baseline](Algorithms/MADDPG/plots/random_baseline.png) | ![MADDPG Training Steps](Algorithms/MADDPG/plots/plots.png) |
| Pure random play over 100 episodes averages ~450–500 steps per game. | Flatline at exactly 175 steps after episode 100 due to untrained actors (action-less critic) and `argmax`-invariant scalar noise. |

> For all **9 training plots** (including `agent1_ppo.png`, `agent2_ppo.png`, and the 3,000-episode `ppo5000` run) plus checkpoint weight forensics, see [`docs/experiments-and-results.md`](docs/experiments-and-results.md).

---

## Quickstart & CLI Commands

### 1. Install Dependencies

```bash
pip install -r requirements.txt
pip install matplotlib   # Required by PPO/utils.py & MADDPG/utils.py for plotting
```

*(Note: [`requirements.txt`](requirements.txt) targets PyTorch CUDA 11.8 via `--index-url https://download.pytorch.org/whl/cu118`. For CPU-only installs, install `pettingzoo==1.24.3`, `pygame==2.6.1`, `torch`, and `matplotlib`.)*

### 2. Play the 2-Player Human Demo

```bash
python Algorithms/game_demo.py
```

Opens an `800×800` Pygame window. Click any empty or friendly square to place an orb (`P1` = blue digits `1–3`, `P2` = green digits `1–3`).

### 3. Train PPO Agents

Run from inside `Algorithms/PPO/` so relative `checkpoints/` and `plots/` directories resolve correctly:

```bash
cd Algorithms/PPO
python train.py
```

Trains `P1` and `P2` for `1,000` episodes, saving weights to `checkpoints/P1/` and `checkpoints/P2/` every 100 episodes and writing plots to `plots/`.

### 4. Run / Train MADDPG Agents

Run from inside `Algorithms/MADDPG/`:

```bash
cd Algorithms/MADDPG
python train.py
```

> **Important:** As committed, [`Algorithms/MADDPG/train.py`](Algorithms/MADDPG/train.py) sets `evaluate = True` (line 44), which loads existing checkpoints and **skips** `maddpg_agents.learn(memory)`. Toggle `evaluate = False` locally if you wish to run gradient updates.

### 5. Play Against a Trained Agent (`Algorithms/main.py`)

Run from inside `Algorithms/` so relative checkpoint paths (`MADDPG\checkpoints\...`, `PPO\checkpoints\...`) resolve:

```bash
cd Algorithms
python main.py
```

**Exact checkpoint loading behavior in `main.py`:**
- **Default (`var = 0`, line 10):** Human plays `P1` (mouse clicks) against `P2` controlled by `MADDPG.networks.ActorNetwork` loaded from `MADDPG\checkpoints\P0_actor`. *(Note: `_render_gui()` waits for a mouse click on every turn, so click once on `P2`'s turn to advance the AI's move.)*
- **PPO branch (`var != 0`):** Points to `PPO\checkpoints\P2\actor_torch_ppo`, but as committed line 4 (`#from PPO.network import ActorNetwork`) is commented out in favor of MADDPG's `ActorNetwork` and line 65 calls `np.argmax(action)` directly on PPO's `Categorical` output — both lines require local adjustment before switching `var` to `1`. See [`docs/code-walkthrough.md`](docs/code-walkthrough.md#12-algorithmsmainpy-74-lines) for details.

---

## Documentation Index

| Document | Contents |
| :--- | :--- |
| [**`docs/architecture.md`**](docs/architecture.md) | Full repository layout, Mermaid module & execution flow diagrams, SHA-256 verification of the 3 identical `ChainReaction_environment/` copies, and `git log` timeline. |
| [**`docs/environment.md`**](docs/environment.md) | Complete specification of `ChainReactionEnvironment`: 5×5 coordinate mapping, 8-channel board + 40-channel history layout, uniform critical-mass (= 4) burst mechanics, code-verified `±1000` & tile-capture rewards, termination logic, and Pygame UI quirks. |
| [**`docs/algorithms.md`**](docs/algorithms.md) | Deep technical dive into PPO and MADDPG: exact PyTorch layers, parameter counts, rollout/replay buffers, GAE/PPO/DDPG losses, hyperparameters, and forensic root-cause analysis of implementation gaps. |
| [**`docs/code-walkthrough.md`**](docs/code-walkthrough.md) | File-by-file recall guide covering all 14 Python files in `Algorithms/`, plus a severity-ranked master table of known quirks and gotchas. |
| [**`docs/experiments-and-results.md`**](docs/experiments-and-results.md) | Complete inventory of all 12 saved checkpoints (with tensor stats), visual walkthrough of all 9 training plots, and step-by-step reproduction guide. |
| [**`archived/README.md`**](archived/README.md) | Exact byte-for-byte archive of the original repository `README.md`. |

---

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details. Copying, modification, and reuse are permitted with attribution.
