# System & Repository Architecture

This document maps out the complete repository layout, module dependency graph, runtime training/gameplay flows, the three per-directory environment copies, and the project's development history.

---

## 1. Repository Layout

```text
Reinforcement-Learning-for-Chain-Reaction-Game/
├── README.md                                  # Showcase overview & quickstart
├── requirements.txt                           # Core Python dependencies
├── chain_react.gif                            # 600×338 gameplay recording (2.45 MB)
├── archived/
│   └── README.md                              # Byte-for-byte archive of original README
├── docs/                                      # Multi-file technical documentation
│   ├── architecture.md                        # (This file) System design & repo map
│   ├── environment.md                         # ChainReactionEnvironment mechanics
│   ├── algorithms.md                          # PPO & MADDPG implementation deep-dive
│   ├── code-walkthrough.md                    # File-by-file recall guide & gotchas
│   └── experiments-and-results.md             # Checkpoints, plots & reproduction guide
└── Algorithms/
    ├── game_demo.py                           # 2-player human Pygame demo
    ├── main.py                                # Human (P1) vs Trained Agent (P2) arena
    ├── ChainReaction_environment/             # Copy #1 (used by game_demo.py & main.py)
    │   └── env/
    │       ├── environment.py                 # PettingZoo AECEnv (414 lines)
    │       ├── images/                        # Grid & numbered orb sprites (7 .jpg files)
    │       └── __pycache__/                   # Tracked CPython 3.8/3.11/3.12 bytecode
    ├── PPO/
    │   ├── agent.py                           # Dual-agent IPPO controller (P1 & P2)
    │   ├── buffer.py                          # On-policy PPOMemory rollout buffer
    │   ├── network.py                         # Conv2d + MLP ActorNetwork & CriticNetwork
    │   ├── train.py                           # 1,000-episode self-play / random-move trainer
    │   ├── utils.py                           # Matplotlib learning-curve helpers
    │   ├── ChainReaction_environment/         # Copy #2 (byte-identical to Copy #1)
    │   ├── checkpoints/
    │   │   ├── P1/                            # actor_torch_ppo, critic_torch_ppo
    │   │   └── P2/                            # actor_torch_ppo, critic_torch_ppo
    │   ├── plots/                             # 7 PNG plots across 3 experiment runs
    │   └── __pycache__/                       # Tracked CPython 3.8 & 3.12 bytecode
    └── MADDPG/
        ├── agent.py                           # Single DDPG agent (online + target nets)
        ├── buffer.py                          # MultiAgentReplayBuffer (off-policy)
        ├── maddpg.py                          # 2-agent MADDPG coordinator & learn()
        ├── networks.py                        # Conv2d + MLP ActorNetwork & CriticNetwork
        ├── train.py                           # Training/evaluation runner script
        ├── utils.py                           # Matplotlib plotting helpers
        ├── ChainReaction_environment/         # Copy #3 (byte-identical to Copy #1)
        ├── checkpoints/                       # 8 files: P{0,1}_{actor,critic,target_actor,target_critic}
        ├── plots/                             # plots.png & random_baseline.png
        └── __pycache__/                       # Tracked CPython 3.8 bytecode
```

> **Note on tracked bytecode:** Pre-compiled `.pyc` files under `__pycache__/` (for Python 3.8, 3.11, and 3.12, including legacy `ChainReaction_environment.cpython-*.pyc` artifacts from an earlier module filename) are tracked in git from the original upload commit (`963cbbe`).

---

## 2. Component Architecture & Module Dependencies

The codebase is organized into three runnable entry domains sharing the same `ChainReactionEnvironment` specification:

1. **Interactive Play & Evaluation (`Algorithms/`)** — `game_demo.py` (human vs. human) and `main.py` (human `P1` vs. checkpointed `P2`).
2. **Independent PPO Training (`Algorithms/PPO/`)** — on-policy actor-critic self-play with two separate actor/critic pairs (`P1`, `P2`) and two separate `PPOMemory` rollout buffers.
3. **MADDPG Training (`Algorithms/MADDPG/`)** — off-policy multi-agent actor-critic with online + target networks (`P0`, `P1`) and a shared `MultiAgentReplayBuffer`.

```mermaid
flowchart TB
    subgraph Interactive["Interactive Play & Evaluation (Algorithms/)"]
        DEMO["game_demo.py (Human vs Human)"]
        MAIN["main.py (Human P1 vs AI P2)"]
        ENV1["ChainReaction_environment (Copy #1)"]
        DEMO --> ENV1
        MAIN --> ENV1
    end

    subgraph PPO_MOD["PPO Pipeline (Algorithms/PPO/)"]
        P_TRAIN["train.py"]
        P_AGENT["agent.py (Agent: P1 & P2)"]
        P_BUF["buffer.py (PPOMemory x2)"]
        P_NET["network.py (Actor & Critic CNN-MLP)"]
        P_UTIL["utils.py"]
        ENV2["ChainReaction_environment (Copy #2)"]
        P_CKPT[("checkpoints/ (P1 & P2 weights)")]
        P_PLOT[("plots/ (7 PNG curves)")]

        P_TRAIN --> ENV2
        P_TRAIN --> P_AGENT
        P_TRAIN --> P_UTIL
        P_AGENT --> P_NET
        P_AGENT --> P_BUF
        P_NET --> P_CKPT
        P_UTIL --> P_PLOT
    end

    subgraph MADDPG_MOD["MADDPG Pipeline (Algorithms/MADDPG/)"]
        M_TRAIN["train.py"]
        M_COORD["maddpg.py (MADDPG)"]
        M_AGENT["agent.py (Agent P0 & P1)"]
        M_BUF["buffer.py (MultiAgentReplayBuffer)"]
        M_NET["networks.py (Actor & Critic CNN-MLP)"]
        M_UTIL["utils.py"]
        ENV3["ChainReaction_environment (Copy #3)"]
        M_CKPT[("checkpoints/ (P0 & P1 online+target)")]
        M_PLOT[("plots/ (2 PNG curves)")]

        M_TRAIN --> ENV3
        M_TRAIN --> M_COORD
        M_TRAIN --> M_BUF
        M_TRAIN --> M_UTIL
        M_COORD --> M_AGENT
        M_AGENT --> M_NET
        M_NET --> M_CKPT
        M_UTIL --> M_PLOT
    end

    MAIN -.->|"var=0 default: loads P0_actor"| M_CKPT
    MAIN -.->|"var!=0: requires PPO import swap"| P_CKPT
```

---

## 3. Runtime Execution Flows

### 3.1 PPO Training Loop (`Algorithms/PPO/train.py`)

```mermaid
sequenceDiagram
    participant T as PPO/train.py
    participant E as ChainReactionEnvironment
    participant A as PPO Agent (P1 & P2)
    participant M as PPOMemory (1 & 2)

    T->>E: env.reset() -> obs = env.board (5x5x8)
    loop For each turn until any(env.terminations.values())
        alt Even step (P1 turn)
            alt i % 10 != 0 and i < 1000
                T->>E: env.step(random 0..24)
            else Policy turn
                T->>A: choose_action(obs, "P1")
                A-->>T: action, log_prob, value
                T->>E: env.step(action)
            end
        else Odd step (P2 turn)
            alt i % 10 != 0 and i < 100
                T->>E: env.step(random 0..24)
            else Policy turn
                T->>A: choose_action(obs, "P2")
                A-->>T: action, log_prob, value
                T->>E: env.step(action)
            end
        end
        E-->>T: next obs = env.board, env.rewards, env.terminations
        T->>M: agent.remember(obs, action, prob, val, reward, done, P1/P2)
        opt n_steps % 50 == 0
            T->>A: agent.learn("P1") (GAE + 4 PPO epochs + clear memory1)
        end
        opt n_steps % 50 == 1
            T->>A: agent.learn("P2") (GAE + 4 PPO epochs + clear memory2)
        end
    end
    opt Episode i % 100 == 0
        T->>A: agent.save_models() -> checkpoints/P{1,2}/
    end
```

### 3.2 MADDPG Training Loop (`Algorithms/MADDPG/train.py`)

```mermaid
sequenceDiagram
    participant T as MADDPG/train.py
    participant E as ChainReactionEnvironment
    participant M as MADDPG (P0 & P1)
    participant R as MultiAgentReplayBuffer

    T->>E: env.reset() -> obs = env.board (5x5x8)
    loop While not done (and episode_steps < 10000)
        T->>M: choose_action(obs) -> [a0, a1]
        alt i % 10 != 0 and i < 1000
            T->>E: env.step(random 0..24)
        else Policy turn
            T->>E: env.step(a0 on even step / a1 on odd step)
        end
        E-->>T: obs_ = env.board, reward = env.rewards, done
        T->>R: store_transition(obs, obs, [a0,a1], reward, obs_, obs_, done)
        opt total_steps % 100 == 0 and not evaluate and memory.ready()
            T->>M: maddpg_agents.learn(memory)
            M->>R: sample_buffer(batch_size=1024)
            M->>M: Update Critic (MSE) -> Actor -> Soft target sync (tau=0.01)
        end
    end
    T->>M: save_checkpoint() -> checkpoints/P{0,1}_*
```

### 3.3 Human vs. AI Gameplay (`Algorithms/main.py`)

```mermaid
flowchart LR
    INIT["Load ActorNetwork (MADDPG P0_actor when var=0)"] --> RESET["env.reset() — Pygame 800x800 renders & waits for click"]
    RESET --> ITER["for agent in env.agent_iter()"]
    ITER --> LAST["obs, reward, term, trunc, info = env.last()"]
    LAST --> CHECK{"term or trunc?"}
    CHECK -- Yes --> DONE["env.close()"]
    CHECK -- No --> WHO{"agent == P1?"}
    WHO -- "Yes (Human)" --> H_STEP["action = info (mouse click) -> env.step(action)"]
    WHO -- "No (P2 AI)" --> AI_STEP["tensor(env.board) -> argmax(model.forward(x)) -> env.step(action)"]
    H_STEP --> ITER
    AI_STEP --> ITER
```

---

## 4. Duplicate `ChainReaction_environment` Copies — Verification & Rationale

The repository contains **three separate copies** of `ChainReaction_environment/`:

| Copy | Path | Consumer Scripts | Files Count | SHA-256 Match? |
| :--- | :--- | :--- | :---: | :---: |
| **Copy #1** | `Algorithms/ChainReaction_environment/` | `Algorithms/game_demo.py`, `Algorithms/main.py` | 12 | Baseline |
| **Copy #2** | `Algorithms/PPO/ChainReaction_environment/` | `Algorithms/PPO/train.py` | 12 | **100% Identical** |
| **Copy #3** | `Algorithms/MADDPG/ChainReaction_environment/` | `Algorithms/MADDPG/train.py`, `Algorithms/MADDPG/maddpg.py` | 12 | **100% Identical** |

### Byte-for-Byte Verification Summary

Every single file across all three directories has an identical byte size and SHA-256 digest:

| Relative File Path (inside `ChainReaction_environment/`) | Size (bytes) | SHA-256 Prefix |
| :--- | :---: | :--- |
| `env/environment.py` | 20,964 | `4EBDDC5A1791...` |
| `env/images/grid.jpg` | 140 | `A0272B5BDCAA...` |
| `env/images/team_a_1.jpg` | 26,886 | `471BC20D57C6...` |
| `env/images/team_a_2.jpg` | 48,776 | `E9C25C5806AB...` |
| `env/images/team_a_3.jpg` | 58,923 | `D1959B9FEFCE...` |
| `env/images/team_b_1.jpg` | 27,989 | `47C5C0B740E0...` |
| `env/images/team_b_2.jpg` | 49,972 | `0B687B363D2E...` |
| `env/images/team_b_3.jpg` | 57,990 | `5CE24D807A57...` |
| `env/__pycache__/environment.cpython-38.pyc` | 12,277 | `E38CE0999C0B...` |
| `env/__pycache__/ChainReaction_environment.cpython-38.pyc` | 12,287 | `4E42B0B468CB...` |
| `env/__pycache__/ChainReaction_environment.cpython-311.pyc` | 27,834 | `5B07FF5D4831...` |
| `env/__pycache__/ChainReaction_environment.cpython-312.pyc` | 24,358 | `652FE09C3FD3...` |

### Why Three Copies Exist

- The project does not define a Python package (`setup.py` / `pyproject.toml`), has no `__init__.py` files, and performs no `sys.path` manipulation.
- Every consumer imports the environment with the identical local statement:
  ```python
  from ChainReaction_environment.env.environment import ChainReactionEnvironment
  ```
- Python resolves this via PEP 420 implicit namespace packages relative to the script's directory (`sys.path[0]`). Placing a local copy of `ChainReaction_environment/` directly inside `Algorithms/`, `Algorithms/PPO/`, and `Algorithms/MADDPG/` allowed each folder to be executed standalone (and developed independently on separate machines/branches).
- **Important maintenance note:** If `environment.py` is ever edited in the future, all three copies would diverge unless consolidated into a single importable package or kept manually synchronized.

---

## 5. Development History (`git log` Context)

Reconstructed from the repository's 39 historical commits on `main` (October–December 2024):

| Date (2024) | Milestone | Key Commits & Authors |
| :--- | :--- | :--- |
| **Oct 25** | Initial PettingZoo environment scaffold | `0d0a3c7` (`suchetan-github`) — First commit; deleted legacy `ChainReaction_environment_v0.py`. |
| **Oct 30–31** | Observation, legal moves, step & termination | `bcb5a7a`..`dd0956d` (`suchetan-github`) — First draft of `observe()`, `None` render mode, board updates, game-over rewards. |
| **Nov 4–10** | Chain burst mechanics & playable Pygame UI | `919771d`..`22d63c6` (`suchetan-github`) — Added `burst()`, updated termination, first playable version. |
| **Nov 21** | 1v1 refactor, temporary 10×10 grid & reward updates | `bc944ea`, `02dc277`, `9a4a0be` (`suchetan-github`) — Narrowed to 1v1 (`P1` vs `P2`), tested 10×10 board and updated rewards. |
| **Nov 22–24** | PPO & MADDPG implementation & PR #1 merge | `d58d21d`..`dc17086` (`Anmitee`, `suchetan-github`) — Uploaded algorithm implementations; merged `anir` branch (PR #1). |
| **Nov 27** | Gameplay GIF & README updates | `55f19de`..`66b136f` (`Manish Gayen`) — Added gameplay visual and README documentation. |
| **Nov 29** | Consolidated `Algorithms/` 5×5 snapshot upload | `ff6aab0`..`963cbbe` (`suchetan-github`) — Replaced earlier layout with the final `Algorithms/` directory containing the 5×5 `environment.py`, PPO & MADDPG code, trained checkpoints, and experiment plots. |
| **Dec 3** | Final README polishing | `583b3a6`..`bb9b020` (`Anmitee`, `suchetan-github`) — Finalized original `README.md` (now preserved in [`archived/README.md`](../archived/README.md)). |

---

## Next Steps

- Read [`environment.md`](environment.md) for the exact board tensor layout, burst mechanics, reward math, and Pygame rendering behavior.
- Read [`algorithms.md`](algorithms.md) for exact PyTorch layers, losses, hyperparameters, and forensic notes on PPO and MADDPG.
- Read [`code-walkthrough.md`](code-walkthrough.md) for a file-by-file recall reference.
