# File-by-File Code Walkthrough & Gotchas Guide

A complete recall reference covering **every Python source file** in the repository, its classes/functions, checkpoint and asset paths, and an honest catalog of implementation quirks discovered during codebase analysis.

---

## 1. Interactive Entry Points (`Algorithms/`)

### 1.1 [`Algorithms/game_demo.py`](../Algorithms/game_demo.py) (14 lines)

Minimal 2-player human-vs-human Pygame loop using PettingZoo's AEC API.

- **Flow:**
  1. Instantiates `ChainReactionEnvironment(render_mode='human')` and calls `env.reset()` (which opens the 800×800 Pygame window and immediately blocks for `P1`'s first mouse click).
  2. Iterates `for agent in env.agent_iter():`, unpacks `observation, reward, termination, truncation, info = env.last()`.
  3. Sets `action = None` if terminated/truncated; otherwise reads `action = info` (the click cell integer stored into `env.infos[agent]` by `_render_gui()`).
  4. Prints `f'Action: {action} by agent: {agent}'` and calls `env.step(action)`.
  5. Calls `env.close()` upon loop exit.
- **Working directory:** Can be run from repo root (`python Algorithms/game_demo.py`) or from `Algorithms/` (`python game_demo.py`), because Python adds the script's directory to `sys.path[0]` and `environment.py` loads sprites relative to `__file__`.

---

### 1.2 [`Algorithms/main.py`](../Algorithms/main.py) (74 lines)

Human (`P1`) vs. Trained AI (`P2`) evaluation script with a hardcoded algorithm toggle `var = 0` (line 10).

- **Imports (lines 1–5):**
  - Line 4: `#from PPO.network import ActorNetwork` *(commented out)*
  - Line 5: `from MADDPG.networks import ActorNetwork` *(active)*
- **Branch 1 (`var == 0`, lines 13–43 — Active Default, MADDPG):**
  - Instantiates `model = ActorNetwork(0.0003, 'P!')` (note: line 16 has inline comment `# PPO`, even though line 5 imported MADDPG's `ActorNetwork`! Passing `'P!'` as the second positional argument binds to unused `fc2_dims`, so it does not raise an error).
  - Loads weights via `T.load('MADDPG\\checkpoints\\P0_actor', map_location=device)` and sets `model.eval()`.
  - Plays `P1` from mouse click (`action = info`); plays `P2` by passing `T.tensor(env.board, dtype=T.float, device=device).unsqueeze(dim=0)` through `model.forward(observation)` and taking `np.argmax(action.detach().cpu().numpy())`.
  - Breaks out of `agent_iter()` on `if termination: break` and closes Pygame.
- **Branch 2 (`else`, lines 45–74 — Inactive PPO Branch):**
  - Intended to load `'PPO\\checkpoints\\P2\\actor_torch_ppo'`.
  - **Two runtime incompatibilities if `var` is simply changed to `1` without code edits:**
    1. Line 5 still imports `MADDPG.networks.ActorNetwork` (which has no `fc2` layer), causing `load_state_dict` to fail on PPO's `fc2.weight`/`fc2.bias` keys unless line 4 is uncommented and line 5 commented out.
    2. Even with `PPO.network.ActorNetwork` imported, `PPO`'s `forward()` returns a `torch.distributions.Categorical` object rather than a tensor, so `np.argmax(action)` on line 65 will fail unless changed to extract `.probs` (e.g., `action.probs.detach().cpu().numpy()`) or sample.
- **Working directory:** **Must be run from `Algorithms/`** (`cd Algorithms && python main.py`), because checkpoint paths `'MADDPG\\checkpoints\\P0_actor'` and `'PPO\\checkpoints\\P2\\actor_torch_ppo'` are relative to `Algorithms/` (and use Windows `\\` separators).
- **Click-to-advance behavior:** Because `environment.py`'s `_render_gui()` blocks on `MOUSEBUTTONDOWN` after every `step()`, the user must click once on the board during `P2`'s turn as well to advance the AI's move (the click coordinate is ignored for `P2`).

---

## 2. Environment Module

### 2.1 [`Algorithms/ChainReaction_environment/env/environment.py`](../Algorithms/ChainReaction_environment/env/environment.py) (414 lines)

*(Also duplicated byte-for-byte in `Algorithms/PPO/ChainReaction_environment/env/environment.py` and `Algorithms/MADDPG/ChainReaction_environment/env/environment.py`.)*

| Method | Lines | Responsibility |
| :--- | :---: | :--- |
| `__init__(render_mode=None, screen_height=800)` | 20–62 | Sets `agents = ["P1", "P2"]`, `agent_selector`, `board (5,5,8)`, `board_history (5,5,32)`, and preloads/scales 7 Pygame images when `render_mode in ["human", "rgb_array"]`. |
| `observation_space(agent)` | 64–79 | Declares `Dict(observation=Box(0,1,(5,5,40),bool), action_mask=Box(0,1,(25,),int8))`. |
| `action_space(agent)` | 81–85 | Declares `Discrete(25)` per agent. |
| `observe(agent)` | 87–98 | Stacks `(self.board, self.board_history)` (yields `(5,5,48)` after `reset()`) and builds `action_mask` where opponent plane is `0`. Unused by RL training scripts. |
| `reset()` | 100–118 | Resets `board` (`float64` zeros `(5,5,8)`), `board_history` (`bool` zeros `(5,5,40)`), `num_steps = 0`, `burst_list`, rewards/terminations/truncations/infos; calls `render()` if `render_mode == "human"`. |
| `step(action)` | 120–196 | Decodes `(action // 5, action % 5)`; ignores opponent-owned cell; increments empty/friendly cell (0→1→2→3→burst); runs `while burst_list['not_done']` loop; updates `board_history`; checks win (`num_steps > 2` & opponent tiles == 0); assigns `±1000` or captured-tile delta reward; switches agent; accumulates rewards; increments `num_steps`; renders if `"human"`. |
| `burst(x_coordinate, y_coordinate)` | 198–359 | Four structurally identical blocks for `x-1` (`x>0`), `x+1` (`x<4`), `y-1` (`y>0`), `y+1` (`y<4`): claims empty neighbor, increments friendly neighbor, or flips+increments opponent neighbor; queues overflowing 3-orb neighbors into `not_done` if not already in `done`. |
| `cleaner(x, y)` | 362–364 | Zeroes orb-count channels `2..7` at `(x, y)`. |
| `render()` | 366–375 | Warns on `None`, dispatches `"human"` to `_render_gui()`, raises `ValueError` on `"ansi"`/`"rgb_array"`. |
| `_render_gui()` | 377–410 | Initializes 800×800 Pygame window, blits `grid.jpg` and active piece sprites (`team_a_{1..3}`, `team_b_{1..3}`), updates display at 2 FPS, then blocks in `while windowRunning:` until `MOUSEBUTTONDOWN` writes `action = (x_//160) + (y_//160)*5` to `self.infos[self.agent_selection]`. |
| `close()` | 412–414 | Calls `pygame.quit()` and clears `self.screen`. |

---

## 3. PPO Modules (`Algorithms/PPO/`)

### 3.1 [`Algorithms/PPO/network.py`](../Algorithms/PPO/network.py) (84 lines)

- **`ActorNetwork(alpha, name, fc1_dims=64, fc2_dims=64, chkpt_dir='checkpoints')`** (lines 10–48):
  - `Conv2d(8, 4, 3, stride=1, padding='valid')` → `Flatten` → `Linear(36, 64)` → `ReLU` → `Linear(64, 64)` → `ReLU` → `Linear(64, 25)` → `Softmax(dim=-1)` → `Categorical(dist)`.
  - Checkpoint: `checkpoints/<name>/actor_torch_ppo`.
- **`CriticNetwork(alpha, name, fc1_dims=64, fc2_dims=64, chkpt_dir='checkpoints')`** (lines 50–83):
  - Same Conv2d + 2-layer MLP stem → `Linear(64, 1)`.
  - Checkpoint: `checkpoints/<name>/critic_torch_ppo`.
- Note: Both classes include commented-out author path `#P:\MARL_project\Reinforcement-Learning-for-Chain-Reaction-Game\Algorithms\PPO\` showing original local dev path.

### 3.2 [`Algorithms/PPO/buffer.py`](../Algorithms/PPO/buffer.py) (44 lines)

- **`PPOMemory(batch_size)`**:
  - `store_memory(state, action, probs, vals, reward, done)` appends single transitions.
  - `generate_batches()` shuffles indices and returns `(states, actions, probs, vals, rewards, dones, batches)` as NumPy arrays + index slice list.
  - `clear_memory()` resets all six lists to `[]`.

### 3.3 [`Algorithms/PPO/agent.py`](../Algorithms/PPO/agent.py) (141 lines)

- **`Agent(gamma=0.99, alpha=0.0003, gae_lambda=0.95, policy_clip=0.2, batch_size=64, n_epochs=10)`**:
  - Instantiates dual actor/critic pairs (`actor1`/`critic1` for `'P1'`, `actor2`/`critic2` for `'P2'`) and dual buffers (`memory1`, `memory2`).
  - `remember(..., agent_idx)` routes transitions to `memory1` (`'P1'`) or `memory2` (`'P2'`).
  - `choose_action(observation, agent_idx)` converts `(5,5,8)` → `(1,5,5,8)` tensor, samples from `Categorical`, returns scalar `(action, log_prob, value)`.
  - `learn(agent_idx)` runs `n_epochs` iterations of GAE advantage calculation + mini-batch PPO clipped objective + `0.5 * MSE` value loss, then clears that player's rollout memory.
  - `save_models()` / `load_models()` save/load all 4 checkpoint files under `checkpoints/P1/` and `checkpoints/P2/`.

### 3.4 [`Algorithms/PPO/train.py`](../Algorithms/PPO/train.py) (97 lines)

- Entry script (`if __name__ == '__main__':`).
- Configures `N = 50`, `batch_size = 64`, `n_epochs = 4`, `alpha = 0.5`, `n_games = 1000`, `resume = False`.
- Plays alternating turns (`steps % 2 == 0` for `P1`, odd for `P2`) with random-move schedules (`P1`: `i % 10 and i < 1000`; `P2`: `i % 10 and i < 100`).
- Calls `agent.learn('P1')` at `n_steps % 50 == 0` and `agent.learn('P2')` at `n_steps % 50 == 1`.
- Saves checkpoints every 100 episodes (`if i % 100 == 0:`).
- Plots three PNGs at the end: `plots/agent_steps_ppo.png`, `plots/agent1_ppo.png`, `plots/agent2_ppo.png`.
- **Working directory:** Run from `Algorithms/PPO/` (`cd Algorithms/PPO && python train.py`) so relative `checkpoints/` and `plots/` directories resolve properly.

### 3.5 [`Algorithms/PPO/utils.py`](../Algorithms/PPO/utils.py) (19 lines)

- `plot_learning_curve(x, scores, figure_file)`: computes 100-step trailing running mean and plots `'Running average of previous 100 scores'`.
- `plot_learning_curve2(x, scores, figure_file)`: plots raw series with title `'Steps to complete the game'`.
- **Quirk:** Neither function calls `plt.figure()` or `plt.clf()`, so sequential calls in `train.py` superimpose all previous plots onto the same Matplotlib axes!

---

## 4. MADDPG Modules (`Algorithms/MADDPG/`)

### 4.1 [`Algorithms/MADDPG/networks.py`](../Algorithms/MADDPG/networks.py) (73 lines)

- **`CriticNetwork(beta, fc1_dims, fc2_dims, name=None, chkpt_dir=None)`** (lines 8–40):
  - `Conv2d(8, 4, 3, padding='valid')` → `Flatten` → `Linear(36, fc1_dims)` → `ReLU` → `Linear(fc1_dims, 64)` → `ReLU` → `Linear(64, 1)`.
  - `forward(self, state, action)` **never uses `action`** (note line 13 TODO comment `#do make sure that action is also channel to the convolution layer`).
- **`ActorNetwork(alpha, fc2_dims=64, name='a', chkpt_dir='a')`** (lines 43–72):
  - `Conv2d(8, 4, 3, padding='valid')` → `Flatten` → `Linear(36, 64)` → `ReLU` → `Linear(64, 25)` → `T.softmax(..., dim=1)`.
  - `fc2_dims` argument is unused.

### 4.2 [`Algorithms/MADDPG/buffer.py`](../Algorithms/MADDPG/buffer.py) (83 lines)

- **`MultiAgentReplayBuffer(max_size, critic_dims, actor_dims, n_actions, n_agents, batch_size)`**:
  - Pre-allocates circular NumPy buffers for shared `state_memory`, `new_state_memory`, `reward_memory`, `terminal_memory`, plus per-agent `actor_state_memory`, `actor_new_state_memory`, `actor_action_memory`.
  - `store_transition(...)` stores transitions at `index = self.mem_cntr % self.mem_size` (contains an explanatory comment inherited from Phil Tabor's MADDPG template about not re-zeroing actor memory on wrap-around).
  - `sample_buffer()` draws `batch_size` indices without replacement.
  - `ready()` returns `True` once `mem_cntr >= batch_size` (else implicitly `None`).

### 4.3 [`Algorithms/MADDPG/agent.py`](../Algorithms/MADDPG/agent.py) (71 lines)

- **`Agent(agent_idx, chkpt_dir, alpha=0.01, beta=0.01, fc1=64, fc2=64, gamma=0.95, tau=0.01)`**:
  - Names agent `'P0'` or `'P1'`, creates 4 networks (`actor`, `critic`, `target_actor`, `target_critic`), and hard-copies online → target via `update_network_parameters(tau=1)`.
  - `choose_action(observation)` adds scalar `noise = T.rand(1)` to the 25-element softmax output and returns `np.argmax(...)`.
  - `update_network_parameters(tau=None)` blends online and target state dicts with Polyak factor `tau`.
  - `save_models()` / `load_models()` persist all 4 networks per agent.

### 4.4 [`Algorithms/MADDPG/maddpg.py`](../Algorithms/MADDPG/maddpg.py) (106 lines)

- **`MADDPG(env, chkpt_dir, alpha=0.01, beta=0.01, fc1=64, fc2=64, gamma=0.99, tau=0.01)`**:
  - Instantiates two `Agent` instances (`agent_idx = 0, 1`), passing only `agent_idx, alpha, beta, chkpt_dir` (leaving `gamma=0.95`, `tau=0.01`, `fc1=64`, `fc2=64` at `Agent`'s defaults).
  - `choose_action(raw_obs)` returns `[a0, a1]`.
  - `learn(memory)` samples 1,024 transitions, computes target/current policy outputs (concatenating on `dim=0`), updates each agent's critic with MSE against `rewards[:, agent_idx].mean() + agent.gamma * critic_value_`, updates each actor with `-mean(critic(states, mu))`, and runs Polyak target sync.
  - Contains a small `if __name__ == '__main__':` smoke-test block (lines 100–105).

### 4.5 [`Algorithms/MADDPG/train.py`](../Algorithms/MADDPG/train.py) (127 lines)

- Defines unused helper `obs_list_to_state_vector(observation)` (lines 10–14).
- Configures `N_GAMES = 10000`, `MAX_STEPS = 10000`, `batch_size = 1024`, replay `max_size = 100000`, `alpha = 0.01`, `beta = 0.01`, **`evaluate = True`** (line 44).
- Loads checkpoints when `evaluate == True`; skips `maddpg_agents.learn(memory)` when `evaluate == True`; calls `env.render()` on every step while `render_mode=None` (warning spam).
- Injects random moves on `i % 10 != 0 and i < 1000` for both players.
- Calls `maddpg_agents.save_checkpoint()` after the episode loop and plots `plots/num_steps` and `plots/rewards` (both via `plot_learning_curve2`).
- **Working directory:** Run from `Algorithms/MADDPG/` (`cd Algorithms/MADDPG && python train.py`).

### 4.6 [`Algorithms/MADDPG/utils.py`](../Algorithms/MADDPG/utils.py) (17 lines)

- Nearly identical to `PPO/utils.py` (difference: `plot_learning_curve2` title is `'Steps needed to complete the game'` instead of `'Steps to complete the game'`). Also omits `plt.figure()`/`plt.clf()`.

---

## 5. Master Catalog of Known Quirks, Bugs & Gotchas

All items below are **documented directly from the unmodified codebase** so the author can recall every subtle behavior immediately (or fix them cleanly in a future code-refactoring pass).

| Severity | File & Lines | Quirk / Bug Description | Practical Impact |
| :--- | :--- | :--- | :--- |
| **Critical** | `MADDPG/networks.py:25–33` | `CriticNetwork.forward(state, action)` ignores `action`. | Zero gradient reaches MADDPG actors; `P0_actor` / `P1_actor` checkpoints remain at random init (`±0.1665`). |
| **Critical** | `MADDPG/agent.py:29–33` | `noise = T.rand(1)` adds a single scalar to all 25 logits before `np.argmax`. | Scalar shift preserves `argmax`; zero policy exploration once random episodes end (causes flat 175-step plateau). |
| **Critical** | `MADDPG/train.py:44` | `evaluate = True` is committed as default with `render_mode=None`. | Running `MADDPG/train.py` as-is skips all learning (`not evaluate`), logs render warnings every step, and still overwrites checkpoints at the end. |
| **Critical** | `PPO/train.py:40–68` | Random-move branches assign `act`, leaving `action, prob, val` stale when `agent.remember(...)` runs. | On 90% of P1 episodes (and first 100 P2 episodes), PPO stores mismatched `(state, stale_action, stale_log_prob, stale_val, new_reward)` tuples. |
| **Critical** | `Algorithms/main.py:4–5, 48–66` | PPO branch (`var != 0`) uses MADDPG's `ActorNetwork` import and calls `np.argmax(action)` on what would be a `Categorical` object. | Changing `var = 1` crashes unless lines 4–5 are swapped and `Categorical.probs` is extracted before `argmax`. |
| **High** | `MADDPG/train.py:92` & `buffer.py:48–50` | Passes single `(5,5,8)` `obs` as `raw_obs`; `raw_obs[agent_idx]` slices rows 0 & 1 `(5,8)` and broadcasts across all 5 rows. | Per-agent replay states contain tiled single-row strips instead of full 5×5 boards. |
| **High** | `MADDPG/maddpg.py:80–83` | Uses `rewards[:, agent_idx].mean()` (scalar batch mean) and comments out `critic_value_[dones] = 0.0`. | Bellman targets average away per-transition rewards and bootstrap past terminal states. |
| **High** | `PPO/train.py:11` | `alpha = 0.5` overrides `Agent`'s default `0.0003`. | Extremely aggressive Adam step size; critic weights grow to `~443`. |
| **High** | `PPO/train.py:64–76` | `agent.remember(..., done, ...)` runs before `done = any(env.terminations.values())`. | Terminal transitions are stored with `done=False`, causing GAE to bootstrap across episode boundaries. |
| **Medium** | `environment.py:137–194` | Uniform critical mass of 4 on corners/edges/center, and illegal moves silently `pass` with `0` reward. | Diverges from classic Chain Reaction rules; unmasked RL agents can stall by picking opponent cells repeatedly. |
| **Medium** | `environment.py:90, 115` | `reset()` allocates `board_history` as `(5,5,40)`, so `observe()` returns `(5,5,48)` instead of declared `(5,5,40)`. | Violates PettingZoo's `observation_space` check (unused by RL scripts since they read `env.board`). |
| **Medium** | `environment.py:155–159` | `burst_list['not_done'].remove(tile)` mutates list during `for` iteration. | Skips alternating tiles per inner pass (still finishes via outer `while`, just out of FIFO order). |
| **Medium** | `environment.py:402–409` | `_render_gui()` blocks for `MOUSEBUTTONDOWN`, lacks `pygame.QUIT`, and hardcodes `160` px cell divisor. | Requires clicks to advance AI turns in `main.py`; window X button does not exit; breaks if `screen_height != 800`. |
| **Medium** | `PPO/utils.py` & `MADDPG/utils.py` | Missing `plt.figure()` / `plt.clf()` before plotting. | Sequential plots overlay steps + P1 score + P2 score onto the same PNG canvas. |
| **Low** | `PPO/train.py:62, 77–81` | Single `score` accumulates both players' rewards; `env.agent_selection` print reports loser instead of winner. | Score plots reflect combined P1+P2 per-step cumulative rewards; console winner message is inverted. |
| **Low** | `MADDPG/maddpg.py:15–18` | `MADDPG.__init__` accepts `gamma=0.99, tau, fc1, fc2` but does not pass them to `Agent(...)`. | `Agent` silently stays on `gamma=0.95`. |
| **Low** | `requirements.txt` | Lists `pettingzoo`, `pygame`, `torch/torchvision/torchaudio`, omitting `matplotlib`. | Running `train.py` requires `pip install matplotlib` in addition to `requirements.txt`. |
| **Low** | Repo root / `Algorithms/` | 3 identical copies of `ChainReaction_environment/` and tracked `__pycache__/*.pyc` binaries. | Works out-of-the-box per folder without packaging, but edits must be mirrored across all 3 copies. |
