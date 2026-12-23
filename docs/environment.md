# Chain Reaction Environment Specification

Complete reference for `ChainReactionEnvironment` implemented in [`Algorithms/ChainReaction_environment/env/environment.py`](../Algorithms/ChainReaction_environment/env/environment.py) (414 lines; identical copies also live under `Algorithms/PPO/` and `Algorithms/MADDPG/`).

---

## 1. Environment Metadata & PettingZoo Interface

`ChainReactionEnvironment` subclasses `pettingzoo.AECEnv` (Agent-Environment Cycle — strictly turn-based).

| Property | Value in Code | Notes |
| :--- | :--- | :--- |
| Environment Name | `"ChainReaction_v0"` | Defined in `metadata["name"]` |
| Agents (`self.agents`) | `["P1", "P2"]` | 2-player competitive zero-sum game |
| Turn Order | Strict alternation via `agent_selector` | `P1` always moves first (`num_steps = 0`) |
| Parallelizable | `False` | `metadata["is_parallelizable"] = False` |
| Grid Dimensions | **5 × 5** (25 cells) | Hardcoded `5` across `board`, `step()`, `burst()`, and `_render_gui()` |
| Action Space | `gymnasium.spaces.Discrete(25)` | Integers `0` through `24` |
| Declared Observation Space | `Dict({"observation": Box(0,1,(5,5,40),bool), "action_mask": Box(0,1,(25,),int8)})` | See Section 3 for shape mismatch & actual RL usage |
| Declared Render Modes | `["human", "ansi", "rgb_array", None]` | Only `"human"` and `None` are actually implemented |
| Render FPS | `2` | `metadata["render_fps"] = 2` |

---

## 2. Coordinate System & Action Mapping

A discrete action $a \in \{0, 1, \dots, 24\}$ maps to 2D board coordinates `(x_coord, y_coord)` via row-major division:

```python
x_coord = action // 5   # Vertical row index:    0 (top) .. 4 (bottom)
y_coord = action % 5    # Horizontal col index:  0 (left) .. 4 (right)
```

Grid index layout (values of `action`):

```text
      col 0  col 1  col 2  col 3  col 4   (y_coord)
row 0 [  0,     1,     2,     3,     4 ]
row 1 [  5,     6,     7,     8,     9 ]
row 2 [ 10,    11,    12,    13,    14 ]
row 3 [ 15,    16,    17,    18,    19 ]
row 4 [ 20,    21,    22,    23,    24 ]
(x_coord)
```

This matches the Pygame mouse-click handler in `_render_gui()`:
- Pixel click `(x_, y_)` maps to `action = (x_ // 160) + (y_ // 160) * 5`.
- Rendering draws `self.board[X % 5, X // 5, Z + 2]` at pixel coordinates `pos_x = (X // 5) * cell_size[0]` and `pos_y = (X % 5) * cell_size[1]`.
- Thus `x_coord` corresponds to screen Y (row) and `y_coord` corresponds to screen X (column) consistently across clicking, stepping, and drawing.

---

## 3. State & Observation Encoding

### 3.1 Single-Frame Board Tensor (`self.board`, shape `(5, 5, 8)`)

Each of the 25 cells is encoded across **8 binary channels**:

| Channel | Meaning | Indexing Formula in Code |
| :---: | :--- | :--- |
| `0` | `P1` owns cell (`1` if `P1` has 1–3 orbs here, else `0`) | `current_index % 2` (for `P1`, `idx = 0`) |
| `1` | `P2` owns cell (`1` if `P2` has 1–3 orbs here, else `0`) | `current_index % 2` (for `P2`, `idx = 1`) |
| `2` | `P1` has **1** orb | `(0 % 2) * 3 + 2 = 2` |
| `3` | `P1` has **2** orbs | `(0 % 2) * 3 + 3 = 3` |
| `4` | `P1` has **3** orbs | `(0 % 2) * 3 + 4 = 4` |
| `5` | `P2` has **1** orb | `(1 % 2) * 3 + 2 = 5` |
| `6` | `P2` has **2** orbs | `(1 % 2) * 3 + 3 = 6` |
| `7` | `P2` has **3** orbs | `(1 % 2) * 3 + 4 = 7` |

- **Mutual exclusivity:** At any valid state, at most one ownership channel (`0` or `1`) and at most one orb-count channel (`2..7`) is `1` at a given cell `(r, c)`. The helper `self.cleaner(x, y)` zeros channels `2..7` before writing a new orb count.
- **Dtype note:** `__init__` allocates `self.board = np.zeros((5, 5, 8), dtype=bool)`, whereas `reset()` overwrites it with `np.zeros(shape=(5, 5, 8))` (default `float64`).

### 3.2 Board History Buffer (`self.board_history`) & `observe()` Discrepancy

The environment maintains a stacked history tensor `self.board_history`:

- In `__init__`: initialized with shape `(5, 5, 32)` (`dtype=bool`).
- In `reset()`: re-initialized with shape `(5, 5, 40)` (`dtype=bool`).
- At the end of every `step()`:
  ```python
  self.board_history = np.dstack((self.board, self.board_history[:, :, :32]))
  ```
  This keeps the **5 most recent board frames** (`5 × 8 = 40` channels):
  - `board_history[:, :, 0:8]` → board **after** the current move ($t$)
  - `board_history[:, :, 8:16]` → board **before** the current move ($t-1$) — used directly for intermediate reward calculation!
  - `board_history[:, :, 16:40]` → frames $t-2$, $t-3$, $t-4$.

**Two important observation caveats:**
1. **Shape mismatch in `observe(agent)`:** `observe()` stacks `np.dstack((self.board, self.board_history))`. Because `reset()` sets `board_history` to `(5, 5, 40)`, `observe()` returns a **`(5, 5, 48)`** tensor rather than the `(5, 5, 40)` declared in `observation_space()`.
2. **RL agents bypass `observe()` and `action_mask`:** `observe()` builds an `action_mask` of shape `(25,)` with `1` on every cell where the opponent's ownership channel `(current_index + 1) % 2 == 0`. However, **neither `PPO/train.py`, `MADDPG/train.py`, nor `Algorithms/main.py` ever calls `env.observe()` or applies `action_mask`**. All RL scripts directly access `env.board` (shape `(5, 5, 8)` — current frame only).

---

## 4. Game Rules, Critical Mass & Chain Explosion Mechanics

### 4.1 Uniform Critical Mass (Key Difference from Classic Chain Reaction)

| Cell Position | Neighbors (`burst` spill targets) | Classic Chain Reaction Critical Mass | **This Environment's Critical Mass** |
| :--- | :---: | :---: | :---: |
| Corner (4 cells) | 2 | 2 (bursts on 2nd orb) | **4** (holds 1–3 orbs; bursts on **4th** orb) |
| Edge (12 cells) | 3 | 3 (bursts on 3rd orb) | **4** (holds 1–3 orbs; bursts on **4th** orb) |
| Interior (9 cells) | 4 | 4 (bursts on 4th orb) | **4** (holds 1–3 orbs; bursts on **4th** orb) |

Every cell on the 5×5 grid follows the exact same state machine: `0 -> 1 -> 2 -> 3 -> burst (reset to 0)`. When a corner or edge cell bursts, orbs only propagate to existing in-bounds orthogonal neighbors (`x > 0`, `x < 4`, `y > 0`, `y < 4`), meaning 2 orbs (corner) or 1 orb (edge) leave the board.

### 4.2 Invalid-Move Handling

If the active player selects a cell currently owned by the opponent:
```python
if self.board[x_coord, y_coord, (current_index + 1) % 2] == 1:
    pass  # Move silently wasted; board unchanged; turn passes to opponent
```
- **No negative penalty** is applied for illegal moves.
- **No retry** is granted: `board_history` duplicates the unchanged board, reward is `0`, `num_steps` increments, and control switches to the opponent.
- Because the PPO and MADDPG policies do not apply `action_mask`, choosing an opponent's cell wastes turns (and can lead to long games or infinite loops unless truncated externally).

### 4.3 Step & Iterative Chain-Reaction Resolution

```mermaid
flowchart TD
    START["step(action): decode (x = a//5, y = a%5)"] --> DEAD{"Already terminated or truncated?"}
    DEAD -- Yes --> WDS["_was_dead_step(action)"]
    DEAD -- No --> LEGAL{"Opponent owns (x, y)?"}
    LEGAL -- Yes --> WASTE["pass (move wasted; board unchanged)"]
    LEGAL -- No --> OWN{"Empty, 1, 2, or 3 friendly orbs?"}
    OWN -- Empty --> SET1["Set owner = current; cleaner(); orb count = 1"]
    OWN -- "1 orb" --> SET2["cleaner(); orb count = 2"]
    OWN -- "2 orbs" --> SET3["cleaner(); orb count = 3"]
    OWN -- "3 orbs" --> QUEUE["cleaner(); owner = 0; append (x,y) to burst_list not_done"]

    QUEUE --> LOOP{"burst_list not_done non-empty?"}
    LOOP -- Yes --> POP["Move tile to burst_list done; call burst(tx, ty)"]
    POP --> NEIGH["For each in-bounds orthogonal neighbor: empty->claim 1; friendly->inc; opponent->flip+inc; 3 orbs->clear & queue if not in done"]
    NEIGH --> LOOP

    WASTE --> HIST
    SET1 --> HIST
    SET2 --> HIST
    SET3 --> HIST
    LOOP -- No --> HIST["Stack self.board onto board_history (keep 5 frames = 40 ch)"]

    HIST --> WIN{"num_steps > 2 AND opponent has 0 tiles?"}
    WIN -- Yes --> TERM["terminations = True; Winner +1000, Loser -1000"]
    WIN -- No --> REW["Active reward = prev_opp_tiles - curr_opp_tiles; Inactive = 0"]
    TERM --> NEXT["agent_selection = next(); _accumulate_rewards(); num_steps += 1"]
    REW --> NEXT
```

### 4.4 Subtle Burst Implementation Details

1. **At-most-once burst per tile per turn (infinite-loop safeguard):**
   When a neighbor with 3 orbs overflows during a burst, it is only queued if `(x_current, y_current) not in self.burst_list['done']`. Consequently, a chain reaction can never loop infinitely within a single move, even if the entire board is packed with 3-orb cells — at most 25 bursts can occur in a single turn.
2. **Opponent tile conversion during bursts:**
   When a bursting cell spills into an opponent-owned cell `(nx, ny)`:
   - Opponent ownership channel is cleared (`0`), active player ownership channel is set (`1`).
   - If the opponent had `1` orb → becomes active player's `2` orbs.
   - If the opponent had `2` orbs → becomes active player's `3` orbs.
   - If the opponent had `3` orbs → cleared (`owner = 0`) and triggers a secondary burst (if not already in `burst_list['done']`).
3. **List mutation while iterating (`step()` lines 155–159):**
   ```python
   while len(self.burst_list['not_done']) != 0:
       for tile in self.burst_list['not_done']:
           self.burst_list['not_done'].remove(tile)
           self.burst_list['done'].append(tile)
           self.burst(tile[0], tile[1])
   ```
   Removing from `self.burst_list['not_done']` while iterating over it skips every other index within a single `for` pass. Because it is wrapped in `while len(self.burst_list['not_done']) != 0:`, no queued cell is lost, though cascade ordering is interleaved rather than strict FIFO breadth-first order. (Also note a cell can theoretically be appended twice to `not_done` before it reaches `done` if two simultaneous neighbors push it over 3 orbs — though once it bursts and resets to 0 orbs, only its first entry triggers a full burst from 3 orbs, while a duplicate entry would burst again from whatever state it currently holds.)

---

## 5. Reward Structure & Termination Logic

> **Correction vs. Original README:** The original README (`archived/README.md`) stated terminal rewards of `+100` / `-100`. Verification of `environment.py` (lines 171–179) confirms the actual rewards are **`+1000` / `-1000`**.

### 5.1 Exact Reward Formula (Code-Verified)

| Condition | `rewards['P1']` | `rewards['P2']` | Code Location |
| :--- | :---: | :---: | :--- |
| **`P1` wins** (`game_over` on `P1` turn) | **`+1000`** | **`-1000`** | `environment.py:171–176` |
| **`P2` wins** (`game_over` on `P2` turn) | **`-1000`** | **`+1000`** | `environment.py:171–179` |
| **Non-terminal `P1` turn** | `sum(board_history[:,:,9]) - sum(board[:,:,1])` | `0` | `environment.py:181–184` |
| **Non-terminal `P2` turn** | `0` | `sum(board_history[:,:,8]) - sum(board[:,:,0])` | `environment.py:186–189` |

**How the intermediate reward works:**
- Immediately before reward calculation, `step()` shifts `self.board` into `board_history[:, :, 0:8]`, pushing the **pre-move board** into `board_history[:, :, 8:16]`.
- `board_history[:, :, 8]` is `P1`'s pre-move ownership plane; `board_history[:, :, 9]` is `P2`'s pre-move ownership plane.
- Therefore, on a non-terminal turn, the acting player receives **+1 for every opponent-owned tile captured or cleared** during that turn's chain reaction (and `0` on a quiet placement or illegal move).
- On the very first turn (`num_steps == 0`), `board_history[:, :, 8:16]` is all zeros and `board[:, :, 1]` is all zeros, yielding `0`.

### 5.2 Termination Condition (`environment.py:164–167`)

```python
if self.num_steps > 2:
    if np.all(self.board[:, :, (current_index + 1) % 2] == np.zeros(shape=(5, 5))):
        game_over = True
        print(f"{current_agent} made the winning play! Game Over!!")
```

- **Grace period (`num_steps > 2`):** Win checking is skipped on `num_steps = 0` (`P1`'s 1st move), `num_steps = 1` (`P2`'s 1st move), and `num_steps = 2` (`P1`'s 2nd move), ensuring both players have had a turn before elimination can trigger.
- **Trigger:** Starting at `num_steps == 3` (`P2`'s 2nd move) and onward, if the opponent owns zero tiles after the active player's move and chain reaction resolve, `terminations` is set to `{'P1': True, 'P2': True}`.
- **Edge case:** If `P2` wastes its first move (`num_steps == 1`) on `P1`'s single tile (illegal move), `P2` has 0 tiles; if `P2` also fails to place legally on `num_steps == 3`, `P1` wins immediately on `num_steps == 4` (explaining the occasional 4–5 step games visible in `Algorithms/PPO/plots/agent_steps_ppo.png`).

---

## 6. Pygame GUI Rendering & Input Quirks

When initialized with `render_mode="human"` (default `screen_height=800`):

- **Window:** `800 × 800` Pygame display titled `"CHAIN REACTION"` (`cell_size = (160.0, 160.0)`).
- **Visual Assets** (`env/images/`):
  - `grid.jpg` — background grid scaled to `(800, 800)`.
  - `team_a_1.jpg`, `team_a_2.jpg`, `team_a_3.jpg` — stylized **blue** digits `1`, `2`, `3` representing `P1` orb counts.
  - `team_b_1.jpg`, `team_b_2.jpg`, `team_b_3.jpg` — stylized **green** digits `1`, `2`, `3` representing `P2` orb counts.
  - *(Note: The sprite files are PNG-encoded images saved with `.jpg` extensions; Pygame's SDL_image loader reads them by header rather than extension.)*
- **Blocking Mouse-Click Loop Inside `_render_gui()` (`environment.py:402–409`):**
  ```python
  windowRunning = True
  while windowRunning:
      for event in pygame.event.get():
          if event.type == pygame.MOUSEBUTTONDOWN:
              x_, y_ = pygame.mouse.get_pos()
              action = (x_ // 160) + (y_ // 160) * 5
              self.infos[self.agent_selection] = action
              windowRunning = False
  ```
  **Consequences to keep in mind:**
  1. `reset()` calls `self.render()`, so the Pygame window blocks immediately for `P1`'s opening click before `agent_iter()` even starts.
  2. `step()` switches `agent_selection` and calls `self.render()`, meaning **every turn blocks on a mouse click** — even when `P2` is controlled by a neural network in `Algorithms/main.py` (where the click unblocks the frame and is then ignored by the AI branch).
  3. **No `pygame.QUIT` handler:** Clicking the window close button does not break the `while windowRunning:` loop.
  4. **Hardcoded `160` divisor:** Mouse coordinates divide by literal `160`, assuming `screen_height == 800`. Passing any other `screen_height` misaligns click targets from rendered grid cells.
  5. **Unsupported declared modes:** Passing `render_mode="ansi"` or `render_mode="rgb_array"` passes `__init__`'s assertion but raises `ValueError` inside `render()`.
