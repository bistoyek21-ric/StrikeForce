# StrikeForce: AI Agent Battle Arena 🎮🤖

> A research-oriented multiplayer battle game where you train AI agents to compete in a zombie-infested arena!

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)

## 🌟 Overview

**StrikeForce** is not just a game—it's a comprehensive AI training environment disguised as an intense survival shooter! Battle zombies, compete against other players, and most importantly: **train your own AI agent** to master the battlefield.

Whether you're an AI researcher looking for a challenging RL/IL environment, a student learning about neural networks, or just someone who loves competitive games, StrikeForce offers something unique:

- 🧠 **Train custom AI agents** using PyTorch/LibTorch, imitation learning, and reinforcement learning
- 🎯 **Multiple game modes**: Solo, Timer, Squad, Battle Royale, and AI Battle Royale
- 🌐 **Online multiplayer** support with a dedicated server
- 💾 **Crowdsourced training** - share and improve AI models collaboratively
- 🎨 **Visual interface** powered by SFML 3 with real-time rendering
- 🔄 **Version control** for AI checkpoints via a centralized API server
- 🏆 **StrikeForce Competition** - a public multi-agent battle royale for agents built by different teams

---

## 📋 Table of Contents

1. [Introduction](#-introduction)
2. [Quick Start](#-quick-start)
3. [Game Features](#-game-features)
4. [Creating Custom AI Agents](#-creating-custom-ai-agents)
5. [Observation Space Design](#-observation-space-design-common-in-all-bots)
6. [Training Your Agent](#-training-your-agent)
7. [Server & Online Play](#-server--online-play)
8. [API Server for Version Control](#-api-server-for-version-control)
9. [Custom Map Design](#-custom-map-design)
10. [Project Structure](#-project-structure)
11. [Research Context](#-research-context)
12. [StrikeForce Competition](#-strikeforce-competition)
13. [Technical Details](#-technical-details)
14. [Citation](#-citation)

---

## 🎮 Introduction

**StrikeForce** is a tactical 2D environment designed for research in imitation learning, multi-agent learning, human-AI interaction, and crowdsourced training. This guide focuses on **how to use and customize the environment** for your own research needs.

### Key Features

- 🎯 **Fully Customizable**: Modify observations, actions, maps, and agent architectures
- 🧠 **Research-Ready**: Built for imitation learning and human-in-the-loop experiments
- 💾 **Resource-Efficient**: CPU-only; the full client peaks at about 110 MB resident memory and roughly 11% of one laptop core (reference machine: Intel Core i7-8550U); training memory depends on your agent
- 🌐 **Crowdsourcing-Ready**: Built-in API server for distributed training
- 📊 **Reproducible**: Deterministic simulation with seed control and frame-level replay logging

---

## 🚀 Quick Start

### Prerequisites

You need a C++17 compiler, `curl`, `7z`, **SFML 3.x**, and **LibTorch** (2.0.0 is the recommended version). Note that SFML 2.x (what `apt install libsfml-dev` gives you on Ubuntu 22.04/24.04) will **not** compile the project.

```bash
git clone https://github.com/bistoyek21-ric/StrikeForce.git
```

The step-by-step setup for Linux, macOS, and Windows (via WSL2) — including the environment variables that make the single build command work — is in **[`INSTALLDEP.md`](INSTALLDEP.md)**. Follow it before building.

### Test Account (Skip Tutorial)

Don't want to start from scratch? Use this pre-configured account:

- **Username**: `1`
- **Password**: `1`

This account has already progressed through early levels and has some items unlocked!

### Build & Run

Once your environment variables are set (see `INSTALLDEP.md`), the whole build is one command, run from inside `StrikeForce-client`:

```bash
cd StrikeForce-client
g++ -std=c++17 main.cpp -o app \
    -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda \
    -lsfml-graphics -lsfml-window -lsfml-system && ./app
# Add -lws2_32 on Windows (native toolchains)
```

`-ltorch_cuda` and `-lc10_cuda` are required by the command even on CPU-only machines; `INSTALLDEP.md` explains how to satisfy them with the `cu117` LibTorch build or with stub libraries. Run `./app` from inside `StrikeForce-client`: the game reads `./map`, `./Items`, `./accounts`, and the font `./DejaVuSansMono.ttf` relative to the current directory. The first compile is slow (LibTorch headers are huge).

### First Steps

1. **Create an account** (or use the test account above)
2. **Try Solo Mode** - Learn the controls manually
3. **Visit the Shop** - Buy weapons and items
4. **Play with AI** - Let your agent learn!

---

## 🎮 Game Features

### Game Modes

| Mode | Description | Victory Condition |
|------|-------------|-------------------|
| **Solo** | Face increasing waves of zombies | Kill 5×(level+1) enemies |
| **Timer** | Survival against the clock | Stay alive + meet kill quota within the time budget |
| **Squad** | 5v5 team battles with NPCs | Eliminate rival team |
| **Battle Royale** | Online multiplayer chaos | Last team standing |
| **AI Battle Royale** | Watch AI agents fight! | Spectate mode |

### Action Space Reference

The environment accepts commands at the character level. The full human command set is listed below (28 keys, plus a few UI keys such as help and backpack view; the exact set is defined in `gameplay.hpp`). The shipped example plugin (`bot-bc-fap`) uses only a **7-action subset**, `"+xeawsd"`; your plugin may use any subset you like.

#### Movement & Orientation (7 keys)
```cpp
'+' : No-op (do nothing)
'w' : Move up
's' : Move down
'a' : Move left
'd' : Move right
'q' : Turn left (rotate counterclockwise)
'e' : Turn right (rotate clockwise)
```

#### Combat Actions (2 keys)
```cpp
'z' : Punch (melee attack in facing direction)
'x' : Shoot with selected item (weapon/throwable)
```

#### Item Selection - Consumables (4 keys)
```cpp
'f' : Select energy_drink    (stamina boost)
'g' : Select first_aid_box   (HP restoration)
'h' : Select food_package    (HP + stamina)
'j' : Select zombie_vaccine  (major HP + effect removal)
```

#### Item Selection - Throwables (4 keys)
```cpp
'k' : Select gas             (area damage)
'l' : Select flash_bang      (stun effect)
';' : Select acid_bomb       (damage over time)
'\'' : Select stinger        (high single-target damage)
```

#### Item Selection - Weapons (8 keys)
```cpp
'c' : Select push_dagger
'v' : Select wing_tactic
'b' : Select F_898
'n' : Select lochabreask
'm' : Select AK_47
',' : Select M416
'.' : Select MOSSBERG
'/' : Select AWM
```

#### Item Usage & Tactical (3 keys)
```cpp
'u' : Use/consume selected item
'[' : Place block (defensive wall)
']' : Place portal (teleportation point)
```

### Controls Summary

```
Movement:  w/a/s/d  or  8/4/2/6 (NumPad)
Turn:      q (left), e (right)
Shoot:     x (use selected item), z (punch)
Block:     [ (place block)
Portal:    ] (place portal)
Items:     f/g/h/j (consumables)
           k/l/;/' (throwables)
           c/v/b/n/m/,/.// (weapons)
Use:       u (consume selected item)
UI:        0 (help), - (backpack), F/O (fullscreen)
Agent:     3 (toggle manual/auto mode)
           Space (pause rendering in auto mode)
```

---

## 🤖 Creating Custom AI Agents

### File Structure

Your custom agent consists of two files:

```
StrikeForce-client/bots/
└── bot-X/              # Your bot folder
    ├── Agent.hpp       # AI implementation
    └── Custom.hpp      # Game integration
```

(Bots that need a separate network definition, such as `bot-bc-fap`, also keep a `Modules.hpp`.)

### Step 1: Create Your Bot Folder

```bash
cd StrikeForce-client/bots
cp -r bot-0 bot-my-agent  # Start from template
```

### Step 2: Implement `Agent.hpp`

**Minimum Required Interface** (three methods used by the simulation loop):

```cpp
class Agent {
public:
    // Constructor - initialize your AI
    Agent(bool training = true) { }

    // Destructor - save models, cleanup
    ~Agent() { }

    // Main decision function
    // obs: observation vector produced by your Custom.hpp encoder
    // Returns: action index into your plugin's own action string
    int predict(const std::vector<float>& obs) {
        // Your AI logic here
        return action_index;
    }

    // Update after the action is applied
    // action: what was done
    // imitate: was it a manual (human) action?
    void update(int action, bool imitate) {
        // Learn from this step
    }

    // Queried each frame: read human keyboard input (true) or use plugin output (false)
    bool is_manual() {
        return false;
    }
};
```

The agent is created in `gameplay::prepare` and destroyed at match teardown. Episode serialization, if you use it, is entirely up to the plugin.

**Example action mappings** (the mapping lives in your `Custom.hpp`; the environment does not enforce it):

```cpp
// bot-bc-fap (7 actions): "+xeawsd"
0: '+' Do nothing
1: 'x' Attack with selected weapon
2: 'e' Turn right
3: 'a' Move left
4: 'w' Move up
5: 's' Move down
6: 'd' Move right

// 9-action template: "+xzqeawsd"
0: '+' Do nothing
1: 'x' Attack with selected weapon
2: 'z' Punch
3: 'q' Turn left
4: 'e' Turn right
5: 'a' Move left
6: 'w' Move up
7: 's' Move down
8: 'd' Move right
```

### Step 3: Implement `Custom.hpp`

**Required Functions:**

```cpp
namespace Environment::Field {
    // Initialize agent before game
    void gameplay::prepare(Environment::Character::Human& player) {
        action = "+xeawsd";               // your action string
        player.agent = new Agent(true);   // true = training mode
        player.set_agent_active();
    }

    // Get action from agent
    char gameplay::bot(Environment::Character::Human& player) const {
        if (!player.get_active_agent())
            return '+';  // Do nothing

        // 1. Extract game state (see "Observation Space Design" below)
        std::vector<float> obs = extract_observations(player);

        // 2. Get agent's decision
        int a = player.agent->predict(obs);

        // 3. Return the corresponding command character
        return action[a];
    }

    // Custom rendering / per-frame bookkeeping (optional)
    void gameplay::view() const {
        // Additional visual feedback
    }
}
```

### Step 4: Connect Your Bot

Edit `selected_agent.hpp`:

```cpp
#include "./bots/bot-my-agent/Agent.hpp"
```

Edit `selected_custom.hpp`:

```cpp
#include "bots/bot-my-agent/Custom.hpp"
```

These two files each contain a single `#include`; pointing them at a different plugin swaps the policy and observation encoder without touching `gameplay.hpp`, `menu.hpp`, `enter.hpp`, or `Character.hpp`.

### Step 5: Compile & Test

```bash
g++ -std=c++17 main.cpp -o app \
    -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda \
    -lsfml-graphics -lsfml-window -lsfml-system && ./app
# add -lws2_32 on Windows
```

---

## 👁️ Observation Space Design (Common in all bots)

The environment exposes the full grid state each frame; turning it into an observation tensor is the plugin's job. The shipped example plugin (`bots/bot-bc-fap/Custom.hpp`) builds an **egocentric 31×31 crop** of the current floor centered on the agent, with **32 per-cell feature channels**, giving a **32 × 31 × 31** (30,752-element) observation per frame. Cells outside the map are padded with an empty node (no wrap-around). Feature values above 5.0 are passed through a bounded squashing transform, `10 − 10 / (β(x − 5) + 2)` with β = 1; values at or below 5.0 are unchanged.

The `describe()` function in `Custom.hpp` encodes **one cell** into 32 channels:

```cpp
std::vector<float> describe(const node &cell,
                           const Environment::Character::Human &player) {
    std::vector<float> res;

    // 7 features: object type
    res.push_back(cell.s[0] || cell.s[1]);  // Character or zombie
    res.push_back(cell.s[2]);               // Bullet
    res.push_back(cell.s[3]);               // Wall / block
    res.push_back(cell.s[4]);               // Chest
    res.push_back(cell.s[5] || cell.s[6]);  // Portal in/out
    res.push_back(cell.s[7]);               // Temporary object
    res.push_back(cell.s[10]);              // Temporary-damage (destructible) flag

    // 4 features: character situation (ally / enemy / NPC / zombie)
    std::vector<float> sit = {0, 0, 0, 0};
    if (cell.s[0]) {
        int t = cell.human->get_team();
        if (!t) sit[2] = 1;                           // NPC
        else if (t == player.get_team()) sit[0] = 1;  // Ally
        else sit[1] = 1;                              // Enemy
    }
    if (cell.s[1]) sit[3] = 1;                        // Zombie
    for (int i = 0; i < 4; ++i)
        res.push_back(sit[i]);

    // 4 features: occupant stats (normalized)
    // kills/20, blocks/20, portals/20, active-portal flag

    // ... continues for 32 total channels ...

    return res;  // Feature vector for ONE cell
}
```

**Feature Channels (32 total):**

```cpp
// Channels 0-6: Object type
[0]  = Character or zombie present
[1]  = Bullet
[2]  = Wall / block
[3]  = Chest (item pickup)
[4]  = Portal (in/out)
[5]  = Temporary object
[6]  = Temporary-damage (destructible) flag

// Channels 7-10: Character situation
[7]  = Ally
[8]  = Enemy
[9]  = NPC
[10] = Zombie

// Channels 11-14: Occupant stats
[11] = Kill count (normalized)
[12] = Blocks available (normalized)
[13] = Portals available (normalized)
[14] = Portal active

// Channels 15-18: Passability, destructibility, HP
[15] = Passable by humans
[16] = Passable by bullets
[17] = Destroyable by shooting
[18] = Health points (normalized)

// Channels 19-26: Attack properties
[19]    = Is bullet
[20-23] = Attack direction (one-hot / range-weighted)
[24]    = Attack damage
[25]    = Attack effect
[26]    = Stamina

// Channels 27-29: Consumable item properties
[27] = Stamina boost
[28] = Effect boost
[29] = HP boost

// Channels 30-31: Occupant debuffs
[30] = Accrued damage
[31] = Accrued effect
```

The example plugin also reads the agent's own cell (indices `FIXED_ROW = FIXED_COL = 15`) as a non-spatial status vector and receives its own previous action as a one-hot vector. These are plugin choices, not properties the environment enforces on all agents.

---

## 🎓 Training Your Agent

### Macros

Control behavior in `macros.hpp`:

```cpp
//#define CROWDSOURCED_TRAINING

//#define DISTRIBUTED_LEARNING

//#define FREEZE_REWARDNET_BLOCK
//#define TL_IMPORT_REWARDNET
//#define FREEZE_TL_BLOCK

//#define FREEZE_AGENT_BLOCK

//#define USE_AGENT_IN_SQUAD_NPCS

//#define AUTOMATIC

//#define HIGHLY_OPTIMIZED   // disables rendering entirely (headless)

#define SLOWMOTION

//#define DATA_GATHERING_MODE

#define DATASET "datasets/bot-bc"
```

### Example: GAIL (bot-1)

The included `bot-1` demonstrates a complete PPO implementation with:

- **RewardNet**: Learns to score actions (human vs agent)
- **AgentModel**: Policy + value network with GRU memory
- **Transfer Learning**: Shares CNN/GRU layers between networks
- **Crowdsourced Training**: Syncs via API server

```cpp
// Key components
AgentModel model;           // Policy network
RewardNet reward_net;       // Reward learning
std::vector<float> rewards; // Episode rewards
std::vector<int> actions;   // Action history
```

### Example: Behavioral Cloning with FAP (bot-bc-fap)

`bot-bc-fap` is a behavioral-cloning policy trained from human demonstrations (`DATA_GATHERING_MODE` + `DATASET`). See [Research Context](#-research-context) for its architecture and the repair and multi-agent extensions built on top of it.

---

## 🌐 Server & Online Play

### Hosting a Match Server

```bash
cd ../StrikeForce-server
g++ -std=c++17 server.cpp -pthread -ltbb -o app_server
./app_server
# in some settings -ltbb is not needed and on Windows -lws2_32 is required
```

**Configuration:**
```
Is it global or local? G/local
Listening on port: 8080
Choose password: mypassword123
Number of players (n): 4
Number of teams (m): 2
Team assignments: 1 1 2 2
```

The server authenticates each connection against the session password, broadcasts a shared timebase and serial number (so every client derives the same deterministic RNG stream), relays one command byte per alive player per frame, and declares the winner when one team remains (a draw if all players are eliminated). The receive timeout is 500 ms per player.

### Joining a Match

1. Select **"Join Battle Royale"** from menu
2. Enter server IP (displayed by host)
3. Enter port (8080)
4. Enter password
5. Wait for all players to connect

### Match Logging

When compiled with `-DLOGGING`, server saves:
```
<timestamp>_<serial>/
├── match_log.txt        # Game events
├── actions-0.txt        # Player 0 actions
├── actions-1.txt        # Player 1 actions
└── ...
```

---

## 💾 API Server for Version Control

### What is the API Server?

The API server (`server.py`) provides:

- **Backup Management**: Store AI model checkpoints
- **Crowdsourced Training**: Share improvements across users
- **Version Control**: Track model evolution with parent-child lineage

### Setup

```bash
cd ../
git clone https://github.com/bistoyek21-ric/StrikeForceAPI.git
cd StrikeForceAPI
pip install flask pycryptodome
python server.py
```

Server runs on `http://0.0.0.0:8080` by default.

### API Endpoints

#### Admin Endpoints (Require API Key)

```bash
# Add a new bot
curl -X POST "http://SERVER_URL/StrikeForce/admin/add_bot?admin_key=YOUR_KEY&bot=my-bot"

# Upload backup
curl -X POST -F "file=@backup.zip" \
  "http://SERVER_URL/StrikeForce/admin/add_backup?admin_key=YOUR_KEY&bot=my-bot"

# Delete backup
curl -X POST \
  "http://SERVER_URL/StrikeForce/admin/delete_backup?admin_key=YOUR_KEY&bot=my-bot&serial=abc123"

# Delete a bot (and all backups)
curl -X POST \
  "http://SERVER_URL/StrikeForce/admin/delete_bot?admin_key=YOUR_KEY&bot=my-bot"
```

#### Client Endpoints

```bash
# Request a backup
curl -o backup.zip "http://SERVER_URL/StrikeForce/api/request_backup?bot=my-bot"

# Submit trained backup
curl -X POST -F "file=@backup.zip" \
  "http://SERVER_URL/StrikeForce/api/return_backup"
```

### Client Integration

With `CROWDSOURCED_TRAINING` defined:

```cpp
// At agent startup
request_and_extract_backup("bots/bot-1/backup", "bot-1");

// At agent shutdown (after training)
zip_and_return_backup("bots/bot-1/backup");
```

**Backup Structure:**
```
bots/bot-1/backup/
├── agent_backup/
│   ├── model.pt
│   ├── optimizer.pt
│   └── agent_log.log
├── reward_backup/
│   ├── model.pt
│   ├── optimizer.pt
│   └── reward_log.log
└── metadata.enc
```

---

## 🗺️ Custom Map Design

### Map File Format

Maps are stored in `StrikeForce-client/map/` as text files. Example from `floor1.txt`:

```
####################^ 2 ^ 2 #################
#.................#.....O....#....#.....#...
#.................#..........#....#.....#...
#.................#..........##..####..##...
```

### Map Symbols

| Symbol | Meaning |
|--------|---------|
| `#` | Solid wall (impassable) |
| `.` | Empty floor (walkable) |
| `O` | Portal exit |
| `^ N` | Portal entrance (N = portal ID) |
| `v N` | Portal entrance with ID |

### Changing Map Dimensions

The default world is 3 stacked floors of 30 × 100 cells. If you modify map size, update `gameplay.hpp`:

```cpp
// In gameplay.hpp
namespace Environment::Field {
    int constexpr F = 3;    // Number of floors
    int constexpr N = 30;   // Map height
    int constexpr M = 100;  // Map width
    // ...
}
```

### Creating a New Map

1. **Create or change some files**: e.g. `StrikeForce-client/map/floor4.txt`
2. **Design layout**: Use symbols above, ensure dimensions match
3. **Update F, N and M constants**: Change 'F', 'N' and 'M' in `gameplay.hpp`
4. **Recompile** with the build command from [Quick Start](#build--run)

---

## 📁 Project Structure

```
StrikeForce/
├── INSTALLDEP.md                   # Per-OS installation guide
├── StrikeForce-client/
│   ├── main.cpp                    # Entry point
│   ├── basic.hpp                   # Core utilities
│   ├── GraphicPrinter.hpp          # SFML rendering
│   ├── gameplay.hpp                # Game loop
│   ├── Character.hpp               # Player/NPC logic
│   ├── Item.hpp                    # Weapons/items
│   ├── enter.hpp                   # Auth system
│   ├── menu.hpp                    # UI menus
│   ├── random.hpp                  # Deterministic RNG
│   ├── selected_agent.hpp          # ← YOUR AGENT HERE
│   ├── selected_custom.hpp         # ← YOUR INTEGRATION HERE
│   ├── macros.hpp                  # Build flags
│   ├── bots/
│   │   ├── bot-0/                  # Dummy agent template
│   │   │   ├── Agent.hpp
│   │   │   └── Custom.hpp
│   │   ├── bot-1/                  # GAIL example
│   │   │   ├── Agent.hpp
│   │   │   ├── Custom.hpp
│   │   │   └── RewardNet.hpp
│   │   ├── bot-bc/                 # Behavioral Cloning (naive approach)
│   │   │   ├── Agent.hpp
│   │   │   ├── Custom.hpp
│   │   │   └── Modules.hpp
│   │   ├── bot-bc-fap/             # BC with an efficient model (FAP)
│   │   │   ├── Agent.hpp
│   │   │   ├── Custom.hpp
│   │   │   ├── Modules.hpp
│   │   │   └── No-BPTT-via-FAP/    # Training, repair, and analysis code
│   │   │       ├── model.cpp       # FAP / behavioral-cloning training
│   │   │       ├── make-lin.cpp    # Linear-aggregator baseline
│   │   │       ├── ewc+kd.cpp      # EWC+KD behavioral repair
│   │   │       ├── compare_models.py  # Paired statistical comparison
│   │   │       └── PAPER_README.md    # Mathematical argument for FAP
│   │   └── bot-tinas/              # Multi-agent communication (TINAS)
│   │       ├── Modules.hpp         # PlayerPolicyNet + CommExtensionNet
│   │       └── PROPOSAL.md         # Theoretical proposal and guarantees
│   ├── Items/                      # Item stats
│   ├── map/                        # Level designs
│   ├── character/                  # Character configs
│   └── accounts/                   # User data
│
└── StrikeForce-server/
    └── server.cpp                  # Match server
```

---

## 📊 Research Context

### Efficient Machine Learning, Behavioral Repair, and Multi-Agent Communication

The latest operational bot is **`bot-bc-fap`**. Together with its related projects, it is part of an ongoing study on **efficiency, reliability, and cooperation in RL/IL**. Three papers describe the architecture, the repair procedure, and the multi-agent extension built on this bot. All are released as preprints and have not been peer reviewed.

**No Back-Propagation Through Time via Future Action Prediction**  
Introduces a decoupled imitation-learning architecture for partially observable games. A **Future-Action Predictor (FAP)** backbone is trained only to predict the expert's future actions over a bounded horizon $H$. A separate **Transformer aggregator** then consumes a sliding window of detached latents, local raw observations, and the agent's own action history. Because policy gradients are stopped before the backbone, the method removes **BPTT** from the perception backbone. This gives memory $\mathcal{O}(H^2)$ independent of episode length $T$, a credit-assignment path of length one under a pseudo-Markovian assumption, a no-regret (Hedge) aggregation guarantee, and a general bias-variance analysis. This is the efficient training backbone behind `bot-bc-fap`.

**Targeted Behavioral Repair with Contaminated Anchors**  
Studies post-hoc correction of a specific, identified behavioral failure in a converged policy without retraining from scratch. The repair objective combines a corrective loss on a small $D_{\mathrm{fix}}$ with **EWC** parameter-space preservation and **KD** output-space preservation on an anchor set $D_{\mathrm{anc}}$. The paper formalizes the **contaminated-anchor** setting—where $D_{\mathrm{anc}}$ may itself contain the failure behavior—and analyzes the local multi-step repair dynamics, showing a curvature-weighted repair equilibrium. This is the repair procedure implemented in `ewc+kd.cpp`. Here "EWC+KD" is the method name; the file in the repository is spelled `ewc+kd.cpp`.

**TINAS: Transformer Interaction among N Agents with Shared Parameters** *(B.Sc. final thesis; in progress)*  
Studies how agents with shared parameters can learn to **communicate** in multi-agent RL. Standard PPO treats each agent's loss as local, and differentiating messages through a full rollout (as in DIAL) requires an $\mathcal{O}(T)$-deep graph. TINAS instead trains messages by **future-gradient injection**: the sender's message loss at time $t$ is built from the receiver's loss at time $t+1$, differentiated with respect to the sender's positional encoding. Because the token construction is linear in both the raw message and the positional encoding, this gradient equals the true message-side gradient, so no re-attachment of detached messages is needed. A **two-pass backward algorithm** (a no-grad forward pass that records detached messages, then a backward pass that reconstructs each step) achieves this at $\mathcal{O}(T)$ cost with no buffer replay. The paper shows that the recurrence computes the detached-BPTT gradient, differs from the exact DIAL gradient by a bounded straight-through-estimator (STE) bias, and converges at rate $\mathcal{O}(1/\sqrt{K})$ to a neighborhood of a stationary point; per-step graph memory is reduced by a factor of $\Omega(L)$ in the long-rollout regime, where $L$ is the transformer depth. Credit-assignment horizon and graph-memory depth are thereby decoupled. The implementation sits on top of a **frozen** `bot-bc-fap` backbone (`PlayerPolicyNet`) and trains only the communication extension (`CommExtensionNet`). The theory is complete; the empirical evaluation (against a no-communication baseline and DIAL, with paired episodes and FDR-corrected metrics) is planned and **not yet reported**.

**Repository links:**
- `bots/bot-bc-fap/No-BPTT-via-FAP/model.cpp` — elementary FAP / behavioral-cloning implementation (related to Paper 1)
- `bots/bot-bc-fap/No-BPTT-via-FAP/make-lin.cpp` — linear-aggregator baseline used in the Paper 1 comparison
- `bots/bot-bc-fap/No-BPTT-via-FAP/ewc+kd.cpp` — EWC+KD behavioral repair (related to Paper 2)
- `bots/bot-bc-fap/No-BPTT-via-FAP/compare_models.py` — paired statistical comparison used in Papers 1 and 2
- `bots/bot-tinas/Modules.hpp` — `PlayerPolicyNet` and `CommExtensionNet` for inter-agent communication (related to Paper 3)
- `bots/bot-tinas/PROPOSAL.md` — theoretical proposal for TINAS (lemmas, contractivity, STE bias, convergence)

**Artifacts, checkpoints, and datasets:**

Pre-trained checkpoints, training logs, demonstration datasets, and evaluation outputs are publicly available:

- 📦 [StrikeForce Research Artifacts (Google Drive)](https://drive.google.com/drive/folders/1S2dE6DfzBU09ILpeJJ8UvtTGE0gAU-x1?usp=sharing)

This folder contains the shared material for:

- **No Back-Propagation Through Time via Future Action Prediction** — FAP backbone checkpoints, Transformer-aggregator checkpoints, linear-aggregator baseline checkpoints, and the corresponding demonstration episodes used for evaluation.
- **Targeted Behavioral Repair with Contaminated Anchors** — pre-repair ($\theta_0$), naive fine-tuning ($\theta_{\mathrm{FT}}$), and EWC+KD repair ($\theta^{*}$) checkpoints, anchor and corrective datasets, and raw-logit failure-rate logs.
- **TINAS** — model checkpoints for the communication extension, as listed in the paper's implementation section.

If you use any of these artifacts in your work, please cite the corresponding paper (see the BibTeX entries below).

**No Back-Propagation Through Time via Future Action Prediction:**
```bibtex
@misc{fouladi2026nobptt,
    title           = {No Back-Propagation Through Time via Future Action Prediction},
    author          = {Fouladi, Kasra},
    year            = {2026},
    doi             = {10.13140/RG.2.2.18971.43049},
    howpublished    = {ResearchGate},
    url             = {https://doi.org/10.13140/RG.2.2.18971.43049}
}
```

**Targeted Behavioral Repair with Contaminated Anchors:**
```bibtex
@misc{fouladi2026ewc+kd,
    title           = {Targeted Behavioral Repair with Contaminated Anchors},
    author          = {Fouladi, Kasra},
    year            = {2026},
    doi             = {10.13140/RG.2.2.11421.68328},
    howpublished    = {ResearchGate},
    url             = {https://doi.org/10.13140/RG.2.2.11421.68328}
}
```

**TINAS: Transformer Interaction among N Agents with Shared Parameters:**
```bibtex
@misc{fouladi2026tinas,
    title           = {{TINAS}: Transformer Interaction among {N} Agents with Shared Parameters},
    author          = {Fouladi, Kasra},
    year            = {2026},
    doi             = {10.13140/RG.2.2.24504.71689},
    howpublished    = {ResearchGate},
    url             = {https://doi.org/10.13140/RG.2.2.24504.71689},
    note            = {B.Sc. final thesis; technical report, not peer reviewed}
}
```

The research code for the three papers is also mirrored at [kasrafouladi/StrikeForce-No-BPTT-via-FAP](https://github.com/kasrafouladi/StrikeForce-No-BPTT-via-FAP).

**Earlier work on GAIL with crowdsourced training is still available in `bots/bot-1` and `bots/bot-1.1`. There is also an elementary version of `bots/bot-bc-fap` in `bots/bot-bc`.**

---

## 🏆 StrikeForce Competition

StrikeForce also hosts a public, research-grade **multi-agent battle royale**. Agents built by different teams enter the same arena under partial observation and play each other directly, so opponent behavior is part of the problem. The last agent standing wins.

- **Format:** Registration → Submission & verification → Group stage → Semifinals → Final
- **Compute:** CPU-only, run locally on each team's own laptop over an isolated competition network
- **Fairness:** every submission is reviewed and integration-tested against the official competition build before the event; verified submissions are hash-locked; every match is logged frame-by-frame and fully replayable
- **Interface:** teams implement the standard agent plugin (`predict`, `update`, `is_manual`)
- **Date:** to be announced

Details, rules, and updates: [kasrafouladi.github.io/competition.html](https://kasrafouladi.github.io/competition.html) and the [Telegram channel](https://t.me/StrikeForce21).

---

## 🔧 Technical Details

### Dependencies

- **SFML 3.x**: Graphics and window management (SFML 2.x is not supported)
- **LibTorch 2.0.0** (recommended): PyTorch C++ API for neural networks
- **C++17**: Modern C++ features
- **curl** and **7z**: used by the checkpoint backup subsystem
- **Python 3.8+**: For API server (optional)

### Performance Notes

- **Rendering:** non-headless builds pace each frame to a fixed 40 ms budget; absolute throughput is therefore not a meaningful metric. Defining `HIGHLY_OPTIMIZED` disables rendering entirely.
- **Footprint:** full client with rendering peaks at about 110 MB resident and about 11% of one i7-8550U core (agent plugin excluded).
- **Map Size:** 3 floors × 30 × 100 cells

### Memory Management

⚠️ **Critical**: Agents are created with `new` and must be deleted:

```cpp
// In gameplay::play()
hum[ind].deleteAgent();  // Calls delete on agent pointer
hum[ind].reset();        // Resets player state
```

### Deterministic Random

For reproducible games:

```cpp
Environment::Random::_srand(timestamp, serial_number);
int random_value = Environment::Random::_rand();
```

Matches can also be logged frame-by-frame to `.sf` sample files and replayed, which re-seeds the RNG from the values stored at the head of the file.

---

## 🎉 Why StrikeForce?

### For AI Researchers
- **Rich observation space** (32 channels × 31×31 egocentric crop)
- **Complex action space** with strategic depth
- **Partial observability** and fog of war
- **Multi-agent competition** out of the box
- **Reward shaping** via human demonstrations

### For Students
- **Learn by doing**: See RL concepts in action
- **Gradual difficulty**: Start with Solo, progress to multiplayer
- **Visual feedback**: Watch your agent learn in real-time
- **Compare approaches**: bot-0 vs bot-1 vs bot-bc-fap vs your own

### For Gamers
- **Actually fun to play!** Solid shooter mechanics
- **Progressive unlocks**: Earn weapons and upgrades
- **Leaderboards**: Compete in Solo/Timer/Squad modes
- **Online battles**: Test your skills (or your AI's)

---

## 📖 Citation

If you use StrikeForce in your research, please cite:

```bibtex
@misc{fouladi2026strikeforce,
  title        = {StrikeForce: A 2D Partially Observable Battle-Arena
                  Testbed for Imitation Learning and Multi-Agent Research},
  author       = {Fouladi, Kasra},
  year         = {2026},
  doi          = {10.13140/RG.2.2.24446.96326},
  howpublished = {ResearchGate},
  url          = {https://doi.org/10.13140/RG.2.2.24446.96326}
}
```

**Plain-text citation:**

> Fouladi, K. (2026). *StrikeForce: A 2D Partially Observable Battle-Arena Testbed for Imitation Learning and Multi-Agent Research*. ResearchGate. https://doi.org/10.13140/RG.2.2.24446.96326

---

## 📝 License

MIT License - see LICENSE file for details.

**Created by**: Kasra Fouladi, bistoyek21 R.I.C.

---

## 🤝 Contributing

We welcome contributions!

1. **New agents**: Share your bot implementations
2. **Map designs**: Create new levels in `map/`
3. **Game modes**: Extend `gameplay.hpp`
4. **Optimizations**: Improve rendering/networking
5. **Research extensions**: Add new observation schemes or training protocols

### Contribution Process

1. Fork the repository
2. Create a feature branch: `git checkout -b my-new-feature`
3. Implement and test your changes
4. Submit a pull request with clear description

---

## 📞 Support

**Found a bug?** Open an issue on the repository.

**Need help with your agent?** Check `bots/bot-bc-fap/` for a complete example.

**Research collaboration?** Email: k4sr405@gmail.com

**Want to play online?** Join our Discord community: [https://discord.gg/4Dmum8Egs](https://discord.gg/4Dmum8Egs).

---

**Good luck, Commander! May your agents dominate the battlefield! 🎯🤖**