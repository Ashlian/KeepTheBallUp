# BallJuggle

A simulated UR5e robot arm learns to keep balloons in the air by hitting them up with a paddle.

The project uses [MuJoCo](https://mujoco.org/) for the physics and PPO (Proximal Policy Optimization, from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)) for the learning. The arm gets no scripted motions. It only gets rewards and penalties, and it learns by trial and error which joint movements keep the balloons up.

There are two versions:

| Version | Balloons | Scene file | Saved model |
|---|---|---|---|
| Single ball | 1 (red) | `models/universal_robots_ur5e/juggle_scene.xml` | `ppo_juggle.zip` |
| Multi ball | 2 (red, blue) | `models/universal_robots_ur5e/juggle_scene_multi.xml` | `ppo_juggle_multi.zip` |

The two models are separate. You cannot use one in place of the other, because the multi-ball model sees more balloons in its input.

## How it works

- **Physics.** The balloons are light spheres with air drag (MuJoCo's fluid model) and partial gravity compensation, which acts as buoyancy. They fall slowly and bounce off the paddle. A flat round paddle (0.14 m radius) is bolted to the arm's tool flange.
- **Control.** The policy runs at 50 Hz. Each step, it outputs 6 values in [-1, 1], one per joint. The environment maps each value to a joint angle around the arm's home pose, and the position servos drive the joints there.
- **Observation.** The policy sees the joint angles and speeds, the paddle position and speed, and the position and velocity of each balloon (also relative to the paddle). The multi-ball version also sees each balloon's spin, its predicted arrival time and its predicted landing spot. In the multi-ball version, the balloon that the arm must hit next is always listed first.
- **Episode.** An episode ends when any balloon touches the floor, or after 30 s (1500 steps) during training.
- **Training.** `train.py` runs 8 simulations in parallel. Every 10 iterations, it tests the policy on 20 fixed episodes and keeps the best version in memory. When training stops, it saves that best version, not only the last one. Training stops in one of three ways:
  - It reaches `TOTAL_TIMESTEPS` (6M steps, about 733 iterations).
  - You press Ctrl+C.
  - **Early stop:** 30 tests in a row (300 iterations) find no new best version. This can only happen after the first 250 iterations of a run (`STOP_AFTER_NO_BEST`, `MIN_ITERATIONS` in `train.py`).

### Files

| File | Purpose |
|---|---|
| `juggle_env.py` | Gymnasium environment: spawns balloons, detects hits, computes rewards and observations. All reward settings are at the top of this file. |
| `arm.py` | `UR5eArm` helper: reads joints and the paddle, and converts actions to joint targets. It knows nothing about balloons or rewards. |
| `train.py` | Trains a model with PPO, or plays a trained model in the viewer (`--watch`). |
| `script.py` | Physics sandbox: watch the scene with no trained model. The arm holds still, moves at random, or you move it with sliders. |
| `models/universal_robots_ur5e/` | UR5e model (from MuJoCo Menagerie) plus the two juggle scenes. |

## Getting started

### 1. Clone and install

The project was developed with Python 3.14 on macOS.

```bash
git clone https://github.com/Ashlian/KeepTheBallUp.git
cd KeepTheBallUp
python3 -m pip install -r requirements.txt
python3 -m pip install tensorboard   # optional: training graphs in runs/
```

`requirements.txt` holds the pinned versions of `mujoco`, `numpy`, `gymnasium` and `stable-baselines3`.

> **macOS note:** the MuJoCo viewer needs `mjpython` (installed with the `mujoco` package) instead of `python3`. Use `mjpython` for every command that opens a window (`--watch` and `script.py`). Training opens no window, so `python3` is correct for it.

### 2. Single ball

```bash
# Watch the trained model (ppo_juggle.zip is included in the repo)
mjpython train.py --watch

# Train a new model from scratch (overwrites ppo_juggle.zip)
python3 train.py

# Continue training the saved model
python3 train.py --continue

# Physics sandbox, no model
mjpython script.py            # arm holds its home pose
mjpython script.py --random   # arm makes random moves
mjpython script.py --manual   # you move the joints with the viewer's Control sliders
```

### 3. Multi ball

Add `--multi` to any command above:

```bash
mjpython train.py --watch --multi
python3 train.py --multi
python3 train.py --continue --multi
mjpython script.py --manual --multi
```

### Reading the training output

During training, the progress table shows these rows:

- `ep_len_mean`: average episode length in steps (1500 = full 30 s).
- `hits_mean`: average hits per episode, over the last 100 episodes.
- `full_ep_rate`: share of the last 100 episodes that lasted the full 30 s without a drop (0 to 1).
- `full_ep_rate_normal`: the same, but only for episodes with a normal start. In multi-ball training, some episodes begin from a hard start (see [Hard starts](#hard-starts-multi-ball-training-only)), and few of those last 30 s. So `full_ep_rate` reads low for multi ball, and `full_ep_rate_normal` is the row to compare with older runs. For single ball, the two rows are the same.

Lines that start with `[best model]` show the result of each test and tell you when a new best policy was found. These tests always use normal starts, so they are the fairest measure of progress. Training actions include random exploration noise, so the table numbers are a little lower than what you see with `--watch`.

### After you change something

- If you change a reward setting, retrain that version. The saved model does not store the reward settings.
- If you add a balloon to `juggle_scene_multi.xml`, turn action smoothing on or off, or turn the extra observation (`MULTI_EXTRA_OBS`, `SINGLE_EXTRA_OBS`) on or off, the observation size changes. You must then train that version from scratch. `--continue` and `--watch` stop with an error message if the saved model does not match. Copy the old `.zip` to a different name first if you want to keep it.
- A change to the hard-start rate (`MULTI_HARD_START_PROB`) does not change the observation, so `--continue` still works.

## Reward system: single ball

The reward is the sum of several terms, computed each step (every 0.02 s). All settings are in `SINGLE_REWARD` at the top of `juggle_env.py`.

| Term | Value | When it applies | Purpose |
|---|---|---|---|
| `alive` | +0.125 | Every step while the balloon is up | Rewards survival time. |
| `track` | up to +0.22 | Every step | Rewards a paddle that is horizontally under the balloon's current position. It is `0.22 × exp(-distance / 0.5 m)`, so it is 100% directly under the balloon and about 37% at 0.5 m. |
| `hit` | 0 to +1.5 | Each hit | Rewards a hit. See below. |
| `arm_touch` | -0.5 | Each time the balloon starts to touch the arm (not the paddle) | Teaches the arm to hit with the paddle only. |
| `horiz_vel` | -0.1 × speed | Every step | Penalizes sideways balloon speed (m/s), so hits go straight up. |
| `jerk` | -0.065 × change² | Every step | Penalizes large changes in the action between steps, so the arm moves smoothly. |
| `drop` | -5.0 | Once, when the balloon touches the floor | Penalizes failure. The episode then ends. |

### How a hit counts

A hit counts at the moment the balloon **leaves** the paddle, not when it first touches. The balloon is still falling at first touch. The balloon must leave with an upward speed of more than `min_launch_vz` (1.4 m/s). This filters out passive bounces off a still paddle and small taps.

Harder hits earn more, up to a limit:

```
hit reward = hit × min(launch_speed / hit_vz_scale, hit_reward_cap)
           = 1.0 × min(launch_speed / 3.0, 1.5)
```

For example, a 1.5 m/s launch earns 0.5, a 3.0 m/s launch earns 1.0, and a launch of 4.5 m/s or more earns 1.5 (the cap). The cap stops the policy from hitting the balloon out of reach for more reward.

### Other single-ball settings

- No action smoothing (`SINGLE_ACTION_SMOOTHING = 1.0`): the joint targets go directly to what the policy asks for.
- Discount factor `GAMMA = 0.99`: the policy plans about 100 steps (2 s) ahead.
- All multi-ball-only terms (below) are set to 0.

## Reward system: multi ball

The multi-ball version uses its own settings in `MULTI_REWARD`. A change to one set never affects the other. The main problem with two balloons is not a single hit. It is to hit one balloon so that the arm has time and space to reach the next one. Most of the changes come from that problem.

### What changes from the single ball

**Changes to the environment**

| Change | Single | Multi | Why |
|---|---|---|---|
| Balloons | 1 | 2 | The scene has two balloons. They spawn 0.75 m apart in height, so they do not arrive at the same time. |
| Balloon buoyancy (`gravcomp`) | 0.8 | 0.9 | Floatier balloons fall slower, which gives the arm more time. |
| Target balloon | always the one balloon | the balloon predicted to come down to paddle height first | See "Target selection" below. |
| Action smoothing | off (1.0) | 0.25 | Each step, the joint targets move only 25% of the way to the requested targets. Fast back-and-forth jitter cancels out. The current targets are added to the observation (6 values). |
| Extra observation | off | on (`MULTI_EXTRA_OBS`) | 6 more values per balloon. See "Extra observation" below. |
| Observation size | 27 | 54 | 18 arm values, 6 smoothing targets, and 15 values for each balloon. |
| Hard starts | none | 20% of training episodes | See "Hard starts" below. |
| `GAMMA` | 0.99 | 0.995 | The policy plans about 4 s ahead. A bad hit often causes a drop 1 to 4 s later, and 0.99 counted that drop too little. |

**Target selection.** The environment predicts, for each balloon, the time until it comes down to paddle height. This prediction includes air drag. The balloon that arrives first is the "target". The tracking rewards follow the target, and the target is first in the observation. To prevent fast switching between two balloons that arrive at almost the same time, the target changes only if another balloon will arrive at least 0.3 s sooner. After the arm hits the target, the target stays the same for 0.12 s, so the paddle follows through instead of moving sideways during the hit.

**Extra observation.** A hit makes a balloon spin (median 1.8 rad/s). In the air model, a spinning balloon curves (Magnus effect): a spin of 5 rad/s moved a 2.5 m/s launch by 0.38 m. Before this change, the policy could not see the spin. Now it gets 6 more values for each balloon:
- the spin, in world axes (3 values)
- the predicted time until the balloon comes down to paddle height (1 value)
- the predicted landing spot, relative to the paddle (2 values)

The rewards already used the arrival time and the landing spot. This change gives the same information to the policy.

### Hard starts (multi-ball training only)

After a bad contact (on the rim, or too soft), most episodes dropped a balloon within 4 s. But bad contacts were rare (about 7%), so the policy had little practice in recovery. Now 20% of training episodes (`MULTI_HARD_START_PROB`) start in the middle of a difficult situation:

- The arm starts at a random pose, up to 30% of each joint's range away from home.
- Both balloons are already in flight, 1.0 to 2.2 m high and 0.2 to 0.65 m from the base.
- Each balloon has up to 0.6 m/s sideways speed and up to 5 rad/s spin.
- The two balloons come down only 0.3 to 1.0 s apart. The first one arrives no sooner than 0.7 s, so the arm has time to react.
- Both balloons land within 0.8 m of the base, which the arm can reach.

The environment makes random positions until one meets all these conditions (up to 200 tries). If none does, the episode starts normally. Only the training environments in `train.py` use hard starts (`JuggleEnv(hard_starts=True)`). The best-model tests, `--watch` and `script.py` always use normal starts. All ranges are in the `HARD_*` settings at the top of `juggle_env.py`.

**Changes to existing reward terms**

| Term | Single | Multi | What changes |
|---|---|---|---|
| `hit` | 1.0 | 1.0 | Same base value, but now summed over both balloons. |
| `min_launch_vz` | 1.4 m/s | 1.0 m/s | Lower: smaller, controlled hits also count. |
| `hit_reward_cap` | 1.5 | 0.9 | Lower: very hard hits send balloons too high and far, which makes the timing of the two balloons harder. |
| `track` | 0.22 | 0.25 | Now aims at the **predicted landing spot** of the target (`track_landing`), not at its current position. The arm moves there early and waits. The reward is also multiplied by how flat the paddle is (`track_flat`): 1 flat, 0.87 at 30°, 0 on its side. |
| `horiz_vel` | -0.1 | -0.05 | Lower, because it now adds up over two balloons. |
| `jerk` | -0.065 | -0.01 | Lower, because action smoothing already removes most jitter. |
| `alive`, `arm_touch`, `drop` | | | Same values. |

**New reward terms (multi ball only)**

| Term | Value | When it applies | Purpose |
|---|---|---|---|
| `track_precise` | up to +0.25 | Each step in the last 0.8 s before the target arrives | A narrow tracking reward (`exp(-distance / 0.05 m)`). `track` brings the paddle close. This term pulls the paddle to the exact center. Before this term, 12% of contacts hit the paddle rim and went outward or soft. |
| `outward_launch_power` | 3.6 | Each hit | Reduces the hit reward when the balloon goes away from the arm's base: `× (vz / √(vz² + outward_speed²))^3.6`. Straight-up and inward hits are not reduced. |
| `balloon_collision` | -1.0 | Each time the two balloons start to touch | A collision often causes a drop about 2.5 s later. This term makes the cost immediate. |
| `paddle_slide` | -0.325 × speed | Once per paddle contact | Penalizes the paddle's fastest sideways speed (m/s) while a balloon is on it. A sideways paddle pushes the balloon sideways. Movement between balloons is free. |
| `spacing` | up to -1.0 | Once per paddle contact | Penalizes a hit that makes the two balloons come down less than 1.0 s apart: `-1.0 × max(0, 1 - gap / 1.0 s)`. This gives the arm time to reach the next balloon. |
| `edge` | -3.0 per meter | Once per paddle contact | Penalizes a hit that sends a balloon to land more than 0.45 m from the base. Past about 0.55 m the arm is almost straight and can only tap the balloon. Most drops were misses at about 0.97 m, where the arm cannot reach (reach is about 0.85 m). |
| `separation` | up to -0.5 | Once per paddle contact | Penalizes a hit that makes the two balloons land less than 0.35 m apart: `-0.5 × max(0, 1 - distance / 0.35 m)`. A balloon hit straight up from the spot where the other balloon is about to land flies up through it. This term gives each balloon its own "lane", like a juggler does. |

**Why `separation` was added.** The `edge` term pulls both balloons toward the center. After it was added, landing spots closer than 0.3 m increased from 15% to 32% of contacts, and collisions in the air doubled (1.5 to 3.1 per minute). With `separation` (and `spacing` raised from -0.3 to -1.0), collisions fell to 2.0 per minute, and drops with a collision in the 4 s before fell from 33% to 24%.

`spacing`, `edge` and `separation` are judged 0.4 s **after** the balloon leaves the paddle (`FLIGHT_CHECK_DELAY`), or earlier if it touches the paddle again first. A hit makes the balloon spin, and the spin curves its flight (Magnus effect). Directly after the hit, the landing prediction is wrong by about 0.22 m. After 0.4 s, the error is about 0.03 m.

## Future plan: camera-based balloon detection (single ball)

At the moment, the policy reads the exact balloon position and velocity directly from the simulator. A real robot does not have this information. The next step for the single-ball version is to find the balloon with a camera and give the policy that estimate instead. There is a `TODO` for this in `JuggleEnv._get_obs`.

### Planned approach

1. **Add cameras to the scene.** Add one or more fixed cameras to `juggle_scene.xml` that look at the area above the arm. Two cameras at different angles (a stereo pair) give depth and reduce the problem of the arm or paddle blocking the view.
2. **Render the images.** Use `mujoco.Renderer` to render an RGB image (and, if useful, a depth image) from each camera at the 50 Hz control rate.
3. **Detect the balloon.** The balloon is the only red object in the scene. A color threshold (for example in HSV) gives a mask, and the center of the mask gives the balloon's pixel position.
4. **Convert to a 3D position.** Use the camera's known position, orientation, and field of view to convert the pixel position to a world position. With one camera, use the depth image. With two cameras, use triangulation.
5. **Estimate velocity.** Frame-to-frame differences are noisy. A Kalman filter with the same drag model that `_arrival_time` and `_landing_xy` already use can smooth the position and estimate the velocity. It can also predict through frames where the balloon is hidden.
6. **Compare with the true state.** Log the estimate next to the true position and velocity from the simulator, and measure the error before training.
7. **Train on the estimate.** Replace the balloon values in the observation with the camera estimate, and retrain from scratch. The **reward can still use the true state** from the simulator, because the reward is only needed during training in simulation. Only the observation must come from the camera.
8. **Make it robust.** Add realistic problems during training: image noise, a delay of one or two frames, small changes to the camera position, and lighting changes. A policy that handles these in simulation has a better chance on real hardware.

### Alternative

The policy could also take the camera image directly as input (a CNN policy) and learn its own detection. This needs much more training time and compute. The detection-and-filter pipeline above keeps the current small policy and is easier to test step by step, so it is the first choice.

## Credits

- UR5e model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (see `models/universal_robots_ur5e/LICENSE`).
- PPO implementation: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
