import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from arm import UR5eArm

# Two versions of the scene. Pick one with JuggleEnv(multi=True/False).
SINGLE_MODEL_PATH = "models/universal_robots_ur5e/juggle_scene.xml"        # one red balloon
MULTI_MODEL_PATH = "models/universal_robots_ur5e/juggle_scene_multi.xml"   # several colored balloons

# ---------- config ----------
FRAME_SKIP = 10              # physics steps per policy step: 10 x 0.002 s = 50 Hz control
MAX_EPISODE_STEPS = 1500     # 30 s at 50 Hz. Training time limit; pass max_episode_steps=None for no limit
# How far (radians) each joint may move below / above its home angle.
#   pan:     +/- pi  -> full 360 degree turn of the base
#   wrist_1, wrist_2: only -0.15 on the low side; past that the paddle tilts into the forearm
# Checked: 0 arm self-collisions across 30k random poses and all corners of this range.
#                        pan     lift  elbow  wrist_1 wrist_2 wrist_3
ACTION_LOW  = np.array([-np.pi, -1.0, -1.0,  -0.15,  -0.15,  -0.5])
ACTION_HIGH = np.array([ np.pi,  1.0,  1.0,   1.0,    1.0,    0.5])

# Action smoothing: each step, the joint targets move only this fraction of the way toward
# the targets the policy asks for. Quick back-and-forth actions mostly cancel out before they
# reach the joints, so the arm can't jitter; a held action still gets through.
#   1.0 = off (targets jump straight to the action, like before)
#   0.3 = back-and-forth jitter reaches the joints ~82% smaller; a held action is 30% there
#         after 1 step, 66% after 3, 83% after 5 (0.1 s), 92% after 7
# Lower = smoother but slower to respond. Turning it on (from 1.0) adds the current targets
# to the observation (6 values), so retrain that version from scratch.
SINGLE_ACTION_SMOOTHING = 1.0
MULTI_ACTION_SMOOTHING = 0.25

# Extra observation per balloon (6 values): its spin (3, world axes), predicted time until it
# reaches paddle height (1), and predicted landing spot relative to the paddle (2, x/y).
# Why: hits leave balloons spinning (median 1.8 rad/s) and the air model's Magnus effect curves
# spinning balloons (5 rad/s moved a 2.5 m/s launch 0.38 m), which the policy couldn't see.
# The rewards already use arrival time and landing spot; this hands them to the policy too.
# Turning it on or off changes the observation size (multi: 42 -> 54), so retrain from scratch.
SINGLE_EXTRA_OBS = False
MULTI_EXTRA_OBS = True

# Hard starts: share of TRAINING episodes that start mid-juggle from a difficult position,
# so the policy practices recovering (after a bad contact, 83% of episodes dropped within 4 s,
# and bad contacts were too rare (~7%) to learn from). Only used with JuggleEnv(hard_starts=True),
# which train.py's training envs set. Best-model tests, --watch and script.py use normal starts.
SINGLE_HARD_START_PROB = 0.0
MULTI_HARD_START_PROB = 0.2
# What a hard start looks like (random within these ranges; resampled until all conditions hold):
HARD_RADIUS = (0.2, 0.65)        # m from the base, balloon start position
HARD_Z = (1.0, 2.2)              # m, balloon start height
HARD_SIDE_SPEED = (0.0, 0.6)     # m/s sideways, random direction
HARD_VZ = (-0.8, 2.0)            # m/s up (negative = already falling)
HARD_SPIN = (0.0, 5.0)           # rad/s, random axis
HARD_FIRST_ARRIVAL = 0.7         # s, the first balloon reaches paddle height no sooner than this
HARD_ARRIVAL_GAP = (0.3, 1.0)    # s between the two balloons' arrivals (short = rushed)
HARD_MAX_LANDING_RADIUS = 0.8    # m, both land within reach
HARD_ARM_ACTION = 0.3            # arm starts at a random pose, each joint up to this much of its
                                 # action range away from home (pan: up to ~0.94 rad)

# Balloon spawn (same as script.py)
SPAWN_MIN_RADIUS, SPAWN_MAX_RADIUS = 0.2, 0.55
SPAWN_MIN_Z, SPAWN_MAX_Z = 1.5, 2.25
# Multi-ball only: each extra balloon spawns this much higher than the previous one,
# so they don't all arrive at the paddle at once. Which color goes highest is random.
SPAWN_Z_GAP = 0.75
SPAWN_MIN_SEPARATION = 0.3   # meters between balloon centers at spawn, so they don't overlap

# Which balloon to go after next (matters with several balloons; see _update_target).
# The target is the balloon predicted to come down to paddle height soonest.
HIT_Z = 0.78                 # balloon-center height when it touches the paddle at home
                             # (paddle top 0.70 + balloon radius 0.08)
BALLOON_TOP_FALL_SPEED = 0.99  # m/s, fastest a balloon falls (air drag balances its weight).
                               # Measured in the sim; re-measure if you change balloon size,
                               # mass, or gravcomp. Net gravity comes from gravcomp automatically.
TARGET_SWITCH_MARGIN = 0.3   # seconds: only switch target if another balloon will arrive at least
                             # this much sooner. Stops flip-flopping when two are nearly tied.
TARGET_HOLD_AFTER_HIT = 0.12 # seconds: after the target balloon is hit, keep it as the target this
                             # long before switching. Its landing spot is right above the paddle,
                             # so `track` pays for a short follow-through instead of pulling the
                             # paddle sideways toward the next balloon during the hit.
                             # No effect with one balloon. 0 = off.
FLIGHT_CHECK_DELAY = 0.4     # seconds after a balloon leaves the paddle before `spacing` and `edge`
                             # judge where/when it will come down (sooner if it touches the paddle
                             # again first). Right at the hit, spin (Magnus effect) still curves the
                             # flight, so the landing prediction is off: measured median error in
                             # distance from the base 0.22 m at the hit, 0.10 at 0.1 s, 0.05 at 0.3 s,
                             # 0.03 at 0.4 s, 0.01 at 0.6 s.



# ---------- reward dials (TODO: tune) ----------
# Two independent sets: JuggleEnv uses SINGLE_REWARD for the one-ball scene and MULTI_REWARD
# for the multi-ball scene. Changing one never affects the other. Retrain a version after
# changing its set; its saved model doesn't store these.
#
# What each setting does (same keys in both sets):
#   alive          Time: reward per step while every balloon is up
#   hit            Hits (balloon launched off the paddle). Harder hits earn more:
#                    hit reward = hit * min(launch_vz / hit_vz_scale, hit_reward_cap)
#                    e.g. with 3.0 / 1.5: launch 1.2 m/s (rises ~0.45 m) -> 0.4x,
#                    3.0 m/s (~1.15 m) -> 1.0x, 4.5+ m/s -> 1.5x (cap)
#   min_launch_vz  m/s upward when the balloon leaves the paddle for it to count as a hit.
#                    Jitter on a still paddle leaves at < 0.05; passive bounces 0.58, 0.36, 0.24...
#   hit_vz_scale   m/s launch speed that earns exactly `hit`
#   hit_reward_cap max multiple of `hit`, so smashing it out of reach doesn't keep paying more
#   arm_touch      Balloon touching any other part of the arm: punish (once per touch)
#   radial         Radial distance of balloon from the arm's base: punish
#   horiz_vel      Horizontal velocity of the balloon: punish
#   jerk           Jerk / instability (change in action between steps): punish
#   drop           One-time penalty when a balloon hits the floor
#   track          Paddle under the balloon: incentivize (max `track` per step, right under it)
#   track_scale    meters; tracking reward drops to ~37% at this horizontal distance, ~5% at 3x
#   track_landing  True: track the spot where the balloon will come down to paddle height
#                    (predicted, with air drag) instead of where it is now. The arm goes there
#                    early and waits, instead of chasing the balloon at the last moment.
#   track_flat     True: multiply `track` by how much the paddle faces up
#                    (1 flat, 0.87 at 30 deg tilt, 0.5 at 60 deg, 0 on its side or flipped).
#                    A small tilt to steer a balloon back costs little.
#   track_precise  Extra, narrow tracking reward for the last moments before contact: per step,
#                    while the target will reach paddle height within track_precise_window seconds.
#                    = track_precise * exp(-distance / track_precise_scale), same aim point as
#                    `track` and same paddle-flat factor if track_flat. `track` (0.5 m scale) gets
#                    the paddle close; this pulls it to the center. Measured before adding it:
#                    12% of contacts hit the rim (balloon center past the 0.14 m paddle edge),
#                    and those launched outward (48% over 20 deg) and soft (57%); contacts on the
#                    flat face all went straight up.
#   track_precise_scale   meters; with 0.05: center 100%, 0.05 m 37%, 0.10 m 14%, rim ~5%
#   track_precise_window  seconds before arrival when it is active (not while a balloon rests on
#                    the paddle: arrival time 0 doesn't count)
#   outward_launch_power  Hit reward cut for launching a balloon AWAY from the base:
#                    hit reward x (vz / sqrt(vz^2 + outward_speed^2)) ** power.
#                    Inward and sideways-around launches are not cut. 0 = off.
#                    With 2: 15 deg outward -> 0.93x, 30 deg -> 0.75x, 45 deg -> 0.5x
#   balloon_collision  Two balloons starting to touch: punish (once per collision).
#                    A collision often leads to a drop ~2.5 s later; this makes the cost immediate.
#   paddle_slide   Paddle moving sideways while a balloon is on it: punish, per m/s, once per
#                    paddle contact (when the balloon leaves). A sideways paddle pushes the balloon
#                    sideways. Moving between balloons is free. Measured on a model trained
#                    without it: ~1.0 m/s per hit (fastest during the contact), so -0.3 costs
#                    ~0.37 per hit against a ~0.65 hit reward. At -0.5 it cancelled almost the
#                    whole hit reward, which risks the policy learning not to hit at all.
#   spacing        Balloons arriving at paddle height too close together: punish, once per paddle
#                    contact (hit or soft touch), judged FLIGHT_CHECK_DELAY after the balloon leaves
#                    the paddle. Compares when that balloon will come back down with when each other
#                    balloon will:
#                    penalty = spacing * max(0, 1 - gap / spacing_target)
#                    e.g. with 1.0 s: gap >= 1.0 s -> 0, 0.5 s -> half, both at once -> full.
#                    Teaches hits that leave the arm time to reach the next balloon.
#                    Measured before adding it: median gap after a hit ~1.6 s, 10% under 0.5 s.
#   spacing_target seconds; gaps at least this long are not punished
#   edge           Balloon sent to come down far from the base: punish, per meter past
#                    edge_radius, once per paddle contact (predicted landing spot, judged
#                    FLIGHT_CHECK_DELAY after the balloon leaves the paddle).
#                    Past ~0.55 m the arm is nearly straight and can only tap the balloon:
#                    soft contacts were 7-8% inside 0.55 m, 27% at 0.55-0.70 m, 38% beyond.
#                    87% of drops were misses with the balloon ~0.97 m out (arm reach ~0.85 m);
#                    the hit that sent it there aimed it ~0.71 m out, which -1.5 past 0.55 m
#                    only charged ~0.24 for, against -5 and the lost future reward of a drop.
#   edge_radius    meters from the base; landing spots inside this are not punished
#   separation     Two balloons sent to come down too close together: punish, once per paddle
#                    contact, judged with `spacing` and `edge`. Compares this balloon's predicted
#                    landing spot with each other balloon's:
#                    penalty = separation * max(0, 1 - distance / separation_target)
#                    A balloon hit straight up from where the other one is about to land flies up
#                    through it. After `edge` -3.0 past 0.45 m pulled balloons to the center,
#                    landing spots closer than 0.3 m went from 15% to 32% of contacts, collisions
#                    from 1.5 to 3.1 per minute (in the air, ~1.55 m up), and drops with a
#                    collision in the 4 s before from 15% to 33%. Gives the two balloons
#                    separate lanes, like a juggler.
#   separation_target  meters between landing spots; at least this far apart is not punished.
#                    Balloon diameter is 0.16 m; the paddle's 0.28 m.
#   min_hit_vz     NOT IN USE
#
# Multi-ball notes: hit / arm_touch / radial / horiz_vel add up across all balloons (so the
# same weight pushes ~2x as hard with two balloons), and tracking follows the balloon
# predicted to reach paddle height soonest. See JuggleEnv._update_target.

SINGLE_REWARD = {
    "alive": 0.125,
    "hit": 1.0,
    "min_launch_vz": 1.4,
    "hit_vz_scale": 3.0,
    "hit_reward_cap": 1.5,
    "arm_touch": -0.5,
    "radial": -0.0,
    "horiz_vel": -0.1,
    "jerk": -0.065,
    "drop": -5.0,
    "track": 0.22,
    "track_scale": 0.5,
    "track_landing": False,
    "track_flat": False,
    "track_precise": 0.0,
    "track_precise_scale": 0.05,
    "track_precise_window": 0.5,
    "outward_launch_power": 0.0,
    "balloon_collision": 0.0,   # one balloon: never happens
    "paddle_slide": 0.0,
    "spacing": 0.0,             # one balloon: nothing to space
    "spacing_target": 1.0,
    "edge": 0.0,
    "edge_radius": 0.55,
    "separation": 0.0,          # one balloon: nothing to separate
    "separation_target": 0.35,
    "min_hit_vz": 0.3,      # NOT IN USE
}

MULTI_REWARD = {
    "alive": 0.125,
    "hit": 1.0,
    "min_launch_vz": 1.0,
    "hit_vz_scale": 3.0,
    "hit_reward_cap": 0.9,
    "arm_touch": -0.5,
    "radial": -0.0,
    "horiz_vel": -0.05,
    "jerk": -0.01,
    "drop": -5.0,
    "track": 0.25,
    "track_scale": 0.5,
    "track_landing": True,
    "track_flat": True,
    "track_precise": 0.25,
    "track_precise_scale": 0.05,
    "track_precise_window": 0.8,
    "outward_launch_power": 3.6,
    "balloon_collision": -1.0,
    "paddle_slide": -0.325,
    "spacing": -1.0,
    "spacing_target": 1.0,
    "edge": -3.0,
    "edge_radius": 0.45,
    "separation": -0.5,
    "separation_target": 0.35,
    "min_hit_vz": 0.3,      # NOT IN USE
}


class JuggleEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, render_mode: str | None = None, max_episode_steps: int | None = MAX_EPISODE_STEPS,
                 multi: bool = False, hard_starts: bool = False):
        """max_episode_steps: end the episode after this many steps even if the balloons are
        still up. None = no limit, the episode only ends when a balloon hits the floor.
        multi: False = one red balloon, True = every balloon in juggle_scene_multi.xml.
        hard_starts: True = some episodes start from a difficult position (training only,
        see MULTI_HARD_START_PROB)."""
        self.max_episode_steps = max_episode_steps
        self.multi = multi
        self.w = MULTI_REWARD if multi else SINGLE_REWARD   # this version's reward settings
        self.smoothing = MULTI_ACTION_SMOOTHING if multi else SINGLE_ACTION_SMOOTHING
        self.extra_obs = MULTI_EXTRA_OBS if multi else SINGLE_EXTRA_OBS
        self.hard_start_prob = (MULTI_HARD_START_PROB if multi else SINGLE_HARD_START_PROB) if hard_starts else 0.0
        self.model = mujoco.MjModel.from_xml_path(MULTI_MODEL_PATH if multi else SINGLE_MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.arm = UR5eArm(self.model, self.data)

        # Every body named "balloon <number>", in number order
        names = sorted(
            (self.model.body(b).name for b in range(self.model.nbody)
             if self.model.body(b).name.startswith("balloon")),
            key=lambda n: int(n.split()[-1]),
        )
        self.balloon_joints = [self.data.joint(self.model.body(n).jntadr[0]) for n in names]
        self.balloon_geoms = [int(self.model.body(n).geomadr[0]) for n in names]
        self.balloon_bodies = [self.model.body(n).id for n in names]
        self.n_balloons = len(names)
        # Net downward gravity on each balloon: gravcomp cancels that fraction of gravity
        self.balloon_g = [
            -self.model.opt.gravity[2] * (1 - self.model.body_gravcomp[self.model.body(n).id])
            for n in names
        ]
        self.target = 0   # index of the balloon to hit next; set properly in reset()
        self.is_hard_start = False   # set in reset()
        self.floor_geom = self.model.geom("floor").id
        self.paddle_geom = self.model.geom("paddle").id

        self.render_mode = render_mode
        self.viewer = None

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.arm.n_joints,), dtype=np.float32)
        obs_dim = len(self._get_obs())
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self.steps = 0
        self.prev_action = np.zeros(self.arm.n_joints)
        self.was_touching_paddle = np.zeros(self.n_balloons, dtype=bool)
        self.was_touching_body = np.zeros(self.n_balloons, dtype=bool)
        self.was_touching_pairs = set()                    # (i, j) balloon pairs in contact
        self.contact_slide = np.zeros(self.n_balloons)     # fastest paddle sideways speed this contact
        self.hold_steps = 0                                # steps left in TARGET_HOLD_AFTER_HIT
        self.hold_len = int(round(TARGET_HOLD_AFTER_HIT / (self.model.opt.timestep * FRAME_SKIP)))
        # Pending `spacing` / `edge` checks: step number when each balloon's check is due, -1 = none
        self.check_due = np.full(self.n_balloons, -1)
        self.check_len = int(round(FLIGHT_CHECK_DELAY / (self.model.opt.timestep * FRAME_SKIP)))

    # ---------- Gymnasium API ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        hard = self.hard_start_prob > 0 and self.np_random.random() < self.hard_start_prob
        if not (hard and self._hard_start()):   # falls back to a normal start if no valid one was found
            hard = False
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
            self.arm.reset_to_home(noise=0.05, rng=self.np_random)
            self._spawn_balloons()
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.prev_action = np.zeros(self.arm.n_joints)
        self.was_touching_paddle[:] = False
        self.was_touching_body[:] = False
        self.was_touching_pairs = set()
        self.contact_slide[:] = 0.0
        self.hold_steps = 0
        self.check_due[:] = -1
        self.target = int(np.argmin(self._arrival_times()))  # no margin on a fresh start
        self.is_hard_start = hard
        return self._get_obs(), {"hard_start": hard}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        wanted = self.arm.targets_from_action(action, ACTION_LOW, ACTION_HIGH)
        # Action smoothing: move the current targets only part of the way toward the wanted ones.
        # The current targets start at the home pose on reset (reset_to_home sets them).
        current = self.arm.targets
        self.arm.set_targets(current + self.smoothing * (wanted - current))

        launch_vzs = []    # one entry per hit this step: launch speed (m/s), used to scale the hit reward
        launch_outs = []   # matching outward speed (m/s, away from the base; 0 if inward)
        n_arm_touches = 0  # balloons that started touching any other part of the arm
        n_collisions = 0   # balloon pairs that started touching each other
        slides = []        # one entry per paddle contact that ended: fastest paddle sideways speed (m/s)
        spacing_shorts = []  # per flight check done this step: how far short of spacing_target (0-1)
        edge_excess = []     # per flight check done this step: meters its landing spot is past edge_radius
        separation_shorts = []  # per flight check done this step: how far short of separation_target (0-1)
        checks_on = bool(self.w["spacing"] or self.w["edge"] or self.w["separation"])

        def flight_check(i):  # judge balloon i's flight for `spacing`, `edge`, `separation`, then clear it
            self.check_due[i] = -1
            if self.w["spacing"] and self.n_balloons > 1:
                spacing_shorts.append(self._spacing_shortfall(i))
            if self.w["edge"]:
                edge_excess.append(max(0.0, np.linalg.norm(self._landing_xy(i)) - self.w["edge_radius"]))
            if self.w["separation"] and self.n_balloons > 1:
                separation_shorts.append(self._separation_shortfall(i))

        dropped = False
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
            touching_paddle, touching_body, touching_floor, touching_pairs = self._balloon_contacts()
            if touching_paddle.any():
                paddle_side_speed = np.linalg.norm(self.arm.ee_vel[:2])
            for i in range(self.n_balloons):
                if touching_paddle[i]:
                    if not self.was_touching_paddle[i]:
                        self.contact_slide[i] = 0.0  # new contact
                        if self.check_due[i] >= 0:   # back on the paddle before its check: judge it now
                            flight_check(i)
                    self.contact_slide[i] = max(self.contact_slide[i], paddle_side_speed)
                # Hit = the moment paddle contact ends, if the balloon is launched upward fast enough.
                # Checked at release (not first touch) because the balloon is still falling on contact.
                if self.was_touching_paddle[i] and not touching_paddle[i]:
                    slides.append(self.contact_slide[i])  # every contact, hit or not
                    if checks_on:  # judge this flight a little later (see FLIGHT_CHECK_DELAY)
                        self.check_due[i] = self.steps + self.check_len
                    vz = self.balloon_joints[i].qvel[2]
                    if vz > self.w["min_launch_vz"]:
                        launch_vzs.append(vz)
                        launch_outs.append(self._outward_speed(i))
                        if i == self.target:  # follow through before switching (see TARGET_HOLD_AFTER_HIT)
                            self.hold_steps = self.hold_len
                # Arm touches count when contact starts, so one long touch counts once
                if touching_body[i] and not self.was_touching_body[i]:
                    n_arm_touches += 1
            n_collisions += len(touching_pairs - self.was_touching_pairs)  # counted when contact starts
            self.was_touching_paddle[:] = touching_paddle
            self.was_touching_body[:] = touching_body
            self.was_touching_pairs = touching_pairs
            if touching_floor.any():  # any balloon on the floor ends the episode
                dropped = True
                break

        self.steps += 1
        if not dropped:  # a drop has its own penalty; pending checks are dropped at reset
            for i in np.where((self.check_due >= 0) & (self.check_due <= self.steps))[0]:
                flight_check(i)
        self._update_target()  # before the reward and observation, so both use the same target
        reward, reward_info = self._compute_reward(action, launch_vzs, launch_outs, n_arm_touches,
                                                   n_collisions, slides, spacing_shorts, edge_excess,
                                                   separation_shorts, dropped)
        terminated = dropped
        truncated = self.max_episode_steps is not None and self.steps >= self.max_episode_steps
        self.prev_action = action

        if self.render_mode == "human":
            self.render()
        info = {
            "hit": len(launch_vzs) > 0,                      # any hit this step
            "n_hits": len(launch_vzs),                       # hits this step (can be >1 with several balloons)
            "launch_vz": max(launch_vzs, default=0.0),       # fastest launch this step
            "arm_touch": n_arm_touches > 0,
            "n_collisions": n_collisions,                    # balloon-balloon collisions started this step
            "target": self.target,                          # balloon index being tracked
            "hard_start": self.is_hard_start,               # this episode began from a hard start
            "reward_terms": reward_info,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    # ---------- helpers ----------
    def _spawn_balloons(self):
        # Random height order, so a given color isn't always the first to fall
        height_rank = self.np_random.permutation(self.n_balloons)
        # One random height for the lowest balloon; the others stack SPAWN_Z_GAP apart above it
        base_z = self.np_random.uniform(SPAWN_MIN_Z, SPAWN_MAX_Z)
        placed = []
        for i, joint in enumerate(self.balloon_joints):
            z = base_z + height_rank[i] * SPAWN_Z_GAP
            for _ in range(100):  # resample x, y until it's clear of the balloons already placed
                theta = self.np_random.uniform(0, 2 * np.pi)
                r = np.sqrt(self.np_random.uniform(SPAWN_MIN_RADIUS ** 2, SPAWN_MAX_RADIUS ** 2))
                pos = np.array([r * np.cos(theta), r * np.sin(theta), z])
                if all(np.linalg.norm(pos - p) >= SPAWN_MIN_SEPARATION for p in placed):
                    break
            placed.append(pos)
            joint.qpos[:3] = pos
            joint.qpos[3:] = [1, 0, 0, 0]
            joint.qvel[:] = 0.0

    def _hard_start(self, tries=200):
        """Set up a difficult mid-juggle position (see HARD_* settings): the arm at a random pose,
        balloons in flight with sideways speed and spin, arriving close together.
        Returns False if no position meeting all conditions was found (caller uses a normal start)."""
        rng = self.np_random
        for _ in range(tries):
            # Arm: random pose around home, motors aimed at it, standing still
            q = self.arm.targets_from_action(rng.uniform(-HARD_ARM_ACTION, HARD_ARM_ACTION, self.arm.n_joints),
                                             ACTION_LOW, ACTION_HIGH)
            self.data.qpos[self.arm.qpos_idx] = q
            self.data.qvel[self.arm.qvel_idx] = 0.0
            self.arm.set_targets(q)
            # Balloons: in flight, with sideways speed and spin
            for joint in self.balloon_joints:
                theta = rng.uniform(0, 2 * np.pi)
                r = np.sqrt(rng.uniform(HARD_RADIUS[0] ** 2, HARD_RADIUS[1] ** 2))
                joint.qpos[:3] = [r * np.cos(theta), r * np.sin(theta), rng.uniform(*HARD_Z)]
                joint.qpos[3:] = [1, 0, 0, 0]   # upright, so local spin axes = world axes
                phi = rng.uniform(0, 2 * np.pi)
                side = rng.uniform(*HARD_SIDE_SPEED)
                axis = rng.normal(size=3)
                joint.qvel[:3] = [side * np.cos(phi), side * np.sin(phi), rng.uniform(*HARD_VZ)]
                joint.qvel[3:] = axis / np.linalg.norm(axis) * rng.uniform(*HARD_SPIN)
            # Conditions: arrivals close together but not instant, both landing within reach,
            # balloons apart, nothing touching anything yet
            times = np.sort(self._arrival_times())
            if times[0] < HARD_FIRST_ARRIVAL:
                continue
            if self.n_balloons > 1 and not np.all((np.diff(times) >= HARD_ARRIVAL_GAP[0]) &
                                                  (np.diff(times) <= HARD_ARRIVAL_GAP[1])):
                continue
            if any(np.linalg.norm(self._landing_xy(i)) > HARD_MAX_LANDING_RADIUS for i in range(self.n_balloons)):
                continue
            pos = [self._balloon_pos(i) for i in range(self.n_balloons)]
            if any(np.linalg.norm(pos[a] - pos[b]) < SPAWN_MIN_SEPARATION
                   for a in range(self.n_balloons) for b in range(a + 1, self.n_balloons)):
                continue
            mujoco.mj_forward(self.model, self.data)
            if any(self.floor_geom in (c.geom1, c.geom2) or c.geom1 in self.balloon_geoms or c.geom2 in self.balloon_geoms
                   for c in self.data.contact[:self.data.ncon]):
                continue
            return True
        return False

    def _balloon_contacts(self):
        """Contacts for this physics step: per-balloon arrays (touching_paddle, touching_body,
        touching_floor), plus touching_pairs, a set of (i, j) balloon index pairs (i < j) that
        touch each other. "body" means any part of the arm other than the paddle."""
        touching_paddle = np.zeros(self.n_balloons, dtype=bool)
        touching_body = np.zeros(self.n_balloons, dtype=bool)
        touching_floor = np.zeros(self.n_balloons, dtype=bool)
        touching_pairs = set()
        for c in self.data.contact[:self.data.ncon]:
            for i, g in enumerate(self.balloon_geoms):
                if g not in (c.geom1, c.geom2):
                    continue
                other = c.geom2 if c.geom1 == g else c.geom1
                if other == self.floor_geom:
                    touching_floor[i] = True
                elif other == self.paddle_geom:
                    touching_paddle[i] = True
                elif other in self.arm.geom_ids:
                    touching_body[i] = True
                elif other in self.balloon_geoms:
                    j = self.balloon_geoms.index(other)
                    touching_pairs.add((min(i, j), max(i, j)))
        return touching_paddle, touching_body, touching_floor, touching_pairs

    def _balloon_pos(self, i=0):
        return self.balloon_joints[i].qpos[:3].copy()

    def _balloon_vel(self, i=0):
        return self.balloon_joints[i].qvel[:3].copy()

    def _balloon_spin(self, i=0):
        """Angular velocity (rad/s) in world axes. MuJoCo stores a free joint's in the body's
        own axes, so rotate it by the body's orientation."""
        return self.data.xmat[self.balloon_bodies[i]].reshape(3, 3) @ self.balloon_joints[i].qvel[3:6]

    def _arrival_time(self, i):
        """Predicted seconds until balloon i comes down to paddle height (HIT_Z).

        Vertical motion only, with the balloon's net gravity and air drag (quadratic drag,
        top fall speed BALLOON_TOP_FALL_SPEED). A rising balloon first climbs to its peak,
        then falls. Checked against the sim: within 0.01 s for heights 0.9-2.5 m and launch
        speeds from -0.9 to +4.5 m/s. 0 if it's already at/below paddle height and not rising."""
        z, vz = self.balloon_joints[i].qpos[2], self.balloon_joints[i].qvel[2]
        g, vt = self.balloon_g[i], BALLOON_TOP_FALL_SPEED
        if z <= HIT_Z and vz <= 0:
            return 0.0
        k = g / vt ** 2  # drag constant
        t = 0.0
        if vz > 0:  # rising: time to reach the peak, and how much higher it gets
            t += np.arctan(vz / vt) * vt / g
            z += np.log1p(k * vz ** 2 / g) / (2 * k)
            vz = 0.0
        drop = z - HIT_Z
        if drop <= 0:
            return t  # peaks below paddle height
        u = min(-vz, 0.999 * vt)                          # current falling speed
        t0 = np.arctanh(u / vt) * vt / g                   # time a fall from rest takes to reach u
        d0 = vt ** 2 / g * np.log(np.cosh(g * t0 / vt))    # ...and how far it falls meanwhile
        return t + vt / g * np.arccosh(np.exp((d0 + drop) * g / vt ** 2)) - t0

    def _arrival_times(self):
        return np.array([self._arrival_time(i) for i in range(self.n_balloons)])

    def _landing_xy(self, i, n=30, passes=3):
        """Predicted (x, y) where balloon i comes down to paddle height (HIT_Z).

        Air drag slows the sideways speed by exp(-k * distance traveled along the path).
        The vertical motion has a closed form (same as _arrival_time); the path length
        uses both the vertical and the sideways speed, refined in a few passes.
        Checked against the sim (sideways 0.2-1.0 m/s, launch -0.5 to +4 m/s, height
        0.9-2.2 m): within 0.04 m. Plain "position + velocity x time" was off by up to 4 m."""
        pos, vel = self.balloon_joints[i].qpos[:3], self.balloon_joints[i].qvel[:3]
        vh = np.hypot(vel[0], vel[1])
        if vh < 1e-6:
            return pos[:2].copy()
        z, vz = pos[2], vel[2]
        g, vt = self.balloon_g[i], BALLOON_TOP_FALL_SPEED
        if z <= HIT_Z and vz <= 0:
            return pos[:2].copy()
        k = g / vt ** 2
        # Sample times and vertical speeds along the flight
        ts, vzs = [], []
        t_up = h_up = 0.0
        if vz > 0:  # rising part
            phi0 = np.arctan(vz / vt)
            t_up = phi0 * vt / g
            h_up = np.log1p((vz / vt) ** 2) / (2 * k)
            tu = np.linspace(0, t_up, n)
            ts.append(tu)
            vzs.append(vt * np.tan(phi0 - g * tu / vt))
            u = 0.0
        else:
            u = min(-vz, 0.999 * vt)
        drop = max(z + h_up - HIT_Z, 0.0)
        t0 = np.arctanh(u / vt) * vt / g
        d0 = np.log(np.cosh(g * t0 / vt)) / k
        t_fall = vt / g * np.arccosh(np.exp((d0 + drop) * k)) - t0
        tf = np.linspace(0, t_fall, n)
        ts.append(t_up + tf)            # falling part
        vzs.append(-vt * np.tanh(g * (tf + t0) / vt))
        t, vzt = np.concatenate(ts), np.concatenate(vzs)
        dt = np.diff(t)
        vht = np.full_like(t, vh)
        for _ in range(passes):
            speed = np.hypot(vzt, vht)
            path = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * dt)])
            vht = vh * np.exp(-k * path)
        drift = np.sum(0.5 * (vht[1:] + vht[:-1]) * dt)
        return pos[:2] + vel[:2] / vh * drift

    def _outward_speed(self, i):
        """Sideways speed of balloon i away from the arm's base (at the origin). 0 if moving inward."""
        pos, vel = self.balloon_joints[i].qpos[:2], self.balloon_joints[i].qvel[:2]
        r = np.hypot(pos[0], pos[1])
        if r < 1e-6:
            return 0.0
        return max(0.0, float(vel @ pos) / r)

    def _separation_shortfall(self, i):
        """0 if balloon i's predicted landing spot is at least separation_target from every other
        balloon's; up to 1 if they would come down in the same spot."""
        mine = self._landing_xy(i)
        dist = min(np.linalg.norm(mine - self._landing_xy(j)) for j in range(self.n_balloons) if j != i)
        return max(0.0, 1.0 - dist / self.w["separation_target"])

    def _spacing_shortfall(self, i):
        """0 if balloon i will come back to paddle height at least spacing_target seconds apart
        from every other balloon; up to 1 if it arrives at the same time as one of them."""
        times = self._arrival_times()
        gap = min(abs(times[i] - times[j]) for j in range(self.n_balloons) if j != i)
        return max(0.0, 1.0 - gap / self.w["spacing_target"])

    def _paddle_up(self):
        """How much the paddle face points up: 1 flat, 0 on its side, -1 upside down."""
        return float(self.data.geom_xmat[self.paddle_geom][8])  # z part of the paddle's axis

    def _update_target(self):
        """Keep the current target unless another balloon will reach paddle height at least
        TARGET_SWITCH_MARGIN seconds sooner. Called once per step, after the physics.

        Using predicted arrival time (not "lowest" or "lowest falling") means a balloon
        that was only popped up a little stays the target, since it comes right back down,
        while one that was launched high hands the target to the other balloon.

        Right after the target is hit, it stays the target for TARGET_HOLD_AFTER_HIT."""
        if self.hold_steps > 0:
            self.hold_steps -= 1
            return
        times = self._arrival_times()
        best = int(np.argmin(times))
        if best != self.target and times[best] < times[self.target] - TARGET_SWITCH_MARGIN:
            self.target = best

    def _balloon_order(self):
        """Balloon indices: the current target first, then the rest by predicted arrival
        time. Used by BOTH the observation order and the tracking reward, so the balloon the
        reward tracks is always in the first slot. With one balloon, it's always that one."""
        times = self._arrival_times()
        rest = sorted((i for i in range(self.n_balloons) if i != self.target), key=lambda i: times[i])
        return [self.target] + rest

    def _get_obs(self):
        ee = self.arm.ee_pos
        parts = [
            self.arm.joint_pos,       # 6
            self.arm.joint_vel,       # 6
            ee,                       # 3
            self.arm.ee_vel,          # 3
        ]
        if self.smoothing < 1.0:
            # With smoothing, where the joints go next depends on the current targets too,
            # so the policy needs to see them. Same [-1, 1] scale as the action.
            parts.append(self.arm.action_from_targets(self.arm.targets, ACTION_LOW, ACTION_HIGH))  # 6
        # 9 per balloon, listed in _balloon_order(): the balloon to hit next (the one the
        # tracking reward follows) FIRST, not by color/number. That way the target is always in
        # the same slot, like the single-ball version. Listing them by color forced the policy
        # to work out the target itself; in an 800k-step test, target-first (then lowest-first)
        # got 8x more hits (0.40 vs 0.05 per episode) and longer episodes (175 vs 140 steps).
        for i in self._balloon_order():
            balloon = self._balloon_pos(i)
            parts += [
                balloon,              # 3
                self._balloon_vel(i), # 3
                balloon - ee,         # 3  where the balloon is relative to the hand
            ]
            if self.extra_obs:        # +6, see MULTI_EXTRA_OBS
                parts += [
                    self._balloon_spin(i),               # 3  spin, world axes
                    [self._arrival_time(i)],             # 1  seconds until it reaches paddle height
                    self._landing_xy(i) - ee[:2],        # 2  predicted landing spot relative to the paddle
                ]
        return np.concatenate(parts).astype(np.float32)
        # TODO later: LIDAR / camera observations

    def _compute_reward(self, action, launch_vzs, launch_outs, n_arm_touches, n_collisions, slides,
                        spacing_shorts, edge_excess, separation_shorts, dropped):
        """launch_vzs: launch speed of each hit this step (empty list if no hits).
        launch_outs: matching outward sideways speed of each hit (see _outward_speed).
        n_collisions: balloon-balloon collisions that started this step.
        slides: fastest paddle sideways speed of each paddle contact that ended this step.
        spacing_shorts: per flight check done this step, 0-1 (see _spacing_shortfall).
        edge_excess: per flight check done this step, meters the landing spot is past edge_radius.
        separation_shorts: per flight check done this step, 0-1 (see _separation_shortfall)."""
        w = self.w  # SINGLE_REWARD or MULTI_REWARD
        positions = [self._balloon_pos(i) for i in range(self.n_balloons)]
        velocities = [self._balloon_vel(i) for i in range(self.n_balloons)]
        # Track the balloon that needs hitting next: the one predicted to reach paddle height
        # soonest, with a switching margin (see _update_target; it's also first in the observation).
        # Horizontal (x, y) distance only: the balloon starts higher than the arm can reach,
        # so the goal is to get the paddle underneath it, not up to it.
        # With track_landing, aim at where it will come down instead of where it is now.
        # ee_pos is the center of the flange, which is also the paddle's center.
        target = self._balloon_order()[0]
        aim = self._landing_xy(target) if w["track_landing"] else positions[target][:2]
        paddle_dist = np.linalg.norm(aim - self.arm.ee_pos[:2])
        flat = max(0.0, self._paddle_up()) if w["track_flat"] else 1.0
        track = w["track"] * np.exp(-paddle_dist / w["track_scale"]) * flat
        # Narrow version, only just before the target arrives (see track_precise in the legend)
        track_precise = 0.0
        if w["track_precise"]:
            arrival = self._arrival_time(target)
            if 0.0 < arrival <= w["track_precise_window"]:
                track_precise = w["track_precise"] * np.exp(-paddle_dist / w["track_precise_scale"]) * flat

        def hit_reward(vz, out):
            # Harder hits earn more, up to the cap. Launching away from the base earns less.
            straightness = vz / np.hypot(vz, out)   # 1 = straight up (or inward)
            return w["hit"] * min(vz / w["hit_vz_scale"], w["hit_reward_cap"]) \
                * straightness ** w["outward_launch_power"]

        terms = {
            "track": track,
            "track_precise": track_precise,
            "alive": w["alive"],
            "hit": sum(hit_reward(vz, out) for vz, out in zip(launch_vzs, launch_outs)),
            "arm_touch": w["arm_touch"] * n_arm_touches,
            "balloon_collision": w["balloon_collision"] * n_collisions,
            "paddle_slide": w["paddle_slide"] * float(sum(slides)),
            "spacing": w["spacing"] * float(sum(spacing_shorts)),
            "edge": w["edge"] * float(sum(edge_excess)),
            "separation": w["separation"] * float(sum(separation_shorts)),
            "radial": w["radial"] * sum(np.linalg.norm(p[:2]) for p in positions),
            "horiz_vel": w["horiz_vel"] * sum(np.linalg.norm(v[:2]) for v in velocities),
            "jerk": w["jerk"] * float(np.sum((action - self.prev_action) ** 2)),
            "drop": w["drop"] * float(dropped),
        }
        return float(sum(terms.values())), terms
