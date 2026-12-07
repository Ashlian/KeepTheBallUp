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
    "min_hit_vz": 0.3,      # NOT IN USE
}

MULTI_REWARD = {
    "alive": 0.125,
    "hit": 1.0,
    "min_launch_vz": 1.0,
    "hit_vz_scale": 3.0,
    "hit_reward_cap": 1.25,
    "arm_touch": -0.5,
    "radial": -0.0,
    "horiz_vel": -0.1,
    "jerk": -0.01,
    "drop": -5.0,
    "track": 0.25,
    "track_scale": 0.5,
    "min_hit_vz": 0.3,      # NOT IN USE
}


class JuggleEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, render_mode: str | None = None, max_episode_steps: int | None = MAX_EPISODE_STEPS,
                 multi: bool = False):
        """max_episode_steps: end the episode after this many steps even if the balloons are
        still up. None = no limit, the episode only ends when a balloon hits the floor.
        multi: False = one red balloon, True = every balloon in juggle_scene_multi.xml."""
        self.max_episode_steps = max_episode_steps
        self.multi = multi
        self.w = MULTI_REWARD if multi else SINGLE_REWARD   # this version's reward settings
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
        self.n_balloons = len(names)
        # Net downward gravity on each balloon: gravcomp cancels that fraction of gravity
        self.balloon_g = [
            -self.model.opt.gravity[2] * (1 - self.model.body_gravcomp[self.model.body(n).id])
            for n in names
        ]
        self.target = 0   # index of the balloon to hit next; set properly in reset()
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

    # ---------- Gymnasium API ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.arm.reset_to_home(noise=0.05, rng=self.np_random)
        self._spawn_balloons()
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.prev_action = np.zeros(self.arm.n_joints)
        self.was_touching_paddle[:] = False
        self.was_touching_body[:] = False
        self.target = int(np.argmin(self._arrival_times()))  # no margin on a fresh start
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.arm.set_targets_from_action(action, ACTION_LOW, ACTION_HIGH)

        launch_vzs = []    # one entry per hit this step: launch speed (m/s), used to scale the hit reward
        n_arm_touches = 0  # balloons that started touching any other part of the arm
        dropped = False
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
            touching_paddle, touching_body, touching_floor = self._balloon_contacts()
            for i in range(self.n_balloons):
                # Hit = the moment paddle contact ends, if the balloon is launched upward fast enough.
                # Checked at release (not first touch) because the balloon is still falling on contact.
                if self.was_touching_paddle[i] and not touching_paddle[i]:
                    vz = self.balloon_joints[i].qvel[2]
                    if vz > self.w["min_launch_vz"]:
                        launch_vzs.append(vz)
                # Arm touches count when contact starts, so one long touch counts once
                if touching_body[i] and not self.was_touching_body[i]:
                    n_arm_touches += 1
            self.was_touching_paddle[:] = touching_paddle
            self.was_touching_body[:] = touching_body
            if touching_floor.any():  # any balloon on the floor ends the episode
                dropped = True
                break

        self.steps += 1
        self._update_target()  # before the reward and observation, so both use the same target
        reward, reward_info = self._compute_reward(action, launch_vzs, n_arm_touches, dropped)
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
            "target": self.target,                           # balloon index being tracked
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

    def _balloon_contacts(self):
        """Per-balloon arrays (touching_paddle, touching_body, touching_floor) for this
        physics step. "body" means any part of the arm other than the paddle.
        Balloons touching each other count as none of these."""
        touching_paddle = np.zeros(self.n_balloons, dtype=bool)
        touching_body = np.zeros(self.n_balloons, dtype=bool)
        touching_floor = np.zeros(self.n_balloons, dtype=bool)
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
        return touching_paddle, touching_body, touching_floor

    def _balloon_pos(self, i=0):
        return self.balloon_joints[i].qpos[:3].copy()

    def _balloon_vel(self, i=0):
        return self.balloon_joints[i].qvel[:3].copy()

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

    def _update_target(self):
        """Keep the current target unless another balloon will reach paddle height at least
        TARGET_SWITCH_MARGIN seconds sooner. Called once per step, after the physics.

        Using predicted arrival time (not "lowest" or "lowest falling") means a balloon
        that was only popped up a little stays the target, since it comes right back down,
        while one that was launched high hands the target to the other balloon."""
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
        return np.concatenate(parts).astype(np.float32)
        # TODO later: LIDAR / camera observations

    def _compute_reward(self, action, launch_vzs, n_arm_touches, dropped):
        """launch_vzs: launch speed of each hit this step (empty list if no hits)."""
        positions = [self._balloon_pos(i) for i in range(self.n_balloons)]
        velocities = [self._balloon_vel(i) for i in range(self.n_balloons)]
        # Track the balloon that needs hitting next: the one predicted to reach paddle height
        # soonest, with a switching margin (see _update_target; it's also first in the observation).
        # Horizontal (x, y) distance only: the balloon starts higher than the arm can reach,
        # so the goal is to get the paddle underneath it, not up to it.
        # ee_pos is the center of the flange, which is also the paddle's center.
        target = positions[self._balloon_order()[0]]
        paddle_dist = np.linalg.norm(target[:2] - self.arm.ee_pos[:2])

        w = self.w  # SINGLE_REWARD or MULTI_REWARD
        terms = {
            "track": w["track"] * np.exp(-paddle_dist / w["track_scale"]),
            "alive": w["alive"],
            "hit": sum(w["hit"] * min(vz / w["hit_vz_scale"], w["hit_reward_cap"]) for vz in launch_vzs),
            "arm_touch": w["arm_touch"] * n_arm_touches,
            "radial": w["radial"] * sum(np.linalg.norm(p[:2]) for p in positions),
            "horiz_vel": w["horiz_vel"] * sum(np.linalg.norm(v[:2]) for v in velocities),
            "jerk": w["jerk"] * float(np.sum((action - self.prev_action) ** 2)),
            "drop": w["drop"] * float(dropped),
        }
        return float(sum(terms.values())), terms
