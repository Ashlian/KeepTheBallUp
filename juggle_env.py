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
# same weight pushes ~2x as hard with two balloons), and tracking follows the LOWEST balloon.

SINGLE_REWARD = {
    "alive": 0.125,
    "hit": 1.0,
    "min_launch_vz": 1.0,
    "hit_vz_scale": 3.0,
    "hit_reward_cap": 1.5,
    "arm_touch": -0.5,
    "radial": -0.0,
    "horiz_vel": -0.1,
    "jerk": -0.01,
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
    "hit_reward_cap": 1.3,
    "arm_touch": -0.5,
    "radial": -0.0,
    "horiz_vel": -0.1,
    "jerk": -0.01,
    "drop": -5.0,
    "track": 0.22,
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

    def _get_obs(self):
        ee = self.arm.ee_pos
        parts = [
            self.arm.joint_pos,       # 6
            self.arm.joint_vel,       # 6
            ee,                       # 3
            self.arm.ee_vel,          # 3
        ]
        # 9 per balloon, listed LOWEST FIRST (not by color/number). That way the balloon to hit
        # next is always in the same slot, like the single-ball version. Listing them by color
        # forced the policy to compare heights itself; in an 800k-step test, lowest-first got
        # 8x more hits (0.40 vs 0.05 per episode) and longer episodes (175 vs 140 steps).
        lowest_first = sorted(range(self.n_balloons), key=lambda i: self._balloon_pos(i)[2])
        for i in lowest_first:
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
        # Track the lowest balloon: it's the one that needs hitting next.
        # Horizontal (x, y) distance only: the balloon starts higher than the arm can reach,
        # so the goal is to get the paddle underneath it, not up to it.
        # ee_pos is the center of the flange, which is also the paddle's center.
        lowest = min(positions, key=lambda p: p[2])
        paddle_dist = np.linalg.norm(lowest[:2] - self.arm.ee_pos[:2])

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
