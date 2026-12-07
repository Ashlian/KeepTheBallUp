"""Train the arm to juggle with PPO (stable-baselines3).

Install first:  python3 -m pip install gymnasium stable-baselines3
Train:          python3 train.py              (no viewer, runs as fast as possible)
Keep training:  python3 train.py --continue   (picks up from the saved model)
Watch result:   mjpython train.py --watch     (macOS needs mjpython to open the viewer)

Add --multi to any of these for the multi-ball version, e.g. python3 train.py --multi
  single ball -> ppo_juggle.zip        multi ball -> ppo_juggle_multi.zip
The two models are separate and can't be swapped (the multi one sees more balloons).

Training saves the BEST version it found, not just the last one: every EVAL_EVERY iterations
it tests the policy (see BestModelKeeper) and keeps the best in memory. Stop any time with
Ctrl+C; that best version is what gets saved. Training also stops by itself once the tests
stop finding a better version (STOP_AFTER_NO_BEST, after at least MIN_ITERATIONS).
"""
import copy
import importlib.util
import os
import sys
import time
from collections import deque

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import HumanOutputFormat
from stable_baselines3.common.utils import configure_logger

from juggle_env import JuggleEnv

MULTI = "--multi" in sys.argv
MODEL_FILE = "ppo_juggle_multi" if MULTI else "ppo_juggle"   # saved as <name>.zip
TOTAL_TIMESTEPS = 6_000_000

# Best-model tracking (see BestModelKeeper)
EVAL_EVERY = 10       # iterations between tests (1 iteration = 8 envs x 1024 steps)
EVAL_EPISODES = 20    # episodes per test, no exploration noise
EVAL_SEED = 1000      # test episodes start from the same balloon positions every time
# Automatic early stop: end the run (saving the best version) once this many tests in a row
# found no new best, i.e. training has leveled off. Not before MIN_ITERATIONS iterations of the
# run, since a reward change takes a few hundred small updates to show. None = never stop early.
STOP_AFTER_NO_BEST = 10   # tests (10 tests x EVAL_EVERY 10 = 100 iterations)
MIN_ITERATIONS = 250      # ~2M steps

# Limit on how much one update may change the policy. PPO measures the change (approx_kl)
# during each update and stops that update early once it passes 1.5 x this value.
# Prevents single oversized updates that can wipe out what was learned (performance collapse).
# Lower = safer but slower learning; None = no limit (SB3 default).
TARGET_KL = 0.02

# Step size of each update. Was 3e-4 (SB3 default). On the trained multi model (std ~0.13),
# 3e-4 gave approx_kl ~0.058 and clip_fraction ~0.42 every iteration, about 3x a stable PPO
# update, and TARGET_KL then stopped every update early. 1e-4 gave ~0.02 and ~0.21.
# Applies to new models and to --continue. A brand-new model learns faster at 3e-4.
LEARNING_RATE = 3e-4

# How far ahead the policy plans: reward k steps away counts gamma^k. It looks ~1/(1-gamma) steps
# ahead: 0.99 -> 100 steps (2 s), 0.995 -> 200 steps (4 s).
# Multi uses 0.995: a rushed or outward hit usually leads to a drop 1-4 s later (median ~2.5 s),
# which 0.99 discounts to ~0.3 of its size. Single stays at 0.99 (its model was trained with it).
# Also applied with --continue. Changing it on a trained model shifts its value estimates, so
# expect a few unsteady iterations first.
GAMMA = 0.995 if MULTI else 0.99

# Training graphs only if tensorboard is installed (python3 -m pip install tensorboard)
TB_LOG = "runs/" if importlib.util.find_spec("tensorboard") else None

# Rows left out of the progress table printed during training.
# Only hidden from the terminal: tensorboard (if installed) still records them.
HIDDEN_LOG_KEYS = {
    "ep_rew_mean", "fps", "entropy_loss", "explained_variance",
    "clip_fraction", "clip_range", "approx_kl",
}


class FilteredTerminalOutput(HumanOutputFormat):
    """SB3's printed table, minus the rows in HIDDEN_LOG_KEYS."""

    def write(self, key_values, key_excluded, step=0):
        # Keys look like "rollout/ep_rew_mean"; match on the part after the slash
        kept = {k: v for k, v in key_values.items() if k.split("/")[-1] not in HIDDEN_LOG_KEYS}
        excluded = {k: key_excluded[k] for k in kept if k in key_excluded}
        super().write(kept, excluded, step)


class EpisodeStatsLogger(BaseCallback):
    """Adds rows to the progress table, over the last 100 finished episodes
    (the same window SB3 uses for ep_len_mean):
      hits_mean     hits per episode
      full_ep_rate  share of episodes that reached the time limit (MAX_EPISODE_STEPS)
                    without a drop, 0-1. E.g. 0.85 = 85 of the last 100 went the full 30 s.
                    Includes hard-start episodes (see MULTI_HARD_START_PROB), so it reads low.
      full_ep_rate_normal  the same, over the last 100 episodes that began from a NORMAL start
                    only. Comparable with runs before hard starts existed. Shown once at least
                    one normal-start episode has finished.
    Training actions include random exploration noise, so these read a bit lower than
    what you see with --watch."""

    def __init__(self):
        super().__init__()
        self.recent_hits = deque(maxlen=100)   # hits in each of the last 100 finished episodes
        self.recent_full = deque(maxlen=100)   # True if that episode reached the time limit
        self.recent_full_normal = deque(maxlen=100)   # same, normal-start episodes only
        self.ep_hits = None                    # running count per parallel env

    def _on_training_start(self):
        self.ep_hits = np.zeros(self.training_env.num_envs)

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            self.ep_hits[i] += info.get("n_hits", 0)
            if done:  # episode ended (the env resets itself); store its totals
                self.recent_hits.append(self.ep_hits[i])
                self.ep_hits[i] = 0
                # SB3 sets this when the episode ended at the time limit, not by a drop
                full = bool(info.get("TimeLimit.truncated", False))
                self.recent_full.append(full)
                if not info.get("hard_start", False):  # info of the last step of that episode
                    self.recent_full_normal.append(full)
        return True

    def _on_rollout_end(self):
        if self.recent_hits:
            self.logger.record("rollout/hits_mean", float(np.mean(self.recent_hits)))
            self.logger.record("rollout/full_ep_rate", float(np.mean(self.recent_full)))
        if self.recent_full_normal:
            self.logger.record("rollout/full_ep_rate_normal", float(np.mean(self.recent_full_normal)))


class BestModelKeeper(BaseCallback):
    """Remembers the best policy found during this run, so stopping at any time saves it.

    Every EVAL_EVERY iterations, runs EVAL_EPISODES test episodes (no exploration noise, same
    start positions every time, like --watch but with the training time limit) and scores:
      1st: episodes that reached the time limit without a drop
      2nd (tie-break): average episode length
    Better than the best so far -> copy the policy (and optimizer) weights into memory.
    The model as it was at the start of the run is tested first, so a run never ends up
    saving something worse than what it started from. Call finish() before saving.

    Also stops training early once STOP_AFTER_NO_BEST tests in a row found no new best
    (only after MIN_ITERATIONS iterations of this run)."""

    def __init__(self, eval_every=EVAL_EVERY, n_episodes=EVAL_EPISODES,
                 stop_after=STOP_AFTER_NO_BEST, min_iterations=MIN_ITERATIONS):
        super().__init__()
        self.eval_every = eval_every
        self.n_episodes = n_episodes
        self.stop_after = stop_after
        self.min_iterations = min_iterations
        self.rollouts = 0
        self.best_score = None
        self.best_state = None
        self.best_label = ""
        self.tests_since_best = 0
        self.stop_now = False

    def _on_training_start(self):
        self.envs = [JuggleEnv(multi=MULTI) for _ in range(self.n_episodes)]
        self._check("start of run")

    def _on_rollout_end(self):
        self.rollouts += 1
        if self.rollouts % self.eval_every == 0:
            self.tests_since_best = 0 if self._check(f"iteration {self.rollouts} of this run") \
                else self.tests_since_best + 1
            if (self.stop_after is not None and self.tests_since_best >= self.stop_after
                    and self.rollouts >= self.min_iterations):
                print(f"[best model] no new best in the last {self.tests_since_best} tests "
                      f"({self.tests_since_best * self.eval_every} iterations): stopping early")
                self.stop_now = True

    def _on_step(self):
        return not self.stop_now  # False ends model.learn()

    def evaluate(self):
        """(full episodes, average length, average hits) over the fixed test episodes."""
        n = self.n_episodes
        obs = [env.reset(seed=EVAL_SEED + k)[0] for k, env in enumerate(self.envs)]
        length, hits, full = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
        active = list(range(n))
        while active:  # step all unfinished episodes together, one policy call per step
            actions, _ = self.model.predict(np.array([obs[i] for i in active]), deterministic=True)
            still = []
            for a, i in zip(actions, active):
                obs[i], _, terminated, truncated, info = self.envs[i].step(a)
                length[i] += 1
                hits[i] += info["n_hits"]
                if terminated or truncated:
                    full[i] = truncated and not terminated
                else:
                    still.append(i)
            active = still
        return int(full.sum()), float(length.mean()), float(hits.mean())

    def _check(self, label):
        """Test the current policy; keep it if it's the best so far. Returns True if it was."""
        t0 = time.time()
        full, length, hits = self.evaluate()
        score = (full, length)
        text = (f"{full}/{self.n_episodes} full episodes, avg length {length:.0f} steps, "
                f"{hits:.1f} hits/ep ({time.time() - t0:.0f}s test)")
        if self.best_score is None or score > self.best_score:
            self.best_score, self.best_label = score, label
            self.best_state = (copy.deepcopy(self.model.policy.state_dict()),
                               copy.deepcopy(self.model.policy.optimizer.state_dict()))
            print(f"[best model] {label}: {text}  <- new best")
            return True
        print(f"[best model] {label}: {text}  (best is still {self.best_label})")
        return False

    def finish(self):
        """Test the current policy once more, then put the best policy back into the model."""
        if self.best_state is None:
            return
        try:
            self._check("end of run")
        except KeyboardInterrupt:  # second Ctrl+C: skip the last test, keep the best so far
            print("[best model] last test skipped")
        policy_state, optimizer_state = self.best_state
        self.model.policy.load_state_dict(policy_state)
        self.model.policy.optimizer.load_state_dict(optimizer_state)
        print(f"[best model] using the policy from {self.best_label}")


def use_filtered_logger(model, resume):
    """Same logger SB3 would make on its own, with the terminal output filtered."""
    logger = configure_logger(verbose=1, tensorboard_log=TB_LOG,
                              tb_log_name="PPO_multi" if MULTI else "PPO_single",
                              reset_num_timesteps=not resume)
    logger.output_formats = [
        FilteredTerminalOutput(sys.stdout) if isinstance(f, HumanOutputFormat) else f
        for f in logger.output_formats
    ]
    model.set_logger(logger)


def train(resume=False):
    # 8 sims in parallel collect data faster. hard_starts: some training episodes start from a
    # difficult position (MULTI_HARD_START_PROB in juggle_env.py); the best-model tests don't.
    env = make_vec_env(JuggleEnv, n_envs=8, env_kwargs={"multi": MULTI, "hard_starts": True})
    print(f"Training the {'multi' if MULTI else 'single'}-ball version -> {MODEL_FILE}.zip")
    if resume and os.path.exists(MODEL_FILE + ".zip"):
        saved_shape = PPO.load(MODEL_FILE).observation_space.shape
        if saved_shape != env.observation_space.shape:
            sys.exit(f"{MODEL_FILE}.zip expects {saved_shape[0]} observation values, the env now gives "
                     f"{env.observation_space.shape[0]} (number of balloons, action smoothing, or extra "
                     f"observation changed). It can't continue; train from scratch without --continue "
                     f"(back the old file up first if you want to keep it).")
        # target_kl, learning_rate and gamma passed here too: a loaded model otherwise keeps the
        # values it was saved with
        model = PPO.load(MODEL_FILE, env=env, tensorboard_log=TB_LOG,
                         target_kl=TARGET_KL, learning_rate=LEARNING_RATE, gamma=GAMMA)
        print(f"Continuing from {MODEL_FILE}.zip")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=1024,         # steps per env before each update
            batch_size=256,
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            target_kl=TARGET_KL,
            verbose=1,
            tensorboard_log=TB_LOG,
        )
    use_filtered_logger(model, resume)
    keeper = BestModelKeeper()
    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=not resume,
                    callback=CallbackList([EpisodeStatsLogger(), keeper]))
    except KeyboardInterrupt:
        print("Stopped early. Testing the current policy, then saving the best one "
              "(Ctrl+C again to skip the test).")
    keeper.finish()
    model.save(MODEL_FILE)
    print(f"Saved {MODEL_FILE}.zip")


def watch():
    # run until a balloon drops
    env = JuggleEnv(render_mode="human", max_episode_steps=None, multi=MULTI)
    model = PPO.load(MODEL_FILE)
    if model.observation_space.shape != env.observation_space.shape:
        sys.exit(f"{MODEL_FILE}.zip was trained with a different observation size than the env has "
                 f"now (number of balloons, action smoothing, or extra observation turned on/off). "
                 f"Retrain it: python3 train.py{' --multi' if MULTI else ''}")
    obs, _ = env.reset()
    env.render()  # opens the viewer
    while env.viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
        time.sleep(1 / env.metadata["render_fps"])
    env.close()


if __name__ == "__main__":
    if "--watch" in sys.argv:
        watch()
    else:
        train(resume="--continue" in sys.argv)
