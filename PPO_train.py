from collections import Counter
from math import sqrt
from pathlib import Path
from random import SystemRandom
from sys import stderr
from time import monotonic, sleep

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from rpg_env import RpgGridWorldEnv

TRAIN_STEPS = 98304
TRAIN_SEEDS = SystemRandom().sample(range(2**31), k=3)
N_ENVS = 8
EVAL_EPISODES = 10
EXPLORATION_BONUS = 0.02
REPLAY_DELAY = 0.15
MODEL_DIR = Path(__file__).resolve().parent / "models"


class TrainingProgress(BaseCallback):
    def _on_training_start(self):
        self.last_update = monotonic()
        print(f"Training 0/{TRAIN_STEPS:,} steps (0.0%)", file=stderr, end="\r", flush=True)

    def _on_step(self):
        now = monotonic()
        if now - self.last_update >= 1:
            steps = min(self.num_timesteps, TRAIN_STEPS)
            print(
                f"Training {steps:,}/{TRAIN_STEPS:,} steps ({steps / TRAIN_STEPS:.1%})",
                file=stderr, end="\r", flush=True,
            )
            self.last_update = now
        return True

    def _on_training_end(self):
        print(f"Training {TRAIN_STEPS:,}/{TRAIN_STEPS:,} steps (100.0%)", file=stderr)


class CountExplorationBonus(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.visits = Counter()

    def step(self, action):
        previous_pos = self.env.agent_pos
        state, reward, terminated, truncated, info = self.env.step(action)
        if not (terminated or truncated) and self.env.agent_pos != previous_pos:
            key = (
                self.env.agent_pos,
                bool(state["x_visited"].item()),
                state["level_margin"].item() >= 0,
                state["coins"].tobytes(),
            )
            self.visits[key] += 1
            reward += EXPLORATION_BONUS / sqrt(self.visits[key])
        return state, reward, terminated, truncated, info


def evaluate(model, episodes, deterministic):
    results = []
    env = RpgGridWorldEnv()
    try:
        for seed in range(3000, 3000 + episodes):
            state, _ = env.reset(seed=seed)
            reharvested = False
            while True:
                action, _ = model.predict(state, deterministic=deterministic)
                state, reward, terminated, truncated, info = env.step(int(action))
                reharvested |= reward > 0 and info["reset_count"] > 0
                if terminated or truncated:
                    break
            results.append({
                "coins": info["score"],
                "steps": info["steps"],
                "reset": info["reset_count"] > 0,
                "reharvested": reharvested,
                "failed": terminated,
            })
    finally:
        env.close()

    return {
        "episodes": episodes,
        "mean_coins": round(sum(r["coins"] for r in results) / episodes, 3),
        "max_coins": max(r["coins"] for r in results),
        "mean_steps": round(sum(r["steps"] for r in results) / episodes, 3),
        "reset_episodes": sum(r["reset"] for r in results),
        "reharvested_episodes": sum(r["reharvested"] for r in results),
        "failed_episodes": sum(r["failed"] for r in results),
    }


def visualize(model, delay):
    env = RpgGridWorldEnv(render_mode="human")
    try:
        state, _ = env.reset(seed=3000)
        finished = False
        next_step = monotonic() + delay
        while not env.window_closed:
            if not finished and monotonic() >= next_step:
                action, _ = model.predict(state, deterministic=True)
                state, _, terminated, truncated, _ = env.step(int(action))
                finished = terminated or truncated
                next_step = monotonic() + delay
            elif env.pygame.event.peek(env.pygame.QUIT):
                env.close()
            sleep(0.01)
    finally:
        env.close()


def evaluation_result(model, seed):
    return {
        "algorithm": "ppo",
        "seed": seed,
        "train_steps": model.num_timesteps,
        "gamma": model.gamma,
        "learning_rate": model.learning_rate,
        "exploration_bonus": EXPLORATION_BONUS,
        "greedy": evaluate(model, 1, deterministic=True),
        "sampled": evaluate(model, EVAL_EPISODES, deterministic=False),
    }


best_model = None
best_score = float("-inf")
MODEL_DIR.mkdir(exist_ok=True)
for seed in TRAIN_SEEDS:
    print(f"Training seed {seed}", flush=True)
    env = make_vec_env(lambda: CountExplorationBonus(RpgGridWorldEnv()), n_envs=N_ENVS, seed=seed)
    try:
        model = PPO(
            "MultiInputPolicy", env, n_steps=256, batch_size=64, learning_rate=0.0003,
            seed=seed, device="cpu", gamma=0.99,
        )
        model.learn(total_timesteps=TRAIN_STEPS, callback=TrainingProgress())
        model_path = MODEL_DIR / f"ppo_coin_rpg_z_seed{seed}.zip"
        model.save(model_path)
        print(f"Saved model to {model_path}", flush=True)
        result = evaluation_result(model, seed)
        print(result, flush=True)
        score = result["greedy"]["mean_coins"]
        if score > best_score:
            best_model = model
            best_score = score
    finally:
        env.close()

visualize(best_model, REPLAY_DELAY)

