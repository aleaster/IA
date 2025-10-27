import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def evaluate_mario(chromosome, render=False, max_frames=2500):
    """Evalúa un individuo de Mario con penalización por estancamiento."""
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    obs = env.reset()

    total_reward = 0
    x_pos = 0
    last_x = 0
    last_score = 0
    stuck_frames = 0
    done = False

    for t, gene in enumerate(chromosome):
        action = int(np.clip(gene * len(SIMPLE_MOVEMENT), 0, len(SIMPLE_MOVEMENT) - 1))
        obs, reward, done, info = env.step(action)

        x_pos = info.get("x_pos", 0)
        score = info.get("score", 0)
        total_reward += reward

        # Detectar estancamiento
        if abs(x_pos - last_x) < 1 and score == last_score:
            stuck_frames += 1
        else:
            stuck_frames = 0
            last_x = x_pos
            last_score = score

        if render:
            env.render()

        # Cortar episodio si está atascado
        if done or stuck_frames > 100 or t > max_frames:
            break

    env.close()

    fitness = x_pos + total_reward * 0.1 - stuck_frames * 0.5
    if np.isnan(fitness) or fitness < 0:
        fitness = 0
    return fitness
