import cv2
import numpy as np
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from python_atrasfin.mario_env import evaluate_mario
from python_atrasfin.genetic_algorithm import toolbox, POP_SIZE, GENERATIONS
import time

GRID_COLS = 3  # número de columnas en la cuadrícula (ej. 3x2 si POP_SIZE=6)
FRAME_DELAY = 1  # ms entre frames (menor = más rápido)

def run_generation_parallel(population, gen):
    """Ejecuta todos los individuos de una generación en paralelo visualmente."""
    envs = []
    obs_list = []
    dones = [False] * len(population)
    fitnesses = [0] * len(population)
    x_positions = [0] * len(population)
    stuck = [0] * len(population)
    last_x = [0] * len(population)

    # Inicializa entornos
    for i in range(len(population)):
        env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        obs = env.reset()
        envs.append(env)
        obs_list.append(obs)

    print(f"🧬 GENERACIÓN {gen} — {len(envs)} Marios jugando simultáneamente 🕹️")

    step = 0
    while not all(dones):
        frames = []
        for i, ind in enumerate(population):
            if dones[i]:
                # mostrar pantalla negra si ya terminó
                frame = np.zeros_like(obs_list[i])
            else:
                gene = ind[step % len(ind)]
                action = int(np.clip(gene * len(SIMPLE_MOVEMENT), 0, len(SIMPLE_MOVEMENT) - 1))
                obs, reward, done, info = envs[i].step(action)
                obs_list[i] = obs
                x = info.get("x_pos", 0)
                fitnesses[i] += reward
                x_positions[i] = x

                if abs(x - last_x[i]) < 1:
                    stuck[i] += 1
                else:
                    stuck[i] = 0
                    last_x[i] = x

                if done or stuck[i] > 100:
                    dones[i] = True

                frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
                cv2.putText(frame, f"Mario {i+1}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                cv2.putText(frame, f"FIT {fitnesses[i]:.0f}", (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                cv2.putText(frame, f"X {int(x_positions[i])}", (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            frame = cv2.resize(frame, (128, 120))
            frames.append(frame)

        # Combina frames en cuadrícula
        rows = [np.hstack(frames[i:i+GRID_COLS]) for i in range(0, len(frames), GRID_COLS)]
        grid = np.vstack(rows)

        cv2.putText(grid, f"GEN {gen}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        cv2.imshow("Mario Evolution Grid", grid)

        if cv2.waitKey(FRAME_DELAY) & 0xFF == ord('q'):
            break

        step += 1

    for env in envs:
        env.close()
    cv2.destroyAllWindows()

    print(f"✅ Generación {gen} completada. Fitness medio: {np.mean(fitnesses):.2f}")
    return fitnesses


def main():
    print("🎮 Modo paralelo — todos los Marios juegan al mismo tiempo por generación.")
    population = [toolbox.individual() for _ in range(POP_SIZE)]

    for gen in range(1, GENERATIONS + 1):
        fitnesses = run_generation_parallel(population, gen)
        # asigna fitness a individuos
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = (fit,)

        # Selección y reproducción como siempre
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if np.random.rand() < 0.6:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values

        for mutant in offspring:
            if np.random.rand() < 0.3:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        population[:] = offspring


if __name__ == "__main__":
    main()
