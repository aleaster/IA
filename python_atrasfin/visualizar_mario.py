import cv2
import numpy as np
import matplotlib.pyplot as plt
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from python_atrasfin.genetic_algorithm import run_genetic_algorithm


def show_individual(ind, generation, index, total, fitness):
    """Renderiza visualmente cada intento de Mario."""
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    obs = env.reset()
    total_reward = 0
    done = False
    stuck = 0
    last_x = 0

    print(f"▶️ Visualizando Gen {generation} - Individuo {index}/{total} (fitness: {fitness:.2f})")

    while not done:
        action = int(np.clip(ind[np.random.randint(len(ind))] * len(SIMPLE_MOVEMENT), 0, len(SIMPLE_MOVEMENT)-1))
        obs, reward, done, info = env.step(action)
        total_reward += reward
        x_pos = info.get("x_pos", 0)

        frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
        cv2.putText(frame, f"GEN {generation} - IND {index}/{total}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"FIT {fitness:.1f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.putText(frame, f"X {int(x_pos)}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.imshow("Evolución de Mario", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

        if abs(x_pos - last_x) < 1:
            stuck += 1
        else:
            stuck = 0
            last_x = x_pos
        if stuck > 100:
            break

    env.close()
    cv2.destroyAllWindows()


# --- Gráfico en vivo ---
plt.ion()
fig, ax = plt.subplots()
line_best, = ax.plot([], [], label="Mejor", linewidth=2)
line_avg, = ax.plot([], [], label="Promedio", linestyle="--")
ax.set_title("Evolución del Fitness de Mario")
ax.set_xlabel("Generación")
ax.set_ylabel("Fitness")
ax.legend()
plt.show(block=False)


def update_plot(history_best, history_avg):
    """Actualiza el gráfico en vivo con los valores de fitness."""
    generations = list(range(1, len(history_best) + 1))
    line_best.set_data(generations, history_best)
    line_avg.set_data(generations, history_avg)
    ax.relim()
    ax.autoscale_view()
    plt.pause(0.01)


def run_training_visual():
    print("🎮 Modo visualización extendido — mostrando todos los intentos + gráfica en vivo.")
    run_genetic_algorithm(show_individual_callback=show_individual, update_plot_callback=update_plot)
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    run_training_visual()
