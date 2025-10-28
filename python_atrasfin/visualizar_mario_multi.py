# Visor paralelo + evolución:
# - Evalúa en paralelo con control limpio de Ctrl+C
# - Mutación adaptativa (stagnation_limit=5)
# - Envejecimiento de élites
# - Inmigración aleatoria
# - Turbo visual con tecla 'f' / 'F'

import cv2
import math
import numpy as np
import random
import multiprocessing

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT as ACTIONS
from nes_py.wrappers import JoypadSpace

from python_atrasfin.mario_env import decode_chromosome, evaluate_mario

# Intentamos importar configuración/costantes desde genetic_algorithm.
try:
    from python_atrasfin.genetic_algorithm import (
        toolbox, POP_SIZE, GENERATIONS,
        # evolución
        CROSSOVER_RATE,
        ELITE_K, ELITE_COPIES_EACH, ELITE_FITNESS_MULT, P_ELITE_AS_PARENT,
        ELITE_MAX_AGE, IMMIGRATION_RATE,
        BASE_MUTATION_RATE, MUTATION_RATE_MAX,
        STAGNATION_LIMIT, STAGNATION_STEP_GAIN,
        GAUSS_SIGMA, INDPB,
        _clip01, _mutate_child_dynamic, _biased_parents,
        _elitist_offspring, make_next_population,
        evaluate_population_parallel,  # reutilizamos el evaluador paralelo seguro
    )
except Exception:
    # Fallback mínimos por si corres este archivo solo
    from deap import base, creator, tools

    POP_SIZE = 12
    GENERATIONS = 100

    CROSSOVER_RATE = 0.7
    ELITE_K = 2
    ELITE_COPIES_EACH = 2
    ELITE_FITNESS_MULT = 1.10
    P_ELITE_AS_PARENT = 0.5
    ELITE_MAX_AGE = 3
    IMMIGRATION_RATE = 0.15

    BASE_MUTATION_RATE   = 0.35
    MUTATION_RATE_MAX    = 0.60
    STAGNATION_LIMIT     = 5
    STAGNATION_STEP_GAIN = 0.05

    GAUSS_SIGMA = 0.25
    INDPB = 0.25

    # Creamos toolbox mínimo
    try:
        creator.FitnessMax
    except AttributeError:
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    try:
        creator.Individual
    except AttributeError:
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=240)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    from deap import tools as _tools
    toolbox.register("mate", _tools.cxBlend, alpha=0.5)

    # reimplementar helpers locales si no pudimos importar
    def _clip01(ind):
        for j in range(len(ind)):
            if ind[j] < 0.0:
                ind[j] = 0.0
            elif ind[j] > 1.0:
                ind[j] = 1.0
        return ind

    def _mutate_child_dynamic(child, mutation_rate):
        for idx in range(len(child)):
            if random.random() < (INDPB * mutation_rate):
                child[idx] += random.gauss(0.0, GAUSS_SIGMA)
        _clip01(child)
        if hasattr(child, "fitness") and hasattr(child.fitness, "values"):
            try:
                del child.fitness.values
            except Exception:
                pass
        child.elite_age = 0

    def _biased_parents(select_pool, elites):
        if random.random() < P_ELITE_AS_PARENT and elites:
            p1 = random.choice(elites)
            p2 = random.choice(select_pool)
        else:
            p1 = random.choice(select_pool)
            p2 = random.choice(select_pool)
        return toolbox.clone(p1), toolbox.clone(p2)

    def _elitist_offspring(elites, base_mut_rate):
        offspring = []
        for e in elites:
            for _ in range(ELITE_COPIES_EACH):
                clone = toolbox.clone(e)
                prev_age = getattr(e, "elite_age", 0)
                clone.elite_age = prev_age + 1
                if clone.elite_age <= ELITE_MAX_AGE:
                    if hasattr(e, "fitness") and hasattr(e.fitness, "values"):
                        clone.fitness.values = e.fitness.values
                else:
                    _mutate_child_dynamic(clone, base_mut_rate * 0.5)
                offspring.append(clone)
        return offspring

    def make_next_population(population, mutation_rate, base_mut_rate):
        sorted_pop = sorted(
            population,
            key=lambda ind: ind.fitness.values[0]
            if hasattr(ind, "fitness") and ind.fitness.valid
            else 0.0,
            reverse=True
        )
        elites = sorted_pop[:ELITE_K]

        new_population = _elitist_offspring(elites, base_mut_rate)

        boosted = []
        for ind in population:
            f = ind.fitness.values[0] if hasattr(ind, "fitness") and ind.fitness.valid else 0.0
            if ind in elites:
                f *= ELITE_FITNESS_MULT
            boosted.append((ind, f))

        weights = np.array([max(0.0, f) for _, f in boosted], dtype=float)
        if weights.sum() == 0:
            weights = np.ones_like(weights)
        select_pool = [boosted[i][0] for i in range(len(boosted))]

        while len(new_population) < POP_SIZE:
            p1, p2 = _biased_parents(select_pool, elites)
            c1, c2 = toolbox.clone(p1), toolbox.clone(p2)
            if random.random() < CROSSOVER_RATE:
                try:
                    toolbox.mate(c1, c2)
                except Exception:
                    point = random.randrange(1, len(c1))
                    c1[point:], c2[point:] = c2[point:], c1[point:]
                _clip01(c1)
                _clip01(c2)
                if hasattr(c1, "fitness") and hasattr(c1.fitness, "values"):
                    try:
                        del c1.fitness.values
                    except Exception:
                        pass
                if hasattr(c2, "fitness") and hasattr(c2.fitness, "values"):
                    try:
                        del c2.fitness.values
                    except Exception:
                        pass
            for child in (c1, c2):
                if len(new_population) >= POP_SIZE:
                    break
                child.elite_age = 0
                _mutate_child_dynamic(child, mutation_rate)
                new_population.append(child)

        return new_population

    def _eval_single_individual(ind):
        fit = evaluate_mario(ind, render=False)
        return fit

    def evaluate_population_parallel(population):
        max_workers = min(
            len(population),
            max(1, multiprocessing.cpu_count() // 2)
        )
        ctx = multiprocessing.get_context("spawn")
        pool = ctx.Pool(processes=max_workers)
        try:
            fits_list = pool.map(_eval_single_individual, population)
        except KeyboardInterrupt:
            pool.terminate()
            pool.join()
            raise
        else:
            pool.close()
            pool.join()
        return fits_list

# ===================== Config visual =====================
GRID_COLS = None            # None => ceil(sqrt(N))
CELL_W, CELL_H = 128, 120   # tamaño de celda

FRAME_DELAY_NORMAL = 5      # ms/frame en modo normal
FRAME_DELAY_FAST   = 1      # ms/frame en modo turbo
FAST_RENDER_SKIP   = 10     # en turbo solo dibujamos 1 de cada N frames

MAX_TOTAL_FRAMES = 6000     # corte duro por individuo

# Atasco definido por TIEMPO en misma X (10 s)
FPS = 60
STUCK_SECONDS = 10
EPS_X = 1.0
STUCK_FRAMES = int(STUCK_SECONDS * FPS)

# Para inmigración
IMMIGRANTS_PER_GEN = max(1, int(round(POP_SIZE * IMMIGRATION_RATE)))

# =========================================================

# ===================== utilidades de grid =====================
def _blank_cell():
    return np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)

def _to_cell_from_obs(frame_rgb):
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)

def _compose_grid(frames, cols):
    n = len(frames)
    rows = math.ceil(n / cols)
    while len(frames) < rows * cols:
        frames.append(_blank_cell())
    row_imgs = []
    for r in range(rows):
        row = np.hstack(frames[r*cols:(r+1)*cols])
        row_imgs.append(row)
    grid = np.vstack(row_imgs)
    return grid

# =========================================================

# ==================== Visualización paralela ===================
def run_generation_parallel(population, gen):
    """
    Visualiza TODOS los individuos en paralelo en una grilla.
    Controles:
      - 'f' / 'F' : alterna modo rápido (menos dibujado por frame)
      - 'q' / ESC : salir de la visualización de esa generación
    """

    n = len(population)
    cols = GRID_COLS if (GRID_COLS and GRID_COLS > 0) else math.ceil(math.sqrt(n))

    envs, obs_list = [], []
    dones = [False] * n
    total_reward = [0.0] * n
    max_x = [0.0] * n
    last_x = [0.0] * n
    total_frames = [0] * n
    no_progress_frames = [0] * n

    macros_list = [decode_chromosome(ind) for ind in population]
    macro_idx = [0] * n
    macro_hold_left = [0] * n
    current_action = [0] * n

    # crear cada entorno individual
    for _ in range(n):
        env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
        env = JoypadSpace(env, ACTIONS)
        obs = env.reset()
        envs.append(env)
        obs_list.append(obs)

    print(f"🎥 Visualizando GEN {gen} — {n} Marios simultáneos")
    print("   Controles: [f]/[F] turbo  |  [q]/[ESC] salir vista actual")

    user_quit = False
    fast_mode = False
    frame_tick = 0

    while not all(dones):
        cell_frames = []

        for i, ind in enumerate(population):
            if dones[i]:
                cell_frames.append(_blank_cell())
                continue

            # Macro-acciones (acción + duración)
            if macro_hold_left[i] <= 0:
                if macro_idx[i] < len(macros_list[i]):
                    act_idx, hold = macros_list[i][macro_idx[i]]
                    macro_idx[i] += 1
                    macro_hold_left[i] = hold
                    current_action[i] = act_idx
                else:
                    # sin macros → empujar 'right' corto
                    try:
                        right_idx = ACTIONS.index(['right'])
                    except ValueError:
                        right_idx = 0
                    current_action[i] = right_idx
                    macro_hold_left[i] = 2

            # step del entorno
            obs, reward, done, info = envs[i].step(current_action[i])
            total_frames[i] += 1
            macro_hold_left[i] -= 1

            x = float(info.get("x_pos", 0.0))
            dx = x - last_x[i]
            last_x[i] = x
            max_x[i] = max(max_x[i], x)
            total_reward[i] += float(reward)

            # atasco por TIEMPO en misma X
            if dx > EPS_X:
                no_progress_frames[i] = 0
            else:
                no_progress_frames[i] += 1

            # condiciones de término del individuo
            if done:
                dones[i] = True
            elif no_progress_frames[i] >= STUCK_FRAMES:
                dones[i] = True
            elif total_frames[i] >= MAX_TOTAL_FRAMES:
                dones[i] = True

            # celda visual
            cell = _to_cell_from_obs(obs)
            fit_est = (
                max_x[i]
                + total_reward[i] * 0.1
                - min(no_progress_frames[i], STUCK_FRAMES) * 0.25
            )
            cv2.putText(cell, f"Mario {i+1}", (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.putText(cell, f"FIT {int(fit_est)}", (5, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
            cv2.putText(cell, f"X {int(x)}", (5, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv2.putText(cell,
                        f"t_stuck={no_progress_frames[i]/FPS:4.1f}s",
                        (5, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
            cell_frames.append(cell)

        # render condicional (turbo = menos draws)
        do_render_now = True
        delay_to_use = FRAME_DELAY_NORMAL
        if fast_mode:
            do_render_now = (frame_tick % FAST_RENDER_SKIP == 0)
            delay_to_use = FRAME_DELAY_FAST

        if do_render_now:
            grid = _compose_grid(cell_frames, cols)
            status_txt = f"GEN {gen}  |  FAST:{'ON' if fast_mode else 'OFF'}"
            cv2.putText(grid, status_txt, (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            cv2.imshow("Mario Evolution Grid", grid)

        key = cv2.waitKey(delay_to_use) & 0xFF
        if key in (ord('q'), 27):
            user_quit = True
            break
        if key in (ord('f'), ord('F')):
            fast_mode = not fast_mode
            print(f"⚡ Fast mode {'ACTIVADO' if fast_mode else 'DESACTIVADO'}")

        frame_tick += 1

    for env in envs:
        env.close()
    cv2.destroyAllWindows()

    if user_quit:
        print("⏹️ Visualización detenida por el usuario.")

# =================== Bucle principal (entrenar+ver) ===================
def main():
    print("🎮 Evolución paralela con visualización interactiva")
    print("   Controles durante visualización: [f] turbo  |  [q]/[ESC] salir")

    # población inicial
    population = [toolbox.individual() for _ in range(POP_SIZE)]
    for ind in population:
        ind.elite_age = 0

    best_fitness_global = -float("inf")
    stagnation_counter = 0
    current_mut_rate = BASE_MUTATION_RATE

    try:
        for gen in range(1, GENERATIONS + 1):
            print(f"\n🧪 Evaluando fitness REAL (paralelo) — Generación {gen}/{GENERATIONS}")

            # 1) Fitness en paralelo seguro (spawn, Ctrl+C limpio)
            fits_list = evaluate_population_parallel(population)

            gen_fits = []
            for i, (ind, fit) in enumerate(zip(population, fits_list)):
                ind.fitness.values = (fit,)
                gen_fits.append(fit)
                print(f"  Individuo {i+1}/{POP_SIZE} → Fitness: {fit:.2f}")

            gen_best = max(gen_fits)
            gen_avg  = float(np.mean(gen_fits))
            print(f"🏁 Mejor gen: {gen_best:.2f} | Promedio: {gen_avg:.2f}")

            # 2) Mutación adaptativa
            if gen_best > best_fitness_global + 1e-6:
                best_fitness_global = gen_best
                stagnation_counter = 0
                current_mut_rate = BASE_MUTATION_RATE
                print(f"✨ Mejora global! Reset estancamiento. MutRate -> {current_mut_rate:.2f}")
            else:
                stagnation_counter += 1
                if stagnation_counter >= STAGNATION_LIMIT:
                    new_rate = min(current_mut_rate + STAGNATION_STEP_GAIN, MUTATION_RATE_MAX)
                    if new_rate > current_mut_rate:
                        current_mut_rate = new_rate
                        print(f"⚠ Sin mejora por {stagnation_counter} gens. Aumento mutación -> {current_mut_rate:.2f}")
                else:
                    print(f"… Sin mejora ({stagnation_counter}/{STAGNATION_LIMIT}). MutRate={current_mut_rate:.2f}")

            # 3) Visualización completa (1 proceso, con turbo opcional)
            run_generation_parallel(population, gen)

            # 4) Nueva población (elitismo con edad + cruce + mutación dinámica)
            new_population = make_next_population(
                population,
                mutation_rate=current_mut_rate,
                base_mut_rate=BASE_MUTATION_RATE
            )

            # 5) Inmigración aleatoria (~15%) para diversidad
            for k in range(IMMIGRANTS_PER_GEN):
                idx_replace = len(new_population) - 1 - k
                if idx_replace < 0:
                    break
                immigrant = toolbox.individual()
                immigrant.elite_age = 0
                if hasattr(immigrant, "fitness") and hasattr(immigrant.fitness, "values"):
                    try:
                        del immigrant.fitness.values
                    except Exception:
                        pass
                new_population[idx_replace] = immigrant

            # avanzar
            population = new_population

    except KeyboardInterrupt:
        print("\n🛑 Interrumpido manualmente por el usuario (Ctrl+C). Cerrando limpio...")

    print("\n🏁 Entrenamiento + visualización finalizados.")

if __name__ == "__main__":
    multiprocessing.freeze_support()  # importante en Windows
    main()
