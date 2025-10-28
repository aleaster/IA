import random
import numpy as np
import multiprocessing
from deap import base, creator, tools
from python_atrasfin.mario_env import evaluate_mario

# ===================== Configuración genética base =====================

MACROS = 120                          # número de macro-acciones por individuo
CHROMOSOME_LENGTH = MACROS * 2        # (g_acción, g_duración) => 2 genes por macro
POP_SIZE = 48
GENERATIONS = 100

# Mutación adaptativa
BASE_MUTATION_RATE   = 0.35           # tasa base de mutación
MUTATION_RATE_MAX    = 0.60           # límite máximo de mutación
STAGNATION_LIMIT     = 5              # gens sin mejora antes de subir mutación
STAGNATION_STEP_GAIN = 0.05           # cuánto sube la tasa cuando hay estancamiento
GAUSS_SIGMA          = 0.25           # sigma de la gaussiana por gen
INDPB                = 0.25           # prob base por gen de mutar

# Cruce
CROSSOVER_RATE       = 0.7

# Elitismo / herencia
ELITE_K              = 2              # cuántos mejores preservamos como élite
ELITE_COPIES_EACH    = 2              # cuántas copias hace de cada élite
ELITE_FITNESS_MULT   = 1.10           # bonus de fitness para selección de padres
P_ELITE_AS_PARENT    = 0.5            # prob de que un padre sea élite
ELITE_MAX_AGE        = 3              # después de esta edad ya no clonamos élite intacta

# Diversidad
IMMIGRATION_RATE     = 0.15           # % nuevos individuos random por generación

# ======================================================================

# ----- DEAP setup -----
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
toolbox.register(
    "individual",
    tools.initRepeat,
    creator.Individual,
    toolbox.attr_float,
    n=CHROMOSOME_LENGTH
)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("mate", tools.cxBlend, alpha=0.5)
# Nota: NO registramos mutate fija; usamos mutación dinámica propia

# ======================================================================
# utilidades genéticas
# ======================================================================

def _clip01(ind):
    """Mantener todos los genes en [0,1]."""
    for j in range(len(ind)):
        if ind[j] < 0.0:
            ind[j] = 0.0
        elif ind[j] > 1.0:
            ind[j] = 1.0
    return ind


def _mutate_child_dynamic(child, mutation_rate):
    """
    Mutación gaussiana escalada por mutation_rate:
    - mutation_rate es dinámico según estancamiento evolutivo.
    - INDPB es la prob base por gen de ser tocado.
    """
    for idx in range(len(child)):
        if random.random() < (INDPB * mutation_rate):
            child[idx] += random.gauss(0.0, GAUSS_SIGMA)
    _clip01(child)

    # Este hijo debe reevaluarse en la próxima gen:
    if hasattr(child, "fitness") and hasattr(child.fitness, "values"):
        try:
            del child.fitness.values
        except Exception:
            pass

    # Ya no es copia exacta "sagrada"
    child.elite_age = 0


def _biased_parents(select_pool, elites):
    """
    Selecciona dos padres con sesgo a élites:
    - Con prob P_ELITE_AS_PARENT, forzamos que uno de los padres sea élite.
    """
    if random.random() < P_ELITE_AS_PARENT and elites:
        p1 = random.choice(elites)
        p2 = random.choice(select_pool)
    else:
        p1 = random.choice(select_pool)
        p2 = random.choice(select_pool)
    return toolbox.clone(p1), toolbox.clone(p2)


def _elitist_offspring(elites, base_mut_rate):
    """
    Clona élites para la siguiente generación con envejecimiento:
    - Cada élite tiene atributo .elite_age.
    - Mientras elite_age <= ELITE_MAX_AGE: clon puro (copia exacta con fitness).
    - Si elite_age > ELITE_MAX_AGE: clon mutado suave
      (para que no congele la población eternamente).
    """
    offspring = []
    for e in elites:
        for _ in range(ELITE_COPIES_EACH):
            clone = toolbox.clone(e)

            prev_age = getattr(e, "elite_age", 0)
            clone.elite_age = prev_age + 1

            if clone.elite_age <= ELITE_MAX_AGE:
                # Copia casi exacta del campeón
                if hasattr(e, "fitness") and hasattr(e.fitness, "values"):
                    clone.fitness.values = e.fitness.values
            else:
                # Viejo: agitamos con mutación leve
                _mutate_child_dynamic(clone, base_mut_rate * 0.5)
                # (fitness se invalida ahí mismo)

            offspring.append(clone)
    return offspring


def make_next_population(population, mutation_rate, base_mut_rate):
    """
    Construye la siguiente generación aplicando:
    - Elitismo con envejecimiento.
    - Bonus de fitness a élites para favorecer su selección como padres.
    - Cruce y mutación dinámica (mutation_rate).
    Devuelve la nueva población SIN inmigración. La inmigración se aplica luego.
    """

    # ----- 1. Ordenar por fitness y seleccionar élites -----
    sorted_pop = sorted(
        population,
        key=lambda ind: ind.fitness.values[0]
        if hasattr(ind, "fitness") and ind.fitness.valid
        else 0.0,
        reverse=True
    )
    elites = sorted_pop[:ELITE_K]

    # ----- 2. Clonar élites (con envejecimiento) -----
    new_population = _elitist_offspring(elites, base_mut_rate)

    # ----- 3. Construir pool de padres con bonus de élite -----
    boosted = []
    for ind in population:
        f = ind.fitness.values[0] if hasattr(ind, "fitness") and ind.fitness.valid else 0.0
        if ind in elites:
            f *= ELITE_FITNESS_MULT
        boosted.append((ind, f))

    # pesos para ruleta proporcional al fitness (con bonus)
    weights = np.array([max(0.0, f) for _, f in boosted], dtype=float)
    if weights.sum() == 0:
        weights = np.ones_like(weights)
    select_pool = [boosted[i][0] for i in range(len(boosted))]

    # ----- 4. Rellenar hasta POP_SIZE con cruce + mutación dinámica -----
    while len(new_population) < POP_SIZE:
        p1, p2 = _biased_parents(select_pool, elites)

        c1, c2 = toolbox.clone(p1), toolbox.clone(p2)
        if random.random() < CROSSOVER_RATE:
            try:
                toolbox.mate(c1, c2)
            except Exception:
                # Fallback: cruce de 1 punto
                point = random.randrange(1, len(c1))
                c1[point:], c2[point:] = c2[point:], c1[point:]
            _clip01(c1)
            _clip01(c2)

            # descendencia post-cruce no puede heredar fitness viejo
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

# ======================================================================
# paralelización de fitness
# ======================================================================

def _eval_single_individual(ind):
    """
    Función que corre Mario sin render y devuelve fitness.
    Se ejecuta en procesos hijos del pool.
    """
    fit = evaluate_mario(ind, render=False)
    return fit


def evaluate_population_parallel(population):
    """
    Evalúa toda la población en paralelo y devuelve lista de fitness.
    - Usa contexto 'spawn' explícito (Windows-friendly).
    - Limita workers para no abrir 30 emuladores a la vez.
    - Maneja Ctrl+C limpiamente (termina pool y relanza KeyboardInterrupt).
    """
    # Heurística: no más workers que individuos, ni más que cpu//2
    # (abrir demasiados emuladores NES a la vez en Windows se vuelve inestable).
    max_workers = min(
        len(population),
        max(1, multiprocessing.cpu_count() // 2)
    )

    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(processes=max_workers)

    try:
        fits_list = pool.map(_eval_single_individual, population)
    except KeyboardInterrupt:
        # Matar rápido todos los workers para que Ctrl+C no deje zombis
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()

    return fits_list

# ======================================================================
# loop principal GA
# ======================================================================

def run_genetic_algorithm(show_individual_callback=None, update_plot_callback=None):
    """
    Corre el GA completo:
    - Evalúa población en paralelo (con control limpio de Ctrl+C).
    - Ajusta mutación adaptativa (stagnation_limit=5).
    - Aplica elitismo con envejecimiento.
    - Inyecta inmigrantes aleatorios cada generación.
    """

    # Población inicial
    population = toolbox.population(n=POP_SIZE)
    for ind in population:
        ind.elite_age = 0  # recién creados

    # Parámetros adaptativos
    best_fitness_global = -float("inf")
    stagnation_counter = 0
    current_mut_rate = BASE_MUTATION_RATE

    # inmigración
    immigrants_per_gen = max(1, int(round(POP_SIZE * IMMIGRATION_RATE)))

    hist_best, hist_avg = [], []

    try:
        for gen in range(1, GENERATIONS + 1):
            print(f"\n🧬 GENERACIÓN {gen}/{GENERATIONS}")

            # ====== 1) EVALUACIÓN EN PARALELO (limpia ante Ctrl+C) ======
            fits_list = evaluate_population_parallel(population)

            # Asignar fitness de vuelta
            for i, (ind, fit) in enumerate(zip(population, fits_list)):
                ind.fitness.values = (fit,)
                print(f" 🎮 Individuo {i+1}/{POP_SIZE} → Fitness: {fit:.2f}")
                if show_individual_callback:
                    show_individual_callback(ind, gen, i+1, POP_SIZE, fit)

            gen_best = max(fits_list)
            gen_avg  = float(np.mean(fits_list))
            hist_best.append(gen_best)
            hist_avg.append(gen_avg)
            print(f"🏁 Mejor gen: {gen_best:.2f} | Promedio: {gen_avg:.2f}")

            # ====== 2) MUTACIÓN ADAPTATIVA SEGÚN ESTANCAMIENTO ======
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

            if update_plot_callback:
                update_plot_callback(hist_best, hist_avg)

            # ====== 3) REPRODUCCIÓN / NUEVA GENERACIÓN ======
            new_population = make_next_population(
                population,
                mutation_rate=current_mut_rate,
                base_mut_rate=BASE_MUTATION_RATE
            )

            # ====== 4) INMIGRACIÓN ALEATORIA ======
            # Reemplaza los últimos slots por individuos completamente nuevos
            for k in range(immigrants_per_gen):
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

            # avanzar a la siguiente generación
            population = new_population

    except KeyboardInterrupt:
        print("\n🛑 Interrumpido manualmente por el usuario (Ctrl+C). Cerrando limpio...")

    # ====== Evaluación final para reportar campeón ======
    try:
        fits_list = evaluate_population_parallel(population)
        for ind, fit in zip(population, fits_list):
            ind.fitness.values = (fit,)
    except KeyboardInterrupt:
        # incluso si interrumpes aquí, devolvemos el mejor conocido
        pass

    best_individual = max(
        population,
        key=lambda ind: ind.fitness.values[0] if hasattr(ind, "fitness") and ind.fitness.valid else -1e9
    )

    print("\n🏆 Entrenamiento finalizado. Campeón listo.")
    print(f"🏅 Fitness campeón final: {best_individual.fitness.values[0]:.2f}")
    return best_individual


# Sugerencia: si corres este archivo directamente en Windows, protégelo con:
# if __name__ == '__main__':
#     multiprocessing.freeze_support()
#     run_genetic_algorithm()
