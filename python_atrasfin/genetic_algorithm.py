import random
import numpy as np
from deap import base, creator, tools
from python_atrasfin.mario_env import evaluate_mario

CHROMOSOME_LENGTH = 100
POP_SIZE = 6
GENERATIONS = 20
MUTATION_RATE = 0.3
CROSSOVER_RATE = 0.6

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_float", random.random)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=CHROMOSOME_LENGTH)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.3)
toolbox.register("select", tools.selRoulette)
toolbox.register("evaluate", lambda ind: (evaluate_mario(ind, render=False),))


def run_genetic_algorithm(show_individual_callback=None, update_plot_callback=None):
    """Ejecuta el algoritmo genético con visualización en vivo."""
    population = toolbox.population(n=POP_SIZE)
    best_fitness = -float("inf")

    history_best = []
    history_avg = []

    for gen in range(1, GENERATIONS + 1):
        print(f"\n🧬 GENERACIÓN {gen}/{GENERATIONS}")
        gen_fitnesses = []

        for i, ind in enumerate(population):
            fit = evaluate_mario(ind, render=False)
            ind.fitness.values = (fit,)
            gen_fitnesses.append(fit)
            print(f" 🎮 Individuo {i+1}/{POP_SIZE} → Fitness: {fit:.2f}")

            if show_individual_callback:
                show_individual_callback(ind, gen, i+1, POP_SIZE, fit)

        best_ind = tools.selBest(population, 1)[0]
        gen_best = max(gen_fitnesses)
        gen_avg = np.mean(gen_fitnesses)
        history_best.append(gen_best)
        history_avg.append(gen_avg)

        print(f"🏁 Mejor fitness gen {gen}: {gen_best:.2f} | Promedio: {gen_avg:.2f}")

        if update_plot_callback:
            update_plot_callback(history_best, history_avg)

        # Selección y reproducción
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CROSSOVER_RATE:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values

        for mutant in offspring:
            if random.random() < MUTATION_RATE:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        population[:] = offspring

    print("\n🏆 Entrenamiento completado.")
    return tools.selBest(population, 1)[0]
