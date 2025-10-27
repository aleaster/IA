# python_atrasfin/mario_env.py
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT as ACTIONS
import numpy as np

# ---------------- Parámetros de atasco basados en tiempo ----------------
FPS = 60                # frames por segundo aprox. NES
STUCK_SECONDS = 10      # segundos máximos sin avanzar
EPS_X = 1.0             # tolerancia de movimiento en X para considerarlo “igual”
STUCK_FRAMES = int(STUCK_SECONDS * FPS)
# ------------------------------------------------------------------------

# ------------------- Penalizaciones / pesos de fitness ------------------
# Queremos dar más peso a la distancia recorrida y castigar MUY duro
# las muertes en precipicio.
DIST_WEIGHT      = 5.0    # peso enorme a la distancia horizontal
SURVIVAL_WEIGHT  = 0.1    # premio leve por sobrevivir más tiempo
STUCK_WEIGHT     = 1.0    # castigo por quedarse atascado
DEATH_PENALTY    = 200.0  # morir nunca es gratis
PIT_EXTRA        = 800.0  # caer al vacío es súper castigado

# Detectar muerte por precipicio: caída brusca justo antes de morir
PIT_FALL_DELTA_Y = 20     # umbral de caída vertical
PIT_LOOKBACK     = 5      # miramos 5 frames atrás en Y
# ------------------------------------------------------------------------

# ---------- Decodificación de cromosomas en macro-acciones ----------
def decode_chromosome(chromosome, min_hold=2, max_hold=12):
    """
    Interpreta el cromosoma en pares (g_acción, g_duración).
    - g_acción -> índice discreto en ACTIONS
    - g_duración -> frames a mantener la acción (controla altura del salto)
    Devuelve lista de (action_idx, hold_frames).
    """
    L = len(chromosome)
    if L < 2:
        return []
    if L % 2 == 1:
        chromosome = chromosome[:-1]

    macros = []
    for i in range(0, len(chromosome), 2):
        g_act = chromosome[i]
        g_hold = chromosome[i + 1]
        act = int(np.clip(g_act * len(ACTIONS), 0, len(ACTIONS) - 1))
        hold = int(np.clip(round(min_hold + g_hold * (max_hold - min_hold)), min_hold, max_hold))
        macros.append((act, hold))
    return macros


def evaluate_mario(
    chromosome,
    render: bool = False,
    max_total_frames: int = 4000,
):
    """
    Calcula el fitness evolutivo de un individuo (cromosoma).

    Cambios clave:
    - Mucho peso a la distancia horizontal (DIST_WEIGHT).
    - Penalización brutal por caer en precipicio (PIT_EXTRA).
    - Penaliza atasco de 10s sin moverse.
    - Pequeño bonus por sobrevivir más tiempo.
    - Muerte normal penalizada (DEATH_PENALTY).

    IMPORTANTE:
    El resto del sistema (GA, visualizador) sólo necesita el fitness final.
    """

    macros = decode_chromosome(chromosome)
    if not macros:
        return 0.0

    env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
    env = JoypadSpace(env, ACTIONS)
    obs = env.reset()

    # Historial / tracking
    x_history = []
    y_history = []
    alive_frames = 0

    last_x = None
    stuck_counter = 0
    total_stuck_frames = 0

    max_x = 0.0
    done = False
    total_frames = 0
    last_info = {}

    # Simulación basada en macro-acciones (acción + duración)
    for (action_idx, hold) in macros:
        if done:
            break
        for _ in range(hold):
            obs, reward, done, info = env.step(action_idx)
            last_info = info  # guardamos para saber cómo murió / si tocó bandera
            total_frames += 1
            alive_frames += 1

            # Extraer posiciones
            x = float(info.get("x_pos", 0.0))
            y = float(info.get("y_pos", 0.0)) if "y_pos" in info else 0.0

            x_history.append(x)
            y_history.append(y)

            # Distancia máxima alcanzada
            if x > max_x:
                max_x = x

            # ---- Lógica de atasco (sin moverse en X por 10s) ----
            if last_x is None:
                last_x = x

            dx = x - last_x
            if abs(dx) > EPS_X:
                # se movió: cerramos tramo de atasco si venía atascado
                if stuck_counter >= STUCK_FRAMES:
                    total_stuck_frames += stuck_counter
                stuck_counter = 0
                last_x = x
            else:
                # sigue basicamente en el mismo sitio
                stuck_counter += 1

            # Corte temprano si está atascado demasiado tiempo
            if stuck_counter >= STUCK_FRAMES:
                done = True

            # Corte por límite de frames total
            if total_frames >= max_total_frames:
                done = True

            if render:
                env.render()

            if done:
                break

    # cerrar tramo final de atasco
    if stuck_counter >= STUCK_FRAMES:
        total_stuck_frames += stuck_counter

    env.close()

    # ----------------- Post-sim: métricas base -----------------
    alive_time_sec = alive_frames / FPS
    stuck_time_sec = total_stuck_frames / FPS

    # Detectar si realmente "murió" o si ganó
    # flag_get suele venir en info cuando Mario toca la bandera final
    died = True
    if "flag_get" in last_info and last_info["flag_get"]:
        died = False

    # Detectar muerte por precipicio:
    # Miramos si justo antes del done hubo caída fuerte en Y.
    fell_in_pit = False
    if died:
        if len(y_history) >= PIT_LOOKBACK + 1:
            y_now = y_history[-1]
            y_prev = y_history[-1 - PIT_LOOKBACK]
            # En la mayoría de wrappers, Y más grande = más abajo en pantalla.
            # Si Y aumenta MUCHO justo antes de morir => se desplomó.
            if (y_now - y_prev) > PIT_FALL_DELTA_Y:
                fell_in_pit = True

    # ----------------- Fitness final -----------------
    # Fórmula:
    #   fitness =
    #       (DIST_WEIGHT * max_x)
    #     + (SURVIVAL_WEIGHT * alive_time_sec)
    #     - (STUCK_WEIGHT * stuck_time_sec)
    #     - muerte (DEATH_PENALTY)
    #     - muerte por hueco (PIT_EXTRA extra)
    fitness = 0.0
    fitness += DIST_WEIGHT * max_x
    fitness += SURVIVAL_WEIGHT * alive_time_sec
    fitness -= STUCK_WEIGHT * stuck_time_sec

    if died:
        fitness -= DEATH_PENALTY
        if fell_in_pit:
            fitness -= PIT_EXTRA

    # sanity check
    if np.isnan(fitness) or fitness < 0:
        return 0.0

    return float(fitness)
