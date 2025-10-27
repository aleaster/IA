from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from python_atrasfin.genetic_algorithm import run_genetic_algorithm
import numpy as np

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI()

# Permitir acceso desde Unity
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/start_ga")
def start_ga():
    try:
        fitness = run_genetic_algorithm(
            pop_size=20,
            generations=50,
            chromosome_length=20,
            mutation_prob=0.2,
            crossover_prob=0.5
        )

        # Limpiar valores antes de enviar a Unity (NaN o infinitos)
        fitness_clean = [float(np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)) for f in fitness]

        return {"fitness": fitness_clean}

    except Exception as e:
        print("🔥 ERROR DETECTADO EN SERVIDOR 🔥")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
