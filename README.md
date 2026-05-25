# PINN Wave Equation Solver

Implementacion de Physics-Informed Neural Networks (PINN) para la ecuacion de onda electromagnetica en 1D y 2D.

## Estructura

```
PINN_GIT/
├── PINN_1D/
│   ├── main.py              # Programa principal: carga, entrena, valida, generaliza
│   └── src/
│       ├── __init__.py
│       ├── data.py           # Carga txt, BC/IC/fuente/dispersos, colocacion 2D, constantes
│       ├── model.py          # Arquitectura de red (input: x, t) — 5x128 softplus
│       ├── losses.py         # Physics loss 1D (u_tt - c^2 u_xx) + data loss separada
│       ├── train.py          # Adam con horizonte temporal creciente + L-BFGS
│       ├── evaluate.py       # Prediccion, validacion, guardado .mat, generalizacion
│       └── plotting.py       # Cortes, mapa espacio-tiempo, perdidas, comparativa generalizacion
│
└── PINN_2D/
    ├── main.py               # Programa principal: carga, entrena, valida
    └── src/
        ├── __init__.py
        ├── data.py           # Carga .mat, BC/IC/fuente/dispersos, colocacion 3D, constantes
        ├── model.py          # Arquitectura de red (input: x, y, t) — 5x128 softplus
        ├── losses.py         # Physics loss 2D (u_tt - c^2(u_xx+u_yy)) + data loss separada
        ├── train.py          # Adam con warmup cosine + balanceo adaptativo + L-BFGS
        ├── evaluate.py       # Snapshots 2D, guardado .mat, validacion
        └── plotting.py       # Historial de perdidas, mapas Ez(x,y)
```

## Ejecucion

```bash
cd PINN_1D && python main.py
cd PINN_2D && python main.py
```

## Entrenamiento

Ambas PINN siguen un esquema de 3 fases:

1. **Pre-entrenamiento**: solo loss de datos (BC, IC, fuente, dispersos)
2. **Rampa de fisica**: introduccion gradual del residual de la PDE
3. **L-BFGS**: refinamiento con optimizacion de segundo orden

### PINN 1D

- Arquitectura: 5 capas densas de 128 neuronas, activacion softplus
- Curriculum learning con horizonte temporal creciente (Moseley)
- Puntos de colocacion con mini-batching filtrado por horizonte
- Extension espacial y temporal para evaluacion de generalizacion (534x534)

### PINN 2D

- Arquitectura: 5 capas densas de 128 neuronas, activacion softplus
- Learning rate: Cosine annealing con warmup lineal
- Balanceo adaptativo de pesos (estilo Wang et al.) con EMA en log-space
- Mini-batching de puntos de colocacion con horizonte temporal creciente
- Puntos de colocacion interiores + extension espaciotemporal para condicion de Sommerfeld implicita

## Requisitos

- Python 3.9+
- TensorFlow 2.x
- NumPy, SciPy, Matplotlib
- pyDOE3
