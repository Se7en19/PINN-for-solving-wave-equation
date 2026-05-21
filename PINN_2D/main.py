import sys
sys.path.append('/kaggle/input')

import numpy as np
import matplotlib.pyplot as plt
import time

from src.model import PINN_WAVE
from src.data import cargar_datos_fdtd, preparar_datos_entrenamiento, preparar_puntos_colocacion, preparar_constantes_fisicas
from src.train import entrenar_adam, entrenar_lbfgs
from src.evaluate import visualizar_snapshot, guardar_predicciones_mat, validar_modelo_final
from src.plotting import plot_historial_perdidas, generar_mapas_ez


def main():
    np.random.seed(42)

    # =========================================================================
    # CARGA DE DATOS
    # =========================================================================
    fdtd_data = cargar_datos_fdtd(
        '/kaggle/input/datasets/reskkles/utilities/archive (1)/Resultados_Simulacion.mat'
    )

    # =========================================================================
    # PREPARACION DE DATOS DE ENTRENAMIENTO
    # =========================================================================
    training_data = preparar_datos_entrenamiento(fdtd_data)

    # =========================================================================
    # PUNTOS DE COLOCACION
    # =========================================================================
    colocacion_data = preparar_puntos_colocacion(training_data)

    # =========================================================================
    # CONSTANTES FISICAS
    # =========================================================================
    phys_data = preparar_constantes_fisicas(training_data)

    # =========================================================================
    # MODELO
    # =========================================================================
    model = PINN_WAVE()
    model.summary()

    # =========================================================================
    # FASE 1 Y 2: ADAM
    # =========================================================================
    adam_results = entrenar_adam(
        model,
        training_data,
        colocacion_data,
        phys_data,
        epochs_adam=15000,
        w_sparse=100.0, w_ic=15.0, w_bc=10.0, w_src=50.0,
        n_pretrain=3000,
        n_ramp=7000,
        clip_norm=1.0,
        batch_size_col=20000,
        use_adaptive_balance=True,
        freq_balance=200,
        balance_start_offset=500,
        peak_lr=8e-3,
        warmup_steps=1000,
        min_lr=1e-4,
        print_every=500,
        snapshot_every=1000,
        callback_snapshot=lambda epoch, mdl: _snapshot_callback(
            epoch, mdl, training_data, '/kaggle/working', prefijo='snap_epoch'
        ),
    )

    # =========================================================================
    # FASE 3: L-BFGS
    # =========================================================================
    lbfgs_results = entrenar_lbfgs(
        model,
        training_data,
        colocacion_data,
        phys_data,
        adam_results,
        w_sparse=100.0, w_ic=15.0, w_bc=10.0, w_src=50.0,
        n_restarts=1,
        maxiter_per_restart=7500,
        maxfun_per_restart=50000,
        ftol=1e-10,
        gtol=1e-7,
        log_every=500,
        min_rel_improv=1e-4,
        callback_snapshot=lambda restart, mdl: _snapshot_callback(
            f'lbfgs_{restart}', mdl, training_data, '/kaggle/working', prefijo='snap_lbfgs'
        ),
    )

    # =========================================================================
    # VALIDACION FINAL
    # =========================================================================
    validacion = validar_modelo_final(model, training_data, carpeta='/kaggle/working')

    # =========================================================================
    # MAPAS Ez(x,y)
    # =========================================================================
    generar_mapas_ez(model, training_data, carpeta='/kaggle/working')

    # =========================================================================
    # HISTORIAL DE PERDIDAS
    # =========================================================================
    plot_historial_perdidas(adam_results, lbfgs_results, carpeta='/kaggle/working')

    # =========================================================================
    # GUARDAR MODELO
    # =========================================================================
    path_model = '/kaggle/working/PINN_2D_WAVE_s42_mejorado.h5'
    model.save(path_model)
    print(f"\nModelo guardado en: {path_model}")


def _snapshot_callback(identificador, model, training_data, carpeta, prefijo='snap'):
    x = training_data['x']
    y = training_data['y']
    t = training_data['t']
    Ez = training_data['Ez']
    Q = training_data['Q']
    escalar_x = training_data['escalar_x']
    escalar_y = training_data['escalar_y']
    escalar_t = training_data['escalar_t']
    descalar_u = training_data['descalar_u']

    idx_test = Q // 2
    rell_err = visualizar_snapshot(
        model, x, y, t, Ez, idx_test,
        escalar_x, escalar_y, escalar_t, descalar_u,
        titulo=f'{prefijo} {identificador}',
        guardar=f'{carpeta}/{prefijo}_{identificador}.png'
    )
    path_mat = guardar_predicciones_mat(
        model, x, y, t, identificador,
        escalar_x, escalar_y, escalar_t, descalar_u,
        carpeta=carpeta
    )
    print(f"Snapshot t={t[idx_test]:.2e}s | Err={rell_err:.3f} | Data: {path_mat}")


if __name__ == '__main__':
    main()
