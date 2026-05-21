import sys
sys.path.append('/kaggle/input')

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.model import PINN_WAVE
from src.data import (
    dataloader, preparar_datos_entrenamiento, preparar_puntos_colocacion,
    preparar_constantes_fisicas, escalar_x, escalar_t, descalar_u, to_tensor,
)
from src.train import entrenar_adam, entrenar_lbfgs
from src.evaluate import (
    predecir_corte, guardar_predicciones_1d_mat,
    validar_cortes, generar_mapa_espacio_tiempo, evaluar_generalizacion,
)
from src.plotting import (
    plot_corte_adam, plot_cortes_validacion, plot_mapa_espacio_tiempo,
    plot_historial_perdidas, plot_generalizacion_comparativa,
)


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    tf.keras.utils.set_random_seed(42)

    carpeta = '/kaggle/working'
    path_datos = "/kaggle/input/datasets/reskkles/utilities/archive (1)/Ez_FDTD.txt"
    path_gen = "/kaggle/input/datasets/reskkles/utilities/archive (1)/Ez_FDTD_M534_Q534.txt"
    source_x = 1.5

    # =========================================================================
    # DATOS
    # =========================================================================
    training_data = preparar_datos_entrenamiento(path_datos, n_sparse=400, source_x=source_x)

    espacio = training_data['espacio']
    tiempo = training_data['tiempo']
    EzenXyT = training_data['EzenXyT']
    delta_x = training_data['delta_x']
    delta_t = training_data['delta_t']
    lb_x = training_data['lb_x']; ub_x = training_data['ub_x']
    lb_t = training_data['lb_t']; ub_t = training_data['ub_t']
    u_mean = training_data['u_mean']; u_std = training_data['u_std']

    print(f"u_mean={u_mean:.4e}  u_std={u_std:.4e}")

    # =========================================================================
    # COLOCACION
    # =========================================================================
    colocacion_data = preparar_puntos_colocacion(
        espacio, delta_x, lb_x, ub_x, lb_t, ub_t,
        n_interior=35000, n_exterior=35000, source_x=source_x,
    )

    # =========================================================================
    # CONSTANTES FISICAS
    # =========================================================================
    phys_data = preparar_constantes_fisicas(lb_x, ub_x, lb_t, ub_t)

    # =========================================================================
    # MODELO
    # =========================================================================
    model = PINN_WAVE()
    model.summary()

    # =========================================================================
    # FASE 1 Y 2: ADAM
    # =========================================================================
    def snapshot_callback(epoch, mdl, t_horizon):
        idx_test = 50
        t_test_val = tiempo[idx_test]
        u_test_real = EzenXyT[:, idx_test]
        _, _, u_pred = predecir_corte(
            mdl, espacio, t_test_val, lb_x, ub_x, lb_t, ub_t, u_mean, u_std
        )
        plot_corte_adam(
            espacio, u_test_real, u_pred,
            training_data['x_sparse'], training_data['t_sparse'], training_data['u_sparse'],
            t_test_val, delta_t, epoch, t_horizon, source_x=source_x,
            guardar=f'{carpeta}/grafica_epoch_{epoch}.png',
        )
        path_archivo = guardar_predicciones_1d_mat(
            mdl, espacio, tiempo, epoch, lb_x, ub_x, lb_t, ub_t, u_mean, u_std,
            carpeta=carpeta,
        )
        print(f" >>> Datos guardados en: {path_archivo}")

    def frame_callback(epoch, mdl, loss_val):
        pass

    adam_results = entrenar_adam(
        model, training_data, colocacion_data, phys_data,
        epochs_adam=6000,
        n_pretrain=2500,
        t_horizon_max=11.0,
        ramp_fisica=2000.0,
        initial_lr=6e-3,
        batch_size_col=5000,
        print_every=500,
        snapshot_every=1000,
        frame_freq=50,
        callback_snapshot=snapshot_callback,
        callback_frame=frame_callback,
    )

    # =========================================================================
    # FASE 3: L-BFGS
    # =========================================================================
    def lbfgs_snapshot_callback(identificador, mdl):
        guardar_predicciones_1d_mat(
            mdl, espacio, tiempo, identificador,
            lb_x, ub_x, lb_t, ub_t, u_mean, u_std,
            carpeta=carpeta,
        )

    lbfgs_results = entrenar_lbfgs(
        model, training_data, colocacion_data, phys_data,
        alpha_phys=1.0,
        maxiter=5000,
        maxfun=50000,
        ftol=1e-12,
        gtol=1e-8,
        log_every=100,
        callback_snapshot=lbfgs_snapshot_callback,
    )

    # =========================================================================
    # VALIDACION FINAL
    # =========================================================================
    print("\nGenerando graficas de validacion final...")
    indices_validacion = [10, 25, 40, 55, 70, 85]
    resultados_validacion = []

    for idx_test in indices_validacion:
        t_test_val = tiempo[idx_test]
        u_test_real = EzenXyT[:, idx_test]
        _, _, u_pred = predecir_corte(
            model, espacio, t_test_val, lb_x, ub_x, lb_t, ub_t, u_mean, u_std
        )
        mse_val = np.mean((u_pred.flatten() - u_test_real) ** 2)
        rel_err = np.linalg.norm(u_pred.flatten() - u_test_real) / (
            np.linalg.norm(u_test_real) + 1e-12
        )
        resultados_validacion.append({
            'idx_test': idx_test,
            't_test_val': t_test_val,
            'u_test_real': u_test_real,
            'u_pred': u_pred,
            'mse_val': mse_val,
            'rel_err': rel_err,
        })
        print(f"  t={t_test_val:.2e}s | MSE={mse_val:.3e} | Err_rel={rel_err:.3f}")

    print(f"\nError relativo promedio: {np.mean([r['rel_err'] for r in resultados_validacion]):.4f}")

    plot_cortes_validacion(resultados_validacion, espacio, source_x=source_x, carpeta=carpeta)

    # =========================================================================
    # MAPA ESPACIO-TIEMPO
    # =========================================================================
    print("\nGenerando mapa espacio-tiempo...")
    mapa = generar_mapa_espacio_tiempo(model, training_data, carpeta=carpeta)

    plot_mapa_espacio_tiempo(
        tiempo, espacio, EzenXyT, mapa['Ez_pred_map'], mapa['err_map'],
        training_data['t_sparse'], training_data['x_sparse'], training_data['n_sparse'],
        guardar=f'{carpeta}/grafica_PINN_FDTD_ERROR.png',
    )

    # =========================================================================
    # HISTORIAL DE PERDIDAS
    # =========================================================================
    plot_historial_perdidas(adam_results, lbfgs_results,
                            guardar=f'{carpeta}/grafica_errores.png')

    # =========================================================================
    # GUARDAR MODELO
    # =========================================================================
    path_model = f'{carpeta}/PINN_WAVE_s42_200.h5'
    model.save(path_model)
    print(f"\nModelo guardado en {path_model}")

    # =========================================================================
    # GENERALIZACION
    # =========================================================================
    print("\nCargando dataset de generalizacion 534x534...")
    gen_results = evaluar_generalizacion(
        model, path_gen, lb_x, ub_x, lb_t, ub_t, u_mean, u_std, espacio,
        idx_dentro=[10, 25, 47, 70, 94],
        idx_fuera=[120, 160, 200, 350, 533],
        carpeta=carpeta,
    )

    print("\nGenerando figura comparativa de generalizacion...")
    plot_generalizacion_comparativa(
        gen_results, model, lb_x, ub_x, lb_t, ub_t, u_mean, u_std, espacio,
        idx_plot=[94, 120, 160, 200, 350],
        guardar=f'{carpeta}/pinn_generalization_comparison_1D.png',
    )


if __name__ == '__main__':
    main()
