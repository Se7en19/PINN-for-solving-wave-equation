import os
import numpy as np
import tensorflow as tf
import scipy.io as sio

from src.data import escalar_x, escalar_t, descalar_u, to_tensor


def predecir_corte(model, espacio, t_test_val, lb_x, ub_x, lb_t, ub_t, u_mean, u_std):
    x_test_col = espacio.reshape(-1, 1)
    t_test_col = np.full_like(x_test_col, t_test_val)
    inputs_test = tf.concat(
        [to_tensor(escalar_x(x_test_col, lb_x, ub_x)),
         to_tensor(escalar_t(t_test_col, lb_t, ub_t))],
        axis=1,
    )
    u_pred = descalar_u(model(inputs_test, training=False).numpy(), u_mean, u_std)
    return x_test_col, t_test_col, u_pred


def guardar_predicciones_1d_mat(model, espacio, tiempo, epoch,
                                 lb_x, ub_x, lb_t, ub_t, u_mean, u_std,
                                 carpeta='/kaggle/working'):
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)
    X_grid, T_grid = np.meshgrid(espacio, tiempo, indexing='ij')
    X_flat = X_grid.reshape(-1, 1)
    T_flat = T_grid.reshape(-1, 1)
    inputs_all = tf.concat([
        to_tensor(escalar_x(X_flat, lb_x, ub_x)),
        to_tensor(escalar_t(T_flat, lb_t, ub_t))
    ], axis=1)
    Ez_pred = descalar_u(model(inputs_all, training=False).numpy(), u_mean, u_std)
    Ez_pred_map = Ez_pred.reshape(len(espacio), len(tiempo))
    path_mat = f"{carpeta}/pinn_1d_epoch_{epoch}.mat"
    sio.savemat(path_mat, {
        'Ez_pred': Ez_pred_map,
        'espacio': espacio,
        'tiempo': tiempo,
        'epoch': epoch
    })
    return path_mat


def validar_cortes(model, training_data, indices_tiempo, carpeta='/kaggle/working'):
    espacio = training_data['espacio']
    tiempo = training_data['tiempo']
    EzenXyT = training_data['EzenXyT']
    lb_x = training_data['lb_x']; ub_x = training_data['ub_x']
    lb_t = training_data['lb_t']; ub_t = training_data['ub_t']
    u_mean = training_data['u_mean']; u_std = training_data['u_std']

    errores_relativos = []

    for idx_test in indices_tiempo:
        t_test_val = tiempo[idx_test]
        u_test_real = EzenXyT[:, idx_test]

        _, _, u_pred = predecir_corte(
            model, espacio, t_test_val, lb_x, ub_x, lb_t, ub_t, u_mean, u_std
        )

        mse_val = np.mean((u_pred.flatten() - u_test_real) ** 2)
        rel_err = np.linalg.norm(u_pred.flatten() - u_test_real) / (
            np.linalg.norm(u_test_real) + 1e-12
        )
        errores_relativos.append(rel_err)

        print(f"  t={t_test_val:.2e}s | MSE={mse_val:.3e} | Err_rel={rel_err:.3f}")

    print(f"\nError relativo promedio: {np.mean(errores_relativos):.4f}")

    return {
        'errores_relativos': errores_relativos,
        'error_promedio': np.mean(errores_relativos),
    }


def generar_mapa_espacio_tiempo(model, training_data, carpeta='/kaggle/working'):
    espacio = training_data['espacio']
    tiempo = training_data['tiempo']
    EzenXyT = training_data['EzenXyT']
    lb_x = training_data['lb_x']; ub_x = training_data['ub_x']
    lb_t = training_data['lb_t']; ub_t = training_data['ub_t']
    u_mean = training_data['u_mean']; u_std = training_data['u_std']

    X_grid, T_grid = np.meshgrid(espacio, tiempo, indexing='ij')
    X_flat = X_grid.reshape(-1, 1)
    T_flat = T_grid.reshape(-1, 1)

    inputs_all = tf.concat([
        to_tensor(escalar_x(X_flat, lb_x, ub_x)),
        to_tensor(escalar_t(T_flat, lb_t, ub_t))
    ], axis=1)
    Ez_pred_map = descalar_u(
        model(inputs_all, training=False).numpy(), u_mean, u_std
    ).reshape(EzenXyT.shape[0], EzenXyT.shape[1])

    err_map = np.abs(EzenXyT - Ez_pred_map)

    return {
        'X_grid': X_grid,
        'T_grid': T_grid,
        'Ez_pred_map': Ez_pred_map,
        'err_map': err_map,
    }


def evaluar_generalizacion(model, path_gen, lb_x, ub_x, lb_t, ub_t,
                            u_mean, u_std, espacio_train,
                            idx_dentro=None, idx_fuera=None,
                            carpeta='/kaggle/working'):
    from src.data import dataloader

    espacio_gen, tiempo_gen, Ez_gen = dataloader(path_gen)

    print(f"x_gen : [{espacio_gen.min():.4f}, {espacio_gen.max():.4f}] m")
    print(f"t_gen : [{tiempo_gen.min():.4e}, {tiempo_gen.max():.4e}] s")
    print(f"x_norm_max = {escalar_x(np.array([espacio_gen.max()]), lb_x, ub_x)[0]:.2f}")
    print(f"t_norm_max = {escalar_t(np.array([tiempo_gen.max()]), lb_t, ub_t)[0]:.2f}")

    if idx_dentro is None:
        idx_dentro = [10, 25, 47, 70, 94]
    if idx_fuera is None:
        idx_fuera = [120, 160, 200, 350, 533]

    errores_dentro = []
    print("\n--- Tiempos DENTRO del entrenamiento ---")
    for idx_t in idx_dentro:
        t_val = tiempo_gen[idx_t]
        u_real = Ez_gen[:, idx_t]
        x_col = espacio_gen.reshape(-1, 1)
        t_col = np.full_like(x_col, t_val)
        inputs_gen = tf.concat([
            to_tensor(escalar_x(x_col, lb_x, ub_x)),
            to_tensor(escalar_t(t_col, lb_t, ub_t))
        ], axis=1)
        u_pred = descalar_u(model(inputs_gen, training=False).numpy(), u_mean, u_std).flatten()

        t_norm = escalar_t(np.array([t_val]), lb_t, ub_t)[0]
        rel_err = np.linalg.norm(u_pred - u_real) / (np.linalg.norm(u_real) + 1e-12)
        errores_dentro.append(rel_err)
        print(f"  t={t_val:.2e}s | t_norm={t_norm:.2f} | Err={rel_err:.4f}")

    errores_fuera = []
    print("\n--- Tiempos FUERA del entrenamiento (GENERALIZACION) ---")
    for idx_t in idx_fuera:
        t_val = tiempo_gen[idx_t]
        u_real = Ez_gen[:, idx_t]
        x_col = espacio_gen.reshape(-1, 1)
        t_col = np.full_like(x_col, t_val)
        inputs_gen = tf.concat([
            to_tensor(escalar_x(x_col, lb_x, ub_x)),
            to_tensor(escalar_t(t_col, lb_t, ub_t))
        ], axis=1)
        u_pred = descalar_u(model(inputs_gen, training=False).numpy(), u_mean, u_std).flatten()

        t_norm = escalar_t(np.array([t_val]), lb_t, ub_t)[0]
        rel_err = np.linalg.norm(u_pred - u_real) / (np.linalg.norm(u_real) + 1e-12)
        errores_fuera.append(rel_err)
        print(f"  t={t_val:.2e}s | t_norm={t_norm:.2f} | Err={rel_err:.4f}")

    print(f"\nError promedio DENTRO  del entrenamiento : {np.mean(errores_dentro):.4f}")
    print(f"Error promedio FUERA del entrenamiento   : {np.mean(errores_fuera):.4f}")

    return {
        'espacio_gen': espacio_gen,
        'tiempo_gen': tiempo_gen,
        'Ez_gen': Ez_gen,
        'errores_dentro': errores_dentro,
        'errores_fuera': errores_fuera,
        'error_dentro_promedio': np.mean(errores_dentro),
        'error_fuera_promedio': np.mean(errores_fuera),
        'idx_dentro': idx_dentro,
        'idx_fuera': idx_fuera,
    }
