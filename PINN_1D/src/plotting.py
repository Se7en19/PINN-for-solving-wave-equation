import numpy as np
import matplotlib.pyplot as plt

from src.data import escalar_x, escalar_t, descalar_u, to_tensor


def plot_corte_adam(espacio, u_test_real, u_pred, x_sparse, t_sparse, u_sparse,
                     t_test_val, delta_t, epoch, t_horizon, source_x=1.5,
                     guardar=None):
    mask_t = np.abs(t_sparse.flatten() - t_test_val) < (2 * delta_t)

    plt.figure(figsize=(10, 4))
    plt.plot(espacio, u_test_real, 'b-', lw=2, label='FDTD')
    plt.plot(espacio, u_pred, 'r--', lw=1.5, label='PINN (Adam)')
    if mask_t.any():
        plt.scatter(x_sparse[mask_t], u_sparse[mask_t],
                    c='lime', s=40, zorder=5, label='Datos dispersos')
    plt.axvline(x=source_x, color='g', linestyle=':', alpha=0.6)
    plt.title(f'[Adam] Epoch {epoch} | t = {t_test_val:.2e} s | t_horizon={t_horizon:.2f}')
    plt.xlabel('Espacio (m)')
    plt.ylabel('Ez (V/m)')
    plt.legend()
    plt.tight_layout()
    if guardar:
        plt.savefig(guardar)
    plt.show()


def plot_cortes_validacion(resultados, espacio, source_x=1.5, carpeta='/kaggle/working'):
    for res in resultados:
        plt.figure(figsize=(10, 4))
        plt.plot(espacio, res['u_test_real'], 'b-', lw=2, label='FDTD')
        plt.plot(espacio, res['u_pred'], 'r--', lw=1.5, label='PINN (Adam+L-BFGS)')
        plt.axvline(x=source_x, color='g', linestyle=':', alpha=0.6, label='Fuente x=1.5m')
        plt.title(
            f't = {res["t_test_val"]:.2e} s  |  '
            f'MSE = {res["mse_val"]:.3e}  |  '
            f'Err rel = {res["rel_err"]:.3f}'
        )
        plt.xlabel('Espacio (m)')
        plt.ylabel('Ez (V/m)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'{carpeta}/grafica_idx_test_{res["idx_test"]}.png',
                    dpi=120, bbox_inches='tight')
        plt.show()


def plot_mapa_espacio_tiempo(tiempo, espacio, EzenXyT, Ez_pred_map, err_map,
                              t_sparse, x_sparse, n_sparse,
                              guardar=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    im0 = axes[0].imshow(EzenXyT, aspect='auto',
                          extent=[tiempo.min(), tiempo.max(),
                                   espacio.max(), espacio.min()],
                          cmap='RdBu_r')
    axes[0].scatter(t_sparse, x_sparse, c='lime', s=8, alpha=0.7,
                    label=f'{n_sparse} pts entrenamiento')
    axes[0].set_title('FDTD (Real)')
    axes[0].legend(fontsize=8)
    axes[0].set_xlabel('Tiempo (s)')
    axes[0].set_ylabel('Espacio (m)')
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(Ez_pred_map, aspect='auto',
                          extent=[tiempo.min(), tiempo.max(),
                                   espacio.max(), espacio.min()],
                          cmap='RdBu_r',
                          vmin=EzenXyT.min(), vmax=EzenXyT.max())
    axes[1].set_title('PINN (Adam + L-BFGS)')
    axes[1].set_xlabel('Tiempo (s)')
    axes[1].set_ylabel('Espacio (m)')
    plt.colorbar(im1, ax=axes[1])

    vmax_err = np.abs(EzenXyT).max()
    im2 = axes[2].imshow(err_map, aspect='auto',
                          extent=[tiempo.min(), tiempo.max(),
                                   espacio.max(), espacio.min()],
                          cmap='hot_r', vmin=0, vmax=vmax_err)
    axes[2].set_title('Error Absoluto |FDTD - PINN|')
    axes[2].set_xlabel('Tiempo (s)')
    axes[2].set_ylabel('Espacio (m)')
    plt.colorbar(im2, ax=axes[2])

    plt.suptitle(f'PINN | {n_sparse} puntos dispersos', fontsize=13)
    plt.tight_layout()
    if guardar:
        plt.savefig(guardar, dpi=120, bbox_inches='tight')
    plt.show()


def plot_historial_perdidas(adam_results, lbfgs_results, guardar=None):
    loss_history = adam_results['loss_history']
    data_history = adam_results['data_history']
    phys_history = adam_results['phys_history']
    mse_s_history = adam_results['mse_s_history']
    mse_ic_history = adam_results['mse_ic_history']
    mse_bc_history = adam_results['mse_bc_history']
    mse_src_history = adam_results['mse_src_history']
    epochs_adam = adam_results['epochs_adam']
    n_pretrain = adam_results['n_pretrain']
    lbfgs_losses = lbfgs_results['lbfgs_losses']

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    axes[0].plot(loss_history, 'b-', lw=0.8, label='Adam total')
    if lbfgs_losses:
        x_lbfgs = np.linspace(epochs_adam,
                               epochs_adam + len(lbfgs_losses) * 100,
                               len(lbfgs_losses))
        axes[0].plot(x_lbfgs, lbfgs_losses, 'r-', lw=0.8, label='L-BFGS')
    axes[0].axvline(x=epochs_adam, color='g', linestyle='--', alpha=0.7, label='Inicio L-BFGS')
    axes[0].axvline(x=n_pretrain, color='orange', linestyle='--', alpha=0.7, label='Inicio fisica')
    axes[0].set_yscale('log')
    axes[0].set_title('Loss Total')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(data_history, 'k-', lw=0.8, label='Data total')
    axes[1].plot(phys_history, 'r-', lw=0.8, label='Fisica (PDE)')
    axes[1].axvline(x=n_pretrain, color='orange', linestyle='--', alpha=0.7, label='Inicio fisica')
    axes[1].set_yscale('log')
    axes[1].set_title('Data vs Fisica')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(mse_s_history, lw=0.8, label='MSE sparse')
    axes[2].plot(mse_ic_history, lw=0.8, label='MSE IC')
    axes[2].plot(mse_bc_history, lw=0.8, label='MSE BC')
    axes[2].plot(mse_src_history, lw=0.8, label='MSE fuente')
    axes[2].set_yscale('log')
    axes[2].set_title('Desglose por termino')
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('MSE')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if guardar:
        plt.savefig(guardar, dpi=120, bbox_inches='tight')
    plt.show()


def plot_generalizacion_comparativa(gen_results, model, lb_x, ub_x, lb_t, ub_t,
                                     u_mean, u_std, espacio_train,
                                     idx_plot=None, guardar=None):
    if idx_plot is None:
        idx_plot = [94, 120, 160, 200, 350]

    espacio_gen = gen_results['espacio_gen']
    tiempo_gen = gen_results['tiempo_gen']
    Ez_gen = gen_results['Ez_gen']

    t_labels = [f't={tiempo_gen[i]*1e9:.2f} ns' for i in idx_plot]

    fig, axes = plt.subplots(2, len(idx_plot), figsize=(20, 7), sharey=False)

    for col, idx_t in enumerate(idx_plot):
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
        es_fuera = idx_t > 94

        axes[0, col].plot(espacio_gen, u_real, 'b-', lw=1.5)
        axes[0, col].axvline(x=espacio_train[-1], color='orange', ls='--', alpha=0.6, lw=1)
        axes[0, col].axvline(x=1.5, color='g', ls=':', alpha=0.5, lw=1)
        axes[0, col].set_title(t_labels[col], fontsize=9)
        if col == 0:
            axes[0, col].set_ylabel('FDTD\nEz (V/m)', fontsize=9)
        axes[0, col].grid(alpha=0.3)
        if es_fuera:
            for spine in axes[0, col].spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(2)

        axes[1, col].plot(espacio_gen, u_pred, 'r--', lw=1.5)
        axes[1, col].axvline(x=espacio_train[-1], color='orange', ls='--', alpha=0.6, lw=1)
        axes[1, col].axvline(x=1.5, color='g', ls=':', alpha=0.5, lw=1)
        axes[1, col].set_title(f'Err={rel_err:.3f}', fontsize=9)
        axes[1, col].set_xlabel('Espacio (m)', fontsize=8)
        if col == 0:
            axes[1, col].set_ylabel('PINN\nEz (V/m)', fontsize=9)
        axes[1, col].grid(alpha=0.3)
        if es_fuera:
            for spine in axes[1, col].spines.values():
                spine.set_edgecolor('red')
                spine.set_linewidth(2)

    plt.suptitle('FDTD vs. PINN: Ez en 1D en la zona de generalizacion\n'
                 '(bordes rojos = fuera del dominio de entrenamiento)', fontsize=12)
    plt.tight_layout()
    if guardar:
        plt.savefig(guardar, dpi=120, bbox_inches='tight')
    plt.show()
