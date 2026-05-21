import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import tensorflow as tf


def visualizar_snapshot(model, x, y, t, Ez, idx_t,
                         escalar_x, escalar_y, escalar_t, descalar_u,
                         titulo='', guardar=None):
    Mx_l, My_l = len(x), len(y)
    t_val = t[idx_t]

    Xg, Yg = np.meshgrid(x, y, indexing='ij')
    Xf = Xg.reshape(-1, 1)
    Yf = Yg.reshape(-1, 1)
    Tf = np.full_like(Xf, t_val)

    inp = tf.concat([
        tf.convert_to_tensor(escalar_x(Xf), dtype=tf.float32),
        tf.convert_to_tensor(escalar_y(Yf), dtype=tf.float32),
        tf.convert_to_tensor(escalar_t(Tf), dtype=tf.float32),
    ], axis=1)

    Ez_pred = descalar_u(model(inp, training=False).numpy()).reshape(Mx_l, My_l)
    Ez_real = Ez[:, :, idx_t]

    vmax = np.abs(Ez_real).max()
    ext = [x.min(), x.max(), y.min(), y.max()]
    kw = dict(origin='lower', aspect='auto', extent=ext,
              cmap='gray', vmin=-vmax, vmax=vmax)
    ke = dict(origin='lower', aspect='auto', extent=ext,
              cmap='gray', vmin=0, vmax=vmax)

    norm_real = np.linalg.norm(Ez_real)
    norm_total = np.linalg.norm(Ez)
    if norm_real < 1e-4 * norm_total:
        rel_err = np.linalg.norm(Ez_pred - Ez_real)
        err_type = 'abs'
    else:
        rel_err = np.linalg.norm(Ez_pred - Ez_real) / norm_real
        err_type = 'rel'

    err_signed = np.abs(Ez_real - Ez_pred)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    im0 = axes[0].imshow(Ez_real.T, **kw)
    im1 = axes[1].imshow(Ez_pred.T, **kw)
    im2 = axes[2].imshow(err_signed.T, **ke)

    for ax, lbl in zip(axes, ['FDTD', 'PINN', 'Error |FDTD - PINN|']):
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_title(lbl)

    plt.colorbar(im0, ax=axes[0], label='Ez (V/m)')
    plt.colorbar(im1, ax=axes[1], label='Ez (V/m)')
    plt.colorbar(im2, ax=axes[2], label='Ez (V/m)')

    suptitle = f't = {t_val:.2e} s  |  Err_{err_type} = {rel_err:.3f}'
    if titulo:
        suptitle = titulo + ' | ' + suptitle
    plt.suptitle(suptitle, fontsize=12)
    plt.tight_layout()
    if guardar:
        plt.savefig(guardar, dpi=120, bbox_inches='tight')
    plt.show()
    return rel_err


def guardar_predicciones_mat(model, x, y, t, epoch,
                              escalar_x, escalar_y, escalar_t, descalar_u,
                              carpeta='/kaggle/working'):
    idx_t = len(t) // 2
    t_val = t[idx_t]
    Xg, Yg = np.meshgrid(x, y, indexing='ij')
    Xf = Xg.reshape(-1, 1)
    Yf = Yg.reshape(-1, 1)
    Tf = np.full_like(Xf, t_val)

    to_tensor = lambda arr: tf.convert_to_tensor(arr, dtype=tf.float32)
    inp = tf.concat([
        to_tensor(escalar_x(Xf)),
        to_tensor(escalar_y(Yf)),
        to_tensor(escalar_t(Tf)),
    ], axis=1)
    Ez_pred = descalar_u(model(inp, training=False).numpy()).reshape(len(x), len(y))

    path = f'{carpeta}/pinn_data_epoch_{epoch}.mat'
    sio.savemat(path, {'Ez_pred': Ez_pred, 't_val': t_val, 'epoch': epoch,
                       'x': x, 'y': y})
    return path


def validar_modelo_final(model, training_data, carpeta='/kaggle/working'):
    print("\nValidacion final...")

    x = training_data['x']
    y = training_data['y']
    t = training_data['t']
    Ez = training_data['Ez']
    Q = training_data['Q']
    escalar_x = training_data['escalar_x']
    escalar_y = training_data['escalar_y']
    escalar_t = training_data['escalar_t']
    descalar_u = training_data['descalar_u']

    t_umbral = t[5]
    indices_val = [idx for idx in [int(Q * f) for f in [0.1, 0.25, 0.5, 0.75, 0.9]]
                   if t[idx] >= t_umbral]
    errores_final = []

    for idx_t in indices_val:
        err = visualizar_snapshot(
            model, x, y, t, Ez, idx_t,
            escalar_x, escalar_y, escalar_t, descalar_u,
            titulo='Adam + L-BFGS',
            guardar=f'{carpeta}/validacion_t{idx_t}.png'
        )
        errores_final.append(err)
        print(f"  t={t[idx_t]:.2e}s | Err_rel={err:.4f}")

    print(f"\nError relativo promedio (t >= {t_umbral:.2e}s): {np.mean(errores_final):.4f}")

    return {
        'indices_val': indices_val,
        'errores_final': errores_final,
        'error_promedio': np.mean(errores_final),
    }
