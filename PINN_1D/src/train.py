import numpy as np
import tensorflow as tf
import time
import scipy.optimize as sopt

from src.losses import data_loss_function_separada, physics_loss_function
from src.data import to_tensor


def get_weights(model):
    return np.concatenate([w.numpy().flatten() for w in model.trainable_variables])


def set_weights(model, flat_weights):
    idx = 0
    for var in model.trainable_variables:
        size = np.prod(var.shape)
        var.assign(tf.reshape(
            tf.cast(flat_weights[idx:idx + size], tf.float32), var.shape))
        idx += size


def loss_and_grads_lbfgs(flat_weights, model,
                          x_sp, t_sp, u_sp,
                          x_ic, t_ic, u_ic,
                          x_bc, t_bc, u_bc,
                          x_src, t_src, u_src,
                          X, T, k_x, k_t, c0,
                          alpha_phys=1.0):
    set_weights(model, flat_weights)
    with tf.GradientTape() as tape:
        total_data, _, _, _, _ = data_loss_function_separada(
            model,
            x_sp, t_sp, u_sp,
            x_ic, t_ic, u_ic,
            x_bc, t_bc, u_bc,
            x_src, t_src, u_src
        )
        MSEF = physics_loss_function(model, X, T, k_x, k_t, c0)
        total_loss = total_data + alpha_phys * MSEF
    grads = tape.gradient(total_loss, model.trainable_variables)
    grads_flat = np.concatenate([g.numpy().flatten() for g in grads])
    return (total_loss.numpy().astype(np.float64),
            grads_flat.astype(np.float64))


def entrenar_adam(
    model,
    training_data,
    colocacion_data,
    phys_data,
    epochs_adam=6000,
    n_pretrain=2500,
    t_horizon_max=11.0,
    ramp_fisica=2000.0,
    initial_lr=6e-3,
    decay_steps=2500,
    decay_rate=0.90,
    batch_size_col=5000,
    print_every=500,
    snapshot_every=1000,
    frame_freq=50,
    callback_snapshot=None,
    callback_frame=None,
):
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=initial_lr,
        decay_steps=decay_steps,
        decay_rate=decay_rate,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    x_sp_t = training_data['x_sp_t'];  t_sp_t = training_data['t_sp_t']
    u_sp_t = training_data['u_sp_t']
    x_ic_t = training_data['x_ic_t'];  t_ic_t = training_data['t_ic_t']
    u_ic_t = training_data['u_ic_t']
    x_bc_t = training_data['x_bc_t'];  t_bc_t = training_data['t_bc_t']
    u_bc_t = training_data['u_bc_t']
    x_src_t = training_data['x_src_t']; t_src_t = training_data['t_src_t']
    u_src_t = training_data['u_src_t']

    colocation_s = colocacion_data['colocation_s']
    n_col_total = colocacion_data['n_col_total']

    k_x = phys_data['k_x']; k_t = phys_data['k_t']; c0 = phys_data['c0']

    loss_history = []
    data_history = []
    phys_history = []
    mse_s_history = []
    mse_ic_history = []
    mse_bc_history = []
    mse_src_history = []
    t_horizon_history = []

    print("\n" + "=" * 60)
    print("FASE 1 & 2: Entrenamiento con Adam + Horizonte Moseley")
    print("=" * 60)
    print(f"  Pretrain (solo datos): {n_pretrain} epochs")
    print(f"  Horizonte t crece de 1.0 a {t_horizon_max} en epochs {n_pretrain}-{epochs_adam}")
    print("=" * 60)

    start_time = time.time()

    for epoch in range(epochs_adam):
        if epoch < n_pretrain:
            t_horizon = 1.0
        else:
            progress = (epoch - n_pretrain) / float(epochs_adam - n_pretrain)
            t_horizon = 1.0 + (t_horizon_max - 1.0) * min(progress, 1.0)

        mask_elegible = colocation_s[:, 1] <= t_horizon
        idx_elegible = np.where(mask_elegible)[0]
        n_sample = min(batch_size_col, len(idx_elegible))
        idx_col_filtered = np.random.choice(idx_elegible, n_sample, replace=False)

        X_batch = to_tensor(colocation_s[idx_col_filtered, 0:1])
        T_batch = to_tensor(colocation_s[idx_col_filtered, 1:2])

        with tf.GradientTape() as tape:
            total_data, MSE_s, MSE_ic, MSE_bc, MSE_src = data_loss_function_separada(
                model,
                x_sp_t, t_sp_t, u_sp_t,
                x_ic_t, t_ic_t, u_ic_t,
                x_bc_t, t_bc_t, u_bc_t,
                x_src_t, t_src_t, u_src_t
            )
            if epoch < n_pretrain:
                total_loss = total_data
                MSEF = tf.constant(0.0)
                alpha = 0.0
            else:
                alpha = min((epoch - n_pretrain) / ramp_fisica, 1.0)
                MSEF = physics_loss_function(model, X_batch, T_batch, k_x, k_t, c0)
                total_loss = total_data + alpha * MSEF

        gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        loss_history.append(float(total_loss))
        data_history.append(float(total_data))
        phys_history.append(float(MSEF))
        mse_s_history.append(float(MSE_s))
        mse_ic_history.append(float(MSE_ic))
        mse_bc_history.append(float(MSE_bc))
        mse_src_history.append(float(MSE_src))
        t_horizon_history.append(float(t_horizon))

        if callback_frame is not None and (epoch % frame_freq == 0 or epoch == epochs_adam - 1):
            callback_frame(epoch, model, float(total_loss))

        if epoch % print_every == 0:
            elapsed = time.time() - start_time
            print(f"[Adam] Epoch {epoch:5d} | Loss: {float(total_loss):.4e} | "
                  f"Data: {float(total_data):.4e} | PDE: {float(MSEF):.4e} | "
                  f"MSE_s: {float(MSE_s):.4e} | MSE_ic: {float(MSE_ic):.4e} | "
                  f"MSE_bc: {float(MSE_bc):.4e} | MSE_src: {float(MSE_src):.4e} | "
                  f"alpha: {alpha:.2e} | t_horizon: {t_horizon:.2f} | t: {elapsed:.1f}s")

        if callback_snapshot is not None and (epoch % snapshot_every == 0 or epoch == epochs_adam - 1):
            callback_snapshot(epoch, model, t_horizon)

    adam_time = time.time() - start_time
    print(f"\nAdam finalizado en {adam_time:.1f}s")

    return {
        'optimizer': optimizer,
        'epochs_adam': epochs_adam,
        'loss_history': loss_history,
        'data_history': data_history,
        'phys_history': phys_history,
        'mse_s_history': mse_s_history,
        'mse_ic_history': mse_ic_history,
        'mse_bc_history': mse_bc_history,
        'mse_src_history': mse_src_history,
        't_horizon_history': t_horizon_history,
        'n_pretrain': n_pretrain,
        'adam_time': adam_time,
    }


def entrenar_lbfgs(
    model,
    training_data,
    colocacion_data,
    phys_data,
    alpha_phys=1.0,
    maxiter=5000,
    maxfun=50000,
    ftol=1e-12,
    gtol=1e-8,
    maxls=50,
    log_every=100,
    callback_snapshot=None,
):
    print("\n" + "=" * 60)
    print("FASE 3: Refinamiento con L-BFGS")
    print("=" * 60)

    x_sp_t = training_data['x_sp_t'];  t_sp_t = training_data['t_sp_t']
    u_sp_t = training_data['u_sp_t']
    x_ic_t = training_data['x_ic_t'];  t_ic_t = training_data['t_ic_t']
    u_ic_t = training_data['u_ic_t']
    x_bc_t = training_data['x_bc_t'];  t_bc_t = training_data['t_bc_t']
    u_bc_t = training_data['u_bc_t']
    x_src_t = training_data['x_src_t']; t_src_t = training_data['t_src_t']
    u_src_t = training_data['u_src_t']

    X_full = colocacion_data['X']
    T_full = colocacion_data['T']

    k_x = phys_data['k_x']; k_t = phys_data['k_t']; c0 = phys_data['c0']

    lbfgs_iter = [0]
    lbfgs_losses = []
    lbfgs_start = time.time()

    def callback_lbfgs(flat_weights):
        lbfgs_iter[0] += 1
        if lbfgs_iter[0] % log_every == 0:
            loss_val, _ = loss_and_grads_lbfgs(
                flat_weights, model,
                x_sp_t, t_sp_t, u_sp_t,
                x_ic_t, t_ic_t, u_ic_t,
                x_bc_t, t_bc_t, u_bc_t,
                x_src_t, t_src_t, u_src_t,
                X_full, T_full, k_x, k_t, c0, alpha_phys
            )
            lbfgs_losses.append(float(loss_val))
            elapsed = time.time() - lbfgs_start
            print(f"[L-BFGS] Iter {lbfgs_iter[0]:4d} | Loss: {loss_val:.4e} | t: {elapsed:.1f}s")

    w0 = get_weights(model).astype(np.float64)
    print(f"Pesos iniciales: {w0.shape[0]} parametros")

    result = sopt.minimize(
        fun=loss_and_grads_lbfgs,
        x0=w0,
        args=(model,
              x_sp_t, t_sp_t, u_sp_t,
              x_ic_t, t_ic_t, u_ic_t,
              x_bc_t, t_bc_t, u_bc_t,
              x_src_t, t_src_t, u_src_t,
              X_full, T_full, k_x, k_t, c0, alpha_phys),
        method='L-BFGS-B',
        jac=True,
        callback=callback_lbfgs,
        options={
            'maxiter': maxiter,
            'maxfun': maxfun,
            'ftol': ftol,
            'gtol': gtol,
            'maxls': maxls,
            'disp': False,
        }
    )

    set_weights(model, result.x)

    lbfgs_time = time.time() - lbfgs_start
    print(f"\nL-BFGS finalizado en {lbfgs_time:.1f}s")
    print(f"  Iteraciones  : {result.nit}")
    print(f"  Evaluaciones : {result.nfev}")
    print(f"  Loss final   : {result.fun:.4e}")
    print(f"  Convergio    : {result.success}")
    print(f"  Mensaje      : {result.message}")

    if callback_snapshot is not None:
        callback_snapshot('lbfgs_final', model)

    return {
        'result': result,
        'lbfgs_iter': lbfgs_iter[0],
        'lbfgs_losses': lbfgs_losses,
        'lbfgs_time': lbfgs_time,
    }
