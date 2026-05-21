import numpy as np
import tensorflow as tf
import time
import scipy.optimize as sopt

from src.losses import data_loss_function_separada, physics_loss_function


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
                          x_sp, y_sp, t_sp, u_sp,
                          x_ic, y_ic, t_ic, u_ic,
                          x_bc, y_bc, t_bc, u_bc,
                          x_src, y_src, t_src, u_src,
                          X, Y, T, k_x, k_y, k_t, c0,
                          w_sparse, w_ic, w_bc, w_src,
                          alpha_phys=1.0, w_phys_val=1.0):
    set_weights(model, flat_weights)
    with tf.GradientTape() as tape:
        total_data, _, _, _, _ = data_loss_function_separada(
            model,
            x_sp, y_sp, t_sp, u_sp,
            x_ic, y_ic, t_ic, u_ic,
            x_bc, y_bc, t_bc, u_bc,
            x_src, y_src, t_src, u_src,
            w_sparse=w_sparse, w_ic=w_ic, w_bc=w_bc, w_src=w_src
        )
        MSEF = physics_loss_function(model, X, Y, T, k_x, k_y, k_t, c0)
        total_loss = total_data + alpha_phys * w_phys_val * MSEF
    grads = tape.gradient(total_loss, model.trainable_variables)
    grads_flat = np.concatenate([g.numpy().flatten() for g in grads])
    return (total_loss.numpy().astype(np.float64),
            grads_flat.astype(np.float64))


class WarmupCosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak_lr, warmup_steps, total_steps, min_lr=1e-6):
        super().__init__()
        self.peak_lr = peak_lr
        self.warmup_steps = float(warmup_steps)
        self.total_steps = float(total_steps)
        self.min_lr = min_lr

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup_frac = tf.minimum(step / self.warmup_steps, 1.0)
        cosine_steps = tf.maximum(step - self.warmup_steps, 0.0)
        cosine_total = self.total_steps - self.warmup_steps
        cosine_frac = 0.5 * (1.0 + tf.cos(np.pi * cosine_steps / cosine_total))
        lr = tf.where(
            step < self.warmup_steps,
            self.min_lr + (self.peak_lr - self.min_lr) * warmup_frac,
            self.min_lr + (self.peak_lr - self.min_lr) * cosine_frac
        )
        return lr

    def get_config(self):
        return {
            'peak_lr': self.peak_lr,
            'warmup_steps': self.warmup_steps,
            'total_steps': self.total_steps,
            'min_lr': self.min_lr,
        }


class AdaptiveWeightBalancer:
    def __init__(self, initial_w=1.0, beta=0.01, clip_ratio=10.0,
                 w_min=0.01, w_max=10.0):
        self.w_phys = initial_w
        self.beta = beta
        self.clip_ratio = clip_ratio
        self.w_min = w_min
        self.w_max = w_max
        self.history = [initial_w]

    def update(self, model, data_loss_fn, phys_loss_fn):
        with tf.GradientTape() as tape_d:
            loss_d = data_loss_fn()
        grads_d = tape_d.gradient(loss_d, model.trainable_variables)

        with tf.GradientTape() as tape_p:
            loss_p = phys_loss_fn()
        grads_p = tape_p.gradient(loss_p, model.trainable_variables)

        abs_grads_d = []
        abs_grads_p = []
        for gd, gp in zip(grads_d, grads_p):
            if gd is not None and gp is not None:
                abs_grads_d.append(tf.reduce_mean(tf.abs(gd)).numpy())
                abs_grads_p.append(tf.reduce_mean(tf.abs(gp)).numpy())

        if len(abs_grads_p) == 0:
            return self.w_phys

        stat_d = np.percentile(abs_grads_d, 75)
        stat_p = np.median(abs_grads_p)

        if stat_p < 1e-15:
            return self.w_phys

        lambda_hat = stat_d / stat_p
        lambda_hat = np.clip(lambda_hat, 1.0 / self.clip_ratio, self.clip_ratio)

        log_w_old = np.log(self.w_phys + 1e-12)
        log_lambda = np.log(lambda_hat + 1e-12)
        log_w_new = (1.0 - self.beta) * log_w_old + self.beta * log_lambda
        new_w = np.exp(log_w_new)

        new_w = np.clip(new_w, self.w_min, self.w_max)
        self.w_phys = float(new_w)
        self.history.append(self.w_phys)
        return self.w_phys


def entrenar_adam(
    model,
    training_data,
    colocacion_data,
    phys_data,
    epochs_adam=15000,
    w_sparse=100.0, w_ic=15.0, w_bc=10.0, w_src=50.0,
    n_pretrain=3000, n_ramp=7000,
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
    callback_snapshot=None,
):
    lr_schedule = WarmupCosineSchedule(
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        total_steps=epochs_adam,
        min_lr=min_lr,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    balancer = AdaptiveWeightBalancer(
        initial_w=1.0, beta=0.01, clip_ratio=10.0,
        w_min=0.01, w_max=10.0
    )

    w_phys_var = tf.Variable(1.0, dtype=tf.float32, trainable=False)
    loss_history = []
    data_history = []
    phys_history = []
    lr_history = []
    wphys_history = []

    x_sp_t  = training_data['x_sp_t'];  y_sp_t  = training_data['y_sp_t']
    t_sp_t  = training_data['t_sp_t'];  u_sp_t  = training_data['u_sp_t']
    x_ic_t  = training_data['x_ic_t'];  y_ic_t  = training_data['y_ic_t']
    t_ic_t  = training_data['t_ic_t'];  u_ic_t  = training_data['u_ic_t']
    x_bc_t  = training_data['x_bc_t'];  y_bc_t  = training_data['y_bc_t']
    t_bc_t  = training_data['t_bc_t'];  u_bc_t  = training_data['u_bc_t']
    x_src_t = training_data['x_src_t']; y_src_t = training_data['y_src_t']
    t_src_t = training_data['t_src_t']; u_src_t = training_data['u_src_t']

    X_full = colocacion_data['X']
    Y_full = colocacion_data['Y']
    T_full = colocacion_data['T']
    colocation_s = colocacion_data['colocation_s']

    k_x = phys_data['k_x']; k_y = phys_data['k_y']
    k_t = phys_data['k_t']; c0  = phys_data['c0']
    phys_args = (k_x, k_y, k_t, c0)

    n_col_total = colocation_s.shape[0]

    print("\n" + "=" * 60)
    print("FASE 1 & 2: Entrenamiento con Adam")
    print("=" * 60)
    print(f"  LR: Cosine annealing, peak={peak_lr:.1e}, warmup={warmup_steps}, min={min_lr:.1e}")
    print(f"  Pretrain: {n_pretrain} epochs (solo datos)")
    print(f"  Rampa fisica: {n_pretrain} -> {n_pretrain + n_ramp} epochs")
    print(f"  Clip norm: {clip_norm}")
    print(f"  Mini-batch colocacion: {batch_size_col}/{n_col_total}")
    print(f"  Balanceo adaptativo: {'SI' if use_adaptive_balance else 'NO'}")
    print("=" * 60)

    start_time = time.time()

    for epoch in range(epochs_adam):
        if epoch < n_pretrain:
            t_horizon = 1.0
        else:
            progress = (epoch - n_pretrain) / float(n_ramp + epochs_adam - n_pretrain)
            t_horizon = 1.0 + 7.0 * min(progress, 1.0)

        idx_col = np.random.choice(n_col_total, batch_size_col, replace=False)
        mask = colocation_s[idx_col, 2] <= t_horizon
        idx_col_filtered = idx_col[mask]

        if len(idx_col_filtered) < 500:
            mask_all = colocation_s[:, 2] <= t_horizon
            idx_col_filtered = np.where(mask_all)[0]
            if len(idx_col_filtered) > batch_size_col:
                idx_col_filtered = np.random.choice(
                    idx_col_filtered, batch_size_col, replace=False)

        X_batch = training_data['to_tensor'](colocation_s[idx_col_filtered, 0:1])
        Y_batch = training_data['to_tensor'](colocation_s[idx_col_filtered, 1:2])
        T_batch = training_data['to_tensor'](colocation_s[idx_col_filtered, 2:3])

        with tf.GradientTape() as tape:
            total_data, MSE_s, MSE_ic, MSE_bc, MSE_src = data_loss_function_separada(
                model,
                x_sp_t, y_sp_t, t_sp_t, u_sp_t,
                x_ic_t, y_ic_t, t_ic_t, u_ic_t,
                x_bc_t, y_bc_t, t_bc_t, u_bc_t,
                x_src_t, y_src_t, t_src_t, u_src_t,
                w_sparse=w_sparse, w_ic=w_ic, w_bc=w_bc, w_src=w_src
            )
            if epoch < n_pretrain:
                total_loss = total_data
                MSEF = tf.constant(0.0)
                alpha = 0.0
            else:
                alpha = min((epoch - n_pretrain) / float(n_ramp), 1.0)
                MSEF = physics_loss_function(model, X_batch, Y_batch, T_batch, *phys_args)
                total_loss = total_data + alpha * w_phys_var * MSEF

        gradients = tape.gradient(total_loss, model.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, clip_norm=clip_norm)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        loss_history.append(float(total_loss))
        data_history.append(float(total_data))
        phys_history.append(float(MSEF))
        current_lr = float(lr_schedule(optimizer.iterations))
        lr_history.append(current_lr)
        wphys_history.append(float(w_phys_var.numpy()))

        if (use_adaptive_balance
                and epoch >= n_pretrain + n_ramp + balance_start_offset
                and epoch % freq_balance == 0
                and float(MSEF) > 1e-12):

            def data_loss_fn():
                return data_loss_function_separada(
                    model,
                    x_sp_t, y_sp_t, t_sp_t, u_sp_t,
                    x_ic_t, y_ic_t, t_ic_t, u_ic_t,
                    x_bc_t, y_bc_t, t_bc_t, u_bc_t,
                    x_src_t, y_src_t, t_src_t, u_src_t,
                    w_sparse=w_sparse, w_ic=w_ic, w_bc=w_bc, w_src=w_src
                )[0]

            def phys_loss_fn():
                return physics_loss_function(model, X_batch, Y_batch, T_batch, *phys_args)

            new_w = balancer.update(model, data_loss_fn, phys_loss_fn)
            w_phys_var.assign(new_w)

        if epoch % print_every == 0:
            contrib_s   = w_sparse * float(MSE_s)
            contrib_ic  = w_ic     * float(MSE_ic)
            contrib_bc  = w_bc     * float(MSE_bc)
            contrib_src = w_src    * float(MSE_src)
            total_contrib = contrib_s + contrib_ic + contrib_bc + contrib_src + 1e-12

            print(f"[Adam] Epoch {epoch:5d} | Loss: {float(total_loss):.4e} | "
                  f"MSE_s: {float(MSE_s):.4e} | MSE_ic: {float(MSE_ic):.4e} | "
                  f"MSE_bc: {float(MSE_bc):.4e} | MSE_src: {float(MSE_src):.4e} | "
                  f"PDE: {float(MSEF):.4e} | alpha: {float(alpha):.2e} | "
                  f"w_phys: {w_phys_var.numpy():.3f} | lr: {current_lr:.2e}")
            print(f"  Contribuciones -> "
                  f"sparse: {100*contrib_s/total_contrib:.1f}% | "
                  f"IC: {100*contrib_ic/total_contrib:.1f}% | "
                  f"BC: {100*contrib_bc/total_contrib:.1f}% | "
                  f"src: {100*contrib_src/total_contrib:.1f}%")

        if callback_snapshot is not None and (epoch % snapshot_every == 0 or epoch == epochs_adam - 1):
            callback_snapshot(epoch, model)

    adam_time = time.time() - start_time
    print(f"\nAdam finalizado en {adam_time:.1f}s")

    return {
        'optimizer': optimizer,
        'epochs_adam': epochs_adam,
        'loss_history': loss_history,
        'data_history': data_history,
        'phys_history': phys_history,
        'lr_history': lr_history,
        'wphys_history': wphys_history,
        'w_phys_var': w_phys_var,
        'n_pretrain': n_pretrain,
        'n_ramp': n_ramp,
        'adam_time': adam_time,
    }


def entrenar_lbfgs(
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
    maxls=100,
    maxcor=50,
    log_every=500,
    min_rel_improv=1e-4,
    callback_snapshot=None,
):
    print("\n" + "=" * 60)
    print("FASE 3: Refinamiento con L-BFGS")
    print("=" * 60)

    final_w_phys = max(float(adam_results['w_phys_var'].numpy()), 1.0)
    print(f"Pesos datos: W_SPARSE={w_sparse}, W_IC={w_ic}, W_BC={w_bc}, W_SRC={w_src}")
    print(f"Peso fisica: w_phys={final_w_phys:.2f}")

    x_sp_t  = training_data['x_sp_t'];  y_sp_t  = training_data['y_sp_t']
    t_sp_t  = training_data['t_sp_t'];  u_sp_t  = training_data['u_sp_t']
    x_ic_t  = training_data['x_ic_t'];  y_ic_t  = training_data['y_ic_t']
    t_ic_t  = training_data['t_ic_t'];  u_ic_t  = training_data['u_ic_t']
    x_bc_t  = training_data['x_bc_t'];  y_bc_t  = training_data['y_bc_t']
    t_bc_t  = training_data['t_bc_t'];  u_bc_t  = training_data['u_bc_t']
    x_src_t = training_data['x_src_t']; y_src_t = training_data['y_src_t']
    t_src_t = training_data['t_src_t']; u_src_t = training_data['u_src_t']

    X_full = colocacion_data['X']
    Y_full = colocacion_data['Y']
    T_full = colocacion_data['T']

    k_x = phys_data['k_x']; k_y = phys_data['k_y']
    k_t = phys_data['k_t']; c0  = phys_data['c0']

    lbfgs_losses = []
    lbfgs_start = time.time()
    w0 = get_weights(model).astype(np.float64)
    print(f"Pesos iniciales: {w0.shape[0]} parametros")
    print("Iniciando L-BFGS...\n")

    loss_prev, _ = loss_and_grads_lbfgs(
        w0, model,
        x_sp_t, y_sp_t, t_sp_t, u_sp_t,
        x_ic_t, y_ic_t, t_ic_t, u_ic_t,
        x_bc_t, y_bc_t, t_bc_t, u_bc_t,
        x_src_t, y_src_t, t_src_t, u_src_t,
        X_full, Y_full, T_full, k_x, k_y, k_t, c0,
        w_sparse, w_ic, w_bc, w_src,
        alpha_phys=1.0, w_phys_val=final_w_phys
    )
    print(f"Loss inicial L-BFGS: {float(loss_prev):.4e}")

    w_current = w0
    total_nit = 0
    total_nfev = 0
    result = None

    for restart in range(1, n_restarts + 1):
        iter_local = [0]
        restart_start = time.time()
        print(f"\n[L-BFGS] Reinicio {restart}/{n_restarts}")

        def callback_lbfgs(flat_weights):
            iter_local[0] += 1
            if iter_local[0] == 1 or iter_local[0] % log_every == 0:
                loss_val, _ = loss_and_grads_lbfgs(
                    flat_weights, model,
                    x_sp_t, y_sp_t, t_sp_t, u_sp_t,
                    x_ic_t, y_ic_t, t_ic_t, u_ic_t,
                    x_bc_t, y_bc_t, t_bc_t, u_bc_t,
                    x_src_t, y_src_t, t_src_t, u_src_t,
                    X_full, Y_full, T_full, k_x, k_y, k_t, c0,
                    w_sparse, w_ic, w_bc, w_src,
                    alpha_phys=1.0, w_phys_val=final_w_phys
                )
                lbfgs_losses.append(float(loss_val))
                elapsed = time.time() - lbfgs_start
                print(f"[L-BFGS r{restart}] Iter {iter_local[0]:4d} | "
                      f"Loss: {loss_val:.4e} | t: {elapsed:.1f}s")

        result = sopt.minimize(
            fun=loss_and_grads_lbfgs,
            x0=w_current,
            args=(model,
                  x_sp_t, y_sp_t, t_sp_t, u_sp_t,
                  x_ic_t, y_ic_t, t_ic_t, u_ic_t,
                  x_bc_t, y_bc_t, t_bc_t, u_bc_t,
                  x_src_t, y_src_t, t_src_t, u_src_t,
                  X_full, Y_full, T_full, k_x, k_y, k_t, c0,
                  w_sparse, w_ic, w_bc, w_src,
                  1.0, final_w_phys),
            method='L-BFGS-B',
            jac=True,
            callback=callback_lbfgs,
            options={
                'maxiter': maxiter_per_restart,
                'maxfun':  maxfun_per_restart,
                'ftol':    ftol,
                'gtol':    gtol,
                'maxls':   maxls,
                'maxcor':  maxcor,
                'disp':    False,
            }
        )

        set_weights(model, result.x)
        w_current = result.x
        total_nit += int(result.nit)
        total_nfev += int(result.nfev)

        loss_new = float(result.fun)
        rel_improv = (float(loss_prev) - loss_new) / (abs(float(loss_prev)) + 1e-12)
        restart_elapsed = time.time() - restart_start
        print(f"   nit={result.nit} | nfev={result.nfev} | "
              f"loss={loss_new:.4e} | mejora_rel={rel_improv:.3e} | "
              f"exito={result.success} | t={restart_elapsed:.1f}s")
        print(f"   Mensaje: {result.message}")

        if callback_snapshot is not None:
            callback_snapshot(restart, model)

        if rel_improv < min_rel_improv:
            print("   Mejora marginal detectada; se detiene L-BFGS.")
            break
        loss_prev = loss_new

    lbfgs_time = time.time() - lbfgs_start
    print(f"\nL-BFGS finalizado en {lbfgs_time:.1f}s")
    print(f"   Iteraciones (total)       : {total_nit}")
    print(f"   Evaluaciones func (total) : {total_nfev}")
    if result is not None:
        print(f"   Loss final                : {result.fun:.4e}")
        print(f"   Convergio (ultimo run)    : {result.success}")
        print(f"   Mensaje (ultimo run)      : {result.message}")

    return {
        'result': result,
        'lbfgs_losses': lbfgs_losses,
        'lbfgs_time': lbfgs_time,
        'total_nit': total_nit,
        'total_nfev': total_nfev,
    }
