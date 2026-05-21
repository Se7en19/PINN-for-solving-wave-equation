import tensorflow as tf


@tf.function(reduce_retracing=True)
def physics_loss_function(model, X, T, k_x, k_t, c0):
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch([X, T])
        with tf.GradientTape() as tape1:
            tape1.watch([X, T])
            u_pred = model(tf.concat([X, T], axis=1))
        u_x, u_t = tape1.gradient(u_pred, [X, T])
    u_xx = tape2.gradient(u_x, X)
    u_tt = tape2.gradient(u_t, T)
    del tape1, tape2
    lambda_sq = (c0 * k_x / k_t) ** 2
    F = u_tt - lambda_sq * u_xx
    return tf.reduce_mean(tf.abs(F))


@tf.function
def data_loss_function_separada(model,
                                 x_sp, t_sp, u_sp,
                                 x_ic, t_ic, u_ic,
                                 x_bc, t_bc, u_bc,
                                 x_src, t_src, u_src,
                                 w_sparse=100.0, w_ic=1.0,
                                 w_bc=1.0, w_src=100.0):
    u_sparse_pred = model(tf.concat([x_sp, t_sp], axis=1))
    u_ic_pred = model(tf.concat([x_ic, t_ic], axis=1))
    u_bc_pred = model(tf.concat([x_bc, t_bc], axis=1))
    u_src_pred = model(tf.concat([x_src, t_src], axis=1))

    MSE_s = tf.reduce_mean(tf.square(u_sparse_pred - u_sp))
    MSE_ic = tf.reduce_mean(tf.square(u_ic_pred - u_ic))
    MSE_bc = tf.reduce_mean(tf.square(u_bc_pred - u_bc))
    MSE_src = tf.reduce_mean(tf.square(u_src_pred - u_src))

    total = w_sparse * MSE_s + w_ic * MSE_ic + w_bc * MSE_bc + w_src * MSE_src
    return total, MSE_s, MSE_ic, MSE_bc, MSE_src
