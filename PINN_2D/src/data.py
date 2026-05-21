import numpy as np
import scipy.io as sio
import tensorflow as tf
from pyDOE3 import lhs


def cargar_datos_fdtd(path):
    data = sio.loadmat(path)

    x = data['x'].flatten()
    y = data['y'].flatten()
    t = data['t'].flatten()
    Ez = data['EzHxHyenXT']

    Mx, My, Q = Ez.shape
    delta_x = (x[1] - x[0]).item()
    delta_y = (y[1] - y[0]).item()
    delta_t = (t[1] - t[0]).item()

    print(f"x_arr : {x.shape}  ->  [{x[0]:.4f}, {x[-1]:.4f}] m")
    print(f"y_arr : {y.shape}  ->  [{y[0]:.4f}, {y[-1]:.4f}] m")
    print(f"t_arr : {t.shape}  ->  [{t[0]:.4e}, {t[-1]:.4e}] s")
    print(f"Ez    : {Ez.shape}  ->  min={Ez.min():.3e}, max={Ez.max():.3e}")

    return {
        'x': x, 'y': y, 't': t, 'Ez': Ez,
        'Mx': Mx, 'My': My, 'Q': Q,
        'delta_x': delta_x, 'delta_y': delta_y, 'delta_t': delta_t,
    }


def preparar_datos_entrenamiento(fdtd_data):
    x = fdtd_data['x']
    y = fdtd_data['y']
    t = fdtd_data['t']
    Ez = fdtd_data['Ez']
    Mx = fdtd_data['Mx']
    My = fdtd_data['My']
    Q = fdtd_data['Q']

    n_bc = int(np.round(0.8 * Mx))
    idx_t_bc = np.random.choice(Q,  n_bc, replace=True)
    idx_x_bc = np.random.choice(Mx, n_bc, replace=False)
    idx_y_bc = np.random.choice(My, n_bc, replace=False)

    x_bc_x0   = np.zeros((n_bc, 1))
    y_bc_x0   = y[idx_y_bc].reshape(-1, 1)
    t_bc_x0   = t[idx_t_bc].reshape(-1, 1)
    u_bc_x0   = np.zeros((n_bc, 1))

    x_bc_xmax = np.full((n_bc, 1), x[-1])
    y_bc_xmax = y[idx_y_bc].reshape(-1, 1)
    t_bc_xmax = t[idx_t_bc].reshape(-1, 1)
    u_bc_xmax = np.zeros((n_bc, 1))

    x_bc_y0   = x[idx_x_bc].reshape(-1, 1)
    y_bc_y0   = np.zeros((n_bc, 1))
    t_bc_y0   = t[idx_t_bc].reshape(-1, 1)
    u_bc_y0   = np.zeros((n_bc, 1))

    x_bc_ymax = x[idx_x_bc].reshape(-1, 1)
    y_bc_ymax = np.full((n_bc, 1), y[-1])
    t_bc_ymax = t[idx_t_bc].reshape(-1, 1)
    u_bc_ymax = np.zeros((n_bc, 1))

    n_ic_grid = 80
    idx_x_ic = np.linspace(0, Mx - 1, n_ic_grid, dtype=int)
    idx_y_ic = np.linspace(0, My - 1, n_ic_grid, dtype=int)
    IXX, IYY = np.meshgrid(idx_x_ic, idx_y_ic, indexing='ij')
    IXX, IYY = IXX.flatten(), IYY.flatten()

    x0IC = x[IXX].reshape(-1, 1)
    y0IC = y[IYY].reshape(-1, 1)
    t0IC = np.full((n_ic_grid * n_ic_grid, 1), t[0])
    u0IC = Ez[IXX, IYY, 0].reshape(-1, 1)
    print(f"IC puntos: {x0IC.shape[0]}")

    nodo_fuente  = Mx // 2 - 1
    radio_fuente = 5

    ix_src = np.arange(max(0,  nodo_fuente - radio_fuente),
                       min(Mx, nodo_fuente + radio_fuente + 1))
    iy_src = np.arange(max(0,  nodo_fuente - radio_fuente),
                       min(My, nodo_fuente + radio_fuente + 1))
    IXS, IYS = np.meshgrid(ix_src, iy_src, indexing='ij')
    IXS, IYS = IXS.flatten(), IYS.flatten()

    x_fuente_arr = np.concatenate([np.full((Q, 1), x[i]) for i in IXS], axis=0)
    y_fuente_arr = np.concatenate([np.full((Q, 1), y[j]) for j in IYS], axis=0)
    t_fuente_arr = np.tile(t.reshape(-1, 1), (len(IXS), 1))
    u_fuente_arr = np.concatenate([Ez[i, j, :].reshape(-1, 1)
                                    for i, j in zip(IXS, IYS)], axis=0)

    print(f"Nodo fuente : {nodo_fuente} | x = {x[nodo_fuente]:.4f} m")
    print(f"Vecindad    : {len(IXS)} nodos ({2*radio_fuente+1}x{2*radio_fuente+1})")
    print(f"Pts fuente  : {x_fuente_arr.shape[0]}")

    n_sparse = 8000
    n_cada   = n_sparse // 4

    idx_x_izq = np.where(x <= x[nodo_fuente])[0]
    idx_x_der = np.where(x >  x[nodo_fuente])[0]
    idx_y_inf = np.where(y <= y[nodo_fuente])[0]
    idx_y_sup = np.where(y >  y[nodo_fuente])[0]

    ix_q1 = np.random.choice(idx_x_der, n_cada, replace=True)
    iy_q1 = np.random.choice(idx_y_sup, n_cada, replace=True)
    ix_q2 = np.random.choice(idx_x_izq, n_cada, replace=True)
    iy_q2 = np.random.choice(idx_y_sup, n_cada, replace=True)
    ix_q3 = np.random.choice(idx_x_izq, n_cada, replace=True)
    iy_q3 = np.random.choice(idx_y_inf, n_cada, replace=True)
    ix_q4 = np.random.choice(idx_x_der, n_cada, replace=True)
    iy_q4 = np.random.choice(idx_y_inf, n_cada, replace=True)

    it_q1 = np.random.choice(Q, n_cada, replace=True)
    it_q2 = np.random.choice(Q, n_cada, replace=True)
    it_q3 = np.random.choice(Q, n_cada, replace=True)
    it_q4 = np.random.choice(Q, n_cada, replace=True)

    x_sparse = np.concatenate([x[ix_q1], x[ix_q2], x[ix_q3], x[ix_q4]]).reshape(-1, 1)
    y_sparse = np.concatenate([y[iy_q1], y[iy_q2], y[iy_q3], y[iy_q4]]).reshape(-1, 1)
    t_sparse = np.concatenate([t[it_q1], t[it_q2], t[it_q3], t[it_q4]]).reshape(-1, 1)
    u_sparse = np.concatenate([
        Ez[ix_q1, iy_q1, it_q1],
        Ez[ix_q2, iy_q2, it_q2],
        Ez[ix_q3, iy_q3, it_q3],
        Ez[ix_q4, iy_q4, it_q4],
    ]).reshape(-1, 1)

    print(f"Dispersos total: {x_sparse.shape[0]} puntos")

    lb_x = x.min(); ub_x = x.max()
    lb_y = y.min(); ub_y = y.max()
    lb_t = t.min(); ub_t = t.max()

    def escalar_x(v): return 2.0 * (v - lb_x) / (ub_x - lb_x) - 1.0
    def escalar_y(v): return 2.0 * (v - lb_y) / (ub_y - lb_y) - 1.0
    def escalar_t(v): return 2.0 * (v - lb_t) / (ub_t - lb_t) - 1.0

    u_mean = Ez.mean()
    u_std  = Ez.std()

    def escalar_u(v):   return (v - u_mean) / u_std
    def descalar_u(v):  return v * u_std + u_mean
    def to_tensor(arr): return tf.convert_to_tensor(arr, dtype=tf.float32)

    x_bc_all = np.concatenate([x_bc_x0, x_bc_xmax, x_bc_y0, x_bc_ymax], axis=0)
    y_bc_all = np.concatenate([y_bc_x0, y_bc_xmax, y_bc_y0, y_bc_ymax], axis=0)
    t_bc_all = np.concatenate([t_bc_x0, t_bc_xmax, t_bc_y0, t_bc_ymax], axis=0)
    u_bc_all = np.concatenate([u_bc_x0, u_bc_xmax, u_bc_y0, u_bc_ymax], axis=0)

    x_sp_t   = to_tensor(escalar_x(x_sparse));   y_sp_t  = to_tensor(escalar_y(y_sparse))
    t_sp_t   = to_tensor(escalar_t(t_sparse));   u_sp_t  = to_tensor(escalar_u(u_sparse))

    x_ic_t   = to_tensor(escalar_x(x0IC));       y_ic_t  = to_tensor(escalar_y(y0IC))
    t_ic_t   = to_tensor(escalar_t(t0IC));       u_ic_t  = to_tensor(escalar_u(u0IC))

    x_bc_t   = to_tensor(escalar_x(x_bc_all));   y_bc_t  = to_tensor(escalar_y(y_bc_all))
    t_bc_t   = to_tensor(escalar_t(t_bc_all));   u_bc_t  = to_tensor(escalar_u(u_bc_all))

    x_src_t  = to_tensor(escalar_x(x_fuente_arr)); y_src_t = to_tensor(escalar_y(y_fuente_arr))
    t_src_t  = to_tensor(escalar_t(t_fuente_arr)); u_src_t = to_tensor(escalar_u(u_fuente_arr))

    total_dominio = Mx * My * Q

    return {
        **fdtd_data,
        'nodo_fuente': nodo_fuente,
        'n_sparse': n_sparse,
        'lb_x': lb_x, 'ub_x': ub_x,
        'lb_y': lb_y, 'ub_y': ub_y,
        'lb_t': lb_t, 'ub_t': ub_t,
        'u_mean': u_mean, 'u_std': u_std,
        'escalar_x': escalar_x, 'escalar_y': escalar_y, 'escalar_t': escalar_t,
        'escalar_u': escalar_u, 'descalar_u': descalar_u, 'to_tensor': to_tensor,
        'x_sp_t': x_sp_t, 'y_sp_t': y_sp_t, 't_sp_t': t_sp_t, 'u_sp_t': u_sp_t,
        'x_ic_t': x_ic_t, 'y_ic_t': y_ic_t, 't_ic_t': t_ic_t, 'u_ic_t': u_ic_t,
        'x_bc_t': x_bc_t, 'y_bc_t': y_bc_t, 't_bc_t': t_bc_t, 'u_bc_t': u_bc_t,
        'x_src_t': x_src_t, 'y_src_t': y_src_t, 't_src_t': t_src_t, 'u_src_t': u_src_t,
        'total_dominio': total_dominio,
    }


def preparar_puntos_colocacion(training_data):
    n_interior = 50000
    n_exterior = 50000

    col_int = -1.0 + 2.0 * lhs(3, samples=n_interior)

    col_ext = lhs(3, samples=n_exterior)
    col_ext[:, 0] = -1.0 + 4.0 * col_ext[:, 0]
    col_ext[:, 1] = -1.0 + 4.0 * col_ext[:, 1]
    col_ext[:, 2] =  1.0 + 7.0 * col_ext[:, 2]

    colocation_s = np.concatenate([col_int, col_ext], axis=0)

    x = training_data['x']
    y = training_data['y']
    nodo_fuente = training_data['nodo_fuente']
    escalar_x   = training_data['escalar_x']
    escalar_y   = training_data['escalar_y']
    delta_x     = training_data['delta_x']
    delta_y     = training_data['delta_y']
    ub_x = training_data['ub_x']; lb_x = training_data['lb_x']
    ub_y = training_data['ub_y']; lb_y = training_data['lb_y']

    x_fuente_norm   = float(escalar_x(np.array(x[nodo_fuente])))
    y_fuente_norm   = float(escalar_y(np.array(y[nodo_fuente])))
    delta_exclusion_x = 3.0 * delta_x * (2.0 / (ub_x - lb_x))
    delta_exclusion_y = 3.0 * delta_y * (2.0 / (ub_y - lb_y))
    mascara = ((np.abs(colocation_s[:, 0] - x_fuente_norm) > delta_exclusion_x) |
               (np.abs(colocation_s[:, 1] - y_fuente_norm) > delta_exclusion_y))
    colocation_s = colocation_s[mascara]

    print(f"\nPuntos de colocacion fisica : {colocation_s.shape[0]}")
    print(f"  Interior [-1,1]^3        : ~{n_interior}")
    print(f"  Exterior x,y:[-1,+3] t:[+1,+8] : ~{n_exterior}")

    to_tensor = training_data['to_tensor']
    X = to_tensor(colocation_s[:, 0:1])
    Y = to_tensor(colocation_s[:, 1:2])
    T = to_tensor(colocation_s[:, 2:3])

    return {
        'n_interior': n_interior,
        'n_exterior': n_exterior,
        'colocation_s': colocation_s,
        'X': X, 'Y': Y, 'T': T,
        'x_fuente_norm': x_fuente_norm,
        'y_fuente_norm': y_fuente_norm,
    }


def preparar_constantes_fisicas(training_data):
    e0 = 8.8541e-12
    m0 = 4 * np.pi * 1e-7
    c0 = tf.cast(1.0 / np.sqrt(e0 * m0), dtype=tf.float32)

    ub_x = training_data['ub_x']; lb_x = training_data['lb_x']
    ub_y = training_data['ub_y']; lb_y = training_data['lb_y']
    ub_t = training_data['ub_t']; lb_t = training_data['lb_t']

    k_x = tf.constant(2.0 / (ub_x - lb_x), dtype=tf.float32)
    k_y = tf.constant(2.0 / (ub_y - lb_y), dtype=tf.float32)
    k_t = tf.constant(2.0 / (ub_t - lb_t), dtype=tf.float32)

    lambda_sq_x = (c0.numpy() * k_x.numpy() / k_t.numpy()) ** 2
    lambda_sq_y = (c0.numpy() * k_y.numpy() / k_t.numpy()) ** 2
    print(f"\nc0          = {c0.numpy():.4e} m/s")
    print(f"k_x         = {k_x.numpy():.4e}")
    print(f"k_y         = {k_y.numpy():.4e}")
    print(f"k_t         = {k_t.numpy():.4e}")
    print(f"lambda_sq_x = {lambda_sq_x:.4f}")
    print(f"lambda_sq_y = {lambda_sq_y:.4f}")

    return {
        'e0': e0, 'm0': m0, 'c0': c0,
        'k_x': k_x, 'k_y': k_y, 'k_t': k_t,
        'lambda_sq_x': lambda_sq_x, 'lambda_sq_y': lambda_sq_y,
    }
