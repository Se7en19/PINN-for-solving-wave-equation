import numpy as np
import tensorflow as tf
from pyDOE3 import lhs


def dataloader(path):
    data = np.loadtxt(path)
    espacio = data[1:, 0]
    tiempo = data[0, 1:]
    EzenXyT = data[1:, 1:]
    return espacio, tiempo, EzenXyT


def escalar_x(v, lb_x, ub_x):
    return 2.0 * (v - lb_x) / (ub_x - lb_x) - 1.0


def escalar_t(v, lb_t, ub_t):
    return 2.0 * (v - lb_t) / (ub_t - lb_t) - 1.0


def escalar_u(v, u_mean, u_std):
    return (v - u_mean) / u_std


def descalar_u(v, u_mean, u_std):
    return v * u_std + u_mean


def to_tensor(arr):
    return tf.convert_to_tensor(arr, dtype=tf.float32)


def preparar_datos_entrenamiento(path, n_sparse=400, source_x=1.5):
    espacio, tiempo, EzenXyT = dataloader(path)

    delta_x = (espacio[1] - espacio[0]).item()
    delta_t = (tiempo[1] - tiempo[0]).item()
    renglon, columna = EzenXyT.shape

    lb_x = espacio.min();  ub_x = espacio.max()
    lb_t = tiempo.min();   ub_t = tiempo.max()

    u_mean = EzenXyT.mean()
    u_std = EzenXyT.std()

    nodo_fuente = int(np.round(source_x / delta_x)) - 1

    # BC extremos (Ez=0 en x=0 y x=max)
    numDatosBCExtr = int(np.round(0.8 * columna))
    idx_pool = np.arange(1, columna)
    idx_ext = np.random.choice(idx_pool, numDatosBCExtr, replace=False)

    x0BC_left_np = np.full((numDatosBCExtr, 1), espacio[0])
    t0BC_left_np = tiempo[idx_ext].reshape(-1, 1)
    u0BC_left_np = np.zeros((numDatosBCExtr, 1))

    x0BC_right_np = np.full((numDatosBCExtr, 1), espacio[-1])
    t0BC_right_np = tiempo[idx_ext].reshape(-1, 1)
    u0BC_right_np = np.zeros((numDatosBCExtr, 1))

    x_bc_np = np.concatenate([x0BC_left_np, x0BC_right_np], axis=0)
    t_bc_np = np.concatenate([t0BC_left_np, t0BC_right_np], axis=0)
    u_bc_np = np.concatenate([u0BC_left_np, u0BC_right_np], axis=0)

    # Condicion inicial
    numDatosIC = int(np.round(0.8 * renglon))
    idx_x_ic = np.random.choice(renglon, numDatosIC, replace=False)
    x0IC_np = espacio[idx_x_ic].reshape(-1, 1)
    t0IC_np = np.zeros((numDatosIC, 1))
    u0IC_np = EzenXyT[idx_x_ic, 0].reshape(-1, 1)

    # Fuente
    x_fuente_np = np.full((columna, 1), espacio[nodo_fuente])
    t_fuente_np = tiempo.reshape(-1, 1)
    u_fuente_np = EzenXyT[nodo_fuente, :].reshape(-1, 1)

    # Puntos dispersos interiores
    idx_izq = np.where(espacio <= source_x)[0]
    idx_der = np.where(espacio > source_x)[0]
    n_cada = n_sparse // 2

    ix_l = np.random.choice(idx_izq, n_cada, replace=True)
    ix_r = np.random.choice(idx_der, n_cada, replace=True)
    it_l = np.random.choice(columna, n_cada, replace=True)
    it_r = np.random.choice(columna, n_cada, replace=True)

    x_sparse_np = np.concatenate([espacio[ix_l], espacio[ix_r]]).reshape(-1, 1)
    t_sparse_np = np.concatenate([tiempo[it_l], tiempo[it_r]]).reshape(-1, 1)
    u_sparse_np = np.concatenate([EzenXyT[ix_l, it_l],
                                   EzenXyT[ix_r, it_r]]).reshape(-1, 1)

    # Escalar y convertir a tensor
    x_sp_t = to_tensor(escalar_x(x_sparse_np, lb_x, ub_x))
    t_sp_t = to_tensor(escalar_t(t_sparse_np, lb_t, ub_t))
    u_sp_t = to_tensor(escalar_u(u_sparse_np, u_mean, u_std))

    x_ic_t = to_tensor(escalar_x(x0IC_np, lb_x, ub_x))
    t_ic_t = to_tensor(escalar_t(t0IC_np, lb_t, ub_t))
    u_ic_t = to_tensor(escalar_u(u0IC_np, u_mean, u_std))

    x_bc_t = to_tensor(escalar_x(x_bc_np, lb_x, ub_x))
    t_bc_t = to_tensor(escalar_t(t_bc_np, lb_t, ub_t))
    u_bc_t = to_tensor(escalar_u(u_bc_np, u_mean, u_std))

    x_src_t = to_tensor(escalar_x(x_fuente_np, lb_x, ub_x))
    t_src_t = to_tensor(escalar_t(t_fuente_np, lb_t, ub_t))
    u_src_t = to_tensor(escalar_u(u_fuente_np, u_mean, u_std))

    print(f"BC izquierdo:      {len(t0BC_left_np)} pts")
    print(f"BC derecho:        {len(t0BC_right_np)} pts")
    print(f"Condicion inicial: {len(t0IC_np)} pts")
    print(f"Fuente:            {len(t_fuente_np)} pts")
    print(f"Sparse:            {len(x_sparse_np)} pts")
    print(f"Nodo fuente: {nodo_fuente} | x = {espacio[nodo_fuente]:.4f} m")

    return {
        "espacio": espacio,
        "tiempo": tiempo,
        "EzenXyT": EzenXyT,
        "delta_x": delta_x,
        "delta_t": delta_t,
        "renglon": renglon,
        "columna": columna,
        "lb_x": lb_x, "ub_x": ub_x,
        "lb_t": lb_t, "ub_t": ub_t,
        "u_mean": u_mean,
        "u_std": u_std,
        "nodo_fuente": nodo_fuente,
        "n_sparse": n_sparse,
        "x_sparse": x_sparse_np,
        "t_sparse": t_sparse_np,
        "u_sparse": u_sparse_np,
        "x_sp_t": x_sp_t, "t_sp_t": t_sp_t, "u_sp_t": u_sp_t,
        "x_ic_t": x_ic_t, "t_ic_t": t_ic_t, "u_ic_t": u_ic_t,
        "x_bc_t": x_bc_t, "t_bc_t": t_bc_t, "u_bc_t": u_bc_t,
        "x_src_t": x_src_t, "t_src_t": t_src_t, "u_src_t": u_src_t,
    }


def preparar_puntos_colocacion(espacio, delta_x, lb_x, ub_x, lb_t, ub_t,
                                n_interior=35000, n_exterior=35000, source_x=1.5):
    col_int = -1.0 + 2.0 * lhs(2, samples=n_interior)

    col_ext = lhs(2, samples=n_exterior)
    col_ext[:, 0] = -2.33 + 5.33 * col_ext[:, 0]
    col_ext[:, 1] = 1.0 + 10.0 * col_ext[:, 1]

    colocation_s = np.concatenate([col_int, col_ext], axis=0)

    x_fuente_norm = float(escalar_x(np.array([source_x]), lb_x, ub_x))
    delta_exclusion = 3.0 * delta_x * (2.0 / (ub_x - lb_x))
    mascara = np.abs(colocation_s[:, 0] - x_fuente_norm) > delta_exclusion
    colocation_s = colocation_s[mascara]

    print(f"\nPuntos de colocacion fisica : {colocation_s.shape[0]}")
    print(f"  Interior [-1,1]^2         : ~{n_interior}")
    print(f"  Exterior x:[-1,+4.4] t:[+1,+11] : ~{n_exterior}")

    X = to_tensor(colocation_s[:, 0:1])
    T = to_tensor(colocation_s[:, 1:2])

    return {
        "colocation_s": colocation_s,
        "X": X,
        "T": T,
        "n_col_total": colocation_s.shape[0],
    }


def preparar_constantes_fisicas(lb_x, ub_x, lb_t, ub_t):
    e0 = 8.8541e-12
    m0 = 4 * np.pi * 1e-7
    c0 = tf.cast(1.0 / np.sqrt(e0 * m0), dtype=tf.float32)

    k_x = tf.constant(2.0 / (ub_x - lb_x), dtype=tf.float32)
    k_t = tf.constant(2.0 / (ub_t - lb_t), dtype=tf.float32)

    lambda_sq = (c0.numpy() * k_x.numpy() / k_t.numpy()) ** 2
    print(f"\nc0        = {c0.numpy():.4e} m/s")
    print(f"k_x       = {k_x.numpy():.4e}")
    print(f"k_t       = {k_t.numpy():.4e}")
    print(f"lambda_sq = {lambda_sq:.4f}")

    return {
        "c0": c0,
        "k_x": k_x,
        "k_t": k_t,
        "lambda_sq": lambda_sq,
    }
