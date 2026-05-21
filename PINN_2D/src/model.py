import tensorflow as tf


def PINN_WAVE():
    inputs = tf.keras.Input(shape=(3,), name='inputs_xyt')
    x = tf.keras.layers.Dense(128, activation='softplus',
                              kernel_initializer='glorot_normal')(inputs)
    for _ in range(4):
        x = tf.keras.layers.Dense(128, activation='softplus',
                                  kernel_initializer='glorot_normal')(x)
    outputs = tf.keras.layers.Dense(1, activation=None, name='output_u')(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name='PINN_WAVE')
