import tensorflow as tf
import numpy as np
import os
import sys

tf_float_type = tf.float32
np_float_type = np.float32

adam_alpha = 0.001
#adam_alpha = 0.01
#adam_alpha = 0.0001
adam_beta_1 = 0
adam_beta_2 = 0.99
adam_epsilon = 1e-8

z = tf.get_variable('z', shape=(2, 2), dtype=tf_float_type) #, initializer=tf.constant_initializer())

optimizer = tf.train.AdamOptimizer(adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2, epsilon=adam_epsilon)
step = optimizer.minimize(loss=tf.reduce_sum(z), var_list=[z])
#optimizer.

def process_training(session):
    res = session.run([step])

with tf.Session() as session:
    #init = tf.global_variables_initializer()
    init = tf.initialize_all_variables()
    # tf.initialize_all_variables().run
    session.run(init)
    try:
        process_training(session)
    except KeyboardInterrupt as e:
        print('Interrupted by user. Exit.')


