from tensor_utils import *
import tensorflow as tf
import numpy as np
import math


def initialize_trainable_variables(variables, session, sigma=1, random_state=None):
    initial_values = []
    #objects = []
    #We initialize all bias parameters to zero and all weights according to the normal distribution with unit variance.
    for v in variables:
        value = None
        if "/bias:" in v.name:
            value = np.zeros(get_dimensions(v.shape))
        elif "/kernel:" in v.name:
            num_inputs_for_tensor = get_num_elements(v.shape)
            #he's normal initialziation
            actual_sigma = math.sqrt(2 / max(num_inputs_for_tensor, 1))
            value = random_state.normal(0, actual_sigma, size=get_dimensions(v.shape))
        else:
            raise Exception("unexpected trainable param type {}".format(v.name))

        #objects.append(tf.assign(v, value))
        session.run(tf.assign(v, value))
        #initial_values.append(value)

    return initial_values
