from tensor_utils import *
from settings import *
import numpy as np
import math
#import scipy
#import scipy.special



def get_random_samples_from_hypersphere(batch_size, input_layer_shape, random_state):
    #An easy way to pick a random point on a hypersphere of arbitrary dimension
    # is to generate n Gaussian random variables x_1, x_2, ..., x_n. Then the normalize.
    # is uniform over the surface S^(n-1) (Muller 1959, Marsaglia 1972).
    # http://mathworld.wolfram.com/HyperspherePointPicking.html

    input_latent_vectors = random_state.normal(0, 1, [batch_size] + get_dimensions(input_layer_shape)[1:]).astype(np_float_type)
    #input_latent_vectors = np.ones([batch_size] + get_dimensions(input_layer_shape)[1:], dtype=np_float_type)
    for i in range(batch_size):
        length = np.linalg.norm(input_latent_vectors[i, :, :, :])
        if length > 1e-9:
            input_latent_vectors[i, :, :, :] /= length
        else:
            input_latent_vectors[i, :, :, :] = 1.0 / math.sqrt(input_latent_vectors[i, :, :, :].size)

    #input_latent_vectors = np.ones([batch_size] + get_dimensions(input_layer_shape)[1:], dtype=np_float_type)
    input_latent_vectors = random_state.uniform(-1, 1, [batch_size] + get_dimensions(input_layer_shape)[1:]).astype(np_float_type)
    return input_latent_vectors
    """
    input_size = [batch_size, latent_vector_size]
    X = np.random.normal(0, 1, input_size).astype(np.double)
    S2 = np.sum(np.square(X), 1)
    r = 1
    n = latent_vector_size
    factors = np.zeros(batch_size, dtype=np.double) #scipy.special.gammainc()
    for i in range(batch_size):
        factors[i] = scipy.special.gammainc(n/2.0, S2[i]/2)
    #factors
    normalization_factors = r*np.power(factors, 1.0/n) / S2
    X2 = normalization_factors
    #np.power()
    np.sum(X, 1)
    """
