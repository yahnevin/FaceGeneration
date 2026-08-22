from tensor_utils import *
from settings import *
import numpy as np
import math
import cv2
#import scipy
#import scipy.special


'''
def get_random_samples_from_hypersphere(batch_size, input_layer_shape, random_state):
    #An easy way to pick a random point on a hypersphere of arbitrary dimension
    # is to generate n Gaussian random variables x_1, x_2, ..., x_n. Then the normalize.
    # is uniform over the surface S^(n-1) (Muller 1959, Marsaglia 1972).
    # http://mathworld.wolfram.com/HyperspherePointPicking.html

    input_latent_vectors = random_state.normal(0, 1, [batch_size] + get_dimensions(input_layer_shape)[1:]).astype(np_float_type)
    for i in range(batch_size):
        length = np.linalg.norm(input_latent_vectors[i, :, :, :])
        if length > 1e-9:
            input_latent_vectors[i, :, :, :] /= length
        else:
            input_latent_vectors[i, :, :, :] = 1.0 / math.sqrt(input_latent_vectors[i, :, :, :].size)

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
'''

class ImagesDataManager(object):
    def __init__(self):
        self.zoom_dir = None
        self.image_side = None

    def set_zoom(self, image_side):
        self.zoom_dir = os.path.join(zoom_levels_root, get_part_name_for_zoom_level(image_side))
        self.image_names = [n for n in sorted(os.listdir(self.zoom_dir)) if n.endswith('.png')]

    def read_images(self, images_order):
        return [cv2.imread(os.path.join(self.zoom_dir, self.image_names[i]), cv2.IMREAD_UNCHANGED).astype(np_float_type)/255.0*2.0 - 1.0 for i in images_order]

    def select_randomly_from_real_images(self, batch_size, random_state):
        images_order = random_state.randint(0, len(self.image_names) - 1, size=batch_size)
        #images_order = [0]*batch_size
        converted = self.read_images(images_order)
        #return converted*0
        #return [i*0 for i in converted]
        return converted
