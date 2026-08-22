import tensorflow as tf
import os
import numpy as np

tf_float_type = tf.float32
np_float_type = np.float32

#tf_float_type = tf.float64
#np_float_type = np.float64
#------------------------------------------------------------
leakiness = 0.2
activation = tf.keras.layers.LeakyReLU(leakiness)
#use_bias_flag = False
use_bias_flag = True

iwass_lambda = 10.0
iwass_epsilon = 0.001
iwass_target = 1.0

#в соответствии с Table 2 на странице 13 (из статьи karras2017gan-paper.pdf)
#latent_vector_size = 512
#latent_vector_size = 256
latent_vector_size = 64
#latent_vector_size = 128
#latent_vector_size = 32
#latent_vector_size = 16
#configuration from table 2

batch_size = 64
#batch_size = 16

"""
num_channels_per_layer = [
    (1, 32), #layer resolution 4 x 4
    (2, 32), #layer resolution 8 x 8
    (3, 16), #layer resolution 16 x 16
    (4, 8), #layer resolution 32 x 32
]
"""

"""
num_channels_per_layer = [
    (1, 256), #layer resolution 4 x 4
    (2, 256), #layer resolution 8 x 8
    (3, 256), #layer resolution 16 x 16
    (4, 256), #layer resolution 32 x 32
]
"""



num_channels_per_layer = [
    (1, 128), #layer resolution 4 x 4
    (2, 128), #layer resolution 8 x 8
    (3, 64), #layer resolution 16 x 16
    (4, 32), #layer resolution 32 x 32
]


num_nodes = latent_vector_size*2
num_channels_per_layer = [
    (1, num_nodes), #layer resolution 4 x 4
    (2, num_nodes), #layer resolution 8 x 8
    (3, num_nodes), #layer resolution 16 x 16
    (4, num_nodes), #layer resolution 32 x 32
]






"""
num_channels_per_layer = [
    (1, 64), #layer resolution 4 x 4
    (2, 64), #layer resolution 8 x 8
    (3, 32), #layer resolution 16 x 16
    (4, 16), #layer resolution 32 x 32
]
"""


"""
num_channels_per_layer = [
    (1, 64), #layer resolution 4 x 4
    (2, 64), #layer resolution 8 x 8
    (3, 32), #layer resolution 16 x 16
    (4, 16), #layer resolution 32 x 32
]
"""

"""
num_channels_per_layer = [
    (1, 256), #layer resolution 4 x 4
    (2, 256), #layer resolution 8 x 8
    (3, 128), #layer resolution 16 x 16
]
"""


'''
num_channels_per_layer = [
    (1, 512), #layer resolution 4 x 4
    (2, 512), #layer resolution 8 x 8
    (3, 512), #layer resolution 16 x 16
]
"""
    (4, 512), #layer resolution 32 x 32
    (5, 256), #layer resolution 64 x 64
    (6, 128), #layer resolution 128 x 8
    (7,  64), #layer resolution 256 x 8
    (8,  32), #layer resolution 512 x 8
    (9,  16), #layer resolution 1024 x 1024
"""
'''


#------------------------------------------------------------
test_data_root = os.path.join('..', 'test_data_for_ai')
dataset_celeba_root = os.path.join(test_data_root, 'CelebA')

zoom_levels_root = os.path.join(dataset_celeba_root, 'generated', 'zoom_levels')

generated_data_root = os.path.join('..', 'generated_data')

def get_part_name_for_zoom_level(side):
    s = str(side).zfill(4)
    return s + "_" + s

#def get_image_destination_name():
#    destination_path = os.path.join(zoom_dir, '{}_{}.png'.format(name_prefix, get_part_name_for_zoom_level(current_side)))

#num_iterations = [7000+2, 7000+2, 7000+2, 7000+2]
#num_iterations = [7000+2]*4
#num_iterations = [80*1000+2]*4
num_iterations = [100*80*1000+2]*4

num_threads = 1
num_threads = 2
session_config = tf.ConfigProto(intra_op_parallelism_threads=num_threads, inter_op_parallelism_threads=num_threads)
#session_config = tf.ConfigProto() #intra_op_parallelism_threads=num_threads, inter_op_parallelism_threads=num_threads)
#session_config = tf.ConfigProto(log_device_placement=True)
