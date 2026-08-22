from settings import *
import cv2
import tensorflow as tf
import os
import numpy as np
import sys
from theano import tensor as T

"""
class Upsample_2D_2X(tf.layers.Layer):
    def __init__(self, X):
        super(Upsample_2D_2X, self).__init__(X)
        self.apply(X)

    def get_output_shape(self, input_shape):
        return [input_shape[0], input_shape[1]*2, input_shape[2]*2, input_shape[3]]

    def _compute_output_shape(self, input_shape):
        return tf.tensor_shape.TensorShape(self.get_output_shape(input_shape))

    def call(self, X):
        expanded_tensor = tf.expand_dims(X, -1)
        repeats = [1, 2, 2, 1]
        multiples = [1] + repeats
        tiled_tensor = tf.tile(expanded_tensor, multiples=multiples)
        output_shape = self.get_output_shape(X.shape)
        if output_shape[0] is None or output_shape[0].value is None:
            output_shape[0] = -1

        repeated_tensor = tf.reshape(tiled_tensor, output_shape)
        return repeated_tensor
"""

def tf_repeat(tensor, repeats):
    expanded_tensor = tf.expand_dims(tensor, -1)
    multiples = [1] + repeats
    #multiples = [1] + repeats
    tiled_tensor = tf.tile(expanded_tensor, multiples=multiples)
    repeated_tesnor = tf.reshape(tiled_tensor, tf.shape(tensor) * repeats)
    return repeated_tesnor


def upsampling(X):
    #tf.layers.Conv2D
    #tf.keras.layers.
    t = tf.keras.layers.UpSampling2D(tf.zeros(shape=(10, 4, 4, 512)), size=(2, 2))
    sys.exit(0)
    tf_repeat(tf.zeros(shape=(10, 4, 4, 512)), [1, 2, 2, 1])
    tf_repeat(X, [1, 2, 2, 1])
    return tf.keras.layers.UpSampling2D(X, size=(2, 2))


def some_checking():
    zoom_dir = os.path.join(zoom_levels_root, '0128_0128')
    image_path = os.path.join(zoom_dir, '000001_0128_0128.png')
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    #A =
    image_4d = np.expand_dims(np.expand_dims(image.astype(np.float32), 0), -1)
    A = tf.constant(image_4d)
    #Z = tf.zeros(shape=(A.shape[0], 2*A.shape[1], 2*A.shape[2], A.shape[3]), dtype=A.dtype)
    Z = tf.zeros(shape=(1, 2 *128, 2 * 128, A.shape[3]), dtype=A.dtype)
    #Z[:, ::2, ::2, :] = A
    B = tf_repeat(A, [1, 2, 2, 1])

    with tf.Session() as sess:
        init = tf.global_variables_initializer()
        sess.run(init)
        Upsampled = sess.run(B)
        pass
    #np.expand_dims(np.expand_dims(image.astype(np.float32), 0)
    pass

def some_checking_2():
    zoom_dir = os.path.join(zoom_levels_root, '0128_0128')
    image_path = os.path.join(zoom_dir, '000001_0128_0128.png')
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    #A =
    image_4d = np.expand_dims(np.expand_dims(image.astype(np.float32), 0), -1)
    A = tf.constant(image_4d)
    #Z = tf.zeros(shape=(A.shape[0], 2*A.shape[1], 2*A.shape[2], A.shape[3]), dtype=A.dtype)
    Z = tf.zeros(shape=(1, 2 *128, 2 * 128, A.shape[3]), dtype=A.dtype)
    #Z[:, ::2, ::2, :] = A
    #B = tf_repeat(A, [1, 2, 2, 1])
    B = downsample_2D_2X(A)

    with tf.Session() as sess:
        init = tf.global_variables_initializer()
        sess.run(init)
        Downsampled = sess.run(B)
        pass
    #np.expand_dims(np.expand_dims(image.astype(np.float32), 0)
    pass

#import matplotlib.pyplot as pyplot
"""
The methods in the layers module for creating convolutional and pooling layers 
for two-dimensional image data expect input tensors to have a shape of
 [batch_size, image_width, image_height, channels], defined as follows:
"""

def Tsum    (*args, **kwargs): return T.sum (*args, dtype=theano.config.floatX, acc_dtype=theano.config.floatX, **kwargs)
def Tmean   (*args, **kwargs): return T.mean(*args, dtype=theano.config.floatX, acc_dtype=theano.config.floatX, **kwargs)

#tf.layers.AveragePooling2D
tf_repeat(tf.zeros([1, 8, 8, 1]), [1, 2, 2, 1])
#tf_float_type = tf.float32
#data_dir = os.path.join('..', 'test_data_for_ai', 'CelebA', 'generated', 'zoom_levels')

#tf.layers.conv2d(tf.pad(input_layer, paddings=[[0, 0], [3, 3], [3, 3], [0, 0]], mode='CONSTANT', constant_values=0), filters=512, kernel_size=4, padding='valid')
#tf.layers.conv2d(tf.pad(input_layer, paddings=[[0, 0], [3, 3], [3, 3], [0, 0]], mode='CONSTANT'), filters=512, kernel_size=4, padding='valid')

#input_layer[]
tf.pad(input_layer, paddings=[[0, 0], [3, 3], [3, 3], [0, 0]], mode='CONSTANT')
tf.layers.conv2d(tf.pad(input_layer, paddings=[[0, 0], [3, 3], [3, 3], [0, 0]], mode='CONSTANT'), filters=512, kernel_size=4, padding='valid')
tf.layers.conv2d(tf.pad(input_layer, paddings=[[0, 0], [3, 3], [3, 3], [0, 0]], mode='CONSTANT', constant_values=0), filters=512, kernel_size=4, padding='valid')

conv_1 = tf.layers.conv2d(inputs=input_layer, filters=512, kernel_size=4, padding='same')
conv_2 = tf.layers.conv2d(inputs=conv_1, filters=512, kernel_size=3, padding='valid')

#tf.layers.conv2d(inputs=tf.layers.Input(shape=(18, 18, latent_vector_size,)), filters=512, kernel_size=4, padding='valid')

#net = ReshapeLayer(name='Ginb', incoming=net, shape=[[0], [1], 1, 1])
#net = PN(BN(WS(Conv2DLayer(net, name='G1a', num_filters=nf(1), filter_size=4, pad='full', nonlinearity=act, W=iact))))
#net = PN(BN(WS(Conv2DLayer(net, name='G1b', num_filters=nf(1), filter_size=3, pad=1, nonlinearity=act, W=iact))))

"""
Given an input tensor of shape [batch, in_height, in_width, in_channels] and a filter / kernel tensor of shape [filter_height, filter_width, in_channels, out_channels], this op performs the following:

A = tf.Variable(tf.constant(A_prepared, dtype=tf_float_type), dtype=tf_float_type)
h = tf.Variable(tf.constant(h_prepared, dtype=tf_float_type), dtype=tf_float_type)
B = tf.nn.conv2d(A, h, strides=[1, 1, 1, 1], padding='SAME', use_cudnn_on_gpu=False)

"""

"""
import lasagne

def Tsum    (*args, **kwargs): return T.sum (*args, dtype=theano.config.floatX, acc_dtype=theano.config.floatX, **kwargs)
def Tmean   (*args, **kwargs): return T.mean(*args, dtype=theano.config.floatX, acc_dtype=theano.config.floatX, **kwargs)
def Tstd    (*args, **kwargs): return T.std (*args, **kwargs)
def Tstdeps (val, **kwargs):   return T.sqrt(Tmean(T.square(val - Tmean(val, **kwargs)), **kwargs) + 1.0e-8)
def Downscale2DLayer(incoming, scale_factor, **kwargs): return Pool2DLayer(incoming, pool_size=scale_factor, mode='average_exc_pad', **kwargs)

#----------------------------------------------------------------------------
# Pixelwise feature vector normalization.

class PixelNormLayer(lasagne.layers.Layer):
    def __init__(self, incoming, **kwargs):
        super(PixelNormLayer, self).__init__(incoming, **kwargs)
    def get_output_for(self, v, **kwargs):
        return v / T.sqrt(Tmean(v**2, axis=1, keepdims=True) + 1.0e-8)

"""

"""
Given an input tensor of shape [batch, in_height, in_width, in_channels] and a filter / kernel tensor of shape [filter_height, filter_width, in_channels, out_channels], this op performs the following:

A = tf.Variable(tf.constant(A_prepared, dtype=tf_float_type), dtype=tf_float_type)
h = tf.Variable(tf.constant(h_prepared, dtype=tf_float_type), dtype=tf_float_type)
B = tf.nn.conv2d(A, h, strides=[1, 1, 1, 1], padding='SAME', use_cudnn_on_gpu=False)

"""

"""res_gen = session.run([generator_result, discriminator_with_generator_as_input.final_result],
                          feed_dict={g.input_layer : input_latent_vectors})

        res_real = session.run([discriminator_with_real_images_as_input.final_result],
                              feed_dict={real_rgb_images_input: input_train_images}) 
"""

"""
NUM_THREADS = …
sess = tf.Session(config=tf.ConfigProto(
    intra_op_parallelism_threads=NUM_THREADS))

"""
