from settings import *
import tensorflow as tf


#we perform pixelwise normalization of the feature vectors after each Conv 3 × 3 in the generator"
#variant of local response normalization
def apply_pixel_normalization(X):
    #return X
    #input - tensor of feature vectors
    #для каждого пикселя есть feature vector
    #normalizing for each featuer vector
    return X / tf.sqrt(tf.reduce_mean(tf.square(X), axis=3, keep_dims=True) + 1.0e-8)
    #return X

#for learning rate equalization
def scale_weights_add_bias_and_apply_activation(X, activation, use_bias, bias_size, name):
    W_variable_name = X.name[:X.name.rfind('/') + 1]    
    if True:
        raise Exception("check this")
        W_variable_name = W_variable_name[:-3] + '/'
    W_variable_name = W_variable_name + 'kernel'

    W = [v for v in tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES) if W_variable_name in v.name][0]
    # convolution_res
    # denominator = tf.sqrt(tf.reduce_mean(tf.square(W)))
    # r = tf.reduce_mean(tf.square(W))
    epsiolon = 1e-8
    #scaled_result = X / tf.sqrt(tf.reduce_mean(tf.square(W)))
    scaled_result = X / tf.sqrt(tf.reduce_mean(tf.square(W)) + epsiolon)
    before_activation = None
    if use_bias:
        bias_trainable_variable = tf.get_variable(shape=bias_size, trainable=True, dtype=tf_float_type,
                                                  name=name + '/bias')
        before_activation = scaled_result + bias_trainable_variable
    else:
        before_activation = scaled_result

    final_result = activation(before_activation) if activation is not None else before_activation
    return final_result


def convolution_layer_with_scaled_weights(inputs, filters, kernel_size, padding, activation, use_bias, name):
    return tf.layers.conv2d(inputs=inputs, filters=filters, kernel_size=kernel_size, padding=padding,
        activation=activation, use_bias=use_bias,
        name=name)

    convolution_res = tf.layers.conv2d(inputs=inputs, filters=filters, kernel_size=kernel_size, padding=padding,
                                  activation=None, use_bias=False,
                                  name=name)

    return scale_weights_add_bias_and_apply_activation(convolution_res, activation=activation, use_bias=use_bias, bias_size=(filters,), name=name)

def dense_layer_with_scaled_weights(inputs, units, activation, use_bias, name):
    return tf.layers.dense(inputs=inputs, units=units,
        activation=activation, name=name, use_bias=use_bias)

    dense_res = tf.layers.dense(inputs=inputs, units=units,
        activation=None, name=name, use_bias=False)

    return scale_weights_add_bias_and_apply_activation(dense_res, activation=activation, use_bias=use_bias, bias_size=(units,), name=name)

def apply_minibatch_stddev(X):
    return X
    # We first compute the standard deviation for each feature in each spatial location over the minibatch.
    # then average these estimates over all features and spatial locations to arrive at a single value.
    # replicate value and concatenate it to all spatial locations and over the minibatch, yielding one additional (constant) feature map.
    # we have foundbest to insert it towards the end
    #standard_deviations_across_minibiatch = (tf.reduce_mean(tf.square(X), axis=0) - tf.square(tf.reduce_mean(X, axis=0)))

    epsilon = 1e-6
    #epsilon = 1e-8
    #epsilon = 0
    #standard_deviations_across_minibiatch = tf.sqrt(tf.reduce_mean(tf.square(X), axis=0) - tf.square(tf.reduce_mean(X, axis=0)) + epsilon)
    standard_deviations_across_minibiatch = (tf.reduce_mean(tf.square(X), axis=0) - tf.square(tf.reduce_mean(X, axis=0)))
    #return standard_deviations_across_minibiatch
    mean_deviation = tf.reduce_mean(standard_deviations_across_minibiatch)

    #d = tf.sqrt(tf.reduce_mean(tf.square(X)) - tf.square(tf.reduce_mean(X)))
    d = mean_deviation

    return tf.pad(X, paddings=[[0, 0], [0, 0], [0, 0], [0, 1]], mode='CONSTANT', constant_values=d)
    #return tf.pad(X, paddings=[[0, 0], [0, 0], [0, 0], [0, 1]], mode='CONSTANT', constant_values=0)
    #return tf.pad(X, paddings=[[0, 0], [0, 0], [0, 0], [0, 1]], mode='CONSTANT', constant_values=mean_deviation)


def upsample_2D_2X(X):
    upsample_layer = tf.keras.layers.UpSampling2D(size=(2, 2))
    return upsample_layer.apply(X)
    #return upsample_layer

def downsample_2D_2X(X):
    return tf.layers.average_pooling2d(X, pool_size=(2, 2), strides=2)

def create_input_layer():
    return tf.layers.Input(shape=(1, 1, latent_vector_size,), dtype=tf_float_type)

def L2(a, b):
    return tf.reduce_mean(tf.square(a - b))
