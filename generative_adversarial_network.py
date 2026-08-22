from custom_layers import *
from initialization import *
from settings import *
import tensorflow as tf
import numpy as np


class Generator(object):
    def __init__(self, generator_name):
        self.generator_scope_name = generator_name + '_scope'
        with tf.variable_scope(self.generator_scope_name):
            #в соответствии с Table 2 на странице 13 (из статьи karras2017gan-paper.pdf)
            self.input_layer = create_input_layer()
            input_layer_padded_to_first_convolution = tf.pad(self.input_layer, paddings=[[0, 0], [3, 3], [3, 3], [0, 0]], mode='CONSTANT', constant_values=0)
            after_first_convolution = convolution_layer_with_scaled_weights(
                inputs=input_layer_padded_to_first_convolution,
                filters=num_channels_per_layer[0][1], kernel_size=4, padding='valid',
                activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(1, 1)
            )
            first_layer_convolution_result = convolution_layer_with_scaled_weights(
                inputs=apply_pixel_normalization(after_first_convolution),
                filters=num_channels_per_layer[0][1], kernel_size=3, padding='same',
                activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(1, 2)
            )
            #"we perform pixelwise normalization of the feature vectors after each Conv 3 × 3 in the generator"
            first_layer_result = apply_pixel_normalization((first_layer_convolution_result))

            self.layer_results = [first_layer_result]
            for i in range(1, len(num_channels_per_layer)):
                upsampled = upsample_2D_2X(self.layer_results[-1])
                first_stage_result = apply_pixel_normalization(convolution_layer_with_scaled_weights(
                    inputs=upsampled, filters=num_channels_per_layer[i][1], kernel_size=3, padding='same',
                    activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(i + 1, 1))
                )
                layer_result = apply_pixel_normalization(convolution_layer_with_scaled_weights(
                    inputs=first_stage_result, filters=num_channels_per_layer[i][1], kernel_size=3, padding='same',
                    activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(i + 1, 2))
                )
                self.layer_results.append(layer_result)

            self.rgb_layer_results = []
            self.convert_to_rgb = []

            for i, layer_result in enumerate(self.layer_results):
                #linear activation function: f(x) = x
                self.convert_to_rgb.append(lambda layer, layer_number: convolution_layer_with_scaled_weights(
                    inputs=layer, filters=3, kernel_size=1, padding='same',
                    activation=tf.tanh, use_bias=True, name=self.get_final_result_in_rgb_params_name(layer_number)
                    #activation=None, use_bias=True, name=self.get_final_result_in_rgb_params_name(layer_number)
                ))
                self.rgb_layer_results.append(self.convert_to_rgb[-1](layer_result, i + 1))
                #self.rgb_layer_results.append(convolution_layer_with_scaled_weights(
                #    inputs=layer_result, filters=3, kernel_size=1, padding='same',
                #    activation=None, use_bias=True, name=self.get_final_result_in_rgb_params_name(i + 1)
                #))

    def get_layer_params_name(self, layer_number, stage_number):
        return 'G_layer_{}_stage_{}'.format(layer_number, stage_number)

    def get_final_result_in_rgb_params_name(self, layer_number):
        return 'G_final_result_in_rbg_layer_{}'.format(layer_number)

    def get_trainable_variables_for_network(self, final_rgb_layer_number):
        generator_variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=self.generator_scope_name)
        def get_key(substring):
            return '/{}/'.format(substring)

        search_patterns = []
        for i in range(1, final_rgb_layer_number + 1):
        #for i in [final_rgb_layer_number]:
            search_patterns.append(self.get_layer_params_name(i, 1))
            search_patterns.append(self.get_layer_params_name(i, 2))

        search_patterns.append(self.get_final_result_in_rgb_params_name(final_rgb_layer_number))
        search_patterns = [get_key(k) for k in search_patterns]
        return [v for v in generator_variables if any([key for key in search_patterns if key in v.name])]


def get_discriminator_scope_name(source_generator_layer_number, discriminator_name):
    return '{}_for_layer_{}_scope'.format(discriminator_name, source_generator_layer_number)


# discriminator - для каждого из входных изображений в наборе
#   возвращает положительное значение, если изображение является оригинальным (не отличим от данных из выборки)
class Discriminator(object):
    def __init__(self, layer_with_rgb_image, source_generator_layer_number, alpha=None, prev_discr=None):
        #self.final_result = tf.reduce_mean(layer_with_rgb_image)
        #return
        self.source_generator_layer_number = source_generator_layer_number

        layer_index = source_generator_layer_number - 1
        converted_input = convolution_layer_with_scaled_weights(
            inputs=layer_with_rgb_image, filters=num_channels_per_layer[layer_index][1], kernel_size=1, padding='same',
            activation=activation, use_bias=True, name=self.get_layer_params_name(layer_index + 1, 0)
        )
        next_layer_input = converted_input
        self.layer_results = []
        is_after_first = True
        for i in reversed(range(1, layer_index + 1)):
            first_stage_result = convolution_layer_with_scaled_weights(
                inputs=next_layer_input, filters=num_channels_per_layer[i][1], kernel_size=3, padding='same',
                activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(i + 1, 1)
            )
            second_stage_result = convolution_layer_with_scaled_weights(
                inputs=first_stage_result, filters=num_channels_per_layer[i - 1][1], kernel_size=3, padding='same',
                activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(i + 1, 2)
            )

            downsampled = downsample_2D_2X(second_stage_result)
            if alpha is not None and is_after_first: # and layer_index == 2:
                converted_input_prev = convolution_layer_with_scaled_weights(
                    inputs=downsample_2D_2X(layer_with_rgb_image), filters=num_channels_per_layer[layer_index - 1][1], kernel_size=1, padding='same',
                    activation=activation, use_bias=True, name=prev_discr.get_layer_params_name(layer_index + 1 - 1, 0)
                )

                combined = (1 - alpha) * converted_input_prev + alpha*downsampled

                self.layer_results.append(combined)
                next_layer_input = combined
            else:
                #downsample_2D_2X()

                self.layer_results.append(downsampled)
                next_layer_input = downsampled

            is_after_first = False


        after_minibatch_stddev_with_new_feature = apply_minibatch_stddev(next_layer_input)
        last_layer_stage_1 = convolution_layer_with_scaled_weights(
            inputs=after_minibatch_stddev_with_new_feature, filters=num_channels_per_layer[0][1], kernel_size=3, padding='same',
            activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(1, 1)
        )
        last_layer_stage_2 = convolution_layer_with_scaled_weights(
            inputs=last_layer_stage_1, filters=num_channels_per_layer[0][1], kernel_size=4, padding='valid',
            activation=activation, use_bias=use_bias_flag, name=self.get_layer_params_name(1, 2)
        )

        dense_scaled = dense_layer_with_scaled_weights(last_layer_stage_2, units=1, 
                                                       activation=None,
                                                       #activation=tf.sigmoid,
                                                       name='final_D_output',
                                                       use_bias=True)
        #self.final_result = dense_scaled
        self.logits = dense_scaled
        self.final_result = tf.sigmoid(dense_scaled)
        self.source_generator_layer_number = source_generator_layer_number

    def get_layer_params_name(self, discriminator_layer_number, stage_number):
        return 'D_for_layer_{}_stage_{}'.format(discriminator_layer_number, stage_number)

    def get_trainable_variables_for_network(self, discriminator_scope_name):
        return [v for v in tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=discriminator_scope_name)
                if 'stage_0' not in v.name or 'layer_{}_stage_0'.format(self.source_generator_layer_number) in v.name]


