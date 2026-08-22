#!/bin/python3
from generative_adversarial_network import *
from custom_layers import *
from input_utils import *
from initialization import *
from tensor_utils import *
from settings import *
from common_utils import *
from optimizing_utils import *
from loss_functions import *
from sampling_utils import *

import tensorflow as tf
import numpy as np
import os
import sys
import math
import matplotlib.pyplot as pyplot
from timeit import default_timer as timer
import cv2


np.random.seed(2017)
tf.set_random_seed(2017)

#o = create_loss_function(use_wasserstein_metric=True)
o = create_loss_function(use_wasserstein_metric=False)

np.random.seed(2017)
#We train the networks using Adam (Kingma & Ba, 2015) with alpha = 0.001, beta_1 = 0, beta_2 = 0.99, and epsilon = 10^-8.
adam_alpha = 0.001
#adam_alpha = 0.01
#adam_alpha = 0.0001
adam_beta_1 = 0
adam_beta_2 = 0.99
adam_epsilon = 1e-8

#We use a minibatch size 16 for resolutions 4^2 - 128^2 and gradually then decrease the size according to 256^2 -> 14, 512^2 -> 6, and 1024^2 -> 3 to avoid exceeding the available memory budget.
#batch_size = 128
#batch_size = 16

image_reader = ImagesDataManager()

ensure_directory(generated_data_root)
scores_root = os.path.join(generated_data_root, 'scores')
ensure_directory(scores_root)
input_latent_vectors = None
input_train_images = None
log_results = []

random_source_initial_values = np.random.RandomState(seed=2017)
random_source_latent_vectors = np.random.RandomState(seed=2017+2018)
random_source_minibatch_selection = np.random.RandomState(seed=2017+2018+100)
random_source_visualization_seed = 2017+2018+200
random_source_visualization = np.random.RandomState(seed=random_source_visualization_seed)

#z = tf.get_variable('z', shape=(), dtype=tf_float_type, initializer=tf.constant_initializer())

def generate_latent_vectors(batch_size, o, random_state):
    return get_random_samples_from_hypersphere(batch_size, o.g.input_layer.shape, random_state=random_state)

def make_visualized_output(session, o, generator, image_side, output_layer_index, random_state, alpha_placeholders,
                           discrminator):
    target_resolution = np.array([128, 128 * 2, 3])
    #target_resolution = np.array([128*2, 128*4, 3])
    results_per_side = np.floor(target_resolution[:2] / image_side).astype(np.int)
    num_images = results_per_side[0]*results_per_side[1]
    input_latent_vectors = generate_latent_vectors(num_images, o, random_state=random_state)
    #[generated, d_values] = session.run(o.generator_result_mixed[output_layer_index], feed_dict=dict([(o.g.input_layer, input_latent_vectors)] + alpha_placeholders))
    #[generated, d_values] = session.run([o.generator_result_mixed[output_layer_index], discrminator.final_result], feed_dict=dict([(o.g.input_layer, input_latent_vectors)] + alpha_placeholders))
    [generated, d_values] = session.run([o.generator_result_mixed[output_layer_index], discrminator.logits], feed_dict=dict([(o.g.input_layer, input_latent_vectors)] + alpha_placeholders))

    visualized = np.zeros(shape=target_resolution, dtype=np_float_type)
    min_score, max_score = np.min(d_values), np.max(d_values)
    print('scores_range {} {}'.format(min_score, max_score))
    end_score = 5
    start_score = -end_score

    start_score = min_score
    end_score = max_score
    visualized_scores = np.zeros(shape=target_resolution, dtype=np_float_type)
    for y in range(results_per_side[0]):
        for x in range(results_per_side[1]):
            image_index = y*results_per_side[1] + x
            visualized[y*image_side:(y+1)*image_side, x*image_side:(x+1)*image_side, :] = generated[image_index, :, :, :]
            visualized_scores[y*image_side:(y+1)*image_side, x*image_side:(x+1)*image_side, :] = (d_values[image_index, :, :, :] - start_score)/(end_score - start_score)*255.0
  
    #visualized
    converted = np.clip(np.round((visualized + 1)/2.0 * 255), 0, 255).astype(np.uint8)
    converted_scores = np.clip(np.round(visualized_scores), 0, 255).astype(np.uint8)

    scale_factor = 3
    #converted = cv2.resize(converted, (target_resolution[1]*scale_factor, target_resolution[0]*scale_factor), interpolation=cv2.INTER_NEAREST)
    converted = cv2.resize(converted, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_NEAREST)
    converted_scores = cv2.resize(converted_scores, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_NEAREST)
    #----------------------------------------------------------
    #print("mean {}; mean2 {}; std {}".format(np.mean(samples), math.sqrt(np.mean(np.square(samples))),
    mean_result = np.mean(generated)
    std_result = np.std(generated)
    return converted, mean_result, std_result, converted_scores

def process_training(session):
    """
    optimizer = tf.train.AdamOptimizer(adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2, epsilon=adam_epsilon)
    step = optimizer.minimize(loss=z, var_list=[z])
    res = session.run([step])
    sys.exit(0)
    optimizer_generator_own = AdamEqualizedLearningRate(learning_rate=adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2,
                                                        epsilon=adam_epsilon,
                                                        minimized_function=z,
                                                        # var_list=o.generator_trainable_variables[training_layer_index]
                                                        var_list=vars
                                                        ,
                                                        name='optimizer_generator_own_{}'.format(training_layer_number))
    sys.exit(0)
    """
    layer_numbers = list(range(1, len(o.g.rgb_layer_results) + 1))
    for training_layer_number in layer_numbers:
    #for training_layer_number in [1]:
        layer_index = training_layer_number - 1
        g_initial_values = initialize_trainable_variables(o.generator_trainable_variables[layer_index], session, random_state=random_source_initial_values)
        #у двух дискриминаторов (discriminator_with_generator_as_input, discriminator_with_real_images_as_input) одни и те же параметры
        d_initial_values = initialize_trainable_variables(o.discriminator_trainable_variables[layer_index], session, sigma=1, random_state=random_source_initial_values) #sigma=0.1)
        layer_index = None

    start = timer()
    #for iteration in range(1000):
    additional_params_for_discriminator_loss_function = {}

    #num_iterations = [500, 6000, 40 * 1000, 40 * 1000]
    #num_iterations = [7000+2, 7000+2, 7000+2, 7000+2]
    #num_iterations = [40*1000]*4
    
    print('batch size {}'.format(batch_size))
    #for training_layer_number in layer_numbers:
    #for training_layer_number in [1, 2]:
    for training_layer_number in [3]:
    #for training_layer_number in [2]:
    #for training_layer_number in [1]:
    #for training_layer_number in [4]:
        training_layer_index = training_layer_number - 1
        image_side = 4 << training_layer_index
        image_reader.set_zoom(image_side)
        #vars = [o.generator_trainable_variables[training_layer_index][0]]
        #vars = [z]
        """
        optimizer_generator_own = AdamEqualizedLearningRate(learning_rate=adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2, epsilon=adam_epsilon,
                                                            minimized_function=z,
                                                            var_list=o.generator_trainable_variables[training_layer_index]
                                                            #var_list=vars
                                                            ,
                                                            name='optimizer_generator_own_{}'.format(training_layer_number))

        optimizer_discriminator_own = AdamEqualizedLearningRate(learning_rate=adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2, epsilon=adam_epsilon,
                                                                minimized_function=o.discriminator_loss[training_layer_index], var_list=o.discriminator_trainable_variables[training_layer_index],
                                                                name='optimizer_discriminator_own_{}'.format(training_layer_number))

        """
        for iteration in range(num_iterations[training_layer_index]):
            input_latent_vectors = generate_latent_vectors(batch_size, o, random_state=random_source_minibatch_selection)
            input_train_images = image_reader.select_randomly_from_real_images(batch_size, random_state=random_source_minibatch_selection)
            additional_params_for_discriminator_loss_function = o.generate_additional_params_for_discriminator_loss_function[training_layer_index](batch_size)

            #первая половина итерация для плавного перехода к новому слою, вторая - уже для полноценной тренировки с добавленным слоем
            alpha_value = min(max(iteration*1.0 / (num_iterations[training_layer_index] // 2), 0), 1)
            #alpha_value = 0
            alpha_value = 1
            alpha_placeholders = [(o.alpha_placeholders[training_layer_number - 1], alpha_value)] if training_layer_number > 1 else []
            placeholder_values_for_generator = dict(list({
                o.g.input_layer: input_latent_vectors,
            }.items()) + alpha_placeholders)
            placeholder_values_for_discriminator = dict(list({
                o.g.input_layer: input_latent_vectors,
                o.real_rgb_images_input[training_layer_index]: input_train_images,
            }.items()) + alpha_placeholders + list(additional_params_for_discriminator_loss_function.items()))

            common_placeholder_values = dict(list(placeholder_values_for_generator.items()) + list(placeholder_values_for_discriminator.items()))

            res = session.run([
                    o.generator_loss[training_layer_index],
                    o.discriminator_loss[training_layer_index],
                    #o.discriminator_with_generator_as_input_for_layer[training_layer_index].final_result,
                    #o.discriminator_with_real_images_as_input_for_layer[training_layer_index].final_result,
                    #o.generator_result[training_layer_index], #step_discriminator,step_generator, step_generator, step_discriminator
                ], feed_dict=common_placeholder_values)

            #res_2 = session.run([vars])

            o.optimizer_discriminator_own[training_layer_index].make_step(session, feed_dict=placeholder_values_for_discriminator, common_placeholders=common_placeholder_values)
            o.optimizer_generator_own[training_layer_index].make_step(session, feed_dict=placeholder_values_for_generator, common_placeholders=common_placeholder_values)
            #optimizer_generator_own.make_step(session, feed_dict={})

            if iteration % 25 == 0:
            #if iteration % 5 == 0:
            #if iteration % 50 == 0:
                #generated_image = res[4][0, :, :, :]
                #converted = np.clip(np.round((generated_image + 1)/2.0 * 255), 0, 255).astype(np.uint8)
                #destination_path = os.path.join(generated_data_root, 'out_iter_{}_{}.png'.format(training_layer_number, str(iteration).zfill(4)))

                name = 'out_iter_{}_{}_2.png'.format(training_layer_number, str(iteration).zfill(4))
                destination_path = os.path.join(generated_data_root, name)
                name_scores = name[:-4] + '_scores.png'
                #destination_path_scores = destination_path[:-4] + '_scores.png'
                random_source_visualization.seed(random_source_visualization_seed)
                visualized, mean_result, std_result, visualized_scores = make_visualized_output(session, o, o.g, image_side, training_layer_index, random_source_visualization, alpha_placeholders, o.discriminator_with_generator_as_input_for_layer[training_layer_index])
                cv2.imwrite(destination_path, visualized)
                cv2.imwrite(os.path.join(generated_data_root, name_scores), visualized_scores)
                cv2.imwrite(os.path.join(scores_root, name_scores), visualized_scores)

                end = timer()
                per_iter = (end - start)*1.0/iteration if iteration > 0 else 0
                log_params = [training_layer_number, iteration, res[0], res[1], mean_result, std_result, per_iter]
                log_results.append(log_params)
                print("layer {};\titeartion: {};\tloss G: {};\tloss D: {};\tmean_g {};\tstd_g {};\tper iter: {};".format(*log_params))
            else:
                end = timer()
                per_iter = (end - start)*1.0/iteration if iteration > 0 else 0
                log_params = [training_layer_number, iteration, res[0], res[1], per_iter]
                log_results.append(log_params)
                print("layer {};\titeartion: {};\tloss G: {};\tloss D: {};\tper iter: {};".format(*log_params))

            if True and iteration % 50 == 0 and iteration > 0:
                pyplot.clf()
                pyplot.subplot(211)
                pyplot.plot([r[2] for r in log_results])
                #pyplot.ylim([0, 1])
                pyplot.subplot(212)
                pyplot.plot([r[3] for r in log_results])
                pyplot.savefig('example_plots.png', figsize=(40, 30), dpi=300)
                #pyplot.show(block=False)
                #pyplot.pause(0.1)


with tf.Session(config=session_config) as session:
    #init_1 = tf.initialize_all_variables()
    #session.run(init_1)

    init = tf.global_variables_initializer()
    #tf.initialize_all_variables().run
    session.run(init)
    try:
        process_training(session)
    except KeyboardInterrupt as e:
        print('Interrupted by user. Exit.')


