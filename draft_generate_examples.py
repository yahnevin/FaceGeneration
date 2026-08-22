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
#o = create_loss_function(use_wasserstein_metric=False)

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

generated_data_root = os.path.join('..', 'input_examples')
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

def make_visualized_output(image_side, random_state):

    #target_resolution = np.array([128, 128 * 2, 3])
    #target_resolution = np.array([128, 128, 3])
    target_resolution = np.array([128*2, 128*4, 3])
    results_per_side = np.floor(target_resolution[:2] / image_side).astype(np.int)
    num_images = results_per_side[0]*results_per_side[1]
    input_train_images = image_reader.select_randomly_from_real_images(num_images, random_state=random_state)

    generated = input_train_images
    visualized = np.zeros(shape=target_resolution, dtype=np_float_type)
    for y in range(results_per_side[0]):
        for x in range(results_per_side[1]):
            image_index = y*results_per_side[1] + x
            visualized[y*image_side:(y+1)*image_side, x*image_side:(x+1)*image_side, :] = generated[image_index][:, :, :]

  
    #visualized
    converted = np.clip(np.round((visualized + 1)/2.0 * 255), 0, 255).astype(np.uint8)

    scale_factor = 3
    #converted = cv2.resize(converted, (target_resolution[1]*scale_factor, target_resolution[0]*scale_factor), interpolation=cv2.INTER_NEAREST)
    #converted = cv2.resize(converted, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_NEAREST)
    mean_result = np.mean(generated)
    std_result = np.std(generated)
    return converted, mean_result, std_result


def process_training():
    #layer_numbers = list(range(1, len(o.g.rgb_layer_results) + 1))
    layer_numbers = list(range(1, 4))
    start = timer()
    #for iteration in range(1000):
    additional_params_for_discriminator_loss_function = {}

    #num_iterations = [500, 6000, 40 * 1000, 40 * 1000]
    #num_iterations = [7000+2, 7000+2, 7000+2, 7000+2]
    #num_iterations = [40*1000]*4
    
    print('batch size {}'.format(batch_size))
    #for training_layer_number in layer_numbers:
    for training_layer_number in [1, 2, 3, 4]:
    #for training_layer_number in range(1,):
    #for training_layer_number in [3]:
    #for training_layer_number in [2]:
    #for training_layer_number in [1]:
    #for training_layer_number in [4]:
        training_layer_index = training_layer_number - 1
        image_side = 4 << training_layer_index
        image_reader.set_zoom(image_side)

        for iteration in range(1):

            #generated_image = res[4][0, :, :, :]
            #converted = np.clip(np.round((generated_image + 1)/2.0 * 255), 0, 255).astype(np.uint8)
            #destination_path = os.path.join(generated_data_root, 'out_iter_{}_{}.png'.format(training_layer_number, str(iteration).zfill(4)))

            name = 'out_iter_{}_{}_2.png'.format(training_layer_number, str(iteration).zfill(4))
            destination_path = os.path.join(generated_data_root, name)
            name_scores = name[:-4] + '_scores.png'
            #destination_path_scores = destination_path[:-4] + '_scores.png'
            random_source_visualization.seed(random_source_visualization_seed)
            visualized, mean_result, std_result = make_visualized_output(image_side, random_source_visualization)
            cv2.imwrite(destination_path, visualized)
            #cv2.imwrite(os.path.join(generated_data_root, name_scores), visualized_scores)
            #cv2.imwrite(os.path.join(scores_root, name_scores), visualized_scores)

            print('mean {}; std {}'.format(mean_result, std_result))
            #end = timer()
            #per_iter = (end - start)*1.0/iteration if iteration > 0 else 0
            #log_params = [training_layer_number, iteration, res[0], res[1], mean_result, std_result, per_iter]
            #log_results.append(log_params)
            #print("layer {};\titeartion: {};\tloss G: {};\tloss D: {};\tmean_g {};\tstd_g {};\tper iter: {};".format(*log_params))


process_training()
"""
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


"""