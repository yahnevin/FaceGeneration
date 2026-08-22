from generative_adversarial_network import *
from custom_layers import *
from common_utils import *
from optimizing_utils import *

def create_loss_function(use_wasserstein_metric):
    #метрика Васерштейна - расстояние между двумя распределениями
    o = Object()
    g = Generator(generator_name='generator')
    o.discriminator_with_generator_as_input_for_layer = []
    o.discriminator_with_real_images_as_input_for_layer = []
    o.generator_loss = []
    o.discriminator_loss = []
    o.generator_result = []
    o.generate_additional_params_for_discriminator_loss_function = []
    o.discriminator_scope_name = []
    o.real_rgb_images_input = []
    o.generator_result = []
    o.generator_trainable_variables = []
    o.discriminator_trainable_variables = []

    o.generator_result_mixed = []
    o.alpha_placeholders = []
    o.optimizer_generator_own = []
    o.optimizer_discriminator_own = []

    if use_wasserstein_metric:
        o.mixing_factors = []
        o.mixed_images = []
        o.discriminator_with_mixed_images = []
        o.result_for_mixed_images = []

    exclude = False
    #exclude = True
    #analyzying_layer_number = 1
    prev_generator_trainable_variables = []
    prev_discriminator_trainable_variables = []
    for i in range(len(g.rgb_layer_results)):
    #for i in [0]:
        analyzying_layer_number = i + 1
        print('analyzying_layer_number {}'.format(analyzying_layer_number))
        generator_trainable_variables = [v for v in g.get_trainable_variables_for_network(analyzying_layer_number) if v not in prev_generator_trainable_variables] if exclude else g.get_trainable_variables_for_network(analyzying_layer_number)
        #generator_trainable_variables = [v for v in g.get_trainable_variables_for_network(analyzying_layer_number) if v not in prev_generator_trainable_variables]
        prev_generator_trainable_variables += generator_trainable_variables
        o.generator_trainable_variables.append(generator_trainable_variables)

        #discriminator_scope_name = get_discriminator_scope_name(analyzying_layer_number, 'discriminator')
        discriminator_scope_name = 'discriminator'
        o.discriminator_scope_name.append(discriminator_scope_name)
        image_side = 4 << i
        real_rgb_images_input = tf.layers.Input(shape=(image_side, image_side, 3,), dtype=tf_float_type)
        o.real_rgb_images_input.append(real_rgb_images_input)
        generator_result = g.rgb_layer_results[analyzying_layer_number - 1]
        o.generator_result.append(generator_result)

        alpha = None
        prev_discr = None
        if analyzying_layer_number > 1:
            #o.generator_result_mixed
            #alpha = tf.placeholder(dtype=tf_float_type, shape=(1,))
            alpha = tf.placeholder(dtype=tf_float_type, shape=())
            #alpha = 0
            o.alpha_placeholders.append(alpha)
            with tf.variable_scope(g.generator_scope_name, reuse=True):
                #upsampled = upsample_2D_2X(g.layer_results[analyzying_layer_number - 1 - 1])
                #converted = g.convert_to_rgb[analyzying_layer_number - 1 - 1](upsampled, analyzying_layer_number - 1)
                o.generator_result_mixed.append(
                    (1 - alpha) * g.convert_to_rgb[analyzying_layer_number - 1 - 1](upsample_2D_2X(g.layer_results[analyzying_layer_number - 1 - 1]), analyzying_layer_number - 1) +
                    alpha*g.rgb_layer_results[analyzying_layer_number - 1]
                )

                #discriminator_with_generator_as_input_for_layer
                #o.generator_result_mixed.append(generator_result)
            trap = 10
            prev_discr = o.discriminator_with_real_images_as_input_for_layer[-1]
            #g.convert_to_rgb[analyzying_layer_number - 1] =
            #pass
        else:
            o.generator_result_mixed.append(generator_result)
            o.alpha_placeholders.append(None)
        #'''
        #o.generator_result_mixed.append(generator_result)
        #o.alpha_placeholders.append(None)

        # real_rgb_images_input = tf.layers.Input(shape=g.input_layer.shape, dtype=tf_float_type)
        # mixing_factors = None #rnd.uniform((real_images_in.shape[0], 1, 1, 1), dtype='float32')
        # mixed_images_out = real_rgb_images_input * (1 - mixing_factors) + fake_images_out * mixing_factors

        mixing_factors = None
        mixed_images = None
        if use_wasserstein_metric:
            mixing_factors = tf.placeholder(dtype=tf_float_type,
                                              shape=((get_dimensions(real_rgb_images_input.shape)[0], 1, 1, 1)),
                                              name='mixing_factors')
            mixed_images = real_rgb_images_input * (1 - mixing_factors) + o.generator_result_mixed[-1] * mixing_factors
            o.mixing_factors.append(mixing_factors)
            o.mixed_images.append(mixed_images)

        discriminator_with_generator_as_input = None
        discriminator_with_real_images_as_input = None
        #with tf.variable_scope(discriminator_scope_name) as discriminator_scope:
        with tf.variable_scope(discriminator_scope_name, reuse=tf.AUTO_REUSE) as discriminator_scope:
            # discriminator - для каждого из входных изображений в наборе
            #   возвращает положительное значение, если изображение является оригинальным (не отличим от данных из выборки)
            # 0 - не принадлежит, 1 - принадлежит
            #discriminator_scope.reuse_variables()
            #discriminator_with_generator_as_input = Discrimantor(o.generator_result_mixed[-1], analyzying_layer_number,
            #                                                     is_reusing_stage=False)
            discriminator_with_generator_as_input = Discriminator(o.generator_result_mixed[-1], analyzying_layer_number, alpha, prev_discr)
            o.discriminator_with_generator_as_input_for_layer.append(discriminator_with_generator_as_input)
            #discriminator_trainable_variables = [v for v in discriminator_with_generator_as_input.get_trainable_variables_for_network(discriminator_scope_name) if v not in prev_discriminator_trainable_variables]
            discriminator_trainable_variables = [v for v in discriminator_with_generator_as_input.get_trainable_variables_for_network(discriminator_scope_name) if v not in prev_discriminator_trainable_variables] if exclude else discriminator_with_generator_as_input.get_trainable_variables_for_network(discriminator_scope_name)
            #if True and analyzying_layer_number > 1:
            #    discriminator_trainable_variables += [v for v in o.discriminator_trainable_variables[-1] if v not in discriminator_trainable_variables]

            o.discriminator_trainable_variables.append(discriminator_trainable_variables)
            prev_discriminator_trainable_variables += discriminator_trainable_variables

            #discriminator_scope.reuse_variables()
            #discriminator_with_real_images_as_input = Discrimantor(real_rgb_images_input, analyzying_layer_number,
            #                                                       is_reusing_stage=True)
            discriminator_with_real_images_as_input = Discriminator(real_rgb_images_input, analyzying_layer_number, alpha, prev_discr)
            o.discriminator_with_real_images_as_input_for_layer.append(discriminator_with_real_images_as_input)
            
            if use_wasserstein_metric:
                #discriminator_scope.reuse_variables()
                discriminator_with_mixed_images = Discriminator(mixed_images, analyzying_layer_number, is_reusing_stage=True, alpha=alpha, prev_discr=prev_discr)
                o.discriminator_with_mixed_images.append(discriminator_with_mixed_images)

        if use_wasserstein_metric:
            result_for_mixed_images = discriminator_with_mixed_images.final_result
            o.result_for_mixed_images.append(result_for_mixed_images)
            # mixed_gradients = tf.gradients(ys=mixed_scores_out, xs=mixing_factors)

            #             df              df            dx              df     (  d(a*(1 - x) + b*x) )
            # grad = ------------------ = ----- * ------------------- = ---- / ( ------------------- )
            #       d(a*(1 - x) + b*x)    dx    d(a*(1 - x) + b*x)      dx     (         dx          )
            #
            #                 df/dx                     df/dx
            # grad = ----------------------- = -----------------------
            #        d(a*(1 - x) + b*x)/dx             -a + b

            # tf.reduce_sum(mixed_scores_out)
            a = real_rgb_images_input
            b = o.generator_result_mixed[-1]
            mixed_gradients = tf.gradients(ys=tf.reduce_sum(result_for_mixed_images), xs=mixing_factors) / (-a + b)

            epsilon = 1e-8
            #mixed_norms = tf.sqrt(tf.reduce_sum(tf.square(mixed_gradients), axis=(0, 2, 3, 4)))
            mixed_norms = tf.sqrt(tf.reduce_sum(tf.square(mixed_gradients), axis=(0, 2, 3, 4)) + epsilon)

            generator_loss = -tf.reduce_mean(discriminator_with_generator_as_input.final_result)
            discriminator_loss = (tf.reduce_mean(discriminator_with_generator_as_input.final_result) - tf.reduce_mean(
                discriminator_with_real_images_as_input.final_result)) \
                     + tf.reduce_mean(tf.square(mixed_norms - iwass_target)) * iwass_lambda / (iwass_target ** 2)


            discriminator_loss += L2(discriminator_with_real_images_as_input.final_result, 0) * iwass_epsilon
            o.generator_loss.append(generator_loss)
            o.discriminator_loss.append(discriminator_loss)
        else:
            #loss functions with L2 metric (square distance)
            L2_fake_weight = 0.1
            #L2_fake_weight = 0.001
            #0 - принадлежит
            #модуль > 0 - не принадлжеит (например, 1 - не принадлежит)
            #проверка принадлежности происходит по модулю
            #generator_loss = tf.reduce_mean(tf.square(discriminator_with_generator_as_input.final_result))
            generator_loss = tf.reduce_mean(tf.square(discriminator_with_generator_as_input.final_result))

            discriminator_loss = tf.reduce_mean(tf.square(discriminator_with_real_images_as_input.final_result)) + \
                tf.reduce_mean(tf.square(1 - discriminator_with_generator_as_input.final_result))*L2_fake_weight

            #---------------------------------------
            alpha = 0.2
            smooth_factor = 0.1

            d_model_real, d_logits_real = discriminator_with_real_images_as_input.final_result, \
                                          discriminator_with_real_images_as_input.logits

            d_model_fake, d_logits_fake = discriminator_with_generator_as_input.final_result, \
                                          discriminator_with_generator_as_input.logits

            d_loss_real = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(logits=d_logits_real,
                                                        labels=tf.ones_like(d_model_real) * (1 - smooth_factor)))

            d_loss_fake = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(logits=d_logits_fake, labels=tf.zeros_like(d_model_fake)))

            g_loss = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(logits=d_logits_fake, labels=tf.ones_like(d_model_fake)))

            generator_loss = g_loss
            discriminator_loss = d_loss_real + d_loss_fake


            o.generator_loss.append(generator_loss)
            o.discriminator_loss.append(discriminator_loss)


        if use_wasserstein_metric:
            o.generate_additional_params_for_discriminator_loss_function.append(lambda batch_size: {mixing_factors : np.random.uniform(-1, 1, [batch_size, 1, 1, 1])})
        else:
            o.generate_additional_params_for_discriminator_loss_function.append(lambda batch_size: {})
        # ---------------------------------------------------


    for i in reversed(range(len(g.rgb_layer_results))):
        analyzying_layer_number = i + 1
        generator_trainable_variables = [v for v in g.get_trainable_variables_for_network(analyzying_layer_number) if v not in prev_generator_trainable_variables] if exclude else g.get_trainable_variables_for_network(analyzying_layer_number)
        prev_generator_trainable_variables += generator_trainable_variables

        if analyzying_layer_number > 1:
            o.generator_trainable_variables[i] += [v for v in o.generator_trainable_variables[i - 1] if v not in o.generator_trainable_variables[i]]
            o.discriminator_trainable_variables[i] += [v for v in o.discriminator_trainable_variables[i - 1] if v not in o.discriminator_trainable_variables[i]]

    """
    batch_size = 64
    z_dim = 100
    learning_rate = 0.00025
    beta1 = 0.45
    
    Make sure the loss of the generator is lower than the loss of the discriminator or close to 0.

    """
    

    adam_alpha = 0.001
    # adam_alpha = 0.01
    # adam_alpha = 0.0001
    adam_beta_1 = 0
    adam_beta_2 = 0.99
    adam_epsilon = 1e-8
    
    adam_alpha = 0.00025
    #adam_beta_1 = 0.45
    adam_beta_2 = 0.999
    
    

    for i in range(len(g.rgb_layer_results)):
    #for i in [0]:
        layer_number = i + 1

        optimizer_generator_own = AdamEqualizedLearningRate(learning_rate=adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2, epsilon=adam_epsilon,
                                                            minimized_function=o.generator_loss[i],
                                                            var_list=o.generator_trainable_variables[i]
                                                            #var_list=vars
                                                            ,
                                                            name='optimizer_generator_own_{}'.format(layer_number ))

        optimizer_discriminator_own = AdamEqualizedLearningRate(learning_rate=adam_alpha, beta1=adam_beta_1, beta2=adam_beta_2, epsilon=adam_epsilon,
                                                                minimized_function=o.discriminator_loss[i], var_list=o.discriminator_trainable_variables[i],
                                                                name='optimizer_discriminator_own_{}'.format(layer_number))

        o.optimizer_generator_own.append(optimizer_generator_own)
        o.optimizer_discriminator_own.append(optimizer_discriminator_own)


    o.g = g
    o.generator = g
    return o



'''
def model_loss(input_real, input_z, out_channel_dim, alpha=0.2, smooth_factor=0.1):
    """
    Get the loss for the discriminator and generator
    :param input_real: Images from the real dataset
    :param input_z: Z input
    :param out_channel_dim: The number of channels in the output image
    :return: A tuple of (discriminator loss, generator loss)
    """
    # TODO: Implement Function
    d_model_real, d_logits_real = discriminator(input_real, alpha=alpha)

    d_loss_real = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(logits=d_logits_real,
                                                labels=tf.ones_like(d_model_real) * (1 - smooth_factor)))

    input_fake = generator(input_z, out_channel_dim, alpha=alpha)
    d_model_fake, d_logits_fake = discriminator(input_fake, reuse=True, alpha=alpha)

    d_loss_fake = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(logits=d_logits_fake, labels=tf.zeros_like(d_model_fake)))

    g_loss = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(logits=d_logits_fake, labels=tf.ones_like(d_model_fake)))

    return d_loss_real + d_loss_fake, g_loss
'''
