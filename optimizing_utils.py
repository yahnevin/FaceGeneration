from settings import *
import tensorflow as tf
import numpy as np
import math
from tensor_utils import *
import sys


class AdamEqualizedLearningRate:
    def __init__(self, learning_rate, beta1, beta2, epsilon, minimized_function, var_list, name):
        self.adam = tf.train.AdamOptimizer(learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
            #name=name
        )
        
        self.adam_step = self.adam.minimize(loss=minimized_function, var_list=var_list)
        #self.adam_step = self.adam.minimize(loss=minimized_function, var_list=[var_list[0]])
        #self.adam_step = self.adam.minimize(loss=var_list[0]*2, var_list=[var_list[0]])
        return
        self.grad = tf.gradients(ys=minimized_function, xs=var_list)
        self.minimized_function = minimized_function
        
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.grad = tf.gradients(ys=minimized_function, xs=var_list)
        self.minimized_function = minimized_function

        self.var_list = var_list
        self.name = name


        #self.m_prev = tf.get_variable('m_prev', initializer=tf.zeros_initializer, shape=self.grad.shape, dtype=tf_float_type, trainable=False) #(Initialize initial 1st moment vector)
        #self.v_prev = tf.get_variable('m_prev', initializer=tf.zeros_initializer, shape=self.grad.shape, dtype=tf_float_type, trainable=False) #(Initialize initial 2nd moment vector)
        #self.t = tf.get_variable('t', initializer=tf.zeros_initializer, shape=(1), dtype=tf_float_type, trainable=False) #(Initialize timestep)


        #self.m_prev = [np.zeros(shape=g.shape, dtype=np_float_type) for g in self.grad] #(Initialize initial 1st moment vector)
        #self.v_prev = [np.zeros(shape=g.shape, dtype=np_float_type) for g in self.grad] #(Initialize initial 2nd moment vector)
        self.t = 0 #(Initialize timestep)

        self.tasks = []
        self.value_placeholders = []
        for i in range(len(var_list)):
            placeholder = tf.placeholder(shape=var_list[i].shape, dtype=tf_float_type, name='{}_{}'.format(name, i))
            self.value_placeholders.append(placeholder)
            self.tasks.append(tf.assign(self.var_list[i], placeholder))


    def make_step(self, session, feed_dict, common_placeholders=None):
        session.run(self.adam_step, feed_dict=feed_dict)
        #sys.exit(0)
        return
        grad_res = session.run(self.grad, feed_dict=feed_dict)
        #func_res = None
        #if common_placeholders is not None:
        #    func_res = session.run(self.minimized_function, feed_dict=common_placeholders)

        if self.t == 0:
            self.m_prev = [np.zeros(shape=g.shape, dtype=np_float_type) for g in grad_res] #(Initialize initial 1st moment vector)
            self.v_prev = [np.zeros(shape=g.shape, dtype=np_float_type) for g in grad_res] #(Initialize initial 2nd moment vector)

        self.t = self.t + 1


        lr_t = self.learning_rate * math.sqrt(1 - self.beta2**2) / (1 - self.beta1**self.t)

        variable_current_values = session.run(self.var_list)
        next_variables = []
        #tasks = []
        def is_contains_nan(lists):
            return any([np.any(np.isnan(v)) for v in lists])

        feed_placeholders = {}
        #print('grad res')
        #print(grad_res)
        for i, gv in enumerate(grad_res):
            if np.any(np.isnan(gv)):
                print('error nan in var: {}', self.var_list[i].name)
                #print('error nan in var: {}; value: {}', self.var_list[i].name, gv)
                #raise Exception()

        #print("func res {}".format(func_res))
        if is_contains_nan(grad_res):
            #print("func res {}", func_res)
            raise Exception()
        for i in range(len(self.var_list)):
            g_ = grad_res[i]
            g = g_


            #length = np.linalg.norm(g_)
            #g = g_/length if length > 1e-8 else np.zeros(g_.shape, dtype=np_float_type)

            m_cur = self.beta1 * self.m_prev[i] + (1 - self.beta1) * g
            v_cur = self.beta2 * self.v_prev[i] + (1 - self.beta2) * g * g

            changed_variable = variable_current_values[i] - lr_t * m_cur / (np.sqrt(v_cur) + self.epsilon)
            #changed_variable = variable_current_values[i] - lr_t * m_cur / (np.sqrt(np.sum(v_cur)) + self.epsilon)
            next_variables.append(changed_variable)
            feed_placeholders[self.value_placeholders[i]] = changed_variable

            #tasks.append(tf.assign(self.var_list[i], changed_variable))
            #pass
            #for_run = [self.grad] + self.var_list
            #run_res = session.run(for_run, feed_dict=feed_dict)

            #for i in range(len(self.var_list)):
            #variable_current_values[i] - self.lr_t * self.m_t / (math.sqrt(v_t) + epsilon)
            #change_variable = variable - self.lr_t * self.m_t / (sqrt(v_t) + epsilon)
        #print('next_variables')
        #print(next_variables)
        if is_contains_nan(next_variables):
            raise Exception()

        #merged = dict(list(feed_dict.items()) + list(feed_placeholders.items()))
        r = session.run(self.tasks, feed_placeholders)
        trap = 10
        #pass
