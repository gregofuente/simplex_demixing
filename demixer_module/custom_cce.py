from tf_keras import backend as K 
import tf_keras as keras
import tensorflow as tf

def custom_CCE_fn(target, output, axis=-1):
    '''
    Custom categorical cross-entropy loss. 

    It is similar on the standard Keras implementation, except that 
    the output is not normalized to one. 

    Arguments:
        - "target" : (n_batch x M) matrix of one-hot-encoded labels.
        - "output" : (n_batch x M) matrix of demixer outputs.

    Return:
        - Scalar CCE loss.
    '''
    target = tf.convert_to_tensor(target)
    output = tf.convert_to_tensor(output)
    target.shape.assert_is_compatible_with(output.shape)

    epsilon_ = K.epsilon()
    output = tf.clip_by_value(output, epsilon_, 1.0 - epsilon_)

    return -tf.reduce_sum(target * tf.math.log(output), axis)

class custom_CCE(keras.losses.Loss):
    '''
    Wrapper class for custom_CCE_fn.
    '''
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, y_true, y_pred):
        return custom_CCE_fn(y_true, y_pred)
    
    def get_config(self):
        base_config = super().get_config()
        return {**base_config}
