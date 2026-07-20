from tf_keras.layers import Layer
from tf_keras.models import Model

from tf_keras import backend as K
import tf_keras as keras
from tf_keras.initializers import Constant
import tensorflow as tf
import numpy as np

from simplex_demixing_pub.demixer_module import custom_cce

# Implementation of the simplex demixer
# We use the Keras Subclassing API

class FractionLayer(Layer):
    def __init__(self, output_dim, **kwargs):
        super().__init__(**kwargs)

        self.output_dim = output_dim
        self.alpha      = 0.0

        # Initialize raw fractions
        self.raw_fractions = self.add_weight(
            shape=(self.output_dim, self.output_dim),
            initializer=Constant(6*K.eye(self.output_dim) - 3.),
            trainable=True
        )

    def call(self, inputs=None):

        # Do a forward calculation of the fractions
        fractions = K.softmax(self.raw_fractions, axis=1)
    
        # Obtain the vertices
        vertices = to_vertices(fractions)

        if self.alpha != 0.0:
            # Calculate the perimeter loss
            perimeter_loss = self.alpha * perimeterLoss(vertices=vertices)

            # Add the perimeter loss
            self.add_loss(perimeter_loss)
            self.add_metric(perimeter_loss, name="perimeter_loss")

        return vertices

    def getVertices(self):

        fractions = K.softmax(self.raw_fractions, axis=1)
        
        return to_vertices(fractions)

class WeightLayer(Layer):
    def __init__(self, output_dim, **kwargs):
        super().__init__(**kwargs)

        self.output_dim = output_dim
        self.beta       = 0.0 

        # Initialize L1 weights 
        self.raw_weights = self.add_weight(
            shape=(self.output_dim,),
            initializer=Constant(4*K.ones((self.output_dim,))),
            trainable=True
        )
    
    def call(self, inputs=None):

        # Do a forward calculation of the weights 
        weights = K.sigmoid(self.raw_weights)

        if self.beta != 0.0:
            # Calculate the L1 loss
            weight_loss = self.beta * weightLoss(weights=weights)

            # Add the weight loss
            self.add_loss(weight_loss)
            self.add_metric(weight_loss, name='weight_loss')

        return weights 

    def getWeights(self):

        return K.sigmoid(self.raw_weights)
    
class DeMixer(Model):
    def __init__(self, output_dim, architecture, **kwargs):
        super().__init__(**kwargs)

        # Save attributes
        self.output_dim = output_dim
       
        # Save inner model
        self.architecture = architecture

        # Instantiate the fraction weights
        self.fraction_layer = FractionLayer(output_dim=self.output_dim)

        # Instantiate the L1 weights
        self.weight_layer   = WeightLayer(output_dim=self.output_dim)

    def call(self, inputs):
        # Get the vertices from the vertex layer
        vertices = self.fraction_layer(None)

        # Get the weights from the weight layer
        weights = self.weight_layer(None)

        # Collect the softmax outputs from the inner model
        softmax_ts = self.architecture(inputs)

        # Multiply the softmax outputs into the vertices
        outputs = softmax_ts @ tf.linalg.diag(weights) @ vertices
    
        # Finally, substitute into the CCE loss
        return outputs
    
    def _compile_model(self):
        self.compile(optimizer='adam',
                     loss=custom_cce.custom_CCE(),
                     weighted_metrics=keras.metrics.MeanMetricWrapper(custom_cce.custom_CCE_fn, name='cce_metric'))
    
    def stageOne(self, *args, **kwargs):
        # Freeze the vertices
        self.fraction_layer.trainable   = False
        self.weight_layer.trainable     = False

        self.fraction_layer.alpha       = 0.0
        self.weight_layer.beta          = 0.0

        # First, compile the model
        self._compile_model()

        # Fit stage
        history = super().fit(*args, **kwargs).history

        return history
    
    def stageTwo(self, alpha, *args, **kwargs):
        # Unfreeze the vertices
        self.fraction_layer.trainable   = True
        self.weight_layer.trainable     = False

        # Set the alpha value
        self.fraction_layer.alpha       = alpha
        self.weight_layer.beta          = 0.0

        # First, compile the model
        self._compile_model()
        
        # Fit stage
        history = super().fit(*args, **kwargs).history

        return history
    
    def stageThree(self, alpha, beta, *args, **kwargs):
        # Unfreeze the weights
        self.fraction_layer.trainable   = True
        self.weight_layer.trainable     = True

        # Set the hps
        self.fraction_layer.alpha       = alpha
        self.weight_layer.beta          = beta

        # First, compile the model
        self._compile_model()
        
        # Fit stage
        history = super().fit(*args, **kwargs).history

        return history
        
    def get_config(self):
        ''' 
        I need to define the get_config method because the 
        subclassing API is annoying.
        '''
        base_config = super().get_config()
        config = {
            "output_dim"      : self.output_dim,
            "architecture"    : keras.saving.serialize_keras_object(self.architecture)
        }
        return {**base_config, **config}
    
    @classmethod
    def from_config(cls, config):
        architecture_config = config.pop("architecture")
        architecture = keras.saving.deserialize_keras_object(architecture_config)

        # Pull required scalars
        output_dim = config.pop("output_dim")
        config.pop("alpha", None)
        config.pop("beta", None)

        return cls(output_dim=output_dim,
                   architecture=architecture, 
                   **config)

#################################################################################
# Auxiliary functions
#################################################################################

@tf.function
def to_vertices(fractions):
    '''
    Convert fractions to vertices.
    '''
    raw_vertices    = K.transpose(fractions)
    denominator     = K.expand_dims(K.sum(raw_vertices, axis=1), axis=-1)
    vertices        = raw_vertices/(denominator + K.epsilon())

    return vertices

@tf.function
def perimeterLoss(vertices):
    '''
    Calculate the edge loss. 
    '''
    A               = K.expand_dims(vertices, axis=0)
    B               = K.expand_dims(vertices, axis=1)
    squares         = K.sum(K.square(A - B), axis=-1)
    distances       = K.sqrt(squares + K.epsilon())

    # Potentially update to the mean soon
    return K.sum(distances)

@tf.function
def weightLoss(weights):

    return K.sum(weights)

#################################################################################

