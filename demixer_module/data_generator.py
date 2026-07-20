import tf_keras as keras
import numpy as np
import os

from simplex_demixing_pub.demixer_module import dataset_utils

class data_generator(keras.utils.Sequence):
    '''
    Data generator. 

    It feeds batches of mem-mapped data to the network
    during training. 
    '''
    def __init__(self, batch_size=1000,
                 n_classes=8, processor=None, list_ids=None, x=None, y=None, w=None, shuffle=True):

        self.batch_size = batch_size

        self.n_classes  = n_classes
        self.list_ids   = np.asarray(list_ids)

        # Load the function for preprocessing batches.
        # It must modify the batch in place; its return value is ignored.
        if processor is None:
            self.processor = dataset_utils.preprocess_batch
        else:
            self.processor = processor

        # Load memmapped arrays
        self._X = x
        self._y = y
        self._w = w

        # List of ids which are selected by a particular bootstrap resamples. 
        # If list_ids is none, the data generator will use the orginal dataset.
        if list_ids is None:
            if self._X is None:
                raise ValueError("X must be provided")
            self.list_ids = np.arange(len(self._X))

        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        '''Calculates the number of batches per epoch.'''

        return int(np.floor(len(self.list_ids) / self.batch_size))

    def __getitem__(self, index):
        '''Return a batch of data.'''

        # Generate batch indices
        indexes         = self.indexes[index*self.batch_size:(index+1)*self.batch_size]

        # Obtain shuffled batches of bootstrap indices
        list_ids_temp   = self.list_ids[indexes]

        # Obtain a batch of data given
        # the shuffled bootstrap indices 
        # The arrays on the left are copies, not views
        X = self._X[list_ids_temp]
        y = self._y[list_ids_temp]
        w = self._w[list_ids_temp]

        # Process the batches using the "processor" function
        self.processor(X)

        return X, y, w
    
    def set_list_ids(self, list_ids, shuffle=True):
        self.list_ids = np.asarray(list_ids)
        if shuffle is not None:
            self.shuffle = shuffle 
        self.on_epoch_end()

    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.indexes = np.arange(len(self.list_ids))

        if self.shuffle == True:
            np.random.shuffle(self.indexes)
