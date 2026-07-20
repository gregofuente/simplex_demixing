from __future__ import absolute_import, division, print_function

import random
import sys

sys.path.insert(0, '/n/home06/gdelafuentesimarr/demixing/simplex_demixing_pub/demixer_module')

import numpy as np
import pickle as pkl
import tensorflow as tf

from simplex_demixing_pub.demixer_module import data_generator

# Fix seeds
random.seed(1)
np.random.seed(1)
tf.random.set_seed(1)

from simplex_demixing_pub.demixer_module import dataset_utils
from simplex_demixing_pub.demixer_module import simplex_demixer
from simplex_demixing_pub.demixer_module.plotter import save_plot_output
from energyflow.archs import PFN

# Global configuration
source_dir      = None
bootstrap_seed  = 0
alpha           = 5e-5
beta            = 2.45e-2

X_train = np.load(source_dir + "X_train.npy", mmap_mode='r')
Y_train = np.load(source_dir + "Y_train.npy", mmap_mode='r')
w_train = np.load(source_dir + "w_train.npy", mmap_mode='r')
I_train = np.load(source_dir + "I_train.npy", mmap_mode='r')

X_val = np.load(source_dir + "X_val.npy", mmap_mode='r')
Y_val = np.load(source_dir + "Y_val.npy", mmap_mode='r')
w_val = np.load(source_dir + "w_val.npy", mmap_mode='r')

X_test = np.load(source_dir + "X_test.npy", mmap_mode='r')

rng = np.random.default_rng(seed=bootstrap_seed)

# Draw events using the bootstrap (sampling with replacement)
unique_events, inverse = np.unique(I_train, return_inverse=True)
bootstrap_event_counts = rng.multinomial(len(unique_events), np.ones(len(unique_events)) / len(unique_events))

sort_order = np.argsort(inverse, kind='stable')
cumcounts  = np.concatenate([[0], np.cumsum(np.bincount(inverse))])
bootstrap  = np.concatenate([
    sort_order[cumcounts[ev]:cumcounts[ev + 1]]
    for ev, count in enumerate(bootstrap_event_counts)
    for _ in range(count)
])

Y_boot_mass       = Y_train[bootstrap].sum(axis=0)
class_weight_boot = Y_boot_mass.sum() / (14 * np.clip(Y_boot_mass, 1e-12, None))
w_train_boot      = Y_train @ class_weight_boot

params = {
    'batch_size': 1000,
    'n_classes' : 14,
    'shuffle': True,
}

# NOTE: for small datasets, it may be advisable
# to preprocess the jets once per run instead of per batch.
training_generator = data_generator.data_generator(
    x=X_train,
    y=Y_train,
    w=w_train,
    **params
)

validation_generator = data_generator.data_generator(
    x=X_val,
    y=Y_val,
    w=w_val,
    **params
)

Phi_sizes, F_sizes = (100, 100, 128), (100, 100, 100)

pfn_hps = {
    "input_dim" : X_train.shape[-1],
    "Phi_sizes" : Phi_sizes,
    "F_sizes"   : F_sizes,
    "output_dim": 14,
    "output_act": 'softmax',
    "F_l2_regs" : 0,
    "Phi_acts"  : 'leaky_relu',
    "F_acts"    : 'leaky_relu',
    "F_dropouts": 0,
}

pfn = PFN(**pfn_hps)
demixer = simplex_demixer.DeMixer(
    architecture    = pfn.model,
    output_dim      = 14
)

training_generator._w = w_train_boot
training_generator.set_list_ids(bootstrap, shuffle=True)

demixer.stageOne(
    x = training_generator,
    epochs = 150,
    validation_data = validation_generator,
    verbose = 2,
    max_queue_size = 16,
    use_multiprocessing = False,
    workers = 4,
    callbacks = []
)

history = demixer.stageTwo(
    alpha = alpha,
    x = training_generator,
    epochs = 150,
    validation_data = validation_generator,
    verbose = 2,
    max_queue_size = 16,
    use_multiprocessing = False,
    workers = 4,
    callbacks = []
)

history = demixer.stageThree(
    alpha = alpha,
    beta = beta,
    x = training_generator,
    epochs = 60,
    validation_data = validation_generator,
    verbose = 2,
    max_queue_size = 16,
    use_multiprocessing = False,
    workers = 4,
    callbacks = []
)

save_dir = None
demixer.save_weights(save_dir + f"demixer.weights.h5")

with open(save_dir + f'demixer_history', 'wb') as file:
    pkl.dump(history, file)

results         = demixer.evaluate(x=validation_generator, verbose=0)

# Save final results
metrics_dict    = dict(zip(demixer.metrics_names, results))
val_cce         = metrics_dict['cce_metric']
val_loss        = metrics_dict['loss']
vertices        = np.asarray(demixer.fraction_layer.getVertices())
weights         = np.asarray(demixer.weight_layer.getWeights())

save_dict = {
    "alpha": alpha,
    "beta": beta,
    "bootstrap_index": bootstrap_seed,
    "val_cce": np.asarray(val_cce),
    "val_loss": np.asarray(val_loss),
    "val_perimeter_loss": np.asarray(metrics_dict.get('perimeter_loss', np.nan)),
    "val_weight_loss": np.asarray(metrics_dict.get('weight_loss', np.nan)),
    "vertices": vertices,
    "weights": weights,
}

np.savez(save_dir + f'demixer_metadata.npz', **save_dict)

plot_count = min(20000, len(X_test))
plot_indices = np.random.default_rng(seed=1).choice(
    len(X_test),
    size=plot_count,
    replace=False
)
X_test_for_plot = X_test[plot_indices]
dataset_utils.preprocess_batch(X_test_for_plot)
points_for_plot = demixer.predict(
    X_test_for_plot,
    verbose=0
)
save_plot_output(
    points=points_for_plot,
    vertices=vertices,
    output_dim=14,
    save_dir=save_dir + "demixer_distribution.pdf"
)

