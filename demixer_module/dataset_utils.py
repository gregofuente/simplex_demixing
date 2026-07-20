import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.optimize import lsq_linear

def linear_assignment(array_of_vertices, reference_vertex):
    '''
    Given a (n_bootstraps x T x M) array of vertex matrices
    and a (T x M) reference vertex matrix,
    reorder the rows of each vertex matrix to minimize
    the euclidean distances between vertices in each row.

    Arguments:
        - "array_of_vertices"   : (n_bootstraps x T x M) array of vertex matrices.
        - "reference_vertex"    : (T x M) reference vertex matrix.

    Return:
        - (n_bootstraps x T x M) array of aligned vertex matrices.
    '''
    # List of ordered vertices
    list_of_col_indices = []

    for vertex in array_of_vertices:
        # Calculate the cost matrix
        cost_matrix = np.sqrt(np.sum(np.square(np.expand_dims(reference_vertex, axis=1) - np.expand_dims(vertex, axis=0)), axis=-1))

        # Solve the linear assigment problem
        _, col_ind  = linear_sum_assignment(cost_matrix, maximize=False)

        # Return indices to reorder matrices
        list_of_col_indices.append(col_ind)

    # Print statement for debugging
    print(np.array(list_of_col_indices))

    # Return updated array of vertices
    return np.take_along_axis(array_of_vertices, np.expand_dims(np.array(list_of_col_indices), axis=2), axis=1)

def vertices_to_fractions(array_of_vertices):
    '''
    Given a list (or array) of (ordered) vertex matrices, 
    for each matrix, obtain the corresponding matrix of fractions
    by solving an overdetermined system of equations.

    Arguments:
        - "array_of_vertices"   : (n_bootstraps x T x M) array of vertex matrices.

    Return:
        - (n_bootstraps x M x T) array of fraction matrices.

    '''
    list_of_fractions = []
    for vertex in array_of_vertices:
        result = lsq_linear(vertex.T, np.ones(vertex.shape[1]), bounds=(1e-8, np.inf))
        s = result.x
        
        fraction = vertex.T @ np.diag(s) 
        list_of_fractions.append(fraction)

    return np.asarray(list_of_fractions)

def fractions_to_vertices(array_of_fractions):
    '''
    It performs the inverse transformation with respect to
    "vertices_to_fractions."

    Arguments:
        - "array_of_fractions"  : (n_bootstraps x M x T) array of fractions.
    
    Return:
        - (n_bootstraps x T x M) array of vertices.
    '''
    # Tranpose the array
    transposed_array    = array_of_fractions.transpose(0, 2, 1)
 
    # Perform the sums (S coefficients) 
    column_sums         = np.sum(transposed_array, axis=2, keepdims=True)

    # Normalize the fractions onto the (M-1)-simplex
    array_of_vertices   = transposed_array/(column_sums + np.finfo(float).eps)

    return array_of_vertices

### VECTORIZED ENERGYFLOW OPERATIONS ###

PARTICLE_PROPERTIES = {
#   PDGID     CHARGE MASS          NAME
    0:       ( 0.,   0.,      ), # void
    1:       (-1./3, 0.33,    ), # down
    2:       ( 2./3, 0.33,    ), # up
    3:       (-1./3, 0.50,    ), # strange
    4:       ( 2./3, 1.50,    ), # charm
    5:       (-1./3, 4.80,    ), # bottom
    6:       ( 2./3, 171.,    ), # top
    11:      (-1.,   5.11e-4, ), # e-
    12:      ( 0.,   0.,      ), # nu_e
    13:      (-1.,   0.10566, ), # mu-
    14:      ( 0.,   0.,      ), # nu_mu
    15:      (-1.,   1.77682, ), # tau-
    16:      ( 0.,   0.,      ), # nu_tau
    21:      ( 0.,   0.,      ), # gluon
    22:      ( 0.,   0.,      ), # photon
    23:      ( 0.,   91.1876, ), # Z
    24:      ( 1.,   80.385,  ), # W+
    25:      ( 0.,   125.,    ), # Higgs
    111:     ( 0.,   0.13498, ), # pi0
    113:     ( 0.,   0.77549, ), # rho0
    130:     ( 0.,   0.49761, ), # K0-long
    211:     ( 1.,   0.13957, ), # pi+
    213:     ( 1.,   0.77549, ), # rho+
    221:     ( 0.,   0.54785, ), # eta
    223:     ( 0.,   0.78265, ), # omega
    310:     ( 0.,   0.49761, ), # K0-short
    321:     ( 1.,   0.49368, ), # K+
    331:     ( 0.,   0.95778, ), # eta'
    333:     ( 0.,   1.01946, ), # phi
    445:     ( 0.,   3.55620, ), # chi_2c
    555:     ( 0.,   9.91220, ), # chi_2b
    2101:    ( 1./3, 0.57933, ), # ud_0
    2112:    ( 0.,   0.93957, ), # neutron
    2203:    ( 4./3, 0.77133, ), # uu_1
    2212:    ( 1.,   0.93827, ), # proton
    1114:    (-1.,   1.232,   ), # Delta-
    2114:    ( 0.,   1.232,   ), # Delta0
    2214:    ( 1.,   1.232,   ), # Delta+
    2224:    ( 2.,   1.232,   ), # Delta++
    3122:    ( 0.,   1.11568, ), # Lambda0
    3222:    ( 1.,   1.18937, ), # Sigma+
    3212:    ( 0.,   1.19264, ), # Sigma0
    3112:    (-1.,   1.19745, ), # Sigma-
    3312:    (-1.,   1.32171, ), # Xi-
    3322:    ( 0.,   1.31486, ), # Xi0
    3334:    (-1.,   1.67245, ), # Omega-
    10441:   ( 0.,   3.41475, ), # chi_0c
    10551:   ( 0.,   9.85940, ), # chi_0b
    20443:   ( 0.,   3.51066, ), # ch
    9940003: ( 0.,   3.29692, ), # J/psi[3S1(8)]
    9940005: ( 0.,   3.75620, ), # chi_2c[3S1(8)]
    9940011: ( 0.,   3.61475, ), # chi_0c[3S1(8)]
    9940023: ( 0.,   3.71066, ), # chi_1c[3S1(8)]
    9940103: ( 0.,   3.88611, ), # psi(2S)[3S1(8)]
    9941003: ( 0.,   3.29692, ), # J/psi[1S0(8)]
    9942003: ( 0.,   3.29692, ), # J/psi[3PJ(8)]
    9942033: ( 0.,   3.97315, ), # psi(3770)[3PJ(8)]
    9950203: ( 0.,   10.5552, ), # Upsilon(3S)[3S1(8)]
}

# PDGid to small float dictionary
PID2FLOAT_MAP = {22: 0,
                 211: .1, -211: .2,
                 321: .3, -321: .4,
                 130: .5,
                 2112: .6, -2112: .7,
                 2212: .8, -2212: .9,
                 11: 1.0, -11: 1.1,
                 13: 1.2, -13: 1.3}

PARTICLE_MASSES  = {pdgid: props[1] for pdgid,props in PARTICLE_PROPERTIES.items()}

def hadronic_to_cartesian_jet(hadronic_array):
    '''
    Convert jet(s) from hadronic coordinates (pt, y, phi, id) to cartesian (E, px, py, pz).
    Accepts a single jet of shape (n_const, 4) or a batch (n_jets, n_const, 4); the output
    keeps the same leading shape with the last axis as (E, px, py, pz).
    '''

    pts = hadronic_array[..., 0]
    ys = hadronic_array[..., 1]
    phis = hadronic_array[..., 2]
    ids = np.abs(hadronic_array[..., 3]).astype(int)

    # Turn ids into masses
    ms = np.zeros_like(pts, dtype=np.float32)

    for key, value in PARTICLE_MASSES.items():
        ms[ids == key] = value

    temps = np.sqrt(np.square(pts) + np.square(ms))

    Es = np.cosh(ys)*temps
    pxs = pts*np.cos(phis)
    pys = pts*np.sin(phis)
    pzs = np.sinh(ys)*temps

    return np.stack([Es, pxs, pys, pzs], axis=-1)

def pseudorapidity(cartesian_array):
    '''
    Pseudorapidity of the jet(s) from cartesian particle four-vectors.
    Accepts a single jet of shape (n_const, 4) or a batch (n_jets, n_const, 4);
    returns a scalar or an array of shape (n_jets,).
    '''

    tot_four_mom = np.sum(cartesian_array, axis=-2)

    px = tot_four_mom[..., 1]
    py = tot_four_mom[..., 2]
    pz = tot_four_mom[..., 3]

    denominator = np.sqrt(px**2 + py**2 + pz**2)

    return np.arctanh(pz/denominator)

def wrap_phi(phi):
    '''
    Maps an angle phi to (-pi, pi].
    '''
    return (phi + np.pi) % (2 * np.pi) - np.pi

def preprocess_batch(X_batch):
    '''
    Vectorized function for centering a batch of (raw) jets in phi and y
    and normalizing in pT in place.

    Arguments: 
        - "X_batch" : (n_batch x max_particles = 200 x jet_features = 4)

    Return: 
        - None. The batches are modified in place. 
    '''
    # Obtain (n_batch x max_particles) matrices of jet features 
    pts_batch   = X_batch[:, :, 0]
    rap_batch   = X_batch[:, :, 1]
    phi_batch   = X_batch[:, :, 2]
    ids_batch   = X_batch[:, :, 3].astype(int)

    # Mask out the zero-padded rows
    real_mask   = pts_batch > 0

    # Calculate the centers in rap and phi
    rap_avgs    = np.average(rap_batch, axis=1, weights=pts_batch)
    phi_avgs    = np.arctan2(np.sum(pts_batch * np.sin(phi_batch), axis=1), np.sum(pts_batch * np.cos(phi_batch), axis=1))

    # For each pt > 0 row, normalize in pt and center in rap, phi
    new_rap     = np.where(real_mask, rap_batch - rap_avgs[:, np.newaxis], rap_batch)
    new_phi     = np.where(real_mask, wrap_phi(phi_batch - phi_avgs[:, np.newaxis]), phi_batch)
    new_pts     = np.where(real_mask, pts_batch / pts_batch.sum(axis=1)[:, np.newaxis], pts_batch)

    # Modify the batch of jets in place
    X_batch[:, :, 1] = new_rap
    X_batch[:, :, 2] = new_phi
    X_batch[:, :, 0] = new_pts

    # Remap pids in place according to PID2FLOAT_MAP using a look-up table
    remapped = np.zeros_like(ids_batch, dtype=np.float32)
    for pid, val in PID2FLOAT_MAP.items():
        remapped[ids_batch == pid] = val
    X_batch[:, :, 3] = remapped
