import matplotlib.pyplot as plt
import corner
import numpy as np

plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.size': 14,
    'figure.titlesize': 'large',
    'axes.titlesize': 'large',
    'axes.labelsize': 'medium',
    'axes.linewidth' : 0.8,
    'xtick.top': False,
    'xtick.major.size': 5,
    'xtick.minor.size': 3,
    'xtick.minor.visible': False,
    'xtick.direction': 'out',
    'xtick.labelsize': 'medium',
    'ytick.right': False,
    'ytick.major.size': 5,
    'ytick.minor.size': 3,
    'ytick.minor.visible': False,
    'ytick.direction': 'out',
    'ytick.labelsize': 'medium',
    'legend.frameon': True,
    'legend.framealpha': 1,
    'legend.fontsize': 'medium',
    'lines.linewidth': 2,
    'figure.dpi' : 200})

def save_plot_output(points, vertices, output_dim, save_dir):
    '''
    Function to plot the classifier distribution.

    Arguments:
        - "points"  : outputs of the simplex demixer on jets.
        - "vertices": matrix of vertices learned by the simplex demixer.
        - "output_dim"  : scalar M, which keeps track of the number of mixtures.
        - "save_dir"    : directory to save the plots.
    '''
    ndim, nsamples  = output_dim, len(points)
    samples         = points.reshape([nsamples, ndim])
    figure          = corner.corner(samples, plot_contours=False, range=output_dim*[(0., 1.)],
                    plot_density=False, color='royalblue')

    axes            = np.array(figure.axes).reshape((ndim, ndim))
    for yi in range(ndim):
        for xi in range(yi):
            ax = axes[yi, xi]

            for j in range(len(vertices)):
                ax.scatter(vertices[j, xi], vertices[j, yi], color='red', s=2)
                ax.annotate(j, (vertices[j, xi], vertices[j, yi]), fontsize=6)

    figure.savefig(save_dir, dpi=300, bbox_inches='tight')
    plt.close(figure)