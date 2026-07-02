import numpy as np
from scipy import special

###############################################################################


def G_bisectionMethod(target, a=-50, b=50, tol=1e-15):
    # scalar float
    """
    bisection search for a target in normalized gaussian dist
    """
    c = (a + b) / 2
    while abs(G_CDF_y(c) - target) > tol:
        if (G_CDF_y(c) - target) < 0 and (G_CDF_y(a) - target) < 0:
            a = c
        else:
            b = c
        c = (a + b) / 2
    return c


###############################################################################


def G_train_y_partition(n_parti):
    # numpy ndarray of shape (n_parti+1)
    """
    Train equiprobable partition of Nb bits for normalized Gaussianl dist
    """
    partition = np.linspace(0, 1, n_parti + 1)
    partition = partition[1:-1]
    for i in range(len(partition)):
        partition[i] = G_bisectionMethod(target=partition[i])
    partition = np.insert(np.append(partition, [50]), 0, -50)
    return partition


###############################################################################


def G_CDF_y(y):
    # numpy ndarray of shape y
    """
    Gives the probability of normalized gaussian dist
    """
    return normal_to_uniform(y, 1) + 0.5


###############################################################################


def G_train_y_midpoint(n_mid):
    # numpy ndarray of shape (n_mid)
    """
    Train equiprobable partition of Nb bits for normalized Gaussianl dist
    """
    partition = np.linspace(0, 1, n_mid + 1)
    midpoint = 0.5 * (partition[0:-1] + partition[1:])
    for i in range(len(midpoint)):
        midpoint[i] = G_bisectionMethod(target=midpoint[i])
    return midpoint


###############################################################################


def normal_to_uniform(x, B=2):
    # numpy ndarray of shape x
    """
    This function converts unit variance Normal RV to uniform RV [-B/2,B/2]
    """
    y = (B / 2) * special.erf(x / np.sqrt(2))  # Q(f) = 0.5 - 0.5 erf(f/sqrt(2))
    return y
