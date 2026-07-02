import module_SVD_CEF_basic as CEF
import module_URP_CEF_basic as URP
from dask.diagnostics import ProgressBar
import dask.multiprocessing
from tqdm import tqdm
import numpy as np
import math
import matplotlib.pyplot as plt
import sys
from scipy.stats import norm

dask.config.set(scheduler="processes", num_workers=8)
ProgressBar().register()
sz = 500000
my_range = 5
data = np.load("data_CEF_Error_Dist/data_nonpruned.npy")
data = data[:, :, 0:sz].ravel()
data = data[(data >= -my_range) & (data <= my_range)]
std_data = np.std(data)


def get_gamma(x, sigma, w):
    len_x = len(x)
    len_sigma = len(sigma)
    len_w = len(w)
    if len_w != len_sigma:
        raise Exception("parameters not equal size")
        return
    x = np.reshape(x, (len_x, 1))
    gamma = np.zeros((len_x, len_w))
    for k in range(len_w):
        gamma[:, k : k + 1] = w[k] * norm.pdf(x, loc=0, scale=sigma[k])
    den = gamma.sum(axis=1).reshape((len_x, 1))
    return gamma / den


def get_mu_sigma_w(x, gamma):
    N, K = np.shape(gamma)
    sigma = np.zeros((K))
    for i in range(K):
        temp2 = np.sum(gamma[:, i : i + 1])
        temp3 = (gamma[:, i : i + 1].T @ (x - 0) ** 2).ravel()
        sigma[i] = np.sqrt(temp3 / temp2)
    w = np.sum(gamma, axis=0) / np.sum(gamma)
    return sigma, w


param_size = 5
# sigma = 2*(np.arange(param_size)+1)
# w = 5*(np.arange(param_size)+1)

sigma = 2 * (np.random.rand(param_size) + 1)
w = 5 * (np.random.rand(param_size) + 1)

w = w / w.sum()
# %%
for i in tqdm(range(200)):
    gamma = get_gamma(data, sigma, w)
    sigma, w = get_mu_sigma_w(data, gamma)
    print(sigma / std_data, w)
    x_test = np.linspace(-my_range, my_range, 1000)
    my_bins = x_test[:-1] - (x_test[0] - x_test[1]) * 0.5
    my_bins = np.append(my_bins, 100)
    my_bins = np.append(-100, my_bins)
    y_test = np.zeros(np.shape(x_test))
    for i in range(len(sigma)):
        y_test = y_test + w[i] * norm.pdf(x_test, loc=0, scale=sigma[i])
    p1 = plt.hist(data, my_bins, density=True)
    plt.plot(x_test, y_test)
    plt.xlim(-5, 5)
    plt.show()
    plt.semilogy(x_test, y_test, color="red")
    plt.semilogy(x_test, p1[0], color="blue")
    plt.show()
    plt.plot(x_test, y_test, color="red")
    plt.plot(x_test, p1[0], color="blue")
    plt.xlim(-5, 5)
    plt.show()
    plt.semilogy(abs(y_test - p1[0]))
    plt.show()
    print("\n\n", np.linalg.norm(y_test - p1[0]) / sz)
