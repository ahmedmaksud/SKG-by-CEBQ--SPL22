import module_SVD_CEF_basic as CEF
import module_URP_CEF_basic as URP
from dask.diagnostics import ProgressBar
import dask.multiprocessing
from tqdm import tqdm
import numpy as np
from numpy.linalg import norm
import math
import matplotlib.pyplot as plt
import sys

dask.config.set(scheduler="processes", num_workers=8)
ProgressBar().register()


def gen_err(N, K, SNRx):
    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    Q = CEF.gen_Q(K, x, math.inf)
    yy, yyprime = CEF.get_yy_yyprime(x, xprime, Q)
    return yyprime - yy


if __name__ == "__main__":
    N_set = [4, 8, 16, 32]
    SNRx_set = [10, 100, 1000, 10000, 100000]
    K = 512
    R = 5000
    e_data = 4 * [5 * [None]]
    for i, N in enumerate(N_set):
        for j, SNRx in enumerate(SNRx_set):
            print(N, SNRx)
            futures = [dask.delayed(gen_err)(N, K, SNRx) for i in range(R)]
            results = dask.compute(futures)[0]
            e = np.ravel(results)
            e_data[i][j] = e * np.sqrt(SNRx)
    np.save("data_CEF_Error_Dist/data_nonpruned", np.array(e_data))
