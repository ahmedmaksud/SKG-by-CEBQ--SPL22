import module_SVD_CEF_basic as CEF
import module_URP_CEF_basic as URP
from dask.diagnostics import ProgressBar
import dask.multiprocessing
from tqdm import tqdm
import numpy as np
from numpy.linalg import norm
import math
import matplotlib.pyplot as plt

dask.config.set(scheduler="processes", num_workers=8)
ProgressBar().register()


def get_single_yy_yyprime(N, K, SNRx, want_prune):
    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    if want_prune:
        Q = CEF.gen_Q(K, x)
    else:
        Q = CEF.gen_Q_noprune(K, x)
    yy, yyprime = CEF.get_yy_yyprime(x, xprime, Q)
    return yy, yyprime


def get_yy_yyprime(N, K, SNRx, want_prune, R):
    futures = [
        dask.delayed(get_single_yy_yyprime)(N, K, SNRx, want_prune) for i in range(R)
    ]
    results = dask.compute(futures)[0]
    results = np.asarray(results)
    return results[:, 0, :, 0].T, results[:, 1, :, 0].T


if __name__ == "__main__":
    # N_set = [8 ,16, 32]
    N_set = [16]
    R = 50000
    K = 1024
    low = 1
    high = 1e7
    count = 36
    SNRx_set = CEF.get_range(low, high, count)
    np.save(
        "../SVD-CEF_data_y/SNRx_set_low"
        + str(int(low))
        + "_high"
        + str(int(high))
        + "_count"
        + str(int(count)),
        SNRx_set,
    )
    # want_prunes = [True, False]
    want_prunes = [False]
    SNRx_set = SNRx_set[26:]

    for N in N_set:
        for want_prune in want_prunes:
            for SNRx in tqdm(SNRx_set):
                print(N, want_prune, SNRx)
                yy, yyprime = get_yy_yyprime(N, K, SNRx, want_prune, R)
                np.save(
                    "../SVD-CEF_data_y/yy_N"
                    + str(N)
                    + "_R"
                    + str(R)
                    + "_K"
                    + str(K)
                    + "_SNRx"
                    + str(round(SNRx, 1))
                    + "_wantprune"
                    + str(want_prune),
                    yy,
                )
                np.save(
                    "../SVD-CEF_data_y/yyprime_N"
                    + str(N)
                    + "_R"
                    + str(R)
                    + "_K"
                    + str(K)
                    + "_SNRx"
                    + str(round(SNRx, 1))
                    + "_wantprune"
                    + str(want_prune),
                    yyprime,
                )
# %%


def myplot1():
    my_range = 2
    x_test = np.linspace(-my_range, my_range, 100)
    my_bins = x_test[:-1] - (x_test[0] - x_test[1]) * 0.5
    my_bins = np.append(my_bins, 100)
    my_bins = np.append(-100, my_bins)

    yy = np.load("../SVD-CEF_data_y/yy_N16_R1000_K1024_SNRx1000_wantpruneTrue.npy")
    yyprime = np.load(
        "../SVD-CEF_data_y/yyprime_N16_R1000_K1024_SNRx1000_wantpruneTrue.npy"
    )
    err = yy - yyprime
    p1 = plt.hist(err.ravel(), my_bins, density=True)
    # p2=plt.hist(yyprime.ravel(),my_bins,density=True)

    yy = np.load("../SVD-CEF_data_y/yy_N16_R1000_K1024_SNRx1000_wantpruneFalse.npy")
    yyprime = np.load(
        "../SVD-CEF_data_y/yyprime_N16_R1000_K1024_SNRx1000_wantpruneFalse.npy"
    )
    err = yy - yyprime
    p3 = plt.hist(err.ravel(), my_bins, density=True)
    # p4=plt.hist(yyprime.ravel(),my_bins,density=True)

    yy = np.load("../SVD-CEF_data_y/yy_N8_R1000_K1024_SNRx1000_wantpruneFalse.npy")
    yyprime = np.load(
        "../SVD-CEF_data_y/yyprime_N8_R1000_K1024_SNRx1000_wantpruneFalse.npy"
    )
    err = yy - yyprime
    p5 = plt.hist(err.ravel(), my_bins, density=True)
    # p6=plt.hist(yyprime.ravel(),my_bins,density=True)

    plt.show()

    plt.semilogy(x_test, p1[0], ":", color="red", label=r"N=16, pruned")
    plt.semilogy(x_test, p3[0], ":", color="blue", label=r"N=16, unpruned")
    # plt.plot(x_test, p5[0], '-', color='green', label=r"N=8, unpruned")
    plt.xlim(-my_range, my_range)
    plt.legend()
    plt.show()
    return
