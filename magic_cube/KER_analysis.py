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


def get_SNRx_set_now():
    return CEF.get_range(low=1, high=1e3, count=19)


def my_Q(f):
    from scipy import special

    return 0.5 - 0.5 * special.erf(f / np.sqrt(2))


def get_KER_theo(N, SNRx_set, keysize, dim):
    data = []
    dmin = CEF.bisectionMethod(N, 0.75) * 2
    for SNR in SNRx_set:
        sigma = 1 / (np.sqrt(N * SNR))
        temp = my_Q((dmin * np.sqrt(dim)) / (2 * sigma))
        data.append(1 - (1 - temp) ** keysize)
    return np.array(data)


def get_OQ_KER_prac_single(
    N, SNRx, keysize, llprime, partition, midpoint, my_power_list, regular_stackbig
):
    data = np.zeros((N, keysize))
    for i in range(keysize):
        data[:, i : i + 1] = CEF.gen_x(N, "unitnorm_gaussian")
    y = data[0, :].reshape((keysize, 1))
    yprime = CEF.add_noise(y, SNRx * N)
    ind, indprime, _ = CEF.get_indAB_over(
        y, yprime, llprime, partition, midpoint, my_power_list, regular_stackbig
    )
    bit = ind[:keysize]
    bitprime = indprime[:keysize]
    return np.count_nonzero(bit - bitprime) == 0


def get_OQ_KER_prac(N, SNRx_set, keysize, R):
    llprime = 1
    over = 8
    partition = CEF.train_y_partition(N, 2 ** (llprime + over))
    midpoint = CEF.train_y_midpoint(N, 2 ** (llprime + over))
    my_power_list = CEF.power_list(over)
    regular_stackbig = CEF.regularCode(llprime + over)
    findata = []
    for SNRx in SNRx_set:
        futures = [
            dask.delayed(get_OQ_KER_prac_single)(
                N,
                SNRx,
                keysize,
                llprime,
                partition,
                midpoint,
                my_power_list,
                regular_stackbig,
            )
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        findata.append(1 - (sum(results) / R))
    return np.array(findata)


def get_VQ_KER_prac_single(
    N, SNRx, keysize, dim, partition, midpoint, MC, mmap, magic_size
):
    data = np.zeros((N, keysize * dim))
    for i in range(keysize * dim):
        data[:, i : i + 1] = CEF.gen_x(N, "unitnorm_gaussian")
    y = data[0, :].reshape((keysize * dim, 1))
    yprime = CEF.add_noise(y, SNRx * N)

    keyA, keyB = CEF.get_indAB_VQ(
        y, yprime, keysize, dim, partition, midpoint, MC, mmap, magic_size
    )
    bit = keyA[:keysize]
    bitprime = keyB[:keysize]
    return np.count_nonzero(bit - bitprime) == 0


def get_VQ_KER_prac(N, SNRx_set, keysize, dim, R):
    bitsperdim = 4
    print("Making Cube")
    MC, mmap = CEF.get_magic_cube(dim, bitsperdim)
    magic_size = MC.size
    print("Cube Making Done")
    partition = CEF.train_y_partition(N, 2**bitsperdim)
    midpoint = CEF.train_y_midpoint(N, 2**bitsperdim)
    findata = []
    for SNRx in SNRx_set:
        futures = [
            dask.delayed(get_VQ_KER_prac_single)(
                N, SNRx, keysize, dim, partition, midpoint, MC, mmap, magic_size
            )
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        findata.append(1 - (sum(results) / R))
    return np.array(findata)


def my_plot1(fname):

    ker_oq_th = np.load("data_" + fname + "/SVD_KER_analysis_theo_OQ_N16kys128dim1.npy")
    ker_oq_pr = np.load(
        "data_" + fname + "/SVD_KER_analysis_prac_OQ_N16kys128dim1bpd4.npy"
    )

    ker_vq_th = np.load("data_" + fname + "/SVD_KER_analysis_theo_VQ_N16kys128dim3.npy")
    ker_vq_pr = np.load(
        "data_" + fname + "/SVD_KER_analysis_prac_VQ_N16kys128dim3bpd4.npy"
    )

    SNRx_set = np.load("data_" + fname + "/SNR.npy")

    lw = 0.5
    ms = 5

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_oq_th,
        "-*",
        color="blue",
        linewidth=lw + 0.25,
        label=r"$KER_{theo}, Q=1$",
        markersize=ms,
    )

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_oq_pr,
        "-o",
        color="magenta",
        linewidth=lw + 0.25,
        label=r"$KER_{prac}, Q=1, r=8$",
        markersize=ms,
    )

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_vq_th,
        "--*",
        color="red",
        linewidth=lw + 0.25,
        label=r"$KER_{theo}, Q=3$",
        markersize=ms,
    )

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_vq_pr,
        "--o",
        color="orange",
        linewidth=lw + 0.25,
        label=r"$KER_{prac}, Q=3, r=4$",
        markersize=ms,
    )

    plt.xlim([0, 20])
    plt.ylim([1e-5, 1])
    plt.grid(which="both")
    plt.legend(loc="lower left", fontsize=9)
    plt.ylabel(r"KER")
    plt.xlabel(r"$SNR_y$ (dB)")
    plt.savefig(
        "data_" + fname + "/fig_KER.jpg", bbox_inches="tight", pad_inches=0.02, dpi=450
    )
    plt.show()
    return


def my_plot2(fname, keysize, N):

    ker_oq_pr = np.load("data_220419/SVD_KER_N16kys128over11wantpruneTrue.npy")
    ker_vq2_pr = np.load("data_220419/SVD_KER_VQ_N16kys128dim2bpd2wantpruneTrue.npy")
    ker_vq4_pr = np.load("data_220419/SVD_KER_VQ_N16kys128dim4bpd2wantpruneTrue.npy")
    ker_vq6_pr = np.load("data_220419/SVD_KER_VQ_N16kys128dim6bpd2wantpruneTrue.npy")

    SNRx_set = np.load("data_220419/SNR.npy")
    eta = 2.5
    SNRy_set = SNRx_set / (eta**2)

    ker_oq_th = get_KER_theo(N, SNRy_set, keysize, dim=1)
    ker_vq2_th = get_KER_theo(N, SNRy_set, keysize, dim=2)
    ker_vq4_th = get_KER_theo(N, SNRy_set, keysize, dim=4)
    ker_vq6_th = get_KER_theo(N, SNRy_set, keysize, dim=6)

    lw = 0.5
    ms = 5

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_oq_th,
        "-*",
        color="blue",
        linewidth=lw + 0.25,
        label=r"$KER_{theo}, Q=1$",
        markersize=ms,
    )

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_oq_pr,
        "--*",
        color="magenta",
        linewidth=lw + 0.25,
        label=r"$KER_{prac}, Q=1, r=11$",
        markersize=ms,
    )

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_vq4_th,
        "-^",
        color="red",
        linewidth=lw + 0.25,
        label=r"$KER_{theo}, Q=4$",
        markersize=ms,
    )

    plt.semilogy(
        10 * (np.log10(SNRx_set)),
        ker_vq4_pr,
        "--^",
        color="orange",
        linewidth=lw + 0.25,
        label=r"$KER_{prac}, Q=4, r=2$",
        markersize=ms,
    )

    plt.xlim([0, 40])
    plt.ylim([1e-4, 1])
    plt.grid(which="both")
    plt.legend(loc="lower left", fontsize=9)
    plt.ylabel(r"KER")
    plt.xlabel(r"$SNR_y$ (dB)")
    plt.savefig(
        "data_" + fname + "/figx_KER.jpg", bbox_inches="tight", pad_inches=0.02, dpi=450
    )
    plt.show()
    return


# %%
if __name__ == "__main__":

    fname = "220506"
    N = 16
    R = 5000
    keysize = 128
    bitsperdim = 4
    SNRx_set = get_SNRx_set_now()
    np.save("data_" + fname + "/SNR", SNRx_set)

    dim = 3
    print("Getting theoretical plot", dim)
    KER_theo = get_KER_theo(N, SNRx_set, keysize, dim)
    print("Getting practical plot", dim)
    KER_prac = get_VQ_KER_prac(N, SNRx_set, keysize, dim, R)

    plt.plot(KER_theo, "red")
    plt.plot(KER_prac, "green")
    plt.show()

    np.save(
        "data_"
        + fname
        + "/SVD_KER_analysis_theo_VQ_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "dim"
        + str(dim),
        np.array(KER_theo),
    )
    np.save(
        "data_"
        + fname
        + "/SVD_KER_analysis_prac_VQ_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "dim"
        + str(dim)
        + "bpd"
        + str(bitsperdim),
        np.array(KER_prac),
    )

    dim = 1
    print("Getting theoretical plot", dim)
    KER_theo = get_KER_theo(N, SNRx_set, keysize, dim)
    print("Getting practical plot", dim)
    KER_prac = get_OQ_KER_prac(N, SNRx_set, keysize, R)

    plt.plot(KER_theo, "blue")
    plt.plot(KER_prac, "black")
    plt.show()

    np.save(
        "data_"
        + fname
        + "/SVD_KER_analysis_theo_OQ_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "dim"
        + str(dim),
        np.array(KER_theo),
    )
    np.save(
        "data_"
        + fname
        + "/SVD_KER_analysis_prac_OQ_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "dim"
        + str(dim)
        + "bpd"
        + str(bitsperdim),
        np.array(KER_prac),
    )
