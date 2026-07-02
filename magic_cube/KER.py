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
    return CEF.get_range(low=1, high=1e4, count=17)


def get_KE_DEF(
    N, keysize, ll, SNRx, partition, midpoint, my_power_list, regular_stackbig
):
    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    ind, indprime, _ = CEF.get_indAB_over(
        x, xprime, ll, partition, midpoint, my_power_list, regular_stackbig
    )
    bit = ind[:keysize]
    bitprime = indprime[:keysize]
    return np.count_nonzero(bit - bitprime) == 0


def KE_DEF_main(N, keysize, over, R, SNRx_set, fname, capacity=False):
    print("DEF")
    def_ker = []
    my_power_list = CEF.power_list(over)
    for SNRx in tqdm(SNRx_set):
        if capacity:
            keysize = int(np.floor((N / 2) * (np.log2(1 + SNRx))))
        ll = int(np.ceil(keysize / N))
        partition = URP.G_train_y_partition(2 ** (ll + over))
        midpoint = URP.G_train_y_midpoint(2 ** (ll + over))
        regular_stackbig = CEF.regularCode(ll + over)
        futures = [
            dask.delayed(get_KE_DEF)(
                N,
                keysize,
                ll,
                SNRx,
                partition,
                midpoint,
                my_power_list,
                regular_stackbig,
            )
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        def_ker.append(1 - (sum(results) / R))
    np.save(
        "data_"
        + fname
        + "/DEF_KER_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "over"
        + str(over),
        np.array(def_ker),
    )
    return


def get_KE_CEF(
    N,
    keysize,
    K,
    llprime,
    SNRx,
    want_prune,
    partition,
    midpoint,
    my_power_list,
    regular_stackbig,
):
    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    if want_prune:
        Q = CEF.gen_Q(K, x)  # pruned
    else:
        Q = CEF.gen_Q(K, x, eta_thres=math.inf)  # notpruned
    yy, yyprime = CEF.get_yy_yyprime(x, xprime, Q)
    ind, indprime, _ = CEF.get_indAB_over(
        yy, yyprime, llprime, partition, midpoint, my_power_list, regular_stackbig
    )
    bit = ind[:keysize]
    bitprime = indprime[:keysize]
    return np.count_nonzero(bit - bitprime) == 0


def KE_CEF_main(
    N, keysize, llprime, over, R, SNRx_set, want_prune, fname, capacity=False
):
    print("SVD-CEF")
    partition = CEF.train_y_partition(N, 2 ** (llprime + over))
    midpoint = CEF.train_y_midpoint(N, 2 ** (llprime + over))
    my_power_list = CEF.power_list(over)
    regular_stackbig = CEF.regularCode(llprime + over)
    svd_ker = []
    for SNRx in tqdm(SNRx_set):
        if capacity:
            keysize = int(np.floor((N / 2) * (np.log2(1 + SNRx))))
        K = int(np.ceil(keysize / llprime))
        futures = [
            dask.delayed(get_KE_CEF)(
                N,
                keysize,
                K,
                llprime,
                SNRx,
                want_prune,
                partition,
                midpoint,
                my_power_list,
                regular_stackbig,
            )
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        svd_ker.append(1 - (sum(results) / R))
    np.save(
        "data_"
        + fname
        + "/SVD_KER_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "over"
        + str(over)
        + "wantprune"
        + str(want_prune),
        np.array(svd_ker),
    )
    return


def get_KE_CEF_VQ(
    N, keysize, K, SNRx, want_prune, dim, partition, midpoint, MC, mmap, magic_size
):
    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    if want_prune:
        Q = CEF.gen_Q(K, x)  # pruned
    else:
        Q = CEF.gen_Q(K, x, eta_thres=math.inf)  # notpruned
    yy, yyprime = CEF.get_yy_yyprime(x, xprime, Q)
    keyA, keyB = CEF.get_indAB_VQ(
        yy, yyprime, keysize, dim, partition, midpoint, MC, mmap, magic_size
    )
    return np.count_nonzero(keyA - keyB) == 0


def KE_CEF_VQ_main(
    N, keysize, R, SNRx_set, want_prune, dim, bitsperdim, fname, capacity=False
):
    print("SVD-CEF-VQ")
    MC, mmap = CEF.get_magic_cube(dim, bitsperdim)
    magic_size = MC.size
    partition = CEF.train_y_partition(N, 2**bitsperdim)
    midpoint = CEF.train_y_midpoint(N, 2**bitsperdim)
    svdVQ_ker = []
    for SNRx in tqdm(SNRx_set):
        if capacity:
            keysize = int(np.floor((N / 2) * (np.log2(1 + SNRx))))
        K = keysize * dim
        futures = [
            dask.delayed(get_KE_CEF_VQ)(
                N,
                keysize,
                K,
                SNRx,
                want_prune,
                dim,
                partition,
                midpoint,
                MC,
                mmap,
                magic_size,
            )
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        svdVQ_ker.append(1 - (sum(results) / R))
    np.save(
        "data_"
        + fname
        + "/SVD_KER_VQ_N"
        + str(N)
        + "kys"
        + str(keysize)
        + "dim"
        + str(dim)
        + "bpd"
        + str(bitsperdim)
        + "wantprune"
        + str(want_prune),
        np.array(svdVQ_ker),
    )
    return


def my_plot1(fname, N):

    # DEF_ker0 = np.load('data_'+fname+'/DEF_KER_N16kys128over0.npy')
    # DEF_ker1 = np.load('data_'+fname+'/DEF_KER_N16kys128over1.npy')

    SVD_kerVQ_2_1 = np.load(
        "data_" + fname + "/SVD_KER_VQ_N16kys128dim2bpd1wantpruneTrue.npy"
    )
    SVD_kerVQ_2_3 = np.load(
        "data_" + fname + "/SVD_KER_VQ_N16kys128dim2bpd3wantpruneTrue.npy"
    )
    SVD_kerVQ_4_1 = np.load(
        "data_" + fname + "/SVD_KER_VQ_N16kys128dim4bpd1wantpruneTrue.npy"
    )
    SVD_kerVQ_4_3 = np.load(
        "data_" + fname + "/SVD_KER_VQ_N16kys128dim4bpd3wantpruneTrue.npy"
    )

    SVD_ker0p = np.load("data_" + fname + "/SVD_KER_N16kys128over0wantpruneTrue.npy")
    SVD_ker1p = np.load("data_" + fname + "/SVD_KER_N16kys128over1wantpruneTrue.npy")
    SNRx_set = np.load("data_" + fname + "/SNR.npy")

    lw = 0.5
    ms = 5

    ax1 = plt.subplot(1, 1, 1)
    # ax1.semilogy(10*(np.log10(SNRx_set)), DEF_ker0, '-*', color="blue",
    #              linewidth=lw+0.25, label=r"DQ,$l=\frac{L_{key}}{N}$,over=0", markersize=ms)
    # ax1.semilogy(10*(np.log10(SNRx_set)), DEF_ker1, '--*', color="blue",
    #              linewidth=lw+0.25, label=r"DQ,$l=\frac{L_{key}}{N}$,over=1", markersize=ms)

    ax1.semilogy(
        10 * (np.log10(SNRx_set)),
        SVD_ker0p,
        "-^",
        color="red",
        linewidth=lw + 0.25,
        label=r"SVD-CEF,l'=1,over=0",
        markersize=ms,
    )
    ax1.semilogy(
        10 * (np.log10(SNRx_set)),
        SVD_ker1p,
        "--^",
        color="red",
        linewidth=lw + 0.25,
        label=r"SVD-CEF,l'=1,over=1",
        markersize=ms,
    )

    ax1.semilogy(
        10 * (np.log10(SNRx_set)),
        SVD_kerVQ_2_1,
        "-o",
        color="green",
        linewidth=lw + 0.25,
        label=r"SVD-CEF-VQ,dim=2,bpd=1",
        markersize=ms,
    )
    ax1.semilogy(
        10 * (np.log10(SNRx_set)),
        SVD_kerVQ_2_3,
        "--o",
        color="green",
        linewidth=lw + 0.25,
        label=r"SVD-CEF-VQ,dim=2,bpd=3",
        markersize=ms,
    )
    ax1.semilogy(
        10 * (np.log10(SNRx_set)),
        SVD_kerVQ_4_1,
        "-.o",
        color="green",
        linewidth=lw + 0.25,
        label=r"SVD-CEF-VQ,dim=4,bpd=1",
        markersize=ms,
    )
    ax1.semilogy(
        10 * (np.log10(SNRx_set)),
        SVD_kerVQ_4_3,
        ":o",
        color="green",
        linewidth=lw + 0.25,
        label=r"SVD-CEF-VQ,dim=4,bpd=3",
        markersize=ms,
    )

    ax1.set_ylabel(r"KER")
    ax1.set_xlabel(r"$SNR_x$ (dB)")

    key = []
    SNRx_set = [SNRx_set[i] for i in range(0, len(SNRx_set), 3)]
    for SNRx in SNRx_set:
        key.append(int(np.floor((N / 2) * (np.log2(1 + SNRx)))))

    fig = ax1.figure
    ax1.set_xlim([1, 60])
    # ax1.set_ylim([1e-3,1.2])
    ax1.grid(which="both")
    ax1.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", fontsize=9)

    # ax2 = ax1.twiny()
    # ax2.set_xticks(10*np.log10(SNRx_set))
    # ax2.set_xticklabels(key)
    # ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
    # ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
    # ax2.spines['bottom'].set_position(('outward', 36))
    # ax2.set_xlabel('Key Length (bits)')
    # ax2.set_xlim(ax1.get_xlim())

    fig.savefig(
        "data_" + fname + "/fig_KER.jpg", bbox_inches="tight", pad_inches=0.02, dpi=450
    )
    fig.show()
    return


# %%
# def main():
# if __name__ == '__main__':
#     import cProfile
#     cProfile.run('main()', "output.dat")
#     import pstats
#     from pstats import SortKey
#     with open("output_time.txt", "w") as f:
#         p = pstats.Stats("output.dat", stream=f)
#         p.sort_stats("time").print_stats()
#     with open("output_calls.txt", "w") as f:
#         p = pstats.Stats("output.dat", stream=f)
#         p.sort_stats("calls").print_stats()


if __name__ == "__main__":
    fname = "220419"
    N = 16
    R = 2000
    keysize = 128
    llprime = 1
    want_prune = True
    SNRx_set = get_SNRx_set_now()
    np.save("data_" + fname + "/SNR", SNRx_set)
    # SNRx_set = [1000, 2000]
    # dim = 3
    # bitsperdim = 2
    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, dim, bitsperdim, fname)

    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 2, 1, fname)
    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 2, 2, fname)
    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 4, 1, fname)
    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 4, 2, fname)
    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 6, 1, fname)
    # KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 6, 2, fname)
    KE_CEF_VQ_main(N, keysize, R, SNRx_set, want_prune, 4, 3, fname)

    # overs = [1,3,7,11]
    # for over in overs:
    #     KE_CEF_main(N, keysize, llprime, over, R, SNRx_set, want_prune, fname)
    # KE_DEF_main(N, keysize, over, R, SNRx_set, fname)
    # over = 1
    # KE_CEF_main(N, keysize, llprime, over, R, SNRx_set, want_prune, fname)
    # KE_DEF_main(N, keysize, over, R, SNRx_set, fname)
