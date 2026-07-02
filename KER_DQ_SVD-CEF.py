from CEF_modules import module_SVD_CEF_basic as CEF
from CEF_modules import module_URP_CEF_basic as URP
from dask.diagnostics import ProgressBar
import dask.multiprocessing
from tqdm import tqdm
import numpy as np
from numpy.linalg import norm
import math
import matplotlib.pyplot as plt

dask.config.set(scheduler="processes", num_workers=8)
ProgressBar().register()

# if __name__ == '__main__':


def KER_CEF():
    # N_set = [8 ,16, 32]
    # N_set=[16]
    # want_prunes = [True, False]
    # low = 1
    # high = 1e3
    # count = 16
    # SNRx_set=CEF.get_range(low, high, count)
    # np.save('data_y/SNRx_set_low'+str(int(low))+'_high'+str(int(high))+'_count'+str(int(count)), SNRx_set)

    N = 16
    R = 50000
    K = 1024
    keysize = 128
    want_prune = False
    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")

    over = 1
    llprime = 2
    Kprime = int(np.ceil(keysize / llprime))

    midpoint = CEF.train_y_midpoint(N, 2 ** (llprime + over))
    partition = CEF.train_y_partition(N, 2 ** (llprime + over))
    my_power_list_over = CEF.power_list(over)
    my_power_list_main = CEF.power_list(llprime)
    regular_stackbig = CEF.regularCode(llprime + over)
    my_GC = CEF.grayCode(llprime)

    KER = np.zeros(np.shape(SNRx_set))
    BER = np.zeros(np.shape(SNRx_set))
    for i, SNRx in enumerate(SNRx_set):
        print(i)
        y_data = np.load(
            "../SVD-CEF_data_y/yy_N"
            + str(N)
            + "_R"
            + str(R)
            + "_K"
            + str(K)
            + "_SNRx"
            + str(int(SNRx))
            + "_wantprune"
            + str(want_prune)
            + ".npy"
        )
        y_dataprime = np.load(
            "../SVD-CEF_data_y/yyprime_N"
            + str(N)
            + "_R"
            + str(R)
            + "_K"
            + str(K)
            + "_SNRx"
            + str(int(SNRx))
            + "_wantprune"
            + str(want_prune)
            + ".npy"
        )
        temp_ker = np.zeros(R)
        temp_ber = np.zeros(R)
        for rr in range(R):
            yy = y_data[:Kprime, rr : rr + 1]
            yyprime = y_dataprime[:Kprime, rr : rr + 1]

            _, _, _, _, ind, indprime, _, _ = CEF.get_indAB_over(
                yy,
                yyprime,
                llprime,
                partition,
                midpoint,
                my_power_list_main,
                my_power_list_over,
                regular_stackbig,
                my_GC,
            )

            ind = ind[:keysize]
            indprime = indprime[:keysize]
            temp_ber[rr] = np.count_nonzero(ind - indprime)
            temp_ker[rr] = np.count_nonzero(ind - indprime) == 0
        BER[i] = np.sum(temp_ber) / (R * keysize)
        KER[i] = np.sum(temp_ker) / (R)
    np.save(
        "data_BER/BER_CEF_N"
        + str(N)
        + "_R"
        + str(R)
        + "_K"
        + str(K)
        + "_wantprune"
        + str(want_prune)
        + "_keysize"
        + str(keysize)
        + "_over"
        + str(over)
        + "_llprime"
        + str(llprime),
        BER,
    )
    np.save(
        "data_BER/KER_CEF_N"
        + str(N)
        + "_R"
        + str(R)
        + "_K"
        + str(K)
        + "_wantprune"
        + str(want_prune)
        + "_keysize"
        + str(keysize)
        + "_over"
        + str(over)
        + "_llprime"
        + str(llprime),
        KER,
    )


# if __name__ == '__main__':
def KER_DQ():
    # N_set = [8 ,16, 32]
    # N_set=[16]
    # want_prunes = [True, False]
    # low = 1
    # high = 1e3
    # count = 16
    # SNRx_set=CEF.get_range(low, high, count)
    # np.save('data_y/SNRx_set_low'+str(int(low))+'_high'+str(int(high))+'_count'+str(int(count)), SNRx_set)

    N = 16
    R = 50000
    K = 1024
    keysize = 128
    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")

    ll = int(np.ceil(keysize / N))
    over = 4

    midpoint = URP.G_train_y_midpoint(2 ** (ll + over))
    partition = URP.G_train_y_partition(2 ** (ll + over))
    my_power_list_over = CEF.power_list(over)
    my_power_list_main = CEF.power_list(ll)
    regular_stackbig = CEF.regularCode(ll + over)
    my_GC = CEF.grayCode(ll)

    KER = np.zeros(np.shape(SNRx_set))
    BER = np.zeros(np.shape(SNRx_set))
    for i, SNRx in enumerate(SNRx_set):
        print(i)
        temp_ker = np.zeros(R)
        temp_ber = np.zeros(R)
        for rr in range(R):
            x = CEF.gen_x(N)
            xprime = CEF.add_noise(x, SNRx)

            _, _, _, _, ind, indprime, _, _ = CEF.get_indAB_over(
                x,
                xprime,
                ll,
                partition,
                midpoint,
                my_power_list_main,
                my_power_list_over,
                regular_stackbig,
                my_GC,
            )

            ind = ind[:keysize]
            indprime = indprime[:keysize]
            temp_ber[rr] = np.count_nonzero(ind - indprime)
            temp_ker[rr] = np.count_nonzero(ind - indprime) == 0
        BER[i] = np.sum(temp_ber) / (R * keysize)
        KER[i] = np.sum(temp_ker) / (R)
    np.save(
        "data_BER/BER_DQ_N"
        + str(N)
        + "_R"
        + str(R)
        + "_K"
        + str(K)
        + "_keysize"
        + str(keysize)
        + "_over"
        + str(over)
        + "_ll"
        + str(ll),
        BER,
    )
    np.save(
        "data_BER/KER_DQ_N"
        + str(N)
        + "_R"
        + str(R)
        + "_K"
        + str(K)
        + "_keysize"
        + str(keysize)
        + "_over"
        + str(over)
        + "_ll"
        + str(ll),
        KER,
    )


def my_plot1():  # BER

    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")
    SNRx_set_dB = 10 * np.log10(SNRx_set)

    berCEF_0_1 = np.load(
        "data_BER/BER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over0_llprime1.npy"
    )
    berCEF_1_1 = np.load(
        "data_BER/BER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over1_llprime1.npy"
    )

    berDRP_0_1 = np.load("data_BER/BER_DRP_N16_R50000_keysize128_over0_llprime1.npy")
    berDRP_1_1 = np.load("data_BER/BER_DRP_N16_R50000_keysize128_over1_llprime1.npy")

    berIoM = np.load("data_BER/BER_IoM_N16_R50000_keysize128.npy")

    berDQ_4_8 = np.load("data_BER/BER_DQ_N16_R50000_K1024_keysize128_over4_ll8.npy")
    berDQ_0_8 = np.load("data_BER/BER_DQ_N16_R50000_K1024_keysize128_over0_ll8.npy")

    lw = 1.0
    ms = 4

    plt.semilogy(
        SNRx_set_dB,
        berDQ_0_8,
        "--",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $m=\L_{key}/M=8;\;l=0$",
    )
    plt.semilogy(
        SNRx_set_dB,
        berDQ_4_8,
        "-",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $m=\L_{key}/M=8;\;l=4$",
    )

    plt.semilogy(
        SNRx_set_dB,
        berCEF_0_1,
        "--o",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEF; $m=1;\;l=0$",
    )
    plt.semilogy(
        SNRx_set_dB,
        berCEF_1_1,
        "--*",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEF; $m=1;\;l=1$",
    )

    plt.semilogy(
        SNRx_set_dB,
        berDRP_0_1,
        "-.o",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP; $m=1;\;l=0$",
    )
    plt.semilogy(
        SNRx_set_dB,
        berDRP_1_1,
        "-.*",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP; $m=1;\;l=1$",
    )

    plt.semilogy(
        SNRx_set_dB,
        berIoM,
        "-.",
        color="magenta",
        markersize=ms,
        linewidth=lw,
        label=r"IoM-2",
    )

    plt.grid("both")
    plt.xlabel(r"$SNR_x$ (dB)")
    plt.ylabel("BER")
    plt.ylim(0.000001, 0)
    plt.legend(loc="lower left", fontsize=8)
    plt.savefig(
        "data_BER/fig_logy_BER_N16_R50000_K1024_keysize128",
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=450,
    )
    plt.show()


def my_plot2():  # KER

    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")
    SNRx_set_dB = 10 * np.log10(SNRx_set)

    kerCEF_0_1 = np.load(
        "data_BER/KER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over0_llprime1.npy"
    )
    kerCEF_1_1 = np.load(
        "data_BER/KER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over1_llprime1.npy"
    )

    kerDRP_0_1 = np.load("data_BER/KER_DRP_N16_R50000_keysize128_over0_llprime1.npy")
    kerDRP_1_1 = np.load("data_BER/KER_DRP_N16_R50000_keysize128_over1_llprime1.npy")

    kerIoM = np.load("data_BER/KER_IoM_N16_R50000_keysize128.npy")

    kerDQ_4_8 = np.load("data_BER/KER_DQ_N16_R50000_K1024_keysize128_over4_ll8.npy")
    kerDQ_0_8 = np.load("data_BER/KER_DQ_N16_R50000_K1024_keysize128_over0_ll8.npy")

    lw = 1.0
    ms = 4
    plt.semilogy(
        SNRx_set_dB,
        1 - kerCEF_0_1,
        "--o",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEbQ; $over=0;\;l'=1$",
    )
    plt.semilogy(
        SNRx_set_dB,
        1 - kerCEF_1_1,
        "--*",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEbQ; $over=1;\;l'=1$",
    )

    plt.semilogy(
        SNRx_set_dB,
        1 - kerDRP_0_1,
        "-.o",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP-CEbQ; $over=0;\;l'=1$",
    )
    plt.semilogy(
        SNRx_set_dB,
        1 - kerDRP_1_1,
        "-.*",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP-CEbQ; $over=1;\;l'=1$",
    )

    plt.semilogy(
        SNRx_set_dB,
        1 - kerIoM,
        "-.",
        color="magenta",
        markersize=ms,
        linewidth=lw,
        label=r"IoM-2",
    )

    plt.semilogy(
        SNRx_set_dB,
        1 - kerDQ_4_8,
        "-",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $over=4;\;l=8$",
    )
    plt.semilogy(
        SNRx_set_dB,
        1 - kerDQ_0_8,
        "--",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $over=0;\;l=8$",
    )

    plt.grid("both")
    plt.xlabel(r"$SNR_x$ (dB)")
    plt.ylabel("KER")
    plt.ylim(0.001, 0)
    plt.legend(loc="lower left", fontsize=9)
    plt.savefig(
        "data_BER/fig_logy_KER_N16_R50000_K1024_keysize128",
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=450,
    )
    plt.show()


def my_plot3():  # BER

    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")
    SNRx_set_dB = 10 * np.log10(SNRx_set)

    berCEF_0_1 = np.load(
        "data_BER/BER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over0_llprime1.npy"
    )
    berCEF_1_1 = np.load(
        "data_BER/BER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over1_llprime1.npy"
    )

    berDRP_0_1 = np.load("data_BER/BER_DRP_N16_R50000_keysize128_over0_llprime1.npy")
    berDRP_1_1 = np.load("data_BER/BER_DRP_N16_R50000_keysize128_over1_llprime1.npy")

    berIoM = np.load("data_BER/BER_IoM_N16_R50000_keysize128.npy")

    berDQ_4_8 = np.load("data_BER/BER_DQ_N16_R50000_K1024_keysize128_over4_ll8.npy")
    berDQ_0_8 = np.load("data_BER/BER_DQ_N16_R50000_K1024_keysize128_over0_ll8.npy")

    lw = 1.0
    ms = 4
    plt.plot(
        SNRx_set_dB,
        berCEF_0_1,
        "--o",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEbQ; $over=0;\;l'=1$",
    )
    plt.plot(
        SNRx_set_dB,
        berCEF_1_1,
        "--*",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEbQ; $over=1;\;l'=1$",
    )

    plt.plot(
        SNRx_set_dB,
        berDRP_0_1,
        "-.o",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP-CEbQ; $over=0;\;l'=1$",
    )
    plt.plot(
        SNRx_set_dB,
        berDRP_1_1,
        "-.*",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP-CEbQ; $over=1;\;l'=1$",
    )

    plt.plot(
        SNRx_set_dB,
        berIoM,
        "-.",
        color="magenta",
        markersize=ms,
        linewidth=lw,
        label=r"IoM-2",
    )

    plt.plot(
        SNRx_set_dB,
        berDQ_4_8,
        "-",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $over=4;\;l=8$",
    )
    plt.plot(
        SNRx_set_dB,
        berDQ_0_8,
        "--",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $over=0;\;l=8$",
    )

    plt.grid("both")
    plt.xlabel(r"$SNR_x$ (dB)")
    plt.ylabel("BER")
    plt.legend(loc="upper right", fontsize=9)
    plt.savefig(
        "data_BER/fig_liny_BER_N16_R50000_K1024_keysize128",
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=450,
    )
    plt.show()


def my_plot4():  # KER

    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")
    SNRx_set_dB = 10 * np.log10(SNRx_set)

    kerCEF_0_1 = np.load(
        "data_BER/KER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over0_llprime1.npy"
    )
    kerCEF_1_1 = np.load(
        "data_BER/KER_CEF_N16_R50000_K1024_wantpruneFalse_keysize128_over1_llprime1.npy"
    )

    kerDRP_0_1 = np.load("data_BER/KER_DRP_N16_R50000_keysize128_over0_llprime1.npy")
    kerDRP_1_1 = np.load("data_BER/KER_DRP_N16_R50000_keysize128_over1_llprime1.npy")

    kerIoM = np.load("data_BER/KER_IoM_N16_R50000_keysize128.npy")

    kerDQ_4_8 = np.load("data_BER/KER_DQ_N16_R50000_K1024_keysize128_over4_ll8.npy")
    kerDQ_0_8 = np.load("data_BER/KER_DQ_N16_R50000_K1024_keysize128_over0_ll8.npy")

    lw = 1.0
    ms = 4
    plt.plot(
        SNRx_set_dB,
        1 - kerCEF_0_1,
        "--o",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEbQ; $over=0;\;l'=1$",
    )
    plt.plot(
        SNRx_set_dB,
        1 - kerCEF_1_1,
        "--*",
        color="red",
        markersize=ms,
        linewidth=lw,
        label=r"SVD-CEbQ; $over=1;\;l'=1$",
    )

    plt.plot(
        SNRx_set_dB,
        1 - kerDRP_0_1,
        "-.o",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP-CEbQ; $over=0;\;l'=1$",
    )
    plt.plot(
        SNRx_set_dB,
        1 - kerDRP_1_1,
        "-.*",
        color="blue",
        markersize=ms,
        linewidth=lw,
        label=r"DRP-CEbQ; $over=1;\;l'=1$",
    )

    plt.plot(
        SNRx_set_dB,
        1 - kerIoM,
        "-.",
        color="magenta",
        markersize=ms,
        linewidth=lw,
        label=r"IoM-2",
    )

    plt.plot(
        SNRx_set_dB,
        1 - kerDQ_4_8,
        "-",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $over=4;\;l=8$",
    )
    plt.plot(
        SNRx_set_dB,
        1 - kerDQ_0_8,
        "--",
        color="green",
        markersize=ms,
        linewidth=lw + 0.25,
        label=r"DQ; $over=0;\;l=8$",
    )

    plt.grid("both")
    plt.xlabel(r"$SNR_x$ (dB)")
    plt.ylabel("KER")
    plt.xlim(-10, 70)
    plt.legend(loc="lower left", fontsize=8)
    plt.savefig(
        "data_BER/fig_liny_KER_N16_R50000_K1024_keysize128",
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=450,
    )
    plt.show()


if __name__ == "__main__":
    # KER_DQ()
    # KER_CEF()
    my_plot1()
    my_plot2()
    my_plot3()
    my_plot4()
