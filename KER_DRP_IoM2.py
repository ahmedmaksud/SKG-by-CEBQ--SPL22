from CEF_modules import module_URP_CEF_basic as URP
from CEF_modules import module_SVD_CEF_basic as CEF
from dask.diagnostics import ProgressBar
import dask.multiprocessing
from tqdm import tqdm
from functools import reduce
import numpy as np
import matplotlib.pyplot as plt
import math

dask.config.set(scheduler="processes", num_workers=8)
ProgressBar().register()


def get_unitary_matrix(N):
    temp = np.random.normal(0, 1, (N, N))
    Q, _ = np.linalg.qr(temp)
    return Q


def random_perm_mat(N):
    I = np.eye(N)
    idx = np.random.permutation(N)
    mat = np.zeros((N, N))
    for i in range(N):
        mat[i, :] = I[idx[i], :]
    return mat


def get_perm_mat_set(N, p, m):
    PM = np.zeros((N, N, m, p))
    for i in range(m):
        for j in range(p):
            PM[:, :, i, j] = random_perm_mat(N)
    return PM


def get_KE_DRP(
    N,
    K,
    keysize,
    llprime,
    SNRx,
    p_partition,
    partition,
    p_midpoint,
    midpoint,
    p_my_power_list_main,
    my_power_list_main,
    p_my_power_list_over,
    my_power_list_over,
    p_regular_stackbig,
    regular_stackbig,
    p_my_GC,
    my_GC,
    L,
):

    Q = np.random.normal(0, 1, (L, N, K))

    if K < N:
        Qid = get_unitary_matrix(N)[0:K, :]
    else:
        Qid = get_unitary_matrix(K)[:, 0:N]

    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    v = Qid @ x
    vprime = Qid @ xprime

    _, _, aaind, aaindprime, _, _, _, _ = CEF.get_indAB_over(
        v,
        vprime,
        int(np.log2(L)),
        p_partition,
        p_midpoint,
        p_my_power_list_main,
        p_my_power_list_over,
        p_regular_stackbig,
        p_my_GC,
    )

    aaind = aaind @ p_my_power_list_main
    aaindprime = aaindprime @ p_my_power_list_main

    newQ = np.zeros((K, N))
    newQprime = np.zeros((K, N))

    for i in range(K):
        newQ[i, :] = Q[aaind[i], :, i]
        newQprime[i, :] = Q[aaindprime[i], :, i]
    yy = newQ @ x
    yyprime = newQprime @ xprime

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

    return np.count_nonzero(ind - indprime), (np.count_nonzero(ind - indprime) == 0)


def KE_DRPCEF_main(N, R, keysize, llprime, SNRx_set, over):

    L = int(N / 2)
    K = int(np.ceil(keysize / llprime))

    p_partition = np.sqrt(N / K) * URP.G_train_y_partition(L * (2**over))
    p_midpoint = np.sqrt(N / K) * URP.G_train_y_midpoint(L * (2**over))
    p_my_power_list_over = CEF.power_list(over)
    p_my_power_list_main = CEF.power_list(int(np.log2(L)))
    p_regular_stackbig = CEF.regularCode(int(np.log2(L)) + over)
    p_my_GC = CEF.grayCode(int(np.log2(L)))

    partition = np.sqrt(N) * URP.G_train_y_partition(2 ** (llprime + over))
    midpoint = np.sqrt(N) * URP.G_train_y_midpoint(2 ** (llprime + over))
    my_power_list_over = CEF.power_list(over)
    my_power_list_main = CEF.power_list(llprime)
    regular_stackbig = CEF.regularCode(llprime + over)
    my_GC = CEF.grayCode(llprime)

    drp_ker = np.zeros(np.shape(SNRx_set))
    drp_ber = np.zeros(np.shape(SNRx_set))

    for i, SNRx in enumerate(SNRx_set):
        print(i)
        futures = [
            dask.delayed(get_KE_DRP)(
                N,
                K,
                keysize,
                llprime,
                SNRx,
                p_partition,
                partition,
                p_midpoint,
                midpoint,
                p_my_power_list_main,
                my_power_list_main,
                p_my_power_list_over,
                my_power_list_over,
                p_regular_stackbig,
                regular_stackbig,
                p_my_GC,
                my_GC,
                L,
            )
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        results = np.asarray(results)
        drp_ber[i] = np.sum(results[:, 0]) / (R * keysize)
        drp_ker[i] = np.sum(results[:, 1]) / (R)

    np.save(
        "data_BER/BER_DRP_N"
        + str(N)
        + "_R"
        + str(R)
        + "_keysize"
        + str(keysize)
        + "_over"
        + str(over)
        + "_llprime"
        + str(llprime),
        drp_ber,
    )
    np.save(
        "data_BER/KER_DRP_N"
        + str(N)
        + "_R"
        + str(R)
        + "_keysize"
        + str(keysize)
        + "_over"
        + str(over)
        + "_llprime"
        + str(llprime),
        drp_ker,
    )


def get_ind_indprime_IOM2(x, xprime, PM, K):

    N, _, m, p = np.shape(PM)

    idx = np.zeros((m, 1))
    idxprime = np.zeros((m, 1))
    for i in range(m):
        v = np.ones((N, 1))
        vprime = np.ones((N, 1))
        for j in range(p):
            v = v * (PM[:, :, i, j] @ x)
            vprime = vprime * (PM[:, :, i, j] @ xprime)
        idx[i, :] = np.argmax(v[0:K, :])
        idxprime[i, :] = np.argmax(vprime[0:K, :])
    return idx.astype(int), idxprime.astype(int)


def get_KE_IOM2(N, Kbits, keysize, SNRx, gc, p=3):

    m = int(np.ceil(keysize / Kbits))
    K = int(2**Kbits)

    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)

    PM = get_perm_mat_set(N, p, m)

    ind, indprime = get_ind_indprime_IOM2(x, xprime, PM, K)
    bit = gc[ind].ravel()
    bitprime = gc[indprime].ravel()

    # bit = CEF.get_binary(ind, Kbits)
    # bitprime = CEF.get_binary(indprime, Kbits)

    # bit = np.ravel(bit)
    # bitprime = np.ravel(bitprime)

    bit = bit[0:keysize]
    bitprime = bitprime[0:keysize]

    # return np.count_nonzero(ind-indprime) == 0, 1-(np.count_nonzero(bit-bitprime)/keysize)
    return np.count_nonzero(bit - bitprime), (np.count_nonzero(bit - bitprime) == 0)


def KE_IoM_main(N, R, keysize, SNRx_set):

    Kbits = np.log2(N).astype(int)
    gc = CEF.grayCode(Kbits)

    iom_ker = np.zeros(np.shape(SNRx_set))
    iom_ber = np.zeros(np.shape(SNRx_set))

    for i, SNRx in enumerate(SNRx_set):
        print(i)
        futures = [
            dask.delayed(get_KE_IOM2)(N, Kbits, keysize, SNRx, gc, p=N)
            for i in range(R)
        ]
        results = dask.compute(futures)[0]
        results = np.asarray(results)

        iom_ber[i] = np.sum(results[:, 0]) / (R * keysize)
        iom_ker[i] = np.sum(results[:, 1]) / (R)

        # iom_ker[i] = np.sum(results[:, 0])/(R)
        # iom_ber[i] = np.sum(results[:, 1])/(R)

    np.save(
        "data_BER/BER_IoM_N" + str(N) + "_R" + str(R) + "_keysize" + str(keysize),
        iom_ber,
    )
    np.save(
        "data_BER/KER_IoM_N" + str(N) + "_R" + str(R) + "_keysize" + str(keysize),
        iom_ker,
    )


# %%

if __name__ == "__main__":
    N = 16
    R = 50000
    llprime = 1
    over = 1
    keysize = 128
    SNRx_set = np.load("data_BER/SNRx_set_low1_high10000000_count36.npy")
    # KE_DRPCEF_main(N, R, keysize, llprime, SNRx_set, over)
    KE_IoM_main(N, R, keysize, SNRx_set)
