import module_SVD_CEF_basic as CEF
import module_URP_CEF_basic as URP
from dask.diagnostics import ProgressBar
import dask.multiprocessing
from tqdm import tqdm
import numpy as np
from numpy.linalg import norm
import math
import matplotlib.pyplot as plt
import random

dask.config.set(scheduler="processes", num_workers=8)
ProgressBar().register()


def rand_key(p):
    key1 = ""
    for i in tqdm(range(p)):
        temp = str(random.randint(0, 1))
        key1 += temp
    return key1


def backtrack(key, L, table):
    if len(key) < L:
        backtrack(key + "0", L, table)
        backtrack(key + "1", L, table)
    else:
        table[key] = 0


def get_C_maurer(L, K):
    temp = 0.7 - (0.8 / L) + ((1.6 + (12.8 / L)) * (K ** (-(4 / L))))
    return temp


def get_C_accurate(L, K):
    if K < 1000 * (2**L):
        raise Exception("K not large enough")
        return 0

    val_tab = {
        3: [0.2732725, 0.4890883],
        4: [0.3045101, 0.4435381],
        5: [0.3296587, 0.4137196],
        6: [0.3489769, 0.3941338],
        7: [0.3631815, 0.3813210],
        8: [0.3732189, 0.3730195],
        9: [0.3800637, 0.3677118],
        10: [0.3845867, 0.3643695],
        11: [0.3874942, 0.3622979],
        12: [0.3893189, 0.3610336],
        13: [0.3904405, 0.3602731],
        14: [0.3911178, 0.3598216],
        15: [0.3915202, 0.3595571],
        16: [0.3917561, 0.3594040],
    }

    d_L, e_L = val_tab[L]
    C2 = d_L + ((e_L * (2**L)) / K)
    return np.sqrt(C2)


def get_fk_alpha2(L, Q, K, bin_sample):

    if Q < 20 * (2**L):
        raise Exception("Q not large enough")

    if K < 1000 * (2**L):
        raise Exception("K not large enough")

    if len(bin_sample) < (Q + K) * L:
        raise Exception("sample not large enough")

    table = {}
    backtrack("", L, table)
    # print(table)
    initialization_segment = bin_sample[0 : Q * L]
    # print(initialization_segment)
    test_segment = bin_sample[Q * L : (Q + K) * L]
    # print(test_segment)
    for i in tqdm(range((Q - 1) * L, -1, -L)):
        block_id = i / L + 1
        # print(block_id)
        block = str(initialization_segment[i : i + L])
        # print(block)
        if table[block] < block_id:
            table[block] = block_id
    # print(table)

    my_sum = 0
    temp = 0
    g_k = np.zeros((K, 1))

    for i in tqdm(range(0, K * L, L)):
        block_id = Q + i / L + 1
        # print(block_id)
        block = str(test_segment[i : i + L])
        # print(block)
        diff = block_id - table[block]
        # print(diff)
        if diff == 1:
            my_sum += 1
            g_k[temp] = 1
        table[block] = block_id
        temp += 1
    fn1 = my_sum / K
    fn2 = np.sum(g_k) / K

    if fn1 != fn2:
        raise Exception("result mismatch")

    return g_k, fn1


def get_X(my_theta, my_alpha, B):
    # B=2**L
    temp1 = my_theta**my_alpha
    temp2 = (1 - my_theta) ** my_alpha
    temp3 = (B - 1) ** (my_alpha - 1)
    return temp1 + (temp2 / temp3)


def get_theta(X, my_alpha, B):
    tol = 1e-12
    lf = 1 / B
    rt = 1

    if X < lf or X > rt:
        return 0

    md = (lf + rt) / 2
    Xhat = get_X(md, my_alpha, B)
    while abs(X - Xhat) > tol:
        if X > Xhat:
            lf = md
        else:
            rt = md
        md = (lf + rt) / 2
        Xhat = get_X(md, my_alpha, B)
    return md


def get_bin_table(bits):
    table = {}
    for i in range(2**bits):
        table[i] = format(i, "b").zfill(bits)
    return table


def get_min_entropy(L, Q, K, bin_sample):
    my_alpha = 2
    g_k, f_k = get_fk_alpha2(L, Q, K, bin_sample)
    X = f_k
    c = get_C_accurate(L, K)
    my_sig = c * np.sqrt(np.var(g_k))
    Xprime = X - 2.576 * (my_sig / np.sqrt(K))
    print("\n", "X", X, "Xprime", Xprime, "1/B", 1 / (2**L))
    theta = get_theta(Xprime, my_alpha, 2**L)
    if theta:
        return -np.log2(theta) / L
    else:
        return 1


def get_single_yy_yyprime_fixedQ(N, K, Q, SNRx):
    x = CEF.gen_x(N)
    xprime = CEF.add_noise(x, SNRx)
    yy, yyprime = CEF.get_yy_yyprime(x, xprime, Q)
    return yy, yyprime


def get_yy_yyprime_fixedQ(N, K, Q, SNRx, R):
    # x = CEF.gen_x(N)
    # Q = CEF.gen_Q_noprune(K, x)
    futures = [
        dask.delayed(get_single_yy_yyprime_fixedQ)(N, K, Q, SNRx) for i in range(R)
    ]
    results = dask.compute(futures)[0]
    results = np.asarray(results)
    return results[:, 0, :, 0].T, results[:, 1, :, 0].T


# %% create DQ samples
if __name__ == "__main__":

    N = 16
    K = 128
    SNRx = 100
    R = 10000
    tt = 50

    bits_per_sample = np.ceil(K / N).astype(int)
    partition = URP.G_train_y_partition(2**bits_per_sample)
    bin_table = get_bin_table(bits_per_sample)

    temp_sample = [None] * tt
    temp_sampleprime = [None] * tt

    for i in range(tt):
        print("epoch", i + 1, "of", tt)
        print("creating x and xprime")

        x = np.random.normal(0, 1, (N, R))
        xprime = CEF.add_noise(x, SNRx)

        ind = CEF.get_ind_partition(x, partition).ravel()
        indprime = CEF.get_ind_partition(xprime, partition).ravel()

        print("creating strings")

        ind_str = [None] * len(ind)
        indprime_str = [None] * len(indprime)

        for j, inds in enumerate(ind):
            ind_str[j] = bin_table[inds]

        for j, inds in enumerate(indprime):
            indprime_str[j] = bin_table[inds]

        temp_sample[i] = "".join(ind_str)
        temp_sampleprime[i] = "".join(indprime_str)

        print("string creation done")

    print("joining epoch samples")
    sample = "".join(temp_sample)
    sampleprime = "".join(temp_sampleprime)

    print("saving epoch samples")

    text_file = open("DQ_data.txt", "w")
    nnn = text_file.write(sample)
    text_file.close()
    print(nnn)

    text_fileprime = open("DQ_data_prime.txt", "w")
    nnnprime = text_fileprime.write(sampleprime)
    text_fileprime.close()
    print(nnnprime)
# %% create CEF samples
if __name__ == "__main__":
    N = 16
    K = 128
    SNRx = 100
    R = 10000
    tt = 50
    x = CEF.gen_x(N)
    Q = CEF.gen_Q_noprune(K, x)
    temp_sample = [None] * tt
    temp_sampleprime = [None] * tt
    for i in range(tt):
        print("epoch", i + 1, "of", tt)
        print("creating yy and yyprime")
        yy, yyprime = get_yy_yyprime_fixedQ(N, K, Q, SNRx, R)
        partition = np.array([-1, 0, 1])
        ind = CEF.get_ind_partition(yy, partition).ravel()
        indprime = CEF.get_ind_partition(yyprime, partition).ravel()
        print("creating strings")

        temp_sample[i] = np.array2string(
            ind,
            separator="",
            threshold=math.inf,
            max_line_width=math.inf,
            prefix="",
            suffix="",
        )[1:-1]

        temp_sampleprime[i] = np.array2string(
            indprime,
            separator="",
            threshold=math.inf,
            max_line_width=math.inf,
            prefix="",
            suffix="",
        )[1:-1]

        print("string creation done")

    print("joining epoch samples")
    sample = "".join(temp_sample)
    sampleprime = "".join(temp_sampleprime)

    print("saving epoch samples")

    text_file = open("CEF_data.txt", "w")
    nnn = text_file.write(sample)
    text_file.close()
    print(nnn)

    text_fileprime = open("CEF_data_prime.txt", "w")
    nnnprime = text_fileprime.write(sampleprime)
    text_fileprime.close()
    print(nnnprime)
# %% evaluate samples for min entropy
if __name__ == "__main__":

    with open("bDQ_data.txt", "r") as file:
        sample = file.read()

    with open("bDQ_data_prime.txt", "r") as file:
        sampleprime = file.read()

    for L in range(3, 17):
        nn = np.floor(len(sample) / L).astype(int)
        Q = np.floor(nn / 10).astype(int)
        K = np.floor((9 * nn) / 10).astype(int)

        # Q = int(2e3)
        # K = int(2e5)
        # n = int(L*(Q+K))

        print("L:", L, "Q:", Q, "K:", K)

        rrr = get_min_entropy(L, Q, K, sample)
        print("\n estimated min entropy:", rrr, "\n")
        rrrprime = get_min_entropy(L, Q, K, sampleprime)
        print("\n estimated min entropy:", rrrprime, "\n\n\n")


# %%
# a, b = get_fk_alpha2(L, Q, K, bin_sample)
# my_alpha=2
# B=2**L
# thetas=np.linspace(1/B, 1,1000)
# Xs=np.zeros(np.shape(thetas))
# thetas_prime=np.zeros(np.shape(thetas))
# for i,my_theta in enumerate(thetas):
#     Xs[i]=get_X(my_theta,my_alpha,B)

# for i,X in enumerate(Xs):
#     thetas_prime[i]=get_theta(X,my_alpha,B)
# plt.plot(thetas,Xs,color='blue')
# plt.plot(thetas_prime,Xs,color='red')
# %%
