import numpy as np
import math
from scipy.linalg import svdvals
from scipy.sparse.linalg import svds
from numpy.linalg import norm
from numpy.linalg import qr
from numpy.linalg import eigh
from scipy.stats import ortho_group

###############################################################################


def gen_x(N, mode="iid_gaussian"):
    # numpy ndarray of shape (N,1)
    """
    This function generates a Nby1 numpy vector of zero mean unit variance
    Gaussian RV. The default mode is "iid_gaussian".
    The mode "unitnorm_gaussian" normalizes the norm of the vector.
    """
    if mode == "iid_gaussian":
        return np.random.normal(0, 1, size=(N, 1))
    elif mode == "unitnorm_gaussian":
        x = np.random.normal(0, 1, size=(N, 1))
        temp = norm(x, 2)
        x = x / temp
        if abs(norm(x, 2) - 1) > 1e-12:
            raise Exception("x not unit norm")
        return x
    else:
        raise Exception("mode not defined correctly")


###############################################################################


def pdf_y(N, y):
    # numpy ndarray of shape y
    """
    This function calculates the theoretical pdf of given y (the output of CEF)
    for given N. -1<=y<=1
    """
    if np.any(abs(y) > 1):
        raise Exception("y value out of bound")
    C = (math.gamma(N / 2)) / ((math.sqrt(math.pi)) * (math.gamma((N - 1) / 2)))
    return C * (1 - (y**2)) ** ((N - 3) / 2)


###############################################################################


def cdf_y(N, y):
    # numpy ndarray of shape y
    """
    This function calculates the cdf of given y (the output of CEF) for
    given N. -1<=y<=1
    """
    if np.any(abs(y) > 1):
        raise Exception("y value out of bound")
    C = (math.gamma(N / 2)) / ((math.sqrt(math.pi)) * (math.gamma((N - 1) / 2)))
    thetay = np.arcsin(y)
    return C * cos_integral(N - 2, thetay) + 0.5


###############################################################################


def cos_integral(N, theta):
    # numpy ndarray of shape theta
    """
    This function recursively finds value of integral int(cos^N(x)dx,0,theta)
    """
    if N == 0:
        return theta
    elif N == 1:
        return np.sin(theta)
    else:
        return ((np.sin(theta) * (np.cos(theta)) ** (N - 1)) / (N)) + (
            ((N - 1) / N) * (cos_integral(N - 2, theta))
        )


###############################################################################


def gen_Q(K, x, eta_thres=2.5, zeta_thres=0.1, check_Q=False):
    # numpy ndarray of shape (N,N,N,K)
    """
    This function generates NbyN Q for all l and k. Takes x satisfying eta is
    below a threshold
    """
    N = x.shape[0]
    Q = np.zeros((N, N, N, K))
    i = 0
    while i < K:
        temp = gen_single_Q(N)
        # and get_zeta(temp, x) >= zeta_thres:
        if get_eta(temp, x) <= eta_thres:
            Q[:, :, :, i] = temp
            i += 1
    if check_Q:
        test_Q(Q)
    return Q


###############################################################################


def gen_Q_noprune(K, x, zeta_thres=0.1, check_Q=False):
    # numpy ndarray of shape (N,N,N,K)
    """
    This function generates NbyN Q for all l and k. Does not care about eta
    """
    N = x.shape[0]
    Q = np.zeros((N, N, N, K))
    i = 0
    while i < K:
        temp = gen_single_Q(N)
        # and get_zeta(temp, x) >= zeta_thres:
        # if get_eta(temp, x) <= eta_thres:
        Q[:, :, :, i] = temp
        i += 1
    if check_Q:
        test_Q(Q)
    return Q


###############################################################################


def gen_single_Q(N):
    # numpy ndarray of shape (N,N,N)
    """
    This function generates NbyN Q for all l and single k
    """
    single_Q = np.zeros((N, N, N))
    for i in range(N):
        temp = np.random.normal(0, 1, (N, N))
        single_Q[:, :, i], _ = qr(temp)
    return single_Q


###############################################################################


def get_zeta(single_Q, x):
    # numpy float scalar
    """
    This function calculates \zeta which is sign preserve performance of CEF
    """
    yy, mm = get_single_Y(single_Q, x)
    return abs(my_norm_proj(yy, mm))


###############################################################################


def get_eta(single_Q, x):
    # numpy float scalar
    """
    This function calculates the \eta which is the error performance of CEF
    """
    T = make_T(single_Q, x)
    St = svdvals(T, overwrite_a=True, check_finite=False)
    St = St[0:-1]
    return np.sqrt((np.inner(St, St)) / (x.shape[0]))


###############################################################################


def make_T(single_Q, x, check_T=False):
    # numpy ndarray of shape (N,N)
    """
    This function calculates T matrix for finding eta
    """
    N = x.shape[0]
    if check_T:
        NQ = single_Q.shape[1]
        if N != NQ:
            raise Exception("x and Q dimension mismatch")
    M = get_M(single_Q, x)
    Z1 = M @ (M.T)
    if check_T:
        Z2 = get_MMt_from_xbar(single_Q, x @ (x.T))
        if norm(Z1 - Z2, "fro") > 1e-12:
            raise Exception("wrong Z")
    D, V = eigh(Z1)
    idx = np.argsort(-1 * D)
    D = D[idx]
    V = V[:, idx]
    if any(np.diff(D) > 0):
        raise Exception("D not in correct order")
    atemp = np.zeros((N, N))
    for j in range(1, N):
        atemp1 = 1 / (D[0] - D[j])
        atemp2 = V[:, j : j + 1] @ V[:, j : j + 1].T
        atemp3 = atemp2 * atemp1
        atemp = atemp + atemp3
    btemp = np.zeros((N, N))
    for l in range(0, N):
        btemp1 = x.T @ single_Q[:, :, l].T @ V[:, 0:1]
        btemp2 = btemp1 * np.eye(N)
        btemp3 = x @ V[:, 0:1].T @ single_Q[:, :, l]
        btemp4 = btemp2 + btemp3
        btemp5 = single_Q[:, :, l] @ btemp4
        btemp = btemp + btemp5
    return atemp @ btemp


###############################################################################


def get_M(single_Q, x):
    # numpy ndarray of shape (N,N)
    """
    This function calculates M matrix of CEF
    """
    dimM, _, L = np.shape(single_Q)
    M = np.zeros((dimM, L))
    for i in range(L):
        M[:, i : i + 1] = single_Q[:, :, i] @ x
    return M


###############################################################################


def get_MMt_from_xbar(single_Q, xbar):
    # numpy ndarray of shape (M,M)
    """
    This function calculates MMt from Q and xbar as described in CEF
    """
    M, _, L = np.shape(single_Q)
    ttemp = np.zeros((M, M))
    for i in range(L):
        temp1 = single_Q[:, :, i]
        temp2 = temp1 @ xbar @ temp1.T
        ttemp = ttemp + temp2
    return ttemp


###############################################################################


def test_Q(Q):
    """
    This functions cross checks the dimension of all Q and unitarity
    """
    M, N, L, K = np.shape(Q)
    if N != M or N != L:
        raise Exception("Q dimension not correct")
    for i in range(K):
        for j in range(L):
            if norm((Q[:, :, j, i].T @ Q[:, :, j, i]) - np.eye(N), "fro") > 1e-12:
                raise Exception("Q matrix not unitary")


###############################################################################


def get_Y(Q, x, check_Y=False):
    # numpy ndarray of shape (N,K)
    """
    This function generates Y matrix according to CEF
    """
    N = x.shape[0]
    K = Q.shape[-1]
    Y = np.zeros((N, K))
    for i in range(K):
        Y[:, i : i + 1], _ = get_single_Y(Q[:, :, :, i], x, check_Y)
    return Y


###############################################################################


def get_single_Y(single_Q, x, check_Y=False):
    # numpy ndarray of shape (N,1)
    """
    This function generates single Y vector according to CEF
    """
    M = get_M(single_Q, x)
    vv = M.mean(axis=1).reshape(x.shape)
    if check_Y:
        MMt = M @ M.T
        MMt1 = get_MMt_from_xbar(single_Q, x @ x.T)
        if norm(MMt - MMt1, "fro") > 1e-12:
            raise Exception("MMt not correct")
    temp, _, _ = svds(M, k=1, tol=1e-12, which="LM", v0=vv)
    return temp, vv

    # temp, _, _ = svds(M, k=1, ncv=x.shape[0]-1, tol=1e-12, which='LM',
    #                   v0=vv, solver='arpack')
    # return temp, vv
    # temp, _, _ = svds(MMt, k=1, which='LM', v0=np.ones(x.shape))
    # temp, _, _ = svds(MMt, k=1, which='LM', v0=x)


#     V=np.eye(x.shape[0])
# #    count=0
#     for count in range(x.shape[0]):
#         vv=V[:,count:count+1]
#         temp, _, _ = svds(MMt, k=1, tol=1e-12, which='LM',v0=vv)
#         if my_norm_proj(vv,-temp)>0.383:
#             #print(vv)
#             break

# for i in range(1,x.shape[0]):
#     if M[:,0].T@M[:,i]<0:
#         M[:,i]=-M[:,i]

#  temp, _, _ = svds(MMt, k=1, tol=1e-12, which='LM',
#                  v0=np.ones(x.shape), solver='arpack')

# temp, _, _ = svds(MMt, k=1, tol=1e-12, which='LM',
#                   v0=-temp, solver='arpack')

# temp, _, _ = svds(M, k=1, ncv=x.shape[0]-1, tol=1e-12, which='LM',
#                   v0=M[:,0], solver='arpack')

# pos=np.argmax(abs(temp))
#     thr=x.shape[0]-1
# #    print(temp)
#     newtemp=M.T@temp
#  #   print(newtemp)
#     a=np.argsort(abs(newtemp),axis=0)
#     newnewtemp=newtemp[a[-thr:]]
#   #  print(newnewtemp)
#     flag=np.sum(np.sign(newnewtemp))
#    # print(flag)

#     if flag>0:
#         return temp
#     else:
#         return -temp

# return temp*(np.sign(np.sum(MMt@temp)))  # numpy ndarray of shape (N,1)

# return temp*(np.sign(temp[pos]))  # numpy ndarray of shape (N,1)

# trysize = 15
# SNR = 10000
# temp = np.zeros((x.shape[0], trysize))
# for i in range(trysize):
#     # temp_v0=add_noise(x,SNR)
#     temp_v0 = add_noise(np.ones(x.shape), SNR)
#     temp[:, i:i+1], _, _ = svds(MMt, k=1, which='LM',
#                                 v0=temp_v0, solver='lobpcg', random_state=0)
# myref = temp[:, 0:1]
# count = 0
# for i in range(trysize):
#     ttemp = temp[:, i:i+1]
#     if myref.T@ttemp > 0:
#         count += 1
#     else:
#         count -= 1
# if count > 0:
#     return myref
# else:
#     return -myref
###############################################################################


def my_norm_proj(a, b):
    # numpy float scalar
    """
    This function takes two Nby1 vectors and return the costheta value
    """
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    temp = (a.T @ b)[0][0]
    return temp / (na * nb)


###############################################################################


def add_noise(x, SNR):
    # numpy ndarray of shape x
    """
    This function adds white gaussian noise to x according to SNR assuming x is
    iid with unit variance
    """
    w = np.random.normal(0, (1 / np.sqrt(SNR)), np.shape(x))
    return x + w


###############################################################################


def find_SNR(x, xprime):
    # scalar float
    """
    This function finds SNR from x and xprime. SNR=var(x)/var(xprime-x)
    """
    w = xprime - x
    return (np.var(x)) / (np.var(w))


###############################################################################


def orient_Y(Y, Yprime):
    # numpy ndarray of shape Yprime
    """
    The function orients all the columns of Yprime according to to original Y
    """
    N1, K1 = np.shape(Y)
    N2, K2 = np.shape(Yprime)
    if N1 != N2 or K1 != K2:
        raise Exception("Y and Yprime dimension mismatch")
    newYprime = np.zeros((N1, K1))
    for i in range(K1):
        temp = Y[:, i : i + 1]
        tempprime = Yprime[:, i : i + 1]
        if norm(temp + tempprime) < norm(temp - tempprime):
            newYprime[:, i : i + 1] = -tempprime
        else:
            newYprime[:, i : i + 1] = tempprime
    return newYprime


###############################################################################


def bisectionMethod(N, target, a=-1, b=1, tol=1e-12):
    # scalar float
    """
    Bisection search algorithm based on CDF_Y
    """
    c = (a + b) / 2
    while abs(cdf_y(N, c) - target) > tol:
        if (cdf_y(N, c) - target) < 0 and (cdf_y(N, a) - target) < 0:
            a = c
        else:
            b = c
        c = (a + b) / 2
    return c


###############################################################################


def train_y_partition(N, n_parti):
    # numpy ndarray of shape (n_parti+1)
    """
    This function computes the boundaries of equiprobable quantizer given N and
    # of partitions n_parti
    """
    partition = np.linspace(0, 1, n_parti + 1)
    partition = partition[1:-1]
    for i in range(len(partition)):
        partition[i] = bisectionMethod(N, target=partition[i])
    partition = np.insert(np.append(partition, [1]), 0, -1)
    return partition


###############################################################################


def train_y_midpoint(N, n_mid):
    # numpy ndarray of shape (n_mid)
    """
    This function computes the boundaries of equiprobable quantizer given N and
    # of partitions Nb
    """
    partition = np.linspace(0, 1, n_mid + 1)
    midpoint = 0.5 * (partition[0:-1] + partition[1:])
    for i in range(len(midpoint)):
        midpoint[i] = bisectionMethod(N, target=midpoint[i])
    return midpoint


###############################################################################


def get_ind_partition(x, partition):
    # numpy int (0 -> n_parti-1) ndarray of shape x
    """
    Returns the indices of partitions where the elements of x falls
    """
    return np.clip((np.digitize(x, partition) - 1), 0, len(partition) - 2)


###############################################################################


def get_yy_yyprime(x, xprime, Q):
    # numpy ndarray of shape (K,1)
    """
    Generates yy & yyprime vectors for Ny=1 which is conventional output of CEF
    """
    K = Q.shape[-1]
    Y = get_Y(Q, x)
    Yprime = get_Y(Q, xprime)
    Yprime = orient_Y(Y, Yprime)
    yy = np.reshape(Y[0, :], (K, 1))
    yyprime = np.reshape(Yprime[0, :], (K, 1))
    return yy, yyprime


###############################################################################


def regularCode(n_bit):
    # numpy int (0,1) ndarray of shape (2**n_bit,n_bit)
    """
    creates 2D-array of all binary of n bits
    """
    aa = "{0:0" + str(n_bit) + "b}"
    idx_stack = np.zeros((2**n_bit, n_bit))
    for i in range(2**n_bit):
        idx_stack[i : i + 1, :] = np.array(list(aa.format(i)))
    return idx_stack.astype(int)


###############################################################################


def power_list(n_bit):
    # numpy int ndarray of shape (n_bits,1)
    """
    creates 2D-array of all binary powers for bin2int conversion
    """
    return np.array([2**i for i in range(n_bit - 1, -1, -1)]).reshape((-1, 1))


###############################################################################


def grayCode(n_bit):
    # numpy ndarray of shape (2**n_bit,n_bit)
    """
    creates 2D-array of all gray code binary of n bits
    """
    result = [0]
    for i in range(n_bit):
        for n in reversed(result):
            result.append(1 << i | n)
    aa = "{0:0" + str(n_bit) + "b}"
    idx_stack = np.zeros((2**n_bit, n_bit))
    for i in range(2**n_bit):
        idx_stack[i : i + 1, :] = np.array(list(aa.format(int(result[i]))))
    return idx_stack.astype(int)


###############################################################################


def get_indAB_over(
    yy,
    yyprime,
    log_num_of_ind,
    partition,
    midpoint,
    my_power_list_main,
    my_power_list_over,
    regular_stackbig,
    my_GC,
):
    # numpy int (0,1) ndarray of shape (len(yy)*log_num_of_ind)
    """
    Gives the generated keys after using over quantization scheme
    log_num_of_ind = number of main quantization intervals
    partition & midpoint contains over quantization bits
    my_power_list_main = power of main quantization bits
    my_power_list_over = power of over quantization bits
    regular_stackbig contains both main & over quantization bits
    my_GC contains main quantization bits only
    """
    over = my_power_list_over.shape[0]
    ind_A = get_ind_partition(yy, partition)
    idx_stackA = regular_stackbig[ind_A[:, 0], :]
    binary_indA = idx_stackA[:, 0:log_num_of_ind]
    if not over:
        copoint = np.zeros(yy.shape).astype(int)
    else:
        copoint = (idx_stackA[:, log_num_of_ind:] @ my_power_list_over).astype(int)
    regular_stacksmall = regular_stackbig[: 2**log_num_of_ind, -log_num_of_ind:]
    base_slot = np.array(
        [i for i in range(0, 2 ** (over + log_num_of_ind), 2**over)]
    ).reshape((1, -1))
    ind_mat = base_slot + copoint
    ind_B = np.argmin(abs(yyprime - midpoint[ind_mat]), axis=1).reshape((-1, 1))
    binary_indB = regular_stacksmall[ind_B[:, 0], :]
    gray_binary_indA = my_GC[(binary_indA @ my_power_list_main).astype(int)][:, 0, :]
    gray_binary_indB = my_GC[(binary_indB @ my_power_list_main).astype(int)][:, 0, :]
    return (
        np.ravel(binary_indA),
        np.ravel(binary_indB),
        binary_indA,
        binary_indB,
        np.ravel(gray_binary_indA),
        np.ravel(gray_binary_indB),
        gray_binary_indA,
        gray_binary_indB,
    )


"""
N=16
K=32
SNRx=75

x=CEF.gen_x(N)
Q=CEF.gen_Q_noprune(K, x)
xprime=CEF.add_noise(x, SNRx)
yy,yyprime=CEF.get_yy_yyprime(x, xprime, Q)

log_num_of_ind=4
over=2
midpoint=CEF.train_y_midpoint(N,2**(log_num_of_ind+over))
partition=CEF.train_y_partition(N,2**(log_num_of_ind+over))
my_power_list_over=CEF.power_list(over)
my_power_list_main=CEF.power_list(log_num_of_ind)
regular_stackbig=CEF.regularCode(log_num_of_ind+over)
my_GC=CEF.grayCode(log_num_of_ind)

a,b,c,d,e,f,g,h=CEF.get_indAB_over(yy, yyprime, log_num_of_ind, partition, midpoint,
                   my_power_list_main, my_power_list_over,
                   regular_stackbig, my_GC)        
"""

###############################################################################


def make_magic(cube):
    # same object as cube but shuffled numbers entered in there
    """
    Takes a N dim numbered tensor and shuffles the entry numbers so that each
    pair of number has the same distance within them
    """
    if cube.ndim == 1:
        raise Exception("Dimension one not allowed")
        return
    num_row, num_col = cube.shape[0:2]
    if num_row != num_col or num_row % 2 != 0:
        raise Exception("Matrix not square and even")
        return
    half_num_row = int(num_row / 2)
    cube[half_num_row:num_row] = np.roll(
        cube[half_num_row:num_row], half_num_row, axis=1
    )
    if cube.ndim == 2:
        return
    for i in range(num_row):
        make_magic(cube[i])
    return


###############################################################################


def get_magic_map(MC):
    # Dict of length MC.size with entry of MC as key its index as value
    """
    Constructs a dictionary to find the position of a given value in the cube
    """
    test_run = MC.size
    my_map = {}
    for i in range(test_run):
        temp = tuple(np.array(np.where(MC == i)).ravel())
        my_map[i] = temp
    return my_map


###############################################################################


def test_magic_cube(cube, dim, bitsperdim, partsperdim):
    # nd array of shape(cube.size/2)
    """
    Creates nd array of shape(cube.size/2) where all the squared distance of
    pair members are calculated for all possible pair
    """
    if cube.size != 2 ** (dim * bitsperdim) or cube.size != partsperdim**dim:
        raise Exception("Cube dimension mismatch")
        return
    test_run = cube.size
    data = np.zeros(test_run)
    for i in range(test_run):
        j = (i + (test_run / 2)) % test_run
        p = np.array(np.where(cube == i)) - np.array(np.where(cube == j))
        data[i] = np.ravel(p.T @ p)
    return data


###############################################################################


def get_magic_cube(dim, bitsperdim):
    # tensor of dim having 2**bitsperdim per dimension and dictionary
    """
    Generates and tests magic cube given by dimension and partition bits per
    dimension, also provides dict of finding position of an entry
    """
    partsperdim = 2**bitsperdim
    cube_shape = tuple([partsperdim] * dim)
    MT = np.arange(partsperdim**dim).reshape(cube_shape)
    make_magic(MT)
    res = test_magic_cube(MT, dim, bitsperdim, partsperdim)
    dist = dim * ((2 ** (bitsperdim - 1)) ** 2)
    print(dist)
    if np.all(res - dist):
        raise Exception("we have a problem")
    my_magic_map = get_magic_map(MT)
    return MT, my_magic_map


###############################################################################


def get_indAB_VQ(yy, yyprime, keysize, dim, partition, midpoint, MC, mmap, magic_size):
    # numpy int (0,1) ndarray of shape (keysize)
    """
    Gives the generated keys after using vector quantization scheme
    """
    yy = yy.reshape(keysize, dim)
    yyprime = yyprime.reshape(keysize, dim)
    ind = get_ind_partition(yy, partition)
    key_numberA = np.array([MC[tuple(ind[i])] for i in range(keysize)])
    keyA = np.digitize(key_numberA, [int(magic_size / 2)])
    key_numberA_compliment = np.array(
        [int((i + (magic_size / 2)) % magic_size) for i in key_numberA]
    )
    sendBob = np.sort(
        np.vstack((key_numberA, key_numberA_compliment)), axis=0, kind="quicksort"
    ).T
    keyB = np.zeros(keysize).astype(int)
    for i in range(keysize):
        tempA = midpoint[list(mmap[sendBob[i, 0]])]
        tempB = midpoint[list(mmap[sendBob[i, 1]])]
        tempy = yyprime[i]
        if norm(tempy - tempA) > norm(tempy - tempB):
            keyB[i] = 1
    return keyA, keyB


###############################################################################


def get_range(low=1, high=1e8, count=41):
    # numpy ndarray of shape (count)
    """
    Get logarithmic range from low to high, number of slots is count
    """
    temp = np.linspace(np.log10(low), np.log10(high), count)
    return 10 ** (temp)
