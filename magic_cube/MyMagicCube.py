import numpy as np


def make_magic(cube):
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


def get_magic_map(MC):
    test_run = MC.size
    my_map = {}
    for i in range(test_run):
        temp = tuple(np.array(np.where(MC == i)).ravel())
        my_map[i] = temp
    return my_map


def test_magic_cube(cube, dim, bitsperdim, partsperdim):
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


def get_magic_cube(dim, bitsperdim):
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
