"""Drop-in replacement for finetune-hf-vits/monotonic_align/__init__.py.

The original needs a Cython build, which on Windows means installing a C++
compiler. This version runs the same monotonic alignment search (a line-by-line
port of its core.pyx) with numba, which installs from a wheel.
setup_windows.ps1 copies it over monotonic_align/__init__.py.
"""

import numba
import numpy as np
import torch


@numba.njit(cache=True)
def _maximum_path_each(path, value, t_y, t_x, max_neg_val=-1e9):
    index = t_x - 1
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[y - 1, x]
            if x == 0:
                if y == 0:
                    v_prev = 0.0
                else:
                    v_prev = max_neg_val
            else:
                v_prev = value[y - 1, x - 1]
            value[y, x] += max(v_prev, v_cur)
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and y != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index = index - 1


@numba.njit(parallel=True, cache=True)
def _maximum_path_batch(paths, values, t_ys, t_xs):
    for i in numba.prange(paths.shape[0]):
        _maximum_path_each(paths[i], values[i], t_ys[i], t_xs[i])


def maximum_path(neg_cent, mask):
    """neg_cent: [b, t_t, t_s], mask: [b, t_t, t_s] -> 0/1 path [b, t_t, t_s]."""
    device = neg_cent.device
    dtype = neg_cent.dtype
    values = np.ascontiguousarray(neg_cent.data.cpu().numpy().astype(np.float32))
    path = np.zeros(values.shape, dtype=np.int32)
    t_t_max = mask.sum(1)[:, 0].data.cpu().numpy().astype(np.int32)
    t_s_max = mask.sum(2)[:, 0].data.cpu().numpy().astype(np.int32)
    _maximum_path_batch(path, values, t_t_max, t_s_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)
