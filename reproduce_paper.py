#!/usr/bin/env python3
"""
Wrapper that regenerates the figures and table of

  A. Maksud and Y. Hua, "Secret Key Generation by Continuous Encryption
  Before Quantization," IEEE Signal Processing Letters, vol. 29, 2022.

The computation is done by the original modules in lib/ and by main_test.py.
This script runs them in parallel and collects the output into results/.

  fig2    KER vs key length for DQ, SVD-CEF, DRP, IoM-2
  fig3    NIST SP 800-22 p-values of the generated keys
  table1  peak correlation of key bits

  python reproduce_paper.py [--preset full|quick|smoke]
                            [--only fig2 fig3 table1] [--workers N]
"""

import os

# one BLAS thread per process (parallelism is at the process level); set
# before numpy is imported.
for _v in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import logging
import warnings
import matplotlib

matplotlib.use("Agg")  # headless
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")

import argparse
import csv
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from lib import module_SVD_CEF_basic as CEF
from lib import module_SVD_CEF_advanced as CEFA
from lib import module_ECC_RCHM as ECC

# original monolithic module (unchanged); Table I uses its get_indAB_over
from lib import module_SVD_CEF_basic_CEbQ_monolithic668 as MONO

# original Fig. 2 key workers (get_KE_DEF / get_KE_CEF / get_KE_DRP / get_KE_IOM2)
import main_test as MT

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
NIST_DIR = os.path.join(HERE, "results", "nist")
os.makedirs(RESULTS_DIR, exist_ok=True)

BASE_SEED = 20220620  # fixed seed
N = 16  # block length (paper Section III)
SNR_LOW, SNR_HIGH, SNR_COUNT = 10, 1e7, 46  # 10..70 dB log grid
NIST_SUITE_URL = "https://github.com/stevenang/randomness_testsuite"

# (tag, over-quantization l); IoM-2 has no l sweep
FIG2_SERIES = (
    [("DEF", o) for o in (0, 1, 3)]
    + [("CEFp", o) for o in (0, 1, 3)]
    + [("CEFu", o) for o in (0, 1, 3)]
    + [("DRP", o) for o in (0, 1, 3)]
    + [("IOM", 0)]
)
RESULTS = {}  # in-memory cache of computed sweep arrays, keyed by stem


def log(msg):
    print(msg, flush=True)


def save_arr(stem, arr):
    arr = np.asarray(arr, dtype=float)
    RESULTS[stem] = arr
    np.save(os.path.join(RESULTS_DIR, stem + ".npy"), arr)
    return arr


def get_arr(stem):
    if stem in RESULTS:
        return RESULTS[stem]
    path = os.path.join(RESULTS_DIR, stem + ".npy")
    if os.path.exists(path):
        RESULTS[stem] = np.load(path)
        return RESULTS[stem]
    return None


def prun(worker, tasks, workers, desc):
    """Run worker over tasks across processes; results in task order."""
    if not tasks:
        return []
    if workers and workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            return list(tqdm(ex.map(worker, tasks), total=len(tasks), desc=desc))
    return [worker(t) for t in tqdm(tasks, desc=desc)]


# Fig. 2: KER vs key length
def keysize_at(snr):
    return int(np.floor((N / 2) * (np.log2(1 + snr))))


def w_fig2(task):
    """Compute one (tag, over, SNRx) cell: KER and BER over R realizations."""
    tag, over, j, snr, llprime, R, seed = task
    np.random.seed(seed)
    keysize = keysize_at(snr)
    kk = 0  # # of realizations with KA == KB
    bb = 0.0  # sum of per-realization bit-accuracy

    if tag == "DEF":
        ll = int(np.ceil(keysize / N))
        partition = ECC.G_train_y_partition(2 ** (ll + over))
        midpoint = ECC.G_train_y_midpoint(2 ** (ll + over))
        gc = CEFA.grayCode(ll)
        for _ in range(R):
            m, b = MT.get_KE_DEF(N, keysize, ll, snr, partition, midpoint, gc)
            kk += m
            bb += b
    elif tag in ("CEFp", "CEFu"):
        want_prune = tag == "CEFp"
        partition = CEFA.train_y_partition(N, 2 ** (llprime + over))
        midpoint = CEFA.train_y_midpoint(N, 2 ** (llprime + over))
        gc = CEFA.grayCode(llprime)
        for _ in range(R):
            m, b = MT.get_KE_CEF(
                N, keysize, llprime, snr, partition, midpoint, gc, want_prune
            )
            kk += m
            bb += b
    elif tag == "DRP":
        partition, midpoint = CEFA.train_y_partition_midpoint_RP(
            N, 2 ** (llprime + over)
        )
        gc = CEFA.grayCode(llprime)
        L = int(N / 2)
        for _ in range(R):
            m, b = MT.get_KE_DRP(
                N, keysize, llprime, snr, partition, midpoint, L, gc, over
            )
            kk += m
            bb += b
    elif tag == "IOM":
        Kbits = int(np.ceil(np.log2(N)))
        gc = CEFA.grayCode(Kbits)
        for _ in range(R):
            m, b = MT.get_KE_IOM2(N, Kbits, keysize, snr, gc, p=N)
            kk += m
            bb += b
    else:
        raise ValueError(tag)

    return tag, over, j, 1 - (kk / R), 1 - (bb / R)


def phase_fig2(cfg, workers):
    snr_set = cfg["SNRx_set"]
    idxs = cfg["snr_idxs"]
    R = cfg["FIG2_R"]
    llprime = 1

    tasks, tid = [], 0
    for (tag, over) in FIG2_SERIES:
        for j in idxs:
            tasks.append(
                (tag, over, j, snr_set[j], llprime, R, BASE_SEED + 10000 + tid)
            )
            tid += 1

    res = prun(w_fig2, tasks, workers, "fig2")

    # bucket results back per series, aligned to the evaluated SNR indices
    ker = {key: np.full(len(idxs), np.nan) for key in FIG2_SERIES}
    ber = {key: np.full(len(idxs), np.nan) for key in FIG2_SERIES}
    pos = {j: p for p, j in enumerate(idxs)}
    for tag, over, j, k_val, b_val in res:
        ker[(tag, over)][pos[j]] = k_val
        ber[(tag, over)][pos[j]] = b_val

    for (tag, over) in FIG2_SERIES:
        save_arr(f"fig2_KER_{tag}_over{over}", ker[(tag, over)])
        save_arr(f"fig2_BER_{tag}_over{over}", ber[(tag, over)])
    save_arr("fig2_SNRx", snr_set[idxs])
    log(f"  Fig.2 sweeps done ({len(FIG2_SERIES)} series x {len(idxs)} SNRx pts)")
    plot_fig2(cfg)


def _semilogy_safe(ax, x, y, *a, **k):
    """semilogy that skips zeros/NaNs (KER=0 has no place on a log axis)."""
    y = np.asarray(y, dtype=float).copy()
    y[y <= 0] = np.nan
    ax.semilogy(x, y, *a, **k)


def plot_fig2(cfg):
    snr = get_arr("fig2_SNRx")
    if snr is None:
        log("  [skip Fig2] no SNRx array")
        return
    snr_db = 10 * np.log10(snr)
    lw, ms = 0.75, 5
    style = {  # tag -> (color, marker)
        "DEF": ("blue", "*"),
        "CEFu": ("red", "^"),
        "CEFp": ("magenta", "v"),
        "DRP": ("green", "s"),
        "IOM": ("#ff7f0e", "o"),
    }
    line_over = {0: "-", 1: "--", 3: ":"}
    label = {
        "DEF": "DQ",
        "CEFu": "SVD-CEF",
        "CEFp": "SVD-CEF pruned",
        "DRP": "DRP",
        "IOM": "IoM-2",
    }

    fig, ax1 = plt.subplots(figsize=(7, 5))
    for i, (tag, over) in enumerate(FIG2_SERIES):
        a = get_arr(f"fig2_KER_{tag}_over{over}")
        if a is None:
            continue
        color, marker = style[tag]
        if tag == "IOM":
            lab, ls = "IoM-2", "-"
        else:
            lab = rf"{label[tag]}, $l$={over}"
            ls = line_over[over]
        _semilogy_safe(
            ax1,
            snr_db,
            a,
            ls + marker,
            color=color,
            linewidth=lw + 0.25,
            label=lab,
            markersize=ms,
            markevery=(i % 4, 4),  # dense lines, staggered/thinned markers
        )

    ax1.set_ylabel("KER")
    ax1.set_xlabel(r"$SNR_x$ (dB)")
    ax1.set_xlim([10, 70])
    ax1.set_ylim([1e-3, 1.2])
    ax1.grid(which="both")
    ax1.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", fontsize=8)

    # secondary axis: key length Lkey = (N/2) log2(1+SNRx)
    step = max(1, len(snr) // 7)
    sub = [snr[i] for i in range(0, len(snr), step)]
    keylen = [keysize_at(s) for s in sub]
    ax2 = ax1.twiny()
    ax2.set_xticks(10 * np.log10(sub))
    ax2.set_xticklabels(keylen)
    ax2.xaxis.set_ticks_position("bottom")
    ax2.xaxis.set_label_position("bottom")
    ax2.spines["bottom"].set_position(("outward", 36))
    ax2.set_xlabel("Key Length (bits)")
    ax2.set_xlim(ax1.get_xlim())

    path = os.path.join(RESULTS_DIR, "fig2_KER_vs_SNRx.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    log(f"  figure -> {path}")


# Fig. 3: NIST SP 800-22 tests, run on the cloned suite
NIST_KEYSIZE = 128  # key length per realization
NIST_CHUNK = 256  # realizations per task (fixed, so seeds are worker-count independent)
Q_SEED = BASE_SEED + 777  # fixed seed for the shared public SVD-CEF matrix Q
NIST_METHODS = [  # (tag, plot label, seed offset)
    ("DQ", "DQ", 100000),
    ("CEF", "SVD-CEF", 200000),
    ("DRP", "DRP", 300000),
    ("IOM", "IoM-2", 400000),
]


def _bits_to_str(arr):
    return "".join(np.asarray(arr, dtype=int).astype(str))


def w_nistgen(task):
    """Generate one chunk of Alice's key bits for a method; returns (idx, str)."""
    method, cidx, n_real, seed, P = task
    np.random.seed(seed)
    Nn, keysize = P["N"], P["keysize"]
    out = []

    if method == "DQ":
        x = np.random.normal(0, 1, (Nn, n_real))
        ind = CEFA.get_ind_partition(x, P["partition"])  # (N, n_real)
        ind = P["gc"][ind]
        out.append(CEFA.get_binary(ind.ravel(order="F"), P["m"]).ravel())

    elif method == "CEF":
        # shared public Q, fixed across all chunks
        st = np.random.get_state()
        np.random.seed(P["q_seed"])
        Q = CEF.gen_Q(P["K"], CEF.gen_x(Nn), eta_thres=math.inf)
        np.random.set_state(st)
        for _ in range(n_real):
            yy = CEFA.get_yy(CEF.gen_x(Nn), Q)
            out.append(CEFA.get_ind_partition(yy, P["partition"]).ravel())

    elif method == "DRP":
        llprime, over, L = P["llprime"], P["over"], P["L"]
        K = int(np.ceil(keysize / llprime))
        # fixed transforms, vary only x (paper Sec. III)
        st = np.random.get_state()
        np.random.seed(P["t_seed"])
        Qd = np.random.normal(0, 1, (L, Nn, K))
        Qid = (
            MT.get_unitary_matrix(Nn)[0:K, :]
            if K < Nn
            else MT.get_unitary_matrix(K)[:, 0:Nn]
        )
        np.random.set_state(st)
        for _ in range(n_real):
            x = CEF.gen_x(Nn)
            v = Qid @ x
            aaind, _ = CEFA.get_ind_indprime_over(L, v, v, P["ppart"], P["pmid"])
            newQ = np.zeros((K, Nn))
            for i in range(K):
                newQ[i, :] = Qd[aaind[i], :, i]
            yy = newQ @ x
            ind, _ = CEFA.get_ind_indprime_over(
                2 ** llprime, yy, yy, P["partition"], P["midpoint"]
            )
            ind = P["gc"][ind]
            out.append(CEFA.get_binary(ind, llprime).ravel()[:keysize])

    elif method == "IOM":
        Kbits, p = P["Kbits"], P["p"]
        m_samp = int(np.ceil(keysize / Kbits))
        st = np.random.get_state()
        np.random.seed(P["t_seed"])
        PM = MT.get_perm_mat_set(Nn, p, m_samp)  # fixed permutation set
        np.random.set_state(st)
        for _ in range(n_real):
            x = CEF.gen_x(Nn)
            ind, _ = MT.get_ind_indprime_IOM2(x, x, PM, 2 ** Kbits)
            ind = P["gc"][ind]
            out.append(CEFA.get_binary(ind, Kbits).ravel()[:keysize])
    else:
        raise ValueError(method)

    return cidx, _bits_to_str(np.concatenate(out))


def _nist_params(method):
    """Shared (per-method) quantizers/params, built once in the parent process."""
    llprime, over = 1, 1
    if method == "DQ":
        m = int(np.ceil(NIST_KEYSIZE / N))  # bits per Gaussian sample
        return dict(N=N, keysize=NIST_KEYSIZE, m=m,
                    partition=ECC.G_train_y_partition(2 ** m),
                    gc=CEFA.grayCode(m))
    if method == "CEF":
        return dict(N=N, keysize=NIST_KEYSIZE, K=NIST_KEYSIZE,
                    partition=np.array([-1.0, 0.0, 1.0]), q_seed=Q_SEED)
    if method == "DRP":
        K = int(np.ceil(NIST_KEYSIZE / llprime))
        L = int(N / 2)
        part, mid = CEFA.train_y_partition_midpoint_RP(N, 2 ** (llprime + over))
        return dict(N=N, keysize=NIST_KEYSIZE, llprime=llprime, over=over, L=L,
                    partition=part, midpoint=mid,
                    ppart=np.sqrt(N / K) * ECC.G_train_y_partition(L * (2 ** over)),
                    pmid=np.sqrt(N / K) * ECC.G_train_y_midpoint(L * (2 ** over)),
                    gc=CEFA.grayCode(llprime), t_seed=BASE_SEED + 888)
    if method == "IOM":
        Kbits = int(np.ceil(np.log2(N)))
        return dict(N=N, keysize=NIST_KEYSIZE, Kbits=Kbits, p=N,
                    gc=CEFA.grayCode(Kbits), t_seed=BASE_SEED + 999)
    raise ValueError(method)


def ensure_nist_suite(suite_arg):
    """Return a usable randomness_testsuite path, cloning the repo if absent."""
    suite = suite_arg or os.path.join(HERE, "randomness_testsuite")
    if not os.path.exists(os.path.join(suite, "FrequencyTest.py")):
        log(f"cloning NIST SP 800-22 suite -> {suite}")
        subprocess.run(
            ["git", "clone", "--depth", "1", NIST_SUITE_URL, suite], check=True
        )
    return suite


def run_nist(bitfile, suite):
    """Drive the suite over the command line; parse the 15 (name, p_value) rows."""
    runner = os.path.join(HERE, "nist_runner.py")
    proc = subprocess.run(
        [sys.executable, runner, bitfile, suite], capture_output=True, text=True
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"nist_runner failed on {bitfile}")
    names, pvals = [], []
    for line in proc.stdout.strip().splitlines():
        _, name, val = line.split("\t")
        names.append(name)
        pvals.append(float(val))
    return names, pvals


def phase_fig3(cfg, workers, suite_arg):
    os.makedirs(NIST_DIR, exist_ok=True)
    suite = ensure_nist_suite(suite_arg)
    nbits = cfg["NIST_BITS"]
    R_total = int(np.ceil(nbits / NIST_KEYSIZE))
    n_chunks = int(np.ceil(R_total / NIST_CHUNK))

    test_names = None
    pvals = {}
    for tag, label, off in NIST_METHODS:
        P = _nist_params(tag)
        tasks = [
            (
                tag,
                c,
                min(NIST_CHUNK, R_total - c * NIST_CHUNK),
                BASE_SEED + off + c,
                P,
            )
            for c in range(n_chunks)
        ]
        res = prun(w_nistgen, tasks, workers, f"gen {label}")
        res.sort(key=lambda r: r[0])
        stream = "".join(s for _, s in res)[:nbits]
        bf = os.path.join(NIST_DIR, f"{tag}_bits.txt")
        with open(bf, "w") as fh:
            fh.write(stream)
        names, pv = run_nist(bf, suite)
        test_names = names
        pvals[tag] = pv
        n_pass = sum(1 for p in pv if not math.isnan(p) and p >= 0.01)
        n_run = sum(1 for p in pv if not math.isnan(p))
        log(f"  {label:8s}: {len(stream):,} bits -> {n_pass}/{n_run} tests pass (p>=0.01)")

    _write_fig3_csv(test_names, pvals)
    plot_fig3(test_names, pvals)


def _write_fig3_csv(names, pvals):
    path = os.path.join(RESULTS_DIR, "fig3_pvalues.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["#", "test"] + [lab for _, lab, _ in NIST_METHODS])
        for i, name in enumerate(names):
            row = [i + 1, name] + [f"{pvals[t][i]:.4f}" for t, _, _ in NIST_METHODS]
            w.writerow(row)
    log(f"  Table -> {path}")


def plot_fig3(names, pvals):
    x = np.arange(len(names))
    color = {"DQ": "tab:blue", "CEF": "tab:red", "DRP": "tab:green", "IOM": "tab:orange"}
    floor = 5e-4  # so exact-zero (failed) p-values still render on a log axis
    nm = len(NIST_METHODS)
    width = 0.8 / nm

    fig, ax = plt.subplots(figsize=(11, 5))
    for k, (tag, label, _) in enumerate(NIST_METHODS):
        y = np.array([p if (p is not None and not math.isnan(p)) else np.nan
                      for p in pvals[tag]])
        y = np.clip(y, floor, None)
        offset = (k - (nm - 1) / 2) * width
        ax.bar(x + offset, y, width=width, color=color[tag], label=label,
               log=True, zorder=3)
    ax.axhline(0.01, color="black", linestyle="--", linewidth=1.3,
               label="0.01 threshold", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i + 1}" for i in x])
    ax.set_xlabel("NIST SP 800-22 test")
    ax.set_ylabel("p-value")
    ax.set_ylim([floor, 1.3])
    ax.set_xlim([-0.5, len(names) - 0.5])
    ax.grid(axis="y", which="both", alpha=0.3, zorder=0)
    ax.legend(loc="lower center", ncol=nm + 1, fontsize=9,
              framealpha=0.95, bbox_to_anchor=(0.5, 1.0))
    path = os.path.join(RESULTS_DIR, "fig3_nist_pvalues.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    log(f"  figure -> {path}")


# Table I: peak correlation of key bits, c_max = max_{i!=j} |(E_x{b b^T})_{i,j}|.
# Keys from MONO.get_indAB_over; c_max (C = b b^T / R, peak off-diagonal) follows
# the original correlation script.
TABLE1_LKEYS = [32, 64, 128, 256, 512]
TABLE1_METHODS = [("DQ", "DQ"), ("CEF", "SVD-CEF"), ("DRP", "DRP"), ("IOM", "IoM-2")]
T1_CHUNK = 250
DQ_MAX_M = 20  # 2**m quantizer cap; m>this (Lkey=512 -> m=32) is infeasible -> NA


def _key_indAB(yy, lp, part, mid):
    """Alice's gray-coded key from the historic unified extractor (over=0)."""
    return MONO.get_indAB_over(
        yy, yy, lp, part, mid,
        MONO.power_list(lp), MONO.power_list(0),
        MONO.regularCode(lp), MONO.grayCode(lp),
    )[4]


def gen_keys_t1(method, lkey, n_real, P):
    """(n_real, lkey) 0/1 Alice keys for Table I; np.random already seeded."""
    rows = []
    if method == "DQ":
        m, part, mid = P["m"], P["partition"], P["midpoint"]
        for _ in range(n_real):
            rows.append(_key_indAB(CEF.gen_x(N), m, part, mid)[:lkey])
    elif method == "CEF":
        st = np.random.get_state()
        np.random.seed(P["q_seed"])
        Q = CEF.gen_Q(lkey, CEF.gen_x(N), eta_thres=math.inf)
        np.random.set_state(st)
        for _ in range(n_real):
            yy = CEFA.get_yy(CEF.gen_x(N), Q)
            rows.append(_key_indAB(yy, 1, P["partition"], P["midpoint"])[:lkey])
    elif method == "DRP":
        L, K = P["L"], lkey
        st = np.random.get_state()
        np.random.seed(P["t_seed"])
        Qd = np.random.normal(0, 1, (L, N, K))
        Qid = (MT.get_unitary_matrix(N)[0:K, :] if K < N
               else MT.get_unitary_matrix(K)[:, 0:N])
        np.random.set_state(st)
        for _ in range(n_real):
            x = CEF.gen_x(N)
            v = Qid @ x
            aaind, _ = CEFA.get_ind_indprime_over(L, v, v, P["ppart"], P["pmid"])
            newQ = np.zeros((K, N))
            for i in range(K):
                newQ[i, :] = Qd[aaind[i], :, i]
            rows.append(_key_indAB(newQ @ x, 1, P["partition"], P["midpoint"])[:lkey])
    elif method == "IOM":
        Kbits, p = P["Kbits"], P["p"]
        m_samp = int(np.ceil(lkey / Kbits))
        st = np.random.get_state()
        np.random.seed(P["t_seed"])
        PM = MT.get_perm_mat_set(N, p, m_samp)
        np.random.set_state(st)
        for _ in range(n_real):
            ind, _ = MT.get_ind_indprime_IOM2(CEF.gen_x(N), CEF.gen_x(N), PM, 2 ** Kbits)
            rows.append(CEFA.get_binary(P["gc"][ind], Kbits).ravel()[:lkey])
    else:
        raise ValueError(method)
    return np.asarray(rows, dtype=np.int8)


def _t1_params(method, lkey):
    if method == "DQ":
        m = int(np.ceil(lkey / N))
        if m > DQ_MAX_M:
            return None  # infeasible (paper: "NA")
        return dict(m=m, partition=ECC.G_train_y_partition(2 ** m),
                    midpoint=ECC.G_train_y_midpoint(2 ** m))
    if method == "CEF":
        return dict(partition=CEFA.train_y_partition(N, 2),
                    midpoint=CEFA.train_y_midpoint(N, 2), q_seed=Q_SEED)
    if method == "DRP":
        L = int(N / 2)
        return dict(L=L, partition=CEFA.train_y_partition(N, 2),
                    midpoint=CEFA.train_y_midpoint(N, 2),
                    ppart=np.sqrt(N / lkey) * ECC.G_train_y_partition(L),
                    pmid=np.sqrt(N / lkey) * ECC.G_train_y_midpoint(L),
                    t_seed=BASE_SEED + 888)
    if method == "IOM":
        Kbits = int(np.ceil(np.log2(N)))
        return dict(Kbits=Kbits, p=N, gc=CEFA.grayCode(Kbits), t_seed=BASE_SEED + 999)
    raise ValueError(method)


def w_table1(task):
    """Generate a chunk of keys; return its (lkey x lkey) correlation sum."""
    method, lkey, n_real, seed, P = task
    np.random.seed(seed)
    keys = gen_keys_t1(method, lkey, n_real, P)
    b = (2.0 * keys - 1.0).T  # (lkey, n_real) in {-1,+1}
    return b @ b.T, n_real


def phase_table1(cfg, workers):
    R = cfg["TABLE1_R"]
    n_chunks = int(np.ceil(R / T1_CHUNK))
    table = {}  # (tag, lkey) -> c_max or None
    for tag, label in TABLE1_METHODS:
        cmaxes = []
        for lkey in TABLE1_LKEYS:
            P = _t1_params(tag, lkey)
            if P is None:
                table[(tag, lkey)] = None
                cmaxes.append("  NA  ")
                continue
            off = (TABLE1_LKEYS.index(lkey) + 1) * 1000
            tasks = [
                (tag, lkey, min(T1_CHUNK, R - c * T1_CHUNK),
                 BASE_SEED + 50000 + off + c, P)
                for c in range(n_chunks)
            ]
            res = prun(w_table1, tasks, workers, f"{label} L={lkey}")
            C = sum(r[0] for r in res) / sum(r[1] for r in res)
            np.fill_diagonal(C, 0.0)
            cmax = float(np.max(np.abs(C)))
            table[(tag, lkey)] = cmax
            cmaxes.append(f"{cmax:.4f}")
        log(f"  {label:8s}: " + "  ".join(cmaxes))
    _write_table1(table, R)


def _write_table1(table, R):
    hdr = ["method \\ Lkey"] + [str(lk) for lk in TABLE1_LKEYS]
    rows = []
    for tag, label in TABLE1_METHODS:
        cells = []
        for lk in TABLE1_LKEYS:
            v = table[(tag, lk)]
            cells.append("NA" if v is None else f"{v:.4f}")
        rows.append([label] + cells)

    csv_path = os.path.join(RESULTS_DIR, "table1_cmax.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)

    width = max(len(h) for h in hdr) + 2
    lines = [f"Table I: peak correlation c_max of key bits (R={R}, N={N})",
             "".join(h.rjust(width) for h in hdr),
             "-" * (width * len(hdr))]
    for r in rows:
        lines.append("".join(c.rjust(width) for c in r))
    body = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "table1_cmax.txt"), "w") as fh:
        fh.write(body + "\n")
    print(body, flush=True)
    log(f"  Table I -> {csv_path}")


# ======================================================================
# main
# ======================================================================
ALL_PHASES = ["fig2", "fig3", "table1"]


def build_config(preset):
    snr_set = CEFA.get_range(SNR_LOW, SNR_HIGH, SNR_COUNT)  # 46 log-spaced pts
    if preset == "full":
        cfg = dict(FIG2_R=200000, SNR_STRIDE=1, NIST_BITS=2_000_000, TABLE1_R=20000)
    elif preset == "quick":
        cfg = dict(FIG2_R=2000, SNR_STRIDE=2, NIST_BITS=600_000, TABLE1_R=3000)
    elif preset == "smoke":
        cfg = dict(FIG2_R=40, SNR_STRIDE=4, NIST_BITS=120_000, TABLE1_R=400)
    else:
        raise ValueError(preset)
    cfg["preset"] = preset
    cfg["SNRx_set"] = snr_set
    cfg["snr_idxs"] = list(range(0, len(snr_set), cfg["SNR_STRIDE"]))
    return cfg


def main():
    ap = argparse.ArgumentParser(
        description="Reproduce Maksud & Hua, SPL'22 (Fig.2 KER, Fig.3 NIST)."
    )
    ap.add_argument("--preset", choices=["full", "quick", "smoke"], default="full")
    ap.add_argument(
        "--only",
        nargs="+",
        default=["all"],
        help="subset of: " + ", ".join(ALL_PHASES) + ", or 'all'",
    )
    ap.add_argument(
        "--workers", type=int, default=os.cpu_count(),
        help="process-level parallelism (default: all cores)",
    )
    ap.add_argument(
        "--nist-suite", default=None,
        help="path to an existing randomness_testsuite clone "
        "(default: clone into results/nist/randomness_testsuite)",
    )
    ap.add_argument("--nist-bits", type=int, default=None,
                    help="override bits/method for the NIST tests")
    ap.add_argument("--fig2-r", type=int, default=None,
                    help="override Fig. 2 Monte-Carlo R per point")
    args = ap.parse_args()

    cfg = build_config(args.preset)
    if args.nist_bits:
        cfg["NIST_BITS"] = args.nist_bits
    if args.fig2_r:
        cfg["FIG2_R"] = args.fig2_r
    want = set(ALL_PHASES if "all" in args.only else args.only)

    print("preset=%s  workers=%s  SNRx pts=%d/%d  NIST bits=%d" % (
        args.preset, args.workers, len(cfg["snr_idxs"]), SNR_COUNT, cfg["NIST_BITS"]))

    if "fig2" in want:
        print("\nfig2: KER vs SNRx")
        phase_fig2(cfg, args.workers)
    if "fig3" in want:
        print("\nfig3: NIST SP 800-22")
        phase_fig3(cfg, args.workers, args.nist_suite)
    if "table1" in want:
        print("\ntable1: peak bit-correlation")
        phase_table1(cfg, args.workers)

    print("\ndone ->", RESULTS_DIR)


if __name__ == "__main__":
    main()
