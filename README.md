# Secret Key Generation by Continuous Encryption Before Quantization

Code for:

> A. Maksud and Y. Hua, "Secret Key Generation by Continuous Encryption Before Quantization,"
> *IEEE Signal Processing Letters*, vol. 29, pp. 1497–1501, 2022.
> [PDF](https://intra.ece.ucr.edu/~yhua/Reprint_Maksud_Hua_SPL_2022.pdf), [doi:10.1109/LSP.2022.3184253](https://doi.org/10.1109/LSP.2022.3184253)

This repository contains the scripts used for the paper together with a wrapper that
regenerates its figures and table. The secret key generation methods are implemented in
the modules under `lib/` and in `main_test.py`. `reproduce_paper.py` runs these over
several processes and writes the output into `results/`; it does not contain any of the
numerical methods itself.

<p align="center">
  <img src="results/fig1_system.png" alt="CEbQ for secret key generation" width="440">
</p>

Fig. 1. Continuous encryption before quantization (CEbQ). Alice and Bob pass their
correlated secret vectors $\mathbf{x}_A$ and $\mathbf{x}_B$ through the same continuous
encryption function (CEF), obtain quasi-continuous outputs $y_k$, and quantize them into
keys. Performing the encryption before the quantization allows a low-rate quantizer to
produce a long key at a low key error rate.

## Overview

A pair of nodes, or a biometric feature measured at two times, provide two highly
correlated secret vectors $\mathbf{x}_A,\mathbf{x}_B\in\mathbb{R}^N$. Secret key generation
(SKG) maps them to two nearly identical bit strings. The common approach in the wireless
literature is to quantize the secret vectors directly (DQ). Several works on biometric
template security instead quantize the output of a one-way transform such as a random
projection. This paper treats both as continuous encryption before quantization (CEbQ) and
uses a singular-value-decomposition continuous encryption function (SVD-CEF) for the
transform.

Alice draws $\mathbf{x}_A\sim\mathcal{N}(0,\mathbf{I}_N)$ and Bob observes
$\mathbf{x}_B=\mathbf{x}_A+\mathbf{w}$ with $\mathbf{w}\sim\mathcal{N}(0,\mathrm{SNR}_x^{-1}\mathbf{I}_N)$.
The key length is set to the mutual information limit
$L_{key}=\tfrac{N}{2}\log_2(1+\mathrm{SNR}_x)$, which the experiments sweep.

For each output index $k$, the public pseudorandom unitary matrices $Q_{k,1},\dots,Q_{k,N}$
form $M_{k,\mathbf{x}}=[\,Q_{k,1}\mathbf{x}\;\cdots\;Q_{k,N}\mathbf{x}\,]$, and the output $y_k$ is an
entry of the leading left singular vector of $M_{k,\mathbf{x}}$. For $N\ge 15$ the samples
follow $f_{y_k}(y)=C_N(1-y^2)^{(N-3)/2}$ on $-1<y<1$ and are close to uncorrelated across
$k$. The singular vector has a sign ambiguity, so one sign bit per $k$ is published to
align the outputs of Alice and Bob. Each $y_k$ is then quantized by an equiprobable
$2^{m+l}$-level quantizer; the $m$ most significant bits form the key and the $l$ least
significant bits are published (over-quantization). The baselines are direct quantization
(DQ), dynamic random projection (DRP, "Function II"), and index-of-max hashing (IoM-2).

```
   Alice                                       Bob
   x_A ~ N(0, I_N)                             x_B = x_A + w        (SNR_x)
     |  SVD-CEF, public {Q_{k,1..N}}             |  SVD-CEF, same {Q_{k,1..N}}
     v                                           v
   y_{k,A}                                      y_{k,B} ~ y_{k,A}
     |---- publish 1 sign bit / k -------------->|
     |  2^(m+l)-level equiprobable quantizer      |  same quantizer
     v       keep m MSBs, publish l LSBs          v
   K_A  ------------- l LSBs ------------------->  K_B          L_key = m * K
```

## Results

`reproduce_paper.py` writes the following into `results/`.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig2_KER_vs_SNRx.png" width="430"><br>
      <sub>Fig. 2. Key error rate versus SNR_x and key length, for DQ, SVD-CEF (pruned and
      unpruned), DRP, and IoM-2, with over-quantization l in {0, 1, 3}.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig3_nist_pvalues.png" width="430"><br>
      <sub>Fig. 3. p-values of the 15 NIST SP 800-22 tests for the keys of each method. DQ
      and SVD-CEF stay above 0.01 on every test; DRP and IoM-2 fall below it on several.</sub>
    </td>
  </tr>
</table>

Table I. Peak correlation of key bits, $c_{max}=\max_{i\neq j}|(\mathbb{E}_x\{\mathbf{b}\mathbf{b}^\top\})_{i,j}|$,
for $N=16$ over $R=2\times10^4$ realizations.

| $L_{key}$ | 32 | 64 | 128 | 256 | 512 |
|-----------|------|------|------|------|------|
| DQ        | 0.0224 | 0.0263 | 0.0246 | 0.0361 | NA |
| SVD-CEF   | 0.0231 | 0.0277 | 0.0279 | 0.0306 | 0.0306 |
| DRP       | 0.1057 | 0.1058 | 0.1201 | 0.1149 | 0.1308 |
| IoM       | 0.1593 | 0.1700 | 0.2127 | 0.2178 | 0.2543 |

At $L_{key}=512$, DQ would need 32 bits per entry, which is not feasible, so the entry is
NA. DQ and SVD-CEF have comparable, low values; DRP and IoM are about an order of magnitude
larger. The regenerated values are written to `results/table1_cmax.csv`.

## Repository layout

```
lib/                                 numerical modules used by the paper (unchanged)
  module_SVD_CEF_basic.py            CEF primitives: gen_x, gen_Q, get_Y, orient_Y, add_noise
  module_SVD_CEF_advanced.py         quantization: train_y_partition, get_ind_indprime_over, grayCode
  module_ECC_RCHM.py                 Gaussian (DQ) quantizer training, Reed-Solomon and SHA helpers
  module_URP_CEF_basic.py            Gaussian quantizer helpers
  module_ReedSolo.py                 Reed-Solomon codec
  module_SVD_CEF_basic_CEbQ_monolithic668.py   earlier combined module; Table I uses its get_indAB_over
  generate_ydata_SVD-CEF.py          generates SVD-CEF y-data
  Kims_min_entropy.py                bit-stream generation and SP 800-90B min-entropy estimate
main_test.py                         Fig. 2 sweep (DQ, SVD-CEF, DRP, IoM-2)
KER_DQ_SVD-CEF.py                    earlier KER scripts (kept for reference)
KER_DRP_IoM2.py
reproduce_paper.py                   wrapper: runs the above and writes results/
nist_runner.py                       calls the NIST SP 800-22 suite on one bit string
requirements.txt
```

## Reproducing

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python reproduce_paper.py
```

The full run reproduces Fig. 2, Fig. 3, and Table I. Two smaller presets are available for
checking the pipeline:

| preset           | Fig. 2 R | NIST bits | Table I R |
|------------------|----------|-----------|-----------|
| `--preset smoke` | 40       | 120000    | 400       |
| `--preset quick` | 2000     | 600000    | 3000      |
| `--preset full`  | 200000   | 2000000   | 20000     |

Other options: `--only fig2 fig3 table1` to run a subset, `--workers N` to set the number of
processes, and `--nist-suite PATH` to point at an existing checkout of the NIST suite.

Fig. 3 uses the NIST SP 800-22 implementation at
[stevenang/randomness_testsuite](https://github.com/stevenang/randomness_testsuite). If it is
not already present, `reproduce_paper.py` clones it into `randomness_testsuite/` and runs the
15 tests on each method's key bits through `nist_runner.py`. The clone is not tracked by git.

The SVD-CEF output is an entry of a leading singular vector, and its sign carries the key
bit. From scipy 1.10, `scipy.sparse.linalg.svds` returns the singular vector with a fixed
sign that does not depend on the input, which makes the one-bit key constant and the
randomness test fail. `requirements.txt` therefore pins `scipy==1.9.3`, the last release with
the original sign behavior. scipy below 1.10 has no Python 3.11 wheels, so the pinned stack
(`numpy 1.23.5`, `scipy 1.9.3`, `matplotlib 3.6.2`) is the closest one that both reproduces the
paper and installs on current Python. Do not use scipy 1.10 or newer.

## Citation

```bibtex
@article{maksud2022skg,
  author  = {Maksud, Ahmed and Hua, Yingbo},
  title   = {Secret Key Generation by Continuous Encryption Before Quantization},
  journal = {IEEE Signal Processing Letters},
  volume  = {29},
  pages   = {1497--1501},
  year    = {2022},
  doi     = {10.1109/LSP.2022.3184253}
}
```
