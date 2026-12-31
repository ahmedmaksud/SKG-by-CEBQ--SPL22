# Secret Key Generation by Continuous Encryption Before Quantization

Code for:

> A. Maksud and Y. Hua, "Secret Key Generation by Continuous Encryption Before Quantization," *IEEE Signal Processing Letters*, vol. 29, pp. 1497–1501, 2022.
> [[PDF](https://intra.ece.ucr.edu/~yhua/Reprint_Maksud_Hua_SPL_2022.pdf), [doi:10.1109/LSP.2022.3184253](https://doi.org/10.1109/LSP.2022.3184253)]

This repository contains the scripts used for the paper together with a wrapper that regenerates its figures and table.
The secret key generation methods are implemented in the modules under `lib/` and in `main_test.py`. `reproduce_paper.py` runs these over several processes and writes the output into `results/`.

<p align="center">
  <img src="docs/fig1_system.png" alt="CEbQ for secret key generation" width="440">
</p>

Fig. 1. Continuous encryption before quantization (CEbQ). Alice and Bob pass their correlated secret vectors $\mathbf{x}_A$ and $\mathbf{x}_B$ through the same continuous encryption function (CEF), obtain quasi-continuous outputs $y_k$, and quantize them into keys.
Performing the encryption before the quantization allows a low-rate quantizer to produce a long key at a low key error rate.

## Overview

A pair of nodes, or a biometric feature measured at two times, provide two highly correlated secret vectors $\mathbf{x}_A,\mathbf{x}_B\in\mathbb{R}^N$.
Secret key generation (SKG) maps them to two nearly identical bit strings. The common approach in the wireless literature is to quantize the secret vectors directly (DQ).
Several works on biometric template security instead quantize the output of a one-way transform such as a random projection.
This paper treats both as continuous encryption before quantization (CEbQ) and uses a singular-value-decomposition based continuous encryption function ([SVD-CEF](https://intra.ece.ucr.edu/~yhua/Reprint_Hua_Maksud_2023)) for the transform.

Alice observes $`\mathbf{x}_A\sim\mathcal{N}(0,\mathbf{I}_N)`$ and Bob observes $`\mathbf{x}_B=\mathbf{x}_A+\mathbf{w}`$ with $`\mathbf{w}\sim\mathcal{N}(0,\mathrm{SNR}_x^{-1}\mathbf{I}_N)`$.
The key length is set to the mutual information limit $`L_{key}=\tfrac{N}{2}\log_2(1+\mathrm{SNR}_x)`$, which the experiments sweep.

For each output index $k$, the public pseudorandom unitary matrices $Q_{k,1},\dots,Q_{k,N}$ form $M_{k,\mathbf{x}}=[\,Q_{k,1}\mathbf{x}\;\cdots\;Q_{k,N}\mathbf{x}\,]$, and the output $y_k$ is an entry of the leading left singular vector of $M_{k,\mathbf{x}}$.
For $N\ge 15$ the samples follow $f_{y_k}(y)=C_N(1-y^2)^{(N-3)/2}$ on $-1<y<1$ and are close to uncorrelated across $k$.
Each $y_k$ is then quantized by an equiprobable $2^{m+l}$-level quantizer; the $m$ most significant bits form the key and the $l$ least significant bits are published (over-quantization).
The baselines are direct quantization (DQ), dynamic random projection (DRP, "Function II"), and index-of-max hashing (IoM-2).

```
   Alice                                       Bob
   x_A ~ N(0, I_N)                             x_B = x_A + w        (SNR_x)
     |  SVD-CEF, public {Q_{k,1..N}}              |  SVD-CEF, same {Q_{k,1..N}}
     v                                            v
   y_{k,A}                                      y_{k,B} ~ y_{k,A}
     |                                            |
     |  2^(m+l)-level equiprobable quantizer      |  same quantizer
     v       keep m MSBs, publish l LSBs          v
   K_A  ------------- l LSBs ------------------->  K_B          L_key = m * K
```

## Results

`reproduce_paper.py` writes the following into `results/`.
Both Alice and Bob can calculate the noise amplification of the CEF from $\mathbf{x}$ and $Q_{k,l}$. They can 'prune' away instances of $y_k$ where the noise amplification is more than the threshold (`eta_thres = 2.5` used here).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig2_KER_vs_SNRx.png" width="430"><br>
      <sub>Fig. 2. Key error rate versus SNR_x and key length, for DQ, SVD-CEF (pruned and unpruned), DRP, and IoM-2, with over-quantization l in {0, 1, 3}.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig3_nist_pvalues.png" width="430"><br>
      <sub>Fig. 3. p-values of the 15 NIST SP 800-22 tests for the keys of each method.
      DQ and SVD-CEF stay above 0.01 on every test; DRP and IoM-2 fall below it on several.</sub>
    </td>
  </tr>
</table>

Table I. Peak correlation of key bits, $`c_{max}=\max_{i\neq j}|(\mathbb{E}_x\{\mathbf{b}\mathbf{b}^\top\})_{i,j}|`$, for $N=16$ over $R=2\times10^4$ realizations.

| $L_{key}$ | 32 | 64 | 128 | 256 | 512 |
|-----------|------|------|------|------|------|
| DQ        | 0.0229 | 0.0230 | 0.0268 | 0.0320 | NA |
| SVD-CEF   | 0.0208 | 0.0232 | 0.0308 | 0.0332 | 0.0341 |
| DRP       | 0.0833 | 0.0934 | 0.1039 | 0.1078 | 0.1451 |
| IoM       | 0.2553 | 0.2549 | 0.2609 | 0.2525 | 0.2550 |

At $L_{key}=512$, DQ would need 32 bits per entry, which is not feasible, so the entry is NA.
DQ and SVD-CEF have comparable, low values; DRP is several times larger and IoM about an order of magnitude larger. The regenerated values are written to `results/table1_cmax.csv`.

## Fractional quantization

The `magic_cube/` directory holds a later extension of this work.
Instead of quantizing each SVD-CEF output sample on its own, it quantizes $Q$ samples jointly through a helper tensor $T$ (the "magic cube"), a $Q$-dimensional array of side $2^r$ whose entries hold the integers $0,\dots,2^{rQ}-1$ arranged so that any two integers differing only in their most significant bit sit at a constant $L_1$ distance.
Mapping a vector of $Q$ samples through $T$ extracts one secret bit per $Q$ samples, a fractional rate of $1/Q$ bits per sample, so a small difference between Alice's and Bob's samples rarely flips the extracted bit and the key error rate drops.

<table>
  <tr>
    <td align="center" width="52%">
      <img src="docs/3Dswap.png" width="430"><br>
      <sub>Construction of $T$: along each axis the second half is swapped, applied recursively in two and three dimensions.</sub>
    </td>
    <td align="center" width="48%">
      <img src="docs/2Dswap.png" width="360"><br>
      <sub>Tensor $T$ for $Q=3$, $r=2$. Integers differing only in the most significant bit, such as 4 and 36 or 24 and 56, sit at the same $L_1$ distance.</sub>
    </td>
  </tr>
</table>

The tensor $T$ is built by the recursive swap procedure below.

<p align="center">
  <img src="docs/algo1_construct_T.png" alt="Algorithm 1: construction of the tensor T" width="560">
</p>

<sub>Algorithm 1. Construction of the helper tensor $T$ (dissertation, Section 4.5).</sub>

Figure 4 plots KER against $\mathrm{SNR}_x$ for per-sample SVD-CEF (over-quantization $l=0,1$) and for the magic-cube vector quantization at $(Q,r) \in \{(2,1),(2,3),(4,1),(4,3)\}$.
A larger fractional dimension $Q$ gives a lower KER.
The SVD-CEF outputs are produced by `lib` as in the rest of this repository; the tensor and the key extractor (`get_magic_cube`, `get_indAB_VQ`) come from `magic_cube/module_SVD_CEF_basic.py`.

<p align="center"><img src="results/fig4_fractional_quant.png" width="560"></p>

The CEF output error $w_y=y'_k-y_k$, normalized by $\sqrt{\mathrm{SNR}_x}$, is close to invariant in $\mathrm{SNR}_x$ and is fit with a zero-mean Gaussian mixture by expectation maximization (Fig. 4.7).
From the fit, the bit error rate is $\mathrm{BER}=\sum_k c_k\,Q\!\big(\tfrac{d_N\sqrt{Q}}{2\sigma_k}\big)$ with $d_N=\tfrac{4\Gamma(N/2)}{(N-1)\sqrt\pi\,\Gamma((N-1)/2)}\sqrt{\mathrm{SNR}_x}$, and $\mathrm{KER}=1-(1-\mathrm{BER})^{L_k}$.
Fig. 4.8 compares this analytical KER with the empirical KER for $Q\in\{1,2,4\}$.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig4_7_gaussian_fit.png" width="400"><br>
      <sub>Fig. 4.7. Histogram of the normalized CEF output error with the Gaussian-mixture fit.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig4_8_ker_theory.png" width="400"><br>
      <sub>Fig. 4.8. Analytical (lines) and empirical (markers) KER versus SNRx for Q in {1, 2, 4}.</sub>
    </td>
  </tr>
</table>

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
magic_cube/                          fractional quantization extension (dissertation 4.5)
  module_SVD_CEF_basic.py            CEF module variant with the magic-cube tensor + get_indAB_VQ
  MyMagicCube.py                     standalone tensor: make_magic, get_magic_cube, test_magic_cube
  KER.py                             original magic-cube KER experiment
  KER_analysis.py, CEF_Error_Dist.py, KDE.py   analysis scripts
docs/                                static figures for this README (system diagram, magic-cube tensor)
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

Do not use scipy 1.10 or newer.

The full run reproduces Fig. 2, Fig. 3, Table I, Fig. 4, and the Fig. 4.7 / Fig. 4.8 analysis.
Two smaller presets are available for checking the pipeline:

| preset           | Fig. 2 R | NIST bits | Table I R | Fig. 4 R |
|------------------|----------|-----------|-----------|----------|
| `--preset smoke` | 40       | 120000    | 400       | 40       |
| `--preset quick` | 2000     | 600000    | 3000      | 1000     |
| `--preset full`  | 20000    | 500000    | 20000     | 4000     |

Other options: `--only fig2 fig3 table1 fig4 fig47 fig48` to run a subset, `--workers N` to set the number of processes, and `--nist-suite PATH` to point at an existing checkout of the NIST suite.

Fig. 3 uses the NIST SP 800-22 implementation at
[stevenang/randomness_testsuite](https://github.com/stevenang/randomness_testsuite).
If it is not already present, `reproduce_paper.py` clones it into `randomness_testsuite/` and runs the 15 tests on each method's key bits through `nist_runner.py`. The clone is not tracked by git.

## Citation

```bibtex
@ARTICLE{9800701,
  author={Maksud, Ahmed and Hua, Yingbo},
  journal={IEEE Signal Processing Letters}, 
  title={Secret Key Generation by Continuous Encryption Before Quantization}, 
  year={2022},
  volume={29},
  number={},
  pages={1497-1501},
  keywords={Quantization (signal);Biometrics (access control);Security;Encryption;Communication system security;Signal to noise ratio;Sensitivity;Biometric security;continuous encryption;network security;quantization;secret key generation;wireless security},
  doi={10.1109/LSP.2022.3184253}}
```

The fractional quantization in `magic_cube/` is from the author's PhD dissertation:

```bibtex
@phdthesis{
author={Maksud,Ahmed},
year={2024},
title={Novel Methods for Wireless Network Security From Continuous Encryption to Information-Theoretic Secret-Key Generation and Beyond},
journal={ProQuest Dissertations and Theses},
pages={190},
note={Copyright - Database copyright ProQuest LLC; ProQuest does not claim copyright in the individual underlying works; Last updated - 2024-10-23},
keywords={Continuous encryption functions; Physical layer security; Secret key capacity; Secret key generation; Secure UAV communications; Wireless network security; Electrical engineering; Computer engineering; 0544:Electrical engineering; 0464:Computer Engineering},
isbn={9798896073529},
language={English},
url={https://libproxy.txstate.edu/login?url=https://www.proquest.com/dissertations-theses/novel-methods-wireless-network-security/docview/3119493414/se-2},
}
```
