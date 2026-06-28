#!/usr/bin/env python3
"""
Run the 15 NIST SP 800-22 tests of Fig. 3 on one binary sequence using the
stevenang/randomness_testsuite checkout, and print "index<TAB>name<TAB>p_value"
per test. A p_value of "nan" means the test was skipped (sequence too short).

    python nist_runner.py <bitfile> <suite_dir>

reproduce_paper.py calls this as a subprocess for each method's key bits.
"""

import sys


# T1..T15 (Serial gives T11/T12; cumulative sums give T14/T15)
def main():
    if len(sys.argv) != 3:
        sys.stderr.write("usage: python nist_runner.py <bitfile> <suite_dir>\n")
        sys.exit(2)
    bitfile, suite_dir = sys.argv[1], sys.argv[2]
    sys.path.insert(0, suite_dir)

    from FrequencyTest import FrequencyTest as ft
    from RunTest import RunTest as rt
    from Matrix import Matrix as mt
    from Spectral import SpectralTest as st
    from TemplateMatching import TemplateMatching as tm
    from Universal import Universal as ut
    from Complexity import ComplexityTest as ct
    from Serial import Serial as sr
    from ApproximateEntropy import ApproximateEntropy as aet
    from CumulativeSum import CumulativeSums as cst

    with open(bitfile) as fh:
        bits = fh.read().strip()

    def p(result):
        """First element of a (p_value, bool[, err]) tuple; <0 -> skipped."""
        v = float(result[0])
        return float("nan") if v < 0 else v

    serial = sr.serial_test(bits)
    rows = [
        ("Frequency (monobit)", p(ft.monobit_test(bits))),
        ("Block frequency", p(ft.block_frequency(bits))),
        ("Runs", p(rt.run_test(bits))),
        ("Longest run of ones", p(rt.longest_one_block_test(bits))),
        ("Binary matrix rank", p(mt.binary_matrix_rank_text(bits))),
        ("DFT (spectral)", p(st.spectral_test(bits))),
        ("Non-overlapping template", p(tm.non_overlapping_test(bits))),
        ("Overlapping template", p(tm.overlapping_patterns(bits))),
        ("Maurer's universal", p(ut.statistical_test(bits))),
        ("Linear complexity", p(ct.linear_complexity_test(bits))),
        ("Serial A", float(serial[0][0])),
        ("Serial B", float(serial[1][0])),
        ("Approximate entropy", p(aet.approximate_entropy_test(bits))),
        ("Cumulative sums (fwd)", p(cst.cumulative_sums_test(bits, 0))),
        ("Cumulative sums (rev)", p(cst.cumulative_sums_test(bits, 1))),
    ]
    for i, (name, pv) in enumerate(rows, 1):
        print(f"{i}\t{name}\t{pv}")


if __name__ == "__main__":
    main()
