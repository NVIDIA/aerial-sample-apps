#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Bitwise regression gate: run every deterministic output of the build into
# <out_dir>; with <baseline_dir>, byte-compare each file and exit 1 on any
# difference. Logger prefixes are stripped from .txt logs before comparing.
#
#   tools/bitwise_gate.sh <build_dir> <out_dir>                  # capture
#   tools/bitwise_gate.sh <build_dir> <out_dir> <baseline_dir>   # compare
set -u
B=$(readlink -f "$1"); mkdir -p "$2"; OUT=$(readlink -f "$2"); BASE=${3:-}
# The run writes and deletes inside OUT; refuse a repository path.
if [ -e "$OUT/CMakeLists.txt" ] || [ -e "$OUT/.git" ]; then
  echo "refusing to run in a repository checkout: $OUT" >&2; exit 2
fi
cd "$OUT" || exit 3
"$B/mom_unit_tests" bitwise_dump > rows.txt 2>&1
"$B/geometry_tests" mutual_impedance_reference_tests --json ref.json > ref_log.txt 2>&1
"$B/geometry_tests" dump_case_matrix > matrix.json 2> err_matrix.txt
# The panel CSV path, through the C++ tool rather than the Python examples:
# the gate compares build outputs byte for byte, so every producer here has to
# be a build artifact. export_panel_csv writes to the path it is given, i.e.
# into OUT, with no directory to clean up afterwards.
"$B/export_panel_csv" single_pol_panel.csv 4 2 single 91 180 > panel_csv_log.txt 2>&1
"$B/regression_gates" branch_check > branch_check.txt 2>&1
for t in library_mom_unit_tests mom_api_unit_tests mom_bug_tests mom_excitation_compare mom_dimension_validation mom_size_stress; do
  "$B/mom_unit_tests" "$t" > "$t.txt" 2>&1
done
[ -z "$BASE" ] && { echo "baseline written to $OUT"; exit 0; }
BASE=$(readlink -f "$BASE"); rc=0
for f in rows.txt ref.json ref_log.txt matrix.json err_matrix.txt single_pol_panel.csv panel_csv_log.txt branch_check.txt library_mom_unit_tests.txt mom_api_unit_tests.txt mom_bug_tests.txt mom_excitation_compare.txt mom_dimension_validation.txt mom_size_stress.txt; do
  if [[ $f == *.txt ]]; then
    cmp -s <(sed 's/^\[[A-Z]*\] //' "$OUT/$f") <(sed 's/^\[[A-Z]*\] //' "$BASE/$f") && echo "IDENTICAL $f" || { echo "DIFF $f"; rc=1; }
  else
    cmp -s "$OUT/$f" "$BASE/$f" && echo "IDENTICAL $f" || { echo "DIFF $f"; rc=1; }
  fi
done
exit $rc
