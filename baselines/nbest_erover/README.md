# Matched-input N-best e-ROVER

This is the regional edit-risk comparison in Table I, following Goel, Kumar and Byrne (2004), DOI [10.1109/TSA.2004.825678](https://doi.org/10.1109/TSA.2004.825678). It is a matched-input implementation, not a reproduction of the original acoustic experiment. Set `SCTK_ROVER` to an available NIST SCTK `rover` executable, or make it available on PATH. No acoustic data or binaries are distributed here.

Build the regional solver in this directory with `c++ -std=c++17 -O2 -fPIC -shared segment_search.cpp -o segment_search.so`. With the repository package installed or its `src/` on PYTHONPATH, `erover.decode(row_1, row_2, workdir)` consumes the two scored lists. Inspect the returned diagnostics: 27 of 45,265 ambiguous test regions reached the fixed search budget without an optimality certificate in the reported evaluation.
