# Version 0.2.1 validation

`unit_tests.json` and `unit_tests.txt` record the full 58-test source-tree run:
54 passed, four optional HTTP transport tests skipped because HTTPX is not
installed, and no failures or errors. All seven new TEDP regression tests pass.

`TEDP_joint_rho_validation.json` records 39 direct comparisons with the supplied
`V2-D-04-TEDP_parameter_estimation.py`, using identical initial parameters and
synthetic observations. These cover three time forms, three random-effect
locations, four distribution families, and the mixed lognormal-eta / normal-
lambda joint configuration. Final parameters, marginal log likelihood and
iteration histories are compared at relative tolerance 1e-9 and absolute
tolerance 1e-10. The script-level unit key `t_prev` is mapped to the package's
`previous_time`. Public case labels and linear-time parameter counts are
adapted to the package interface and checked by the regression suite.

Short fits with small quadrature grids check integration and equivalence to
the supplied numerical algorithm. They do not establish global optimization,
quadrature convergence or reproduction of the manuscript's application tables.
The original algorithm's saddlepoint and posterior-moment approximations are
retained.
