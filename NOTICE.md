# Notices

**Local review copy. Do not pass it on.** The licence below is proposed. It takes
effect only when the owner releases this software.

## This package

Copyright 2026 Alex Gray

Proposed licence: Apache License, Version 2.0. The text is in `LICENSE`. It is
meant to cover every file here, including those without a licence header
(`reference/`, the package metadata and the documents), except where a section
below names other terms.

## covXtreme

`py_covx` contains a Python port of parts of covXtreme:

> Copyright © [2023] Shell Global Solutions International B.V. All Rights Reserved.
> SPDX-License-Identifier: Apache-2.0
> <https://github.com/covXtreme/covXtreme>, commit
> `016a69aefaf8aa92307a8a9ff7a014d0c357e464`

The port is a modified work. The MATLAB code was translated to Python and changed.
Each ported file names its covXtreme sources and its main changes at the top. The
upstream repository has no NOTICE file at that commit. This package is not a product
of the covXtreme authors or of Shell, and they do not endorse it.

Comments that give MATLAB line numbers are a guide only. Some of them count two
lines that a local copy of `MarginalModel.m` had in addition.

## ColorBrewer

This product includes color specifications and designs developed by Cynthia Brewer
(http://colorbrewer.org/).

`src/py_covx/plots/style.py` holds the eight colour values of the Set2 scheme.
Copyright (c) 2002 Cynthia Brewer, Mark Harrower, and The Pennsylvania State
University. The terms are in `LICENSE-ColorBrewer.txt`.

## Citation

Towe, R., Ross, E., Randell, D. and Jonathan, P. (2024). covXtreme: MATLAB
software for non-stationary penalised piecewise constant marginal and conditional
extreme value models. *Environmental Modelling & Software*, 177, 106035.
<https://doi.org/10.1016/j.envsoft.2024.106035>

Heffernan, J. E. and Tawn, J. A. (2004). A conditional approach for multivariate
extreme values. *Journal of the Royal Statistical Society: Series B*.
