# SPDX-FileCopyrightText: 2026 Alex Gray
# SPDX-License-Identifier: Apache-2.0
import warnings

import pandas as pd
import pytest

import ht_cases as cases


@pytest.fixture(scope="session")
def marginals():
    """Paired four-sector marginals with three bootstrap replicates."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return cases.paired_marginals_case()


@pytest.fixture(scope="session")
def record():
    """The paired reference time series."""
    return pd.read_csv(cases.ROOT / "reference/inputs/paired.csv",
                       parse_dates=["time"]).set_index("time")
