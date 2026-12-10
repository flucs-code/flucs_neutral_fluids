"""
Shared pytest support.
"""

import numpy as np
import pytest

pytest_plugins = ["flucs.testing.pytest_plugin"]

################################################################################
# Fixtures
################################################################################


@pytest.fixture
def tolerances(precision):
    """
    Default numerical tolerances for each precision.
    """
    dtype = np.float32 if precision == "single" else np.float64
    eps = np.finfo(dtype).eps
    return 100 * eps, 100 * eps
