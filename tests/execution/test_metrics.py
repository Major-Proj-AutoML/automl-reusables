# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 The VESIT AutoML Project contributors

from src.contracts import TaskType
from src.execution.metrics import extract_score


def test_regression_score_requires_negative_rmse():
    assert extract_score("SCORE: -53.7775", TaskType.REGRESSION) == -53.7775
    assert extract_score("SCORE: 0", TaskType.REGRESSION) == 0.0
    assert extract_score("SCORE: 53.7775", TaskType.REGRESSION) is None
