"""Unit tests for Recall@k / Pairwise Consistent Recall@k / Triple Consistent Recall@k.

    python -m simulation.tests.test_recall_consistency      # or: pytest simulation/tests
"""

from simulation.sanity_checks import check_recall_consistency_toy_cases


def test_recall_consistency_toy_cases():
    check_recall_consistency_toy_cases(log=lambda *_: None)


if __name__ == '__main__':
    check_recall_consistency_toy_cases()
