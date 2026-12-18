"""Unit tests of Consistent Recall@k.

    python -m simulation.tests.test_consistent_recall      # or: pytest simulation/tests
"""

from simulation.sanity_checks import check_consistent_recall_toy_cases


def test_consistent_recall_toy_cases():
    check_consistent_recall_toy_cases(log=lambda *_: None)


if __name__ == '__main__':
    check_consistent_recall_toy_cases()
