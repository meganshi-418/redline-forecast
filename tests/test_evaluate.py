"""The committed test set + saved model reproduce the published test scores."""
from src import evaluate


def test_committed_test_set_reproduces_published_scores(capsys):
    assert evaluate.main() == 0
    assert "Matches results/metrics.json." in capsys.readouterr().out
