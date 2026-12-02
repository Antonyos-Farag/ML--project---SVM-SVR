"""End-to-end smoke test using FAST_MODE to stay quick."""

from src.pipeline import run_pipeline


def test_fast_pipeline_runs_and_beats_baseline():
    results = run_pipeline(fast_mode=True, save_artifacts=False, make_plots=False, verbose=False)
    scores = results["scores"]

    assert "SVR | test" in scores
    assert "Mean baseline | test" in scores
    assert scores["SVR | test"]["R2"] > scores["Mean baseline | test"]["R2"]
    assert scores["SVR | test"]["R2"] > 0.9
    assert 0.0 <= results["accuracy"]["test_accuracy"] <= 1.0


def test_fast_pipeline_predictions_are_valid():
    results = run_pipeline(fast_mode=True, save_artifacts=False, make_plots=False, verbose=False)
    predictions = results["test_predictions"]
    assert (predictions >= 1.0).all()
    assert len(predictions) == len(results["y_test"])
