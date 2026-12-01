"""Unit and integration tests for Student Performance Prediction project."""
from pathlib import Path

from src.data_utils import FEATURES, TARGET_CLF, TARGET_REG, clean_dataset, load_dataset, make_sample_data
from src.modeling import predict_one, train_models
from src.scientific_methods import (
    basic_calculations,
    fit_and_optimize_demo,
    interpolation_ode_demo,
    linear_algebra_demo,
    matrix_demo,
    multiprocessing_square_sum,
    numpy_demo,
    profile_demo,
    root_and_integral_demo,
)


def test_make_and_clean_dataset():
    raw = make_sample_data(n=100, seed=42)
    assert raw.duplicated().sum() >= 1
    assert raw.isna().sum().sum() >= 1
    cleaned = clean_dataset(raw)
    assert cleaned.duplicated().sum() == 0
    assert cleaned.isna().sum().sum() == 0
    for col in FEATURES + [TARGET_REG, TARGET_CLF]:
        assert col in cleaned.columns


def test_load_default_dataset():
    df = load_dataset()
    assert len(df) >= 500
    cleaned = clean_dataset(df)
    assert cleaned.isna().sum().sum() == 0


def test_train_and_predict_both_models():
    df = clean_dataset(load_dataset())
    for model_name in ("Random Forest", "Linear"):
        reg, clf, metrics = train_models(df, test_size=0.2, random_state=42, model_name=model_name)
        assert metrics["r2"] > 0.3
        assert 0.0 <= metrics["accuracy"] <= 1.0
        sample = {
            "attendance_pct": 92.0,
            "study_hours_per_day": 5.5,
            "assignment_avg": 88.0,
            "previous_marks": 84.0,
            "sleep_hours": 7.5,
            "class_participation": 4.2,
        }
        pred_marks, pred_status = predict_one(reg, clf, sample)
        assert 0.0 <= pred_marks <= 100.0
        assert pred_status in ("Pass", "Needs Support")


def test_scientific_methods():
    assert basic_calculations(12, 5)["sum"] == 17
    assert numpy_demo()["mean"] == 25.0
    assert abs(matrix_demo()["determinant"] - 10.0) < 1e-6
    la = linear_algebra_demo()
    assert len(la["solution"]) == 2
    ri = root_and_integral_demo()
    assert abs(ri["root_of_x2_minus_9"] - 3.0) < 1e-4
    assert abs(ri["integral_x2_0_to_3"] - 9.0) < 1e-4
    io_res = interpolation_ode_demo()
    assert abs(io_res["interpolated_at_1_5"] - 3.0) < 1e-6
    opt = fit_and_optimize_demo()
    assert abs(opt["minimum_x"] - 3.0) < 1e-4
    prof = profile_demo(10_000)
    assert prof["list_seconds"] >= 0 and prof["numpy_seconds"] >= 0
    assert multiprocessing_square_sum([1, 2, 3]) == 14


def test_streamlit_app_renders():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
