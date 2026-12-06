"""Commit 07: filters, diagnostics, segmentation and pipeline integration."""
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import filters as fl
from src import filter_statistics as fs
from src import filter_experiment as fe
from src import filter_order_experiment as fo
from src import baseline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def image():
    rng = np.random.default_rng(31426)
    data = rng.integers(0, 10, (128, 128), dtype=np.uint8)
    data[16:40, 16:40] = 180
    data[78:102, 78:102] = 100
    return data


def test_filter_registry():
    assert len(fl.FILTERS) == 16
    assert {s.experiment_id for s in fl.FILTERS} == {f"FL-{i:03d}" for i in range(16)}
    assert len({s.method for s in fl.FILTERS}) == 6


@pytest.mark.parametrize("spec", fl.FILTERS, ids=lambda s: s.experiment_id)
def test_filter_invariants(image, spec):
    original = image.copy()
    result = fl.apply_filter(image, spec)
    assert result.shape == original.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(result, fl.apply_filter(image, spec))
    constant = np.full_like(image, 80)
    np.testing.assert_array_equal(fl.apply_filter(constant, spec), constant)


def test_identity(image):
    np.testing.assert_array_equal(fl.apply_filter(image, fl.FILTERS[0]), image)


def test_mean_known_center():
    data = np.zeros((9, 9), dtype=np.uint8)
    data[4, 4] = 90
    spec = next(s for s in fl.FILTERS if s.experiment_id == "FL-001")
    assert fl.apply_filter(data, spec)[4, 4] == 10


def test_median_removes_impulse():
    data = np.full((9, 9), 40, dtype=np.uint8)
    data[4, 4] = 255
    spec = next(s for s in fl.FILTERS if s.experiment_id == "FL-007")
    assert fl.apply_filter(data, spec)[4, 4] == 40


def test_gaussian_symmetry():
    data = np.zeros((33, 33), dtype=np.uint8)
    data[16, 16] = 255
    result = fl.gaussian_filter(data, kernel_size=5, sigma=1.2)
    np.testing.assert_array_equal(result, result[::-1, :])
    np.testing.assert_array_equal(result, result[:, ::-1])
    assert 0 < result[16, 16] < 255


@pytest.mark.parametrize("function,kwargs", [
    (fl.mean_filter, {"kernel_size": 2}),
    (fl.gaussian_filter, {"kernel_size": 5, "sigma": -1}),
    (fl.median_filter, {"kernel_size": 0}),
    (fl.bilateral_filter, {"diameter": 5, "sigma_color": -1, "sigma_space": 3}),
    (fl.non_local_means_filter, {"h": 3, "template_window": 7, "search_window": 5}),
])
def test_invalid_filter_parameters(image, function, kwargs):
    with pytest.raises(ValueError):
        function(image, **kwargs)


def test_background_mask(image):
    mask = fs.select_background_mask(image)
    assert mask.dtype == bool
    assert mask.shape == image.shape
    assert mask.sum() == image.size // 4
    np.testing.assert_array_equal(mask, fs.select_background_mask(image))


@pytest.mark.parametrize("block,fraction", [(0,.25), (32,0), (32,1.1), (256,.25)])
def test_invalid_background_parameters(image, block, fraction):
    with pytest.raises(ValueError):
        fs.select_background_mask(image, block_size=block, fraction=fraction)


def test_identity_statistics(image):
    result = fs.calculate_filter_statistics(image, image.copy(), fs.prepare_reference_regions(image))
    for key, value in {"ssim":1, "highpass_reduction_pct":0,
                       "edge_strength_retention_pct":100, "edge_cosine_similarity":1,
                       "local_contrast_retention_pct":100, "mean_absolute_pixel_change":0,
                       "changed_pixel_ratio_pct":0}.items():
        assert result[key] == pytest.approx(value, abs=1e-8)


def test_constant_statistics():
    image = np.full((64,64), 80, dtype=np.uint8)
    regions = fs.prepare_reference_regions(image)
    result = fs.calculate_filter_statistics(image, image.copy(), regions)
    assert not regions["edge_mask"].any()
    assert np.isnan(result["edge_strength_retention_pct"])
    assert np.isnan(result["edge_cosine_similarity"])
    assert result["ssim"] == pytest.approx(1)


def test_gaussian_statistics(image):
    filtered = fl.gaussian_filter(image, kernel_size=5, sigma=1.2)
    result = fs.calculate_filter_statistics(image, filtered, fs.prepare_reference_regions(image))
    assert result["highpass_reduction_pct"] > 0
    assert result["mean_absolute_pixel_change"] > 0
    assert -1 <= result["edge_cosine_similarity"] <= 1


def test_ratios():
    assert fs.calculate_reduction(5,1) == pytest.approx(80)
    assert fs.calculate_reduction(1,2) == pytest.approx(-100)
    assert fs.calculate_retention(10,8) == pytest.approx(80)
    assert np.isnan(fs.calculate_reduction(0,0))
    assert np.isnan(fs.calculate_retention(0,0))


def test_statistics_shape_mismatch(image):
    with pytest.raises(ValueError):
        fs.calculate_filter_statistics(image, image[:64], fs.prepare_reference_regions(image))


def test_filter_segmentation_identity(image):
    expected = baseline.run_baseline(image)
    actual = fe.run_filter_segmentation(image, fl.FILTERS[0])
    result = actual["result"]
    assert result.threshold == expected.threshold
    assert result.cell_count == expected.cell_count
    np.testing.assert_array_equal(result.labels, expected.labels)
    np.testing.assert_array_equal(result.binary_mask, expected.binary_mask)
    assert actual["processing_time_ms"] == pytest.approx(actual["filtering_time_ms"] + actual["segmentation_time_ms"], abs=1e-6)


@pytest.fixture(scope="module")
def filter_results():
    return pd.read_csv(ROOT / "outputs/filter_segmentation_results.csv", dtype={"sequence":str})


def test_filter_results_validation(filter_results):
    fe.validate_experiment_results(filter_results)
    original = pd.read_csv(ROOT / "outputs/baseline_development_results.csv", dtype={"sequence":str})
    fe.verify_identity_baseline(filter_results, original)
    summary = fe.summarize_experiment(filter_results)
    assert len(summary) == 16
    assert summary.mae.min() == pytest.approx(12.1)
    assert summary.loc[summary.experiment_id.eq("FL-000"), "mae"].iloc[0] == pytest.approx(807.2)


def test_filter_results_reject_test(filter_results):
    bad = filter_results.copy()
    bad.loc[bad.index[0], "data_group"] = "test"
    with pytest.raises(PermissionError):
        fe.validate_experiment_results(bad)


def test_filter_results_reject_duplicate(filter_results):
    bad = pd.concat([filter_results.iloc[:-1], filter_results.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        fe.validate_experiment_results(bad)


def test_pipeline_registry():
    assert len(fo.PIPELINES) == 388
    assert len({p.experiment_id for p in fo.PIPELINES}) == 388
    assert Counter(p.order for p in fo.PIPELINES) == {"CONTROL":28,"FT":180,"TF":180}


@pytest.mark.parametrize("id_", ["MX-TR-000-FL-000-CONTROL", "MX-TR-001-FL-000-CONTROL"])
def test_pipeline_polarity_control(image, id_):
    spec = next(p for p in fo.PIPELINES if p.experiment_id == id_)
    expected = baseline.run_baseline(image)
    result = fo.run_pipeline(image, spec)["result"]
    np.testing.assert_array_equal(result.binary_mask, expected.binary_mask)


def test_order_results_regression():
    results = pd.read_csv(ROOT / "outputs/filter_order_results.csv", dtype={"sequence":str})
    fo.validate_results(results, expected_images=10)
    fo.verify_controls(results)
    paired = fo.compare_orders(results)
    assert paired.count_error_winner.value_counts().to_dict() == {"FT":900,"TIE":465,"TF":435}
    summary = fo.summarize_results(results)
    assert summary.mae.min() == pytest.approx(1.8)


def test_filter_visualization_isolated(tmp_path):
    # Run the real CLI in a temporary project; only the selected development
    # source image is copied. No GT or validation/test image is available.
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "selected_frames.csv", tmp_path)
    (tmp_path / "outputs").mkdir()
    shutil.copy2(ROOT / "outputs/dataset_inventory.csv", tmp_path / "outputs")
    relative = Path("data/Fluo-N2DH-GOWT1/01/t011.tif")
    (tmp_path / relative).parent.mkdir(parents=True)
    shutil.copy2(ROOT / relative, tmp_path / relative)
    result = subprocess.run([sys.executable,"-m","src.filter_visualization"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    import matplotlib.image as mpimg
    for name in ["t011_filters_full.png", "t011_filters_zoom_512.png"]:
        path = tmp_path / "outputs/figures/filters" / name
        assert min(mpimg.imread(path).shape[:2]) > 100
