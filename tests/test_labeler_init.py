"""OracleLabeler construction with the confirmatory label configuration (M2 log 18): every configured label file must
be loaded, and a missing one must raise instead of Sionna silently falling back to its shipped tables."""
import pytest

pytest.importorskip("sionna")

from src.labels.oracle import LabelConfig, OracleLabeler  # noqa: E402
from src.sim.env import _dc  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def _labels():
    return load_config("configs/data/m2_munich_v3s.yaml")["labels"]


def test_labeler_builds_with_v3s_labels():
    ol = OracleLabeler(_dc(LabelConfig, _labels()), device="cpu")
    assert ol.l2s is not None and ol.cfg.l2s_model == "cb_miesm"
    assert len(ol.spectral_efficiency_nominal(13312)) == 26


def test_missing_label_file_raises():
    with pytest.raises(FileNotFoundError):
        OracleLabeler(_dc(LabelConfig, {**_labels(), "bler_table": "data/processed/bler_tables/does_not_exist.json"}), device="cpu")
