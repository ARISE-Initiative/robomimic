import pytest

from robomimic.models.obs_core import VisualCore


def _core(**kwargs):
    return VisualCore(
        input_shape=(3, 32, 32),
        backbone_class="ResNet18Conv",
        backbone_kwargs=dict(pretrained=False),
        **kwargs,
    )


def test_pool_class_is_a_name_not_code(tmp_path):
    marker = tmp_path / "pwned"
    payload = f"(__import__('pathlib').Path({str(marker)!r}).write_text('x'), SpatialSoftmax)[1]"
    with pytest.raises(ValueError):
        _core(pool_class=payload)
    assert not marker.exists()


def test_known_pool_classes_still_resolve():
    assert type(_core(pool_class="SpatialSoftmax").pool).__name__ == "SpatialSoftmax"
    assert type(_core(pool_class="SpatialMeanPool").pool).__name__ == "SpatialMeanPool"
