"""Structured actions should load consistently with or without HDF5 caching."""

import h5py
import numpy as np
import pytest

import robomimic.utils.obs_utils as ObsUtils
from robomimic.utils.dataset import SequenceDataset


@pytest.fixture(autouse=True)
def observation_modalities():
    old_keys = ObsUtils.OBS_KEYS_TO_MODALITIES
    old_modalities = ObsUtils.OBS_MODALITIES_TO_KEYS
    ObsUtils.initialize_obs_modality_mapping_from_dict(
        {"low_dim": ["eef_pos"], "rgb": ["image"]}
    )
    yield
    ObsUtils.OBS_KEYS_TO_MODALITIES = old_keys
    ObsUtils.OBS_MODALITIES_TO_KEYS = old_modalities


@pytest.mark.parametrize("cache_mode", [None, "low_dim", "all"])
@pytest.mark.parametrize(
    "action_keys",
    [
        ("actions", "gripper"),
        ("action/eef_pos", "action/eef_rot"),
        ("action_dict/eef_pos", "action_dict/eef_rot"),
        ("action_dict/arm/eef_pos", "action_dict/arm/eef_rot"),
    ],
)
@pytest.mark.parametrize("normalization", [(None, None), ("min_max", "gaussian")])
def test_structured_action_paths(tmp_path, cache_mode, action_keys, normalization):
    path = str(tmp_path / "demo.hdf5")
    # Deliberately use the same basename for an observation and an action,
    # whose numerical values differ. A cache must never confuse the two.
    positions = np.array([[11, 12], [13, 14], [15, 16]], dtype=np.float32)
    rotations = np.array([[21, 22], [23, 24], [25, 26]], dtype=np.float32)
    observations = positions + 100
    image = np.arange(3 * 2 * 2 * 3, dtype=np.uint8).reshape(3, 2, 2, 3)
    with h5py.File(path, "w") as file:
        demo = file.create_group("data/demo_0")
        demo.attrs["num_samples"] = len(positions)
        demo.create_dataset("obs/eef_pos", data=observations)
        demo.create_dataset("next_obs/eef_pos", data=observations + 10)
        demo.create_dataset("obs/image", data=image)
        demo.create_dataset("next_obs/image", data=image + 1)
        demo.create_dataset(action_keys[0], data=positions)
        demo.create_dataset(action_keys[1], data=rotations)

    ds = SequenceDataset(
        hdf5_path=path,
        obs_keys=("eef_pos", "image"),
        action_keys=action_keys,
        dataset_keys=(),
        action_config={key: {"normalization": method}
                       for key, method in zip(action_keys, normalization)},
        hdf5_cache_mode=cache_mode,
        seq_length=2,
        get_pad_mask=True,
    )
    try:
        if cache_mode == "low_dim":
            # Dataset action components are always cached, even when images
            # remain on disk. The action read must not reopen the HDF5 file.
            assert ds._hdf5_file is None
            np.testing.assert_array_equal(
                ds.get_dataset_for_ep("demo_0", action_keys[0]), positions
            )
            assert ds._hdf5_file is None

        expected_positions = positions
        expected_rotations = rotations
        if normalization[0] == "min_max":
            expected_positions = (positions - positions.mean(axis=0)) / (2 / 0.999999)
            expected_rotations = (rotations - rotations.mean(axis=0)) / rotations.std(axis=0)

        for index, steps in [(0, [0, 1]), (1, [1, 2]), (2, [2, 2])]:
            sample = ds[index]
            expected_actions = np.concatenate(
                (expected_positions[steps], expected_rotations[steps]), axis=1
            )
            np.testing.assert_allclose(sample["actions"], expected_actions, atol=1e-6)
            np.testing.assert_array_equal(sample["obs"]["eef_pos"], observations[steps])
            np.testing.assert_array_equal(sample["obs"]["image"], image[steps])
            np.testing.assert_array_equal(sample["next_obs"]["eef_pos"], observations[steps] + 10)
            np.testing.assert_array_equal(sample["next_obs"]["image"], image[steps] + 1)
            np.testing.assert_array_equal(sample["pad_mask"], [[True], [index != 2]])
            if cache_mode == "all":
                assert ds._hdf5_file is None
    finally:
        ds.close_and_delete_hdf5_handle()
