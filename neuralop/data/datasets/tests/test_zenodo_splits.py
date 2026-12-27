"""Offline coverage of split selection and error reporting for remote records."""

from unittest.mock import patch

import pytest
import requests

from ..darcy import DarcyDataset, load_darcy_flow_small
from ..navier_stokes import NavierStokesDataset


def test_bundled_darcy_splits_need_no_network():
    with patch("neuralop.data.datasets.web_utils.requests.get") as get:
        train, tests, _ = load_darcy_flow_small(
            n_train=10,
            batch_size=16,
            test_resolutions=[16, 32],
            n_tests=[10, 5],
            test_batch_sizes=[32, 32],
        )
        get.assert_not_called()
    assert len(train.dataset) == 10
    assert {res: len(loader.dataset) for res, loader in tests.items()} == {16: 10, 32: 5}


@pytest.mark.parametrize(
    "present, expected",
    [
        ([], ["darcy_16.tgz", "darcy_32.tgz"]),
        (["darcy_train_16.pt"], ["darcy_32.tgz"]),
        (["darcy_test_32.pt"], ["darcy_16.tgz"]),
    ],
)
def test_request_only_missing_darcy_splits(tmp_path, present, expected):
    for name in present:
        (tmp_path / name).touch()
    with patch("neuralop.data.datasets.darcy.download_from_zenodo_record") as download:
        download.side_effect = RuntimeError("download requested")
        with pytest.raises(RuntimeError, match="download requested"):
            DarcyDataset(
                root_dir=tmp_path,
                n_train=1,
                n_tests=[1],
                batch_size=1,
                test_batch_sizes=[1],
                train_resolution=16,
                test_resolutions=[32],
            )
        download.assert_called_once_with(
            record_id="12784353", root=tmp_path, files_to_download=expected
        )


@pytest.mark.parametrize(
    "dataset, resolution, record",
    [(DarcyDataset, 16, "12784353"), (NavierStokesDataset, 128, "12825163")],
)
@pytest.mark.parametrize("status", [206, 403])
def test_metadata_error_keeps_status_and_record(
    tmp_path, dataset, resolution, record, status
):
    response = requests.Response()
    response.status_code = status
    response.url = f"https://zenodo.org/api/records/{record}"
    with patch("neuralop.data.datasets.web_utils.requests.get", return_value=response) as get:
        with pytest.raises(requests.HTTPError) as caught:
            dataset(
                root_dir=tmp_path,
                n_train=1,
                n_tests=[1],
                batch_size=1,
                test_batch_sizes=[1],
                train_resolution=resolution,
                test_resolutions=[resolution],
            )
        get.assert_called_once_with(response.url, timeout=(10, 60))
    assert caught.value.response.status_code == status
    assert response.url in str(caught.value)
    assert not list(tmp_path.iterdir())
