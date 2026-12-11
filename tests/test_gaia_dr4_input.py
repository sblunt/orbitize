from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord, name_resolve
from astropy.io.votable import from_table
from astropy.io.votable.tree import Param
from astropy.table import Table

import orbitize
from orbitize import gaia, read_input


@pytest.fixture
def native():
    return Table(
        {
            "source_id": [123],
            "transit_id": [0],
            "ra0": [100.0],
            "dec0": [20.0],
            "parallax_factor_al": [0.5],
            "parallax_factor_ac": [0.25],
            "obs_time_bary_corr": [2_000_000_000] * u.ns,
            "obs_time_tcb": [86_400_000_000_000 + np.arange(3) * 1_000_000_000] * u.ns,
            "centroid_pos_al": [[1.0, 2.0, 3.0]] * u.mas,
            "centroid_pos_error_al": [[0.1, 0.2, 0.3]] * u.mas,
            "ipd_error_al": [[0.01, 0.02, 0.03]] * u.mas,
            "scan_pos_angle": [[0.0, 90.0, 180.0]] * u.deg,
            "used_by_agis_al": [[False, True, True]],
        }
    )


@pytest.fixture
def archive(monkeypatch, native):
    archive = Mock()
    archive.load_data.return_value = {
        "EPOCH_ASTROMETRY-Gaia DR4 123.xml": [from_table(native).get_first_table()]
    }
    monkeypatch.setattr(
        read_input, "import_module", Mock(return_value=SimpleNamespace(Gaia=archive))
    )
    return archive


@pytest.mark.parametrize("target", [123, "123", np.int64(123)])
def test_download_returns_likelihood_ready_ccds(archive, target):
    data = read_input.download_gaia_dr4(target)
    archive.launch_job_async.assert_not_called()
    archive.load_data.assert_called_once_with(
        ids=[123],
        data_release="Gaia DR4",
        retrieval_type="EPOCH_ASTROMETRY",
        data_structure="DATAMODEL_STANDARD",
        format="votable",
        avoid_datatype_check=True,
    )
    np.testing.assert_allclose(
        data["obs_time_tcb"],
        55198.0 + np.array([3.0, 4.0]) / 86400,
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(data["scan_pos_angle"], [np.pi / 2, np.pi])
    np.testing.assert_allclose(data["centroid_pos_error_al"], [0.2, 0.3])
    np.testing.assert_allclose(data["parallax_factor_ac"], [0.25, 0.25])
    np.testing.assert_array_equal(data["component_index"], [1, 2])
    assert data.meta["source_id"] == 123
    assert data.meta["time_format"] == "mjd"
    assert data.meta["time_scale"] == "tcb"
    assert data.meta["data_release"] == "Gaia DR4"
    dr4 = gaia.DR4LogProb(data.meta["source_id"], data)
    np.testing.assert_array_equal(dr4.epochs_mjd, data["obs_time_tcb"])
    assert dr4.n_obs == 2


def test_download_keeps_ccds_when_agis_filter_disabled(archive, native):
    archive.load_data.return_value = {"epoch.xml": [native]}
    data = read_input.download_gaia_dr4(123, agis_only=False)
    assert len(data) == 3
    np.testing.assert_array_equal(data["used_by_agis_al"], [False, True, True])
    np.testing.assert_array_equal(native["scan_pos_angle"], [[0, 90, 180]])


def test_name_match_accounts_for_proper_motion(archive, monkeypatch):
    def resolve(name):
        assert name == "eps Eri"
        assert name_resolve.sesame_database.get() == "all"
        return SkyCoord(100, 20, unit="deg")

    monkeypatch.setattr(read_input.SkyCoord, "from_name", resolve)
    archive.launch_job_async.return_value.get_results.return_value = Table(
        {
            "source_id": [456, 123],
            "ra": [100 + 2 / 3600, 100 + 17.5 / (3600 * np.cos(np.deg2rad(20)))],
            "dec": [20, 20],
            "pmra": [0.0, 1000.0],
            "pmdec": [0.0, 0.0],
            "ref_epoch": [2017.5, 2017.5],
        }
    )
    with name_resolve.sesame_database.set("simbad"):
        data = read_input.download_gaia_dr4("eps Eri")
        assert name_resolve.sesame_database.get() == "simbad"
    assert data.meta["source_id"] == 123
    assert "gaiadr4.gaia_source" in archive.launch_job_async.call_args.args[0]


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_ambiguous_name_does_not_download(archive, monkeypatch, count):
    monkeypatch.setattr(
        read_input.SkyCoord, "from_name", lambda name: SkyCoord(100, 20, unit="deg")
    )
    archive.launch_job_async.return_value.get_results.return_value = Table(
        {
            "source_id": np.arange(count),
            "ra": np.full(count, 100.0),
            "dec": np.full(count, 20.0),
            "pmra": np.zeros(count),
            "pmdec": np.zeros(count),
            "ref_epoch": np.full(count, 2017.5),
        }
    )
    with pytest.raises(ValueError, match=f"Found {count} Gaia DR4 matches"):
        read_input.download_gaia_dr4("ambiguous star")
    archive.load_data.assert_not_called()


def test_missing_product(archive):
    archive.load_data.return_value = {}
    with pytest.raises(ValueError, match="No supported epoch astrometry"):
        read_input.download_gaia_dr4(123)


def test_wrong_source_is_rejected(archive):
    with pytest.raises(ValueError, match="No epoch astrometry found"):
        read_input.download_gaia_dr4(456)


@pytest.mark.parametrize(
    "column,unit", [("obs_time_tcb", u.day), ("scan_pos_angle", u.rad)]
)
def test_unexpected_units_are_rejected(archive, native, column, unit):
    native[column].unit = unit
    archive.load_data.return_value = {"epoch.xml": [native]}
    with pytest.raises(ValueError, match="Native EAS column"):
        read_input.download_gaia_dr4(123)


def test_download_real_prerelease_payload(archive):
    native = Table.read(
        Path(orbitize.DATADIR) / "GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml",
        format="votable",
    )
    archive.load_data.return_value = {
        "epoch.xml": [from_table(native).get_first_table()]
    }
    data = read_input.download_gaia_dr4(3937211745905473024)
    assert len(data) == 558
    assert len(np.unique(data["transit_id"])) == 63
    assert gaia.DR4LogProb(data.meta["source_id"], data).n_obs == 558


@pytest.fixture
def public_dr4(native):
    source_id = 5164707970261890560
    data = native.copy()
    data.remove_columns(["source_id", "ra0", "dec0"])
    document = from_table(data)
    table = document.get_first_table()
    for name, value, datatype, unit in (
        ("source_id", source_id, "long", None),
        ("ra0", 53.22788183916483, "double", u.deg),
        ("dec0", -9.458159875940183, "double", u.deg),
    ):
        table.params.append(
            Param(
                document,
                name=name,
                datatype=datatype,
                value=value,
                unit=unit,
            )
        )
    return document


@pytest.mark.parametrize("as_file", [False, True])
def test_public_dr4_parameters_are_preserved(public_dr4, tmp_path, as_file):
    table = public_dr4.get_first_table()
    path = tmp_path / "epoch.xml"
    public_dr4.to_xml(str(path))
    data = read_input.from_dl2(path if as_file else table, 5164707970261890560)
    np.testing.assert_array_equal(data["source_id"], [5164707970261890560] * 2)
    np.testing.assert_allclose(data["ra0"], 53.22788183916483)
    np.testing.assert_allclose(data["dec0"], -9.458159875940183)
    assert data["ra0"].unit == data["dec0"].unit == u.deg
    assert data.meta["time_format"] == "mjd"
    assert data.meta["time_scale"] == "tcb"
    assert "source_id" not in table.to_table().colnames
    assert gaia.DR4LogProb(5164707970261890560, data).n_obs == 2
    transit = read_input.combine_transits(data, rng=42)
    np.testing.assert_allclose(transit["ra0"], 53.22788183916483)
    np.testing.assert_allclose(transit["dec0"], -9.458159875940183)
    np.testing.assert_allclose(transit["parallax_factor_ac"], 0.25)
    assert transit["ra0"].unit == transit["dec0"].unit == u.deg
    with pytest.raises(ValueError, match="No epoch astrometry found"):
        read_input.from_dl2(path if as_file else table, 123)


def test_download_keeps_public_dr4_parameters(archive, public_dr4):
    archive.load_data.return_value = {"epoch.xml": [public_dr4.get_first_table()]}
    data = read_input.download_gaia_dr4(5164707970261890560)
    assert data.meta["source_id"] == 5164707970261890560
    np.testing.assert_array_equal(data["source_id"], [5164707970261890560] * 2)
    np.testing.assert_allclose(data["ra0"], 53.22788183916483)
