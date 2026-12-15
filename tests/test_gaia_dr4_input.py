import numpy as np
import pytest
from astropy import units as u
from astropy.io.votable import from_table
from astropy.io.votable.tree import Param
from astropy.table import Table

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
