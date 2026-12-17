"""Export policy checks using synthetic tool output. No plots or TeX invocations."""

import pytest

from rechunk.__main__ import parser
from rechunk.figure_style import DOUBLE, SINGLE, _validate_fonts, export_mode
from rechunk.planar.plots import _status


HEADER = (
    "name                     type              encoding   emb sub uni object ID\n"
    "------------------------ ----------------- ---------- --- --- --- ---------\n"
)
EMBEDDED = "ABCDEF+Helvetica    Type 1     Custom        yes yes no    4  0\n"


def test_column_widths_and_explicit_paper_option():
    assert 2 * SINGLE + 0.25 == DOUBLE == 6.75
    cli = parser()
    for action in ("plot", "aggregate"):
        argv = [action, "inputs", "--out", "figures"]
        assert not cli.parse_args(argv).paper
        assert cli.parse_args([*argv, "--paper"]).paper


def test_export_fails_before_render_on_missing_tool(monkeypatch):
    def available(name):
        return None if name == "pdffonts" else f"/bin/{name}"

    monkeypatch.setattr("rechunk.figure_style.shutil.which", available)
    with pytest.raises(RuntimeError, match="pdffonts"):
        with export_mode(True):
            pytest.fail("Cannot check publication fonts without pdffonts")


def test_embedded_type1_fonts():
    _validate_fonts(HEADER + EMBEDDED + "CMR10    Type 1    Builtin   yes no no    7 0\n")


@pytest.mark.parametrize(
    "rows",
    [
        "",
        EMBEDDED + "Missing   Type 1     Custom     no yes yes  3  0",
        EMBEDDED + "Other     CID TrueType    Identity-H   yes yes yes  1  0",
        "Bitmap   Type 3      Custom   yes yes yes  2  0",
        "Unknown    Type 1     Custom     yes",
    ],
)
def test_paper_export_rejects_unverifiable_font_inventory(rows):
    with pytest.raises(ValueError, match="embedded Type 1"):
        _validate_fonts(HEADER + rows)


def test_route_flag_distinguishes_multiple_crossings_from_failure():
    checks = {"ambiguous_crossing": True, "collision": False}
    result = {"final": {"checks": checks}, "failures": []}
    assert _status(result) == "Route ambiguous"
    checks["collision"] = True
    result["failures"] = ["collision"]
    assert _status(result).splitlines() == ["Collision", "Route ambiguous"]
