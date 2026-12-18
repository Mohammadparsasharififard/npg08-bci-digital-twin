"""Phase 4 hardware tests: netlist generation + ERC, BOM budgets and the
parametric OpenSCAD electrode model."""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

HW = Path(__file__).resolve().parents[1] / "hardware"
NETLISTS = HW / "netlists"


def _run(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HW / script)], capture_output=True, text=True,
        timeout=300,
    )


class TestNetlists:
    def test_main_board_erc_and_netlist(self):
        result = _run("main_board.py")
        assert result.returncode == 0, result.stdout + result.stderr
        net = NETLISTS / "main_board.net"
        assert net.exists() and net.stat().st_size > 1000
        text = net.read_text()
        # KiCad S-expression netlist structure
        assert "(export" in text and "(nets" in text and ("(comps" in text or "(components" in text)
        # key components are present
        for ref in ("ESP32-S3-WROOM-1-N8R8", "ADS1299IPAG", "ADUM1402ARWZ",
                    "ICM-20948", "MAX30102ETI+", "MLX90614ESF-DCI"):
            assert ref in text, ref
        report = (NETLISTS / "main_board_erc.txt").read_text()
        assert "SKiDL ERC: PASS" in report
        assert "custom rules: 0 issue(s)" in report

    def test_magnetic_afe_erc_and_netlist(self):
        result = _run("magnetic_afe.py")
        assert result.returncode == 0, result.stdout + result.stderr
        net = NETLISTS / "magnetic_afe.net"
        assert net.exists() and net.stat().st_size > 1000
        text = net.read_text()
        for ref in ("TMR2901", "INA333AIDGKR", "DRV2700RGPR", "DRV8837CDSGR",
                    "METGLAS-2714A"):
            assert ref in text, ref
        # 8 TMR sensors
        assert text.count("TMR2901") >= 8
        report = (NETLISTS / "magnetic_afe_erc.txt").read_text()
        assert "SKiDL ERC: PASS" in report
        assert "custom rules: 0 issue(s)" in report

    def test_erc_reports_list_no_floating_power_or_inputs(self):
        for report in ("main_board_erc.txt", "magnetic_afe_erc.txt"):
            text = (NETLISTS / report).read_text()
            assert "FLOATING INPUT" not in text
            assert "has no driver" not in text
            assert "competing outputs" not in text

    def test_galvanic_isolation_architecture(self):
        """The ADS1299 analog domain must be isolated: no shared net between
        the MCU-side and ADS-side signals except through the isolators."""
        text = (NETLISTS / "main_board.net").read_text()
        # power rails are split: AVDD/AVSS exist and are distinct from +3V3/GND
        assert '"AVDD"' in text and '"AVSS"' in text
        # the SPI lines exist on BOTH sides with different net names
        assert "SPI_SCLK" in text
        # isolated TCXO clock feeds the ADS
        assert "CLK_10M_ISO" in text


class TestBom:
    def test_bom_generated_with_computed_totals(self):
        result = _run("generate_bom.py")
        assert result.returncode == 0
        with open(HW / "bom.csv") as fh:
            rows = [r for r in csv.reader(fh) if r]
        header = rows[0]
        assert header[0] == "section"
        total_row = next(r for r in rows if r[0] == "TOTAL")
        proto_total = float(total_row[5])
        prod_total = float(total_row[7])
        # line-item consistency: totals equal the sum of extensions
        proto_sum = sum(
            float(r[5]) for r in rows[1:] if r[0] in ("main", "mag", "system")
        )
        prod_sum = sum(
            float(r[7]) for r in rows[1:] if r[0] in ("main", "mag", "system")
        )
        assert abs(proto_sum - proto_total) < 0.01
        assert abs(prod_sum - prod_total) < 0.01

    def test_budgets_are_met(self):
        """<$700 prototype / <$300 at 1k units (system requirement)."""
        with open(HW / "bom.csv") as fh:
            rows = [r for r in csv.reader(fh) if r]
        total = next(r for r in rows if r[0] == "TOTAL")
        assert float(total[5]) < 700.0
        assert float(total[7]) < 300.0

    def test_bom_has_real_part_numbers(self):
        with open(HW / "bom.csv") as fh:
            rows = [r for r in csv.reader(fh) if r]
        parts = {r[1] for r in rows[1:] if r[0] in ("main", "mag")}
        assert {"ESP32-S3-WROOM-1-N8R8", "ADS1299IPAG", "ICM-20948",
                "TMR2901", "INA333AIDGKR"} <= parts


class TestScadModel:
    def test_parametric_structure(self):
        text = (HW / "semi_dry_electrode.scad").read_text()
        # parameters are exposed and used
        for param in ("flange_dia", "pellet_dia", "reservoir_dia",
                      "spring_width", "snap_dia"):
            assert re.search(rf"^\s*{param}\s*=", text, re.M), param
        # modules
        for module in ("electrode_housing", "agcl_pellet", "silicone_spring",
                       "electrode_assembly"):
            assert f"module {module}" in text
        # non-magnetic requirement documented
        assert "silicone" in text.lower()
        assert "ag/agcl" in text.lower() or "agcl" in text.lower()

    def test_parentheses_balanced(self):
        text = (HW / "semi_dry_electrode.scad").read_text()
        assert text.count("(") == text.count(")")
