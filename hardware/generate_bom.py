"""NPG-08 Bill of Materials generator (Phase 4).

Prices are representative distributor pricing (Digi-Key/Mouser style,
USD): the prototype column at qty=1 pricing, the production column at
1,000-unit volume. They are engineering estimates, not live quotes —
the TOTALS are computed by this script from the line items.

Run:  python hardware/generate_bom.py
  -> hardware/bom.csv  (+ totals printed)
"""

from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "bom.csv"

# (section, part number, description, qty, proto_unit_usd, prod1k_unit_usd)
BOM: list[tuple[str, str, str, int, float, float]] = [
    # ---- main board: compute + EEG front-end -----------------------------
    ("main", "ESP32-S3-WROOM-1-N8R8", "MCU module, Wi-Fi/BLE, 8 MB PSRAM", 1, 3.50, 2.20),
    ("main", "ADS1299IPAG", "8-ch 24-bit low-noise EEG AFE (TQFP-64)", 1, 19.50, 12.50),
    ("main", "ADUM1402ARWZ", "quad digital isolator 3 fwd + 1 rev", 2, 5.80, 3.40),
    ("main", "B0505S-1WR3", "isolated 1 W DC/DC (analog domain supply)", 1, 3.20, 1.80),
    ("main", "ASTX-H10.000MHZ-T", "10 MHz TCXO (shared hardware clock)", 1, 0.90, 0.45),
    # ---- main board: complementary modalities -----------------------------
    ("main", "ICM-20948", "9-axis IMU (gyro+accel+magnetometer)", 1, 2.60, 1.50),
    ("main", "MAX30102ETI+", "fNIRS optical front-end (660/880 nm)", 1, 2.90, 1.60),
    ("main", "MLX90614ESF-DCI", "IR forehead thermal sensor (I2C)", 1, 4.20, 2.40),
    # ---- main board: power + connectors -----------------------------------
    ("main", "MCP73831T-2ACI/OT", "Li-ion charger 500 mA", 1, 0.50, 0.25),
    ("main", "TPS22965DSGR", "load switch VBUS -> +5 V", 1, 0.55, 0.30),
    ("main", "TPS7A2033PDBVR", "200 mA low-noise 3.3 V LDO", 1, 0.60, 0.28),
    ("main", "USB4105-GF-A", "USB-C receptacle", 1, 0.60, 0.32),
    ("main", "ELECTRODE-HARNESS-20P", "electrode harness FPC connector", 1, 0.40, 0.18),
    ("main", "MAG-AFE-B2B-15P", "magnetic AFE board-to-board connector", 1, 0.40, 0.18),
    ("main", "PROG-6P", "programming header", 1, 0.30, 0.12),
    ("main", "PASSIVES-SET", "R/C/L passives (approx. 60 pieces)", 1, 1.20, 0.35),
    ("main", "PCB-4L-MAIN", "4-layer main PCB (100x80 mm, ENIG)", 1, 18.00, 4.20),
    # ---- magnetic AFE board -----------------------------------------------
    ("mag", "TMR2901", "TMR linear magnetic sensor", 8, 4.50, 2.60),
    ("mag", "INA333AIDGKR", "zero-drift low-noise in-amp", 8, 3.10, 1.70),
    ("mag", "DRV2700RGPR", "piezo driver with 105 V boost", 2, 4.80, 2.60),
    ("mag", "DRV8837CDSGR", "H-bridge for the shaking coil", 1, 1.10, 0.55),
    ("mag", "PZT-5A-STACK", "anti-phase stacked piezo actuator", 2, 8.50, 4.20),
    ("mag", "METGLAS-2714A", "Metglas flux concentrator set (2 halves)", 1, 25.00, 12.00),
    ("mag", "SHAKE-COIL", "orthogonal magnetic shaking coil", 1, 6.00, 2.50),
    ("mag", "PCB-4L-MAG", "4-layer magnetic AFE PCB (60x40 mm)", 1, 9.00, 2.20),
    ("mag", "PASSIVES-SET", "AFE passives (approx. 30 pieces)", 1, 0.80, 0.25),
    # ---- shielding + electrodes + enclosure --------------------------------
    ("system", "NANOCRYST-FOIL-KIT", "nanocrystalline shielding foil kit",
     1, 35.00, 15.00),
    ("system", "CANCELLATION-COILS", "active Earth-field cancellation coil set",
     1, 12.00, 5.50),
    ("system", "SEMI-DRY-ELECTRODE", "non-magnetic semi-dry electrode",
     16, 4.50, 1.20),
    ("system", "ELECTRODE-RESERVOIR", "sterile saline reservoir per electrode", 16, 0.60, 0.15),
    ("system", "ENCLOSURE-3DP", "3D-printed wearable enclosure (batch of 1)", 1, 45.00, 8.00),
    ("system", "BATTERY-104040", "Li-po battery 2000 mAh 3.7 V", 1, 8.50, 4.00),
    ("system", "ASSEMBLY-PROTO", "assembly labor, stencil, rework (prototype)", 1, 90.00, 12.00),
]

PROTOTYPE_BUDGET_USD = 700.0
PRODUCTION_BUDGET_USD = 300.0


def main() -> tuple[float, float]:
    proto_total = sum(q * p for _, _, _, q, p, _ in BOM)
    prod_total = sum(q * p for _, _, _, q, _, p in BOM)
    with open(OUT, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "section", "part_number", "description", "qty",
            "prototype_unit_usd", "prototype_ext_usd",
            "production_1k_unit_usd", "production_1k_ext_usd",
        ])
        for section, pn, desc, qty, p, m in BOM:
            writer.writerow([section, pn, desc, qty, f"{p:.2f}", f"{qty * p:.2f}",
                             f"{m:.2f}", f"{qty * m:.2f}"])
        writer.writerow([])
        writer.writerow(["TOTAL", "", "", "", "", f"{proto_total:.2f}",
                         "", f"{prod_total:.2f}"])
        writer.writerow(["BUDGET", "", "", "", "", f"{PROTOTYPE_BUDGET_USD:.2f}",
                         "", f"{PRODUCTION_BUDGET_USD:.2f}"])
        writer.writerow(["HEADROOM", "", "", "", "", f"{PROTOTYPE_BUDGET_USD - proto_total:.2f}",
                         "", f"{PRODUCTION_BUDGET_USD - prod_total:.2f}"])
    print(f"prototype total: ${proto_total:.2f} "
          f"(budget ${PROTOTYPE_BUDGET_USD:.0f}, headroom ${PROTOTYPE_BUDGET_USD - proto_total:.2f})")
    print(f"production 1k total: ${prod_total:.2f} "
          f"(budget ${PRODUCTION_BUDGET_USD:.0f}, headroom ${PRODUCTION_BUDGET_USD - prod_total:.2f})")
    print(f"saved: {OUT}")
    return proto_total, prod_total


if __name__ == "__main__":
    raise SystemExit(0 if all(
        t < b for t, b in zip(main(), (PROTOTYPE_BUDGET_USD, PRODUCTION_BUDGET_USD),
                              strict=True)) else 1)
