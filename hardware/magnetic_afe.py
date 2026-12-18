"""NPG-08 Magnetic Analog Front-End — SKiDL circuit definition (Phase 4).

Architecture (mirrors backend/physics/magnetic_sim.py):
- 8x TMR2901 parallel sensors behind the Metglas 2714A flux concentrator
  (sqrt(N) white-noise reduction; the digital twin predicts a ~148 fT/rtHz
  input-referred module floor).
- 8x INA333 instrumentation amps buffer the TMR bridges into the
  board-to-board analog link to the main-board ADC.
- DRV2700 high-voltage piezo driver excites TWO anti-phase stacked piezos
  at 10 kHz: the gap between the Metglas halves is a quadratic function
  of displacement, so the flux gain is modulated at 2f = 20 kHz while the
  10 kHz mechanical vibration cancels between the anti-phase pair.
- DRV8837 H-bridge drives the orthogonal magnetic-shaking coil (Metglas
  hysteresis linearization / Barkhausen suppression).

Run:  python hardware/magnetic_afe.py
  -> hardware/netlists/magnetic_afe.net
  -> hardware/netlists/magnetic_afe_erc.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import skidl
from skidl import Net, generate_netlist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skidl_parts import (
    capacitor,
    drv2700,
    hbridge,
    header,
    ina333,
    metglas_concentrator,
    piezo,
    resistor,
    shake_coil,
    tmr_sensor,
)

OUT = Path(__file__).resolve().parent / "netlists"


def build() -> None:
    # ---- power from the main board ---------------------------------------
    p5v = Net("+5V")
    gnd = Net("GND")
    clk_ref = Net("CLK_10M")       # 10 MHz system clock (shared TCXO)
    piezo_ref = Net("PIEZO_10K_REF")
    piezo_inv = Net("PIEZO_10K_INV")  # 180-deg-phase drive for the pair
    shake_en = Net("SHAKE_DRV")
    shake_pwm = Net("SHAKE_PWM")

    # ---- TMR sensor array behind the flux concentrator -------------------
    conc = metglas_concentrator()
    conc["FLUX_IN"] += Net("MEG_FLUX_IN")
    conc["FLUX_OUT"] += Net("MEG_FLUX_OUT")
    tmr_out_nets = []
    for i in range(8):
        tmr = tmr_sensor(i)
        tmr["VSUPPLY"] += p5v
        tmr["GND"] += gnd
        outp = Net(f"TMR_CH{i + 1}")
        outn = Net(f"TMR_CH{i + 1}_N")
        tmr["OUTP"] += outp
        tmr["OUTN"] += outn
        tmr_out_nets.append((outp, outn))

    # ---- instrumentation amplifiers ---------------------------------------
    for i, (outp, outn) in enumerate(tmr_out_nets):
        amp = ina333(f"U{i + 1}")
        amp["V+"] += p5v
        amp["V-"] += gnd
        amp["VIN+"] += outp
        amp["VIN-"] += outn
        amp["REF"] += gnd
        # gain network: RG between the two RG pins
        rg = resistor(f"R{i + 1}", "1k")
        rg[1] += amp["RG"]
        rg[2] += amp["RG2"]
        # balanced output to the analog link
        amp["VO"] += Net(f"AFE_CH{i + 1}_OUT")

    # ---- 2f piezoelectric flux chopper ------------------------------------
    drv = drv2700("U9")
    drv["VIN"] += p5v
    drv["GND"] += gnd
    drv["GND2"] += gnd
    drv["IN1"] += piezo_ref      # 10 kHz drive (anti-phase pair)
    drv["IN2"] += piezo_inv          # inverted-phase drive input
    # DRV2700 boost network
    c_boost = capacitor("C9", "1u")
    c_boost[1] += drv["VBOOST"]
    c_boost[2] += gnd
    # two anti-phase piezo stacks on the concentrator gap
    pz1 = piezo(0)
    pz2 = piezo(1)
    drv["OUT1"] += pz1["P"]
    drv["OUT2"] += pz1["N"]
    # second piezo driven 180 deg out of phase (inverting drive stage)
    inv = drv2700("U10")
    inv["VIN"] += p5v
    inv["GND"] += gnd
    inv["GND2"] += gnd
    inv["IN1"] += piezo_inv
    inv["IN2"] += piezo_ref
    inv["OUT1"] += pz2["P"]
    inv["OUT2"] += pz2["N"]
    c_boost2 = capacitor("C10", "1u")
    c_boost2[1] += inv["VBOOST"]
    c_boost2[2] += gnd

    # ---- magnetic shaking coil (hysteresis linearization) ------------------
    bridge = hbridge("U11")
    bridge["VCC"] += p5v
    bridge["VMS"] += p5v
    bridge["GND"] += gnd
    bridge["IN1"] += shake_en
    bridge["IN2"] += shake_pwm
    bridge["SLEEP"] += p5v
    coil = shake_coil()
    bridge["OUT1"] += coil["1"]
    bridge["OUT2"] += coil["2"]

    # ---- board-to-board connector ------------------------------------------
    b2b = header(15, "J5", "MAIN-B2B-15P")
    for i in range(8):
        b2b[f"P{i + 1}"] += Net(f"AFE_CH{i + 1}_OUT")
    b2b["P9"] += piezo_ref
    b2b["P10"] += Net("LOCKIN_20K_REF")
    b2b["P11"] += shake_en
    b2b["P12"] += p5v
    b2b["P13"] += gnd
    b2b["P14"] += clk_ref
    b2b["P15"] += shake_pwm


def custom_erc() -> list[str]:
    """Same project rules as the main board."""
    issues = []
    probe = Net("PROBE")
    circuit = probe.circuit
    for net in list(circuit.nets):
        if net.name == "PROBE" or net.name.startswith("__"):
            continue
        pins = net.pins
        if not pins:
            issues.append(f"EMPTY NET {net.name}")
            continue
        drives = [p for p in pins if p.func in (
            skidl.Pin.types.OUTPUT, skidl.Pin.types.PWROUT)]
        # rails fed through a board-to-board connector are externally
        # driven (this is a daughter board)
        connector_fed = any(p.part.ref.startswith("J") for p in pins)
        if net.name in ("+5V", "+3V3", "AVDD", "VBUS") and not (
            drives or connector_fed
        ):
            issues.append(f"POWER NET {net.name} has no driver")
        if len(drives) > 1:
            issues.append(f"NET {net.name}: {len(drives)} competing outputs")
        if len(pins) == 1 and pins[0].func == skidl.Pin.types.INPUT:
            issues.append(f"FLOATING INPUT on net {net.name}")
    return issues


def main() -> int:
    OUT.mkdir(exist_ok=True)
    build()
    skidl.ERC()
    issues = custom_erc()
    report = ["NPG-08 magnetic AFE — ERC report",
              f"SKiDL ERC: {'PASS' if not skidl.erc_logger.error.count else 'ERRORS'}",
              f"custom rules: {len(issues)} issue(s)"]
    report += [f"  - {i}" for i in issues]
    (OUT / "magnetic_afe_erc.txt").write_text("\n".join(report) + "\n")
    generate_netlist(file_=str(OUT / "magnetic_afe.net"))
    print("\n".join(report))
    print(f"netlist: {OUT / 'magnetic_afe.net'}")
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
