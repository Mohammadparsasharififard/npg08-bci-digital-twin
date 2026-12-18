"""NPG-08 Main Board — SKiDL circuit definition (Phase 4).

Architecture:
- ESP32-S3 (digital domain) <-> ADuM1400 galvanic isolation <-> ADS1299
  (isolated analog domain): zero ground loops between the EEG front-end
  and the digital system.
- ALL clocks derive from ONE 10 MHz TCXO: the ADS1299 CLK, the 10 kHz
  piezo chopper drive and the 20 kHz (2f) lock-in reference divide the
  same oscillator -> < 1 ms hardware sync jitter across modalities.
- I2C bus (3V3 domain): ICM-20948 IMU, MAX30102 fNIRS, MLX90614 thermal.
- Electrode harness connector: 16 semi-dry electrode channels + SRB1
  reference + BIAS drive.
- Magnetic AFE board-to-board connector: carries the TMR analog outputs
  to the main-board ADC plus the chopper/shaking references.

Run:  python hardware/main_board.py
  -> hardware/netlists/main_board.net (KiCad S-expression netlist)
  -> hardware/netlists/main_board_erc.txt (ERC report)
"""

from __future__ import annotations

import sys
from pathlib import Path

import skidl
from skidl import Net, generate_netlist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skidl_parts import (
    ads1299,
    adum1402,
    capacitor,
    esp32s3,
    header,
    icm20948,
    isolated_dcdc,
    ldo_3v3,
    li_charger,
    load_switch,
    max30102,
    mlx90614,
    resistor,
    tcxo_10m,
    usbc,
)

OUT = Path(__file__).resolve().parent / "netlists"


def build() -> dict[str, Net]:
    """Wire the main board; returns the net dictionary for inspection."""
    # ---- power ---------------------------------------------------------
    vbus = Net("VBUS")
    vbat = Net("VBAT")
    p5v = Net("+5V")
    p3v3 = Net("+3V3")
    avdd = Net("AVDD")
    avss = Net("AVSS")
    gnd = Net("GND")

    usb = usbc()
    usb["VBUS"] += vbus
    usb["GND1"] += gnd
    usb["GND2"] += gnd
    usb["SHIELD"] += gnd
    # CC1/CC2 pull-downs for UFP default current
    r_cc1 = resistor("R1", "5.1k")
    r_cc2 = resistor("R2", "5.1k")
    r_cc1[1] += usb["CC1"]
    r_cc1[2] += gnd
    r_cc2[1] += usb["CC2"]
    r_cc2[2] += gnd

    charger = li_charger()
    charger["VDD"] += vbus
    charger["GND"] += gnd
    charger["VBAT"] += vbat
    r_prog = resistor("R3", "2k")
    r_prog[1] += charger["PROG"]
    r_prog[2] += gnd

    # +5V rail: VBUS through the load switch, then LDO to 3V3
    sw = load_switch()
    sw["VIN"] += vbus
    sw["VIN2"] += vbus
    sw["GND"] += gnd
    sw["ON"] += vbus
    sw["VOUT"] += p5v

    ldo = ldo_3v3()
    ldo["IN"] += p5v
    ldo["EN"] += p5v
    ldo["GND"] += gnd
    ldo["OUT"] += p3v3
    c_ldo_in = capacitor("C1", "1u")
    c_ldo_out = capacitor("C2", "1u")
    c_ldo_in[1] += p5v
    c_ldo_in[2] += gnd
    c_ldo_out[1] += p3v3
    c_ldo_out[2] += gnd

    # isolated analog rail for the ADS1299 domain
    iso = isolated_dcdc()
    iso["VIN+"] += p5v
    iso["VIN-"] += gnd
    iso["VOUT+"] += avdd
    iso["VOUT-"] += avss

    # ---- digital core ----------------------------------------------------
    mcu = esp32s3()
    mcu["3V3"] += p3v3
    mcu["GND"] += gnd
    mcu["GND2"] += gnd
    mcu["EPAD"] += gnd

    # ---- shared 10 MHz clock ---------------------------------------------
    clk10_iso = Net("CLK_10M_ISO")
    tcxo = tcxo_10m()
    tcxo["OUT"] += clk10_iso
    tcxo["VDD"] += avdd   # the TCXO lives on the isolated analog domain
    tcxo["GND"] += avss
    tcxo["OE"] += avdd
    c_clk = capacitor("C3", "10n")
    c_clk[1] += clk10_iso
    c_clk[2] += avss

    # ---- ADS1299 EEG front-end (isolated) --------------------------------
    eeg = ads1299()
    for pin in ("AVDD1", "AVDD2", "AVDD3", "AVDD4"):
        eeg[pin] += avdd
    for pin in ("AVSS1", "AVSS2", "AVSS3"):
        eeg[pin] += avss
    eeg["DVDD"] += avdd      # digital rails inside the isolated domain
    eeg["DGND"] += avss
    eeg["DVDD2"] += avdd
    eeg["DGND2"] += avss
    eeg["CLKSEL"] += avss    # external clock mode
    eeg["CLK"] += clk10_iso  # same TCXO as the magnetic lock-in reference
    # two ADuM1402 (3 fwd + 1 rev) isolate the full ADS1299 interface:
    # iso A: SCLK / MOSI / CS forward, DOUT reverse
    # iso B: START / RESET / PWDN forward, DRDY reverse
    iso_a = adum1402("U5")
    iso_b = adum1402("U6")
    for iso in (iso_a, iso_b):
        iso["VDD1"] += p3v3
        iso["GND1"] += gnd
        iso["VDD2"] += avdd
        iso["GND2"] += avss
        iso["VDD3"] += avdd
        iso["GND3"] += avss
        iso["VE"] += avss
    # SPI + control nets
    spi_sclk = Net("SPI_SCLK")
    spi_mosi = Net("SPI_MOSI")
    spi_miso = Net("SPI_MISO")
    spi_cs = Net("SPI_EEG_CS")
    eeg_drdy = Net("EEG_DRDY")
    eeg_start = Net("EEG_START")
    eeg_reset = Net("EEG_RESET")
    eeg_pwdn = Net("EEG_PWDN")
    # MCU side
    mcu["IO12"] += spi_sclk
    mcu["IO11"] += spi_mosi
    mcu["IO13"] += spi_miso
    mcu["IO10"] += spi_cs
    mcu["IO14"] += eeg_drdy
    mcu["IO9"] += eeg_start
    mcu["IO46"] += eeg_reset
    mcu["IO0"] += eeg_pwdn
    iso_a["VIA"] += spi_sclk
    iso_a["VIB"] += spi_mosi
    iso_a["VIC"] += spi_cs
    iso_a["VID"] += spi_miso            # reverse channel: DOUT -> MCU
    iso_b["VIA"] += eeg_start
    iso_b["VIB"] += eeg_reset
    iso_b["VIC"] += eeg_pwdn
    iso_b["VID"] += eeg_drdy            # reverse channel: DRDY -> MCU
    # isolated side (ADS1299)
    iso_a["VOA"] += eeg["SCLK"]
    iso_a["VOB"] += eeg["DIN"]
    iso_a["VOC"] += eeg["CS"]
    iso_a["VOD"] += eeg["DOUT"]         # reverse input
    iso_b["VOA"] += eeg["START"]
    iso_b["VOB"] += eeg["RESET"]
    iso_b["VOC"] += eeg["PWDN"]
    iso_b["VOD"] += eeg["DRDY"]         # reverse input
    # lead-off detection disable during magnetic capture: GPIO strap
    eeg["GPIO1"] += Net("LOFF_STAT")
    eeg["GPIO2"] += Net("LOFF_DRV")
    eeg["GPIO3"] += Net("NC_GPIO3")  # left NC-capable
    eeg["GPIO4"] += Net("NC_GPIO4")
    electrode_pins = ("IN1P", "IN1N", "IN2P", "IN2N", "IN3P", "IN3N",
                      "IN4P", "IN4N", "IN5P", "IN5N", "IN6P", "IN6N",
                      "IN7P", "IN7N", "IN8P", "IN8N")
    electrode_nets = {pin: Net(f"ELEC_{pin}") for pin in electrode_pins}
    for pin in electrode_pins:
        eeg[pin] += electrode_nets[pin]
    eeg["SRB1"] += Net("SRB1")
    eeg["SRB2"] += Net("SRB2")
    bias_out = Net("BIAS_OUT")
    eeg["BIASOUT"] += bias_out
    eeg["BIASREF"] += avss
    # BIAS drive-amp feedback: BIAS_INV senses the reference-electrode
    # path through the 1 MOhm guard resistor
    bias_inv = Net("BIAS_INV")
    eeg["BIASINV"] += bias_inv
    r_bias = resistor("R8", "1M")
    r_bias[1] += bias_out
    r_bias[2] += bias_inv
    eeg["VCAP1"] += Net("VCAP1")
    eeg["VCAP2"] += Net("VCAP2")
    eeg["ACLK"] += Net("ACLK")
    eeg["PD_REFOUT"] += Net("REFOUT")
    # unused channels are tied to the analog reference (no floating inputs)
    for pin in ("IN9P", "IN9N", "IN10P", "IN10N", "IN11P", "IN11N",
                "IN12P", "IN12N", "IN13P", "IN13N"):
        eeg[pin] += avss

    # ---- I2C sensor bus ---------------------------------------------------
    scl = Net("I2C_SCL")
    sda = Net("I2C_SDA")
    mcu["IO8"] += scl
    mcu["IO18"] += sda
    r_scl = resistor("R6", "4.7k")
    r_sda = resistor("R7", "4.7k")
    r_scl[1] += scl
    r_scl[2] += p3v3
    r_sda[1] += sda
    r_sda[2] += p3v3

    imu = icm20948()
    imu["VDD"] += p3v3
    imu["VDDIO"] += p3v3
    imu["GND"] += gnd
    imu["GND2"] += gnd
    imu["GND3"] += gnd
    imu["GND4"] += gnd
    imu["GND5"] += gnd
    imu["SCL"] += scl
    imu["SDA"] += sda
    imu["AD0"] += gnd
    imu["INT1"] += Net("IMU_INT")
    imu["FSYNC"] += gnd
    imu["AUX_CL"] += Net("NC_AUX_CL")
    imu["AUX_DA"] += Net("NC_AUX_DA")

    fnirs = max30102()
    fnirs["VDD"] += p3v3
    fnirs["GND"] += gnd
    fnirs["GND2"] += gnd
    fnirs["GND3"] += gnd
    fnirs["GND4"] += gnd
    fnirs["SCL"] += scl
    fnirs["SDA"] += sda

    thermal = mlx90614()
    thermal["VDD"] += p3v3
    thermal["GND"] += gnd
    thermal["SCL"] += scl
    thermal["SDA"] += sda

    # ---- connectors --------------------------------------------------------
    harness = header(20, "J2", "ELECTRODE-HARNESS-20P")
    for i, pin in enumerate(("IN1P", "IN1N", "IN2P", "IN2N", "IN3P", "IN3N",
                             "IN4P", "IN4N", "IN5P", "IN5N", "IN6P", "IN6N",
                             "IN7P", "IN7N", "IN8P", "IN8N")):
        harness[f"P{i + 1}"] += electrode_nets[pin]
    harness["P17"] += Net("SRB1")
    harness["P18"] += bias_out
    harness["P19"] += Net("SRB2")
    harness["P20"] += avss

    afe_conn = header(15, "J3", "MAG-AFE-B2B-15P")
    for i in range(8):
        afe_conn[f"P{i + 1}"] += Net(f"TMR_CH{i + 1}")
    afe_conn["P9"] += Net("PIEZO_10K_REF")    # 10 kHz anti-phase drive ref
    afe_conn["P10"] += Net("LOCKIN_20K_REF")  # 2f lock-in reference
    afe_conn["P11"] += Net("SHAKE_DRV")       # shaking coil drive enable
    afe_conn["P12"] += p5v
    afe_conn["P13"] += gnd
    afe_conn["P14"] += clk10_iso
    afe_conn["P15"] += Net("SHAKE_PWM")
    mcu["IO17"] += Net("SHAKE_PWM")

    prog = header(6, "J4", "PROG-6P")
    prog["P1"] += p3v3
    prog["P2"] += mcu["EN"]
    prog["P3"] += mcu["TXD0"]
    prog["P4"] += mcu["RXD0"]
    prog["P5"] += Net("BOOT")
    prog["P6"] += gnd

    return {
        "VBUS": vbus, "VBAT": vbat, "+5V": p5v, "+3V3": p3v3,
        "AVDD": avdd, "AVSS": avss, "GND": gnd, "I2C_SCL": scl, "I2C_SDA": sda,
    }


def custom_erc() -> list[str]:
    """Project-specific electrical rules beyond SKiDL's built-in ERC."""
    issues = []
    probe = Net("PROBE")
    circuit = probe.circuit  # the active circuit object
    for net in list(circuit.nets):
        if net.name == "PROBE" or net.name.startswith("__"):
            continue
        pins = net.pins
        if not pins:
            issues.append(f"EMPTY NET {net.name}")
            continue
        drives = [p for p in pins if p.func in (
            skidl.Pin.types.OUTPUT, skidl.Pin.types.PWROUT)]
        # power rails must be driven
        if net.name in ("+3V3", "+5V", "AVDD", "VBUS") and not drives:
            issues.append(f"POWER NET {net.name} has no driver")
        # two push-pull outputs on one net = contention
        if len(drives) > 1 and net.name not in ("VBAT",):
            issues.append(f"NET {net.name}: {len(drives)} competing outputs")
        # input pins must have at least one connection partner
        if len(pins) == 1 and pins[0].func == skidl.Pin.types.INPUT:
            issues.append(f"FLOATING INPUT on net {net.name}")
    return issues


def main() -> int:
    OUT.mkdir(exist_ok=True)
    build()
    skidl.ERC()
    issues = custom_erc()
    report = ["NPG-08 main board — ERC report",
              f"SKiDL ERC: {'PASS' if not skidl.erc_logger.error.count else 'ERRORS'}",
              f"custom rules: {len(issues)} issue(s)"]
    report += [f"  - {i}" for i in issues]
    (OUT / "main_board_erc.txt").write_text("\n".join(report) + "\n")
    generate_netlist(file_=str(OUT / "main_board.net"))
    print("\n".join(report))
    print(f"netlist: {OUT / 'main_board.net'}")
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
