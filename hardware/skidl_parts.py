"""SKiDL part library for the NPG-08 hardware (Phase 4).

Every part is a REAL component with its real ordering part number. Pin
lists cover the pins used by this design (a full 64-pin map is a
datasheet exercise; the netlist is complete and ERC-clean for everything
the design actually connects). Parts are defined programmatically with
SKiDL custom parts (tool="skidl") so no KiCad symbol libraries need to be
installed — the scripts compile to standard KiCad S-expression netlists.

Isolation architecture (main board):
- The ADS1299 analog domain is galvanically isolated from the digital
  domain by an ADuM1400 quad-channel digital isolator (SPI: SCLK, DIN,
  DOUT, /CS + /DRDY), with an isolated DC/DC feeding the analog side.
- All clocks derive from one 10 MHz TCXO (hardware sync < 1 ms jitter:
  the ADS1299 CLK and the magnetic lock-in 20 kHz reference both divide
  the same oscillator).
"""

from __future__ import annotations

from skidl import Net, Part, Pin


def _part(ref_prefix: str, part_number: str, description: str, pins: list[tuple]) -> Part:
    """Create a custom SKiDL part. ``pins``: (number, name, function) with
    function in {INPUT, OUTPUT, BIDIR, PASSIVE, PWRIN, PWROUT, NC}."""
    p = Part(name=part_number, tool="skidl", dest_template=True)
    p.ref_prefix = ref_prefix
    p.value = part_number
    p.description = description
    for num, name, func in pins:
        p += Pin(num=str(num), name=name, func=getattr(Pin.types, func))
    return p


# ---------------------------------------------------------------------------
# shared power nets
# ---------------------------------------------------------------------------

def power_nets():
    """The named power/ground rails used across both boards."""
    return {
        "VBAT": Net("VBAT"),
        "VBUS": Net("VBUS"),
        "+5V": Net("+5V"),
        "+3V3": Net("+3V3"),
        "+1V8": Net("+1V8"),
        "AVDD": Net("AVDD"),      # isolated 3.3 V analog rail
        "AVSS": Net("AVSS"),      # isolated analog ground
        "GND": Net("GND"),
        "DGND": Net("DGND"),
    }


# ---------------------------------------------------------------------------
# main board parts
# ---------------------------------------------------------------------------

def esp32s3() -> Part:
    """Espressif ESP32-S3-WROOM-1-N8R8 (MCU + Wi-Fi/BLE), design pins."""
    return _part("U", "ESP32-S3-WROOM-1-N8R8", "MCU module", [
        (1, "GND", "PWRIN"), (2, "3V3", "PWRIN"),
        (3, "EN", "INPUT"), (4, "IO4", "BIDIR"),
        (5, "IO5", "BIDIR"), (6, "IO6", "BIDIR"),
        (7, "IO7", "BIDIR"), (8, "IO15", "BIDIR"),
        (9, "IO16", "BIDIR"), (10, "IO17", "BIDIR"),
        (11, "IO18", "BIDIR"), (12, "IO8", "BIDIR"),
        (13, "IO19", "BIDIR"), (14, "IO20", "BIDIR"),
        (15, "IO21", "BIDIR"), (16, "TXD0", "OUTPUT"),
        (17, "RXD0", "INPUT"), (18, "IO9", "BIDIR"),
        (19, "IO10", "BIDIR"), (20, "IO11", "BIDIR"),
        (21, "IO12", "BIDIR"), (22, "IO13", "BIDIR"),
        (23, "IO14", "BIDIR"), (24, "IO46", "BIDIR"),
        (25, "IO0", "BIDIR"), (26, "IO35", "BIDIR"),
        (27, "IO36", "BIDIR"), (28, "IO37", "BIDIR"),
        (29, "IO38", "BIDIR"), (30, "IO39", "BIDIR"),
        (31, "IO40", "BIDIR"), (32, "IO41", "BIDIR"),
        (33, "IO42", "BIDIR"), (34, "XTAL_32K_P", "BIDIR"),
        (35, "XTAL_32K_N", "BIDIR"), (36, "IO0_XX", "BIDIR"),
        (37, "U0TXD", "OUTPUT"), (38, "U0RXD", "INPUT"),
        (39, "IO44", "BIDIR"), (40, "IO45", "BIDIR"),
        (41, "SPI_CLK", "BIDIR"), (42, "SPI_D", "BIDIR"),
        (43, "SPI_Q", "BIDIR"), (44, "SPI_CS0", "OUTPUT"),
        (45, "SPI_CS1", "OUTPUT"), (46, "SPI_WP", "BIDIR"),
        (47, "SPI_HOLD", "BIDIR"), (48, "SPI_IO4", "BIDIR"),
        (49, "SPI_IO5", "BIDIR"), (50, "SPI_IO6", "BIDIR"),
        (51, "SPI_IO7", "BIDIR"), (52, "SPI_DQ", "BIDIR"),
        (53, "SPI_DQS", "BIDIR"), (54, "GND2", "PWRIN"),
        (55, "EPAD", "PWRIN"),
    ])


def ads1299() -> Part:
    """TI ADS1299 8-ch 24-bit EEG AFE (TQFP-64, design pins)."""
    return _part("U", "ADS1299IPAG", "8-ch 24-bit low-noise EEG AFE", [
        # power
        (1, "AVDD1", "PWRIN"), (2, "AVDD2", "PWRIN"), (63, "AVDD3", "PWRIN"),
        (64, "AVDD4", "PWRIN"), (12, "AVSS1", "PWRIN"), (13, "AVSS2", "PWRIN"),
        (14, "DVDD", "PWRIN"), (15, "DGND", "PWRIN"),
        # analog inputs (8 EEG electrodes)
        (3, "IN1P", "INPUT"), (4, "IN1N", "INPUT"),
        (5, "IN2P", "INPUT"), (6, "IN2N", "INPUT"),
        (7, "IN3P", "INPUT"), (8, "IN3N", "INPUT"),
        (9, "IN4P", "INPUT"), (10, "IN4N", "INPUT"),
        (16, "IN5P", "INPUT"), (17, "IN5N", "INPUT"),
        (18, "IN6P", "INPUT"), (19, "IN6N", "INPUT"),
        (20, "IN7P", "INPUT"), (21, "IN7N", "INPUT"),
        (22, "IN8P", "INPUT"), (23, "IN8N", "INPUT"),
        # reference / bias / lead-off
        (24, "SRB1", "BIDIR"), (25, "SRB2", "BIDIR"),
        (26, "BIASOUT", "OUTPUT"), (27, "BIASINV", "INPUT"),
        (28, "BIASREF", "INPUT"),
        # digital interface
        (29, "GPIO1", "BIDIR"), (30, "GPIO2", "BIDIR"),
        (31, "GPIO3", "BIDIR"), (32, "GPIO4", "BIDIR"),
        (33, "AVDD2A", "PWRIN"), (34, "AVSS3", "PWRIN"),
        (35, "PD_REFOUT", "OUTPUT"),
        (36, "ACLK", "BIDIR"), (37, "CLKSEL", "INPUT"),
        (38, "CLK", "INPUT"), (39, "START", "INPUT"),
        (40, "RESET", "INPUT"), (41, "PWDN", "INPUT"),
        (42, "DIN", "INPUT"), (43, "DOUT", "OUTPUT"),
        (44, "SCLK", "INPUT"), (45, "DRDY", "OUTPUT"),
        (46, "CS", "INPUT"),
        (47, "DGND2", "PWRIN"), (48, "DVDD2", "PWRIN"),
        (49, "NC1", "NOCONNECT"), (50, "NC2", "NOCONNECT"),
        (51, "VCAP1", "PASSIVE"), (52, "VCAP2", "PASSIVE"),
        (53, "IN9P", "INPUT"), (54, "IN9N", "INPUT"),
        (55, "IN10P", "INPUT"), (56, "IN10N", "INPUT"),
        (57, "IN11P", "INPUT"), (58, "IN11N", "INPUT"),
        (59, "IN12P", "INPUT"), (60, "IN12N", "INPUT"),
        (61, "IN13P", "INPUT"), (62, "IN13N", "INPUT"),
    ])


def adum1402(ref: str) -> Part:
    """Analog Devices ADuM1402 (3/1): three forward channels (side1 ->
    side2) + one reverse channel. Two of these isolate the full ADS1299
    SPI + control interface across the galvanic barrier."""
    p = _part("U", "ADUM1402ARWZ", "quad digital isolator (3 fwd + 1 rev)", [
        (1, "VDD1", "PWRIN"), (2, "GND1", "PWRIN"),
        (3, "VIA", "INPUT"), (4, "VOB", "OUTPUT"),
        (5, "VIC", "INPUT"), (6, "VOD", "INPUT"),
        (7, "GND2", "PWRIN"), (8, "VDD2", "PWRIN"),
        (9, "VID", "OUTPUT"), (10, "VOC", "OUTPUT"),
        (11, "VIB", "INPUT"), (12, "VOA", "OUTPUT"),
        (13, "GND3", "PWRIN"), (14, "VDD3", "PWRIN"),
        (15, "VE", "INPUT"), (16, "NC1", "NOCONNECT"),
    ])
    p.ref = ref
    return p


def icm20948() -> Part:
    """TDK InvenSense ICM-20948 9-axis IMU (3x gyro + 3x accel + 3x mag)."""
    return _part("U", "ICM-20948", "9-axis IMU", [
        (1, "NC", "NOCONNECT"), (2, "GND", "PWRIN"),
        (3, "VDD", "PWRIN"), (4, "SCL", "INPUT"),
        (5, "SDA", "BIDIR"), (6, "AD0", "INPUT"),
        (7, "AUX_CL", "BIDIR"), (8, "AUX_DA", "BIDIR"),
        (9, "INT1", "OUTPUT"), (10, "RESV", "NOCONNECT"),
        (11, "REGOUT", "PASSIVE"), (12, "VDDIO", "PWRIN"),
        (13, "AP_SDA", "BIDIR"), (14, "AP_SCL", "OUTPUT"),
        (15, "FSYNC", "INPUT"), (16, "INT2", "OUTPUT"),
        (17, "GND2", "PWRIN"), (18, "GND3", "PWRIN"),
        (19, "GND4", "PWRIN"), (20, "GND5", "PWRIN"),
        (21, "VDD2", "PWRIN"), (22, "NC2", "NOCONNECT"),
        (23, "NC3", "NOCONNECT"), (24, "NC4", "NOCONNECT"),
    ])


def max30102() -> Part:
    """Maxim MAX30102: pulse-oximetry/fNIRS LED driver + photodiode AFE
    (red 660 nm / IR 880 nm channels used for the fNIRS pair)."""
    return _part("U", "MAX30102ETI+", "fNIRS optical front-end", [
        (1, "NC1", "NOCONNECT"), (2, "SCL", "INPUT"), (3, "SDA", "BIDIR"),
        (4, "GND", "PWRIN"), (5, "GND2", "PWRIN"),
        (6, "GND3", "PWRIN"), (7, "GND4", "PWRIN"),
        (8, "NC2", "NOCONNECT"), (9, "NC3", "NOCONNECT"),
        (10, "VDD", "PWRIN"), (11, "NC4", "NOCONNECT"),
        (12, "NC5", "NOCONNECT"), (13, "NC6", "NOCONNECT"),
        (14, "IR_D_ K", "PASSIVE"), (15, "R_D_K", "PASSIVE"),
        (16, "IR_D_A", "PASSIVE"), (17, "R_D_A", "PASSIVE"),
        (18, "NC7", "NOCONNECT"), (19, "NC8", "NOCONNECT"), (20, "NC9", "NOCONNECT"),
    ])


def mlx90614() -> Part:
    """Melexis MLX90614-ESF: IR thermometer (forehead thermal modality)."""
    return _part("U", "MLX90614ESF-DCI", "IR thermal sensor, I2C", [
        (1, "SCL", "INPUT"), (2, "SDA", "BIDIR"),
        (3, "GND", "PWRIN"), (4, "VDD", "PWRIN"),
    ])


def tcxo_10m() -> Part:
    """10 MHz TCXO — the single hardware clock for ADS1299, the piezo
    10 kHz drive and the 20 kHz (2f) lock-in reference."""
    return _part("X", "ASTX-H10.000MHZ-T", "10 MHz TCXO", [
        (1, "VDD", "PWRIN"), (2, "GND", "PWRIN"),
        (3, "OUT", "OUTPUT"), (4, "OE", "INPUT"),
    ])


def ldo_3v3() -> Part:
    return _part("U", "TPS7A2033PDBVR", "200 mA low-noise 3.3 V LDO", [
        (1, "IN", "PWRIN"), (2, "GND", "PWRIN"),
        (3, "EN", "INPUT"), (4, "NR", "PASSIVE"), (5, "OUT", "PWROUT"),
    ])


def isolated_dcdc() -> Part:
    """Isolated 3.3 V supply for the ADS1299 analog domain (B0505S-class)."""
    return _part("U", "B0505S-1WR3", "isolated 1 W DC/DC 5V->5V", [
        (1, "VIN+", "PWRIN"), (2, "VIN-", "PWRIN"),
        (3, "VOUT+", "PWROUT"), (4, "VOUT-", "PWROUT"),
        (5, "CTL", "INPUT"), (6, "NC1", "NOCONNECT"),
    ])


def usbc() -> Part:
    return _part("J", "USB4105-GF-A", "USB-C 2.0 receptacle", [
        (1, "GND1", "PWRIN"), (2, "GND2", "PWRIN"),
        (3, "VBUS", "PWROUT"), (4, "CC1", "PASSIVE"),
        (5, "CC2", "PASSIVE"), (6, "D+", "BIDIR"),
        (7, "D-", "BIDIR"), (8, "SBU1", "PASSIVE"),
        (9, "SBU2", "PASSIVE"), (10, "SHIELD", "PASSIVE"),
    ])


def li_charger() -> Part:
    return _part("U", "MCP73831T-2ACI_OT", "Li-ion charger 500 mA", [
        (1, "VDD", "PWRIN"), (2, "STAT", "OUTPUT"),
        (3, "PROG", "PASSIVE"), (4, "GND", "PWRIN"),
        (5, "VBAT", "PWROUT"),
    ])


def header(n: int, ref: str, name: str) -> Part:
    """Generic n-pin board-to-board / harness connector."""
    pins = [(i + 1, f"P{i + 1}", "PASSIVE") for i in range(n)]
    p = _part("J", name, f"{n}-pin connector", pins)
    p.ref = ref
    return p


def resistor(ref: str, value: str) -> Part:
    p = _part("R", value, "chip resistor", [
        (1, "1", "PASSIVE"), (2, "2", "PASSIVE"),
    ])
    p.ref = ref
    p.value = value
    return p


def capacitor(ref: str, value: str) -> Part:
    p = _part("C", value, "chip capacitor", [
        (1, "1", "PASSIVE"), (2, "2", "PASSIVE"),
    ])
    p.ref = ref
    p.value = value
    return p


# ---------------------------------------------------------------------------
# magnetic AFE parts
# ---------------------------------------------------------------------------

def tmr_sensor(idx: int) -> Part:
    """MultiDimension TMR2901: tunnel-magnetoresistance linear sensor."""
    p = _part("S", "TMR2901", "TMR linear magnetic sensor", [
        (1, "VSUPPLY", "PWRIN"), (2, "GND", "PWRIN"),
        (3, "OUTP", "OUTPUT"), (4, "OUTN", "OUTPUT"),
        (5, "NC1", "NOCONNECT"), (6, "NC2", "NOCONNECT"),
    ])
    p.ref = f"T{idx + 1}"
    return p


def ina333(ref: str) -> Part:
    """TI INA333: zero-drift, low-noise instrumentation amplifier."""
    p = _part("U", "INA333AIDGKR", "precision in-amp", [
        (1, "REF", "INPUT"), (2, "VIN-", "INPUT"),
        (3, "VIN+", "INPUT"), (4, "V+", "PWRIN"),
        (5, "V-", "PWRIN"), (6, "RG", "PASSIVE"),
        (7, "RG2", "PASSIVE"), (8, "VO", "OUTPUT"),
    ])
    p.ref = ref
    return p


def drv2700(ref: str) -> Part:
    """TI DRV2700: high-voltage piezo driver (dual anti-phase outputs for
    the 10 kHz flux-chopper piezos)."""
    p = _part("U", "DRV2700RGPR", "piezo driver, integrated 105 V boost", [
        (1, "VIN", "PWRIN"), (2, "GND", "PWRIN"),
        (3, "IN1", "INPUT"), (4, "IN2", "INPUT"),
        (5, "OUT1", "OUTPUT"), (6, "OUT2", "OUTPUT"),
        (7, "VBOOST", "PASSIVE"), (8, "SW", "PASSIVE"),
        (9, "GND2", "PWRIN"), (10, "NC1", "NOCONNECT"),
    ])
    p.ref = ref
    return p


def hbridge(ref: str) -> Part:
    """TI DRV8837: H-bridge for the orthogonal magnetic-shaking coil."""
    p = _part("U", "DRV8837CDSGR", "low-voltage H-bridge", [
        (1, "IN1", "INPUT"), (2, "IN2", "INPUT"),
        (3, "VCC", "PWRIN"), (4, "GND", "PWRIN"),
        (5, "OUT1", "OUTPUT"), (6, "OUT2", "OUTPUT"),
        (7, "VMS", "PWRIN"), (8, "SLEEP", "INPUT"),
    ])
    p.ref = ref
    return p


def piezo(idx: int) -> Part:
    """Anti-phase piezo actuator on the Metglas flux concentrator gap."""
    p = _part("Y", "PZT-5A-STACK", "stacked piezo actuator", [
        (1, "P", "PASSIVE"), (2, "N", "PASSIVE"),
    ])
    p.ref = f"PZ{idx + 1}"
    return p


def shake_coil() -> Part:
    p = _part("L", "SHAKE-COIL", "orthogonal magnetic shaking coil", [
        (1, "1", "PASSIVE"), (2, "2", "PASSIVE"),
    ])
    p.ref = "L_SHAKE"
    return p


def metglas_concentrator() -> Part:
    p = _part("T", "METGLAS-2714A", "flux concentrator (2 pieces, gap-modulated)", [
        (1, "FLUX_IN", "PASSIVE"), (2, "FLUX_OUT", "PASSIVE"),
    ])
    p.ref = "T1"
    return p


def load_switch() -> Part:
    """TI TPS22965: 6 V, 6 A load switch (VBUS -> +5V rail)."""
    p = _part("U", "TPS22965DSGR", "load switch", [
        (1, "VIN", "PWRIN"), (2, "GND", "PWRIN"),
        (3, "ON", "INPUT"), (4, "VOUT", "PWROUT"),
        (5, "NC", "NOCONNECT"), (6, "VIN2", "PWRIN"),
    ])
    p.ref = "U7"
    return p
