"""3D head model & forward modeling — NPG-08 digital twin (Phase 2a).

Physics:
- EEG forward: MNE-Python three-shell spherical conductor model
  (automated synthetic BEM — no MRI/fsaverage download required, works
  offline) with a standard 10-20-inspired electrode set on the scalp sphere.
- Magnetic forward: exact Sarvas (1987) dipole-in-a-sphere solution for the
  TMR array. The external field of a spherical conductor is independent of
  the shell radii/conductivities (only the sphere center matters), so the
  magnetic leadfield is anatomy-robust — one of the two pillars that make a
  ~100 fT portable magnetic module viable at all.

The magnetic implementation is a from-scratch NumPy port of the algebra
published in Sarvas (1987) as manipulated by Hämäläinen (1990); it is
cross-validated against MNE-Python's reference kernel in the test suite
(max relative deviation < 1e-12).

Sources modeled (positions in head coordinates, sphere centered at origin):
- V1 (primary visual cortex): radial dipole — maximal EEG, zero magnetic.
- V4: oblique dipole — mixed EEG/magnetic.
- Occipital alpha generator: tangential — the classic MEG-visible geometry.
- Motor mu (hand area, contralateral): tangential.

All units SI: positions m, dipole moments A*m, EEG gains V/(A*m),
magnetic gains T/(A*m).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

MU0_OVER_4PI = 1e-7  # T*m/A


# ---------------------------------------------------------------------------
# Cortical source definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorticalSource:
    name: str
    pos: tuple[float, float, float]      # dipole location (m, head coords)
    ori: tuple[float, float, float]      # unit dipole orientation
    band_hz: float                       # characteristic oscillation
    amplitude_nm: float                  # typical dipole strength (nA*m)
    kind: str                            # "radial" | "tangential" | "oblique"


CORTICAL_SOURCES: dict[str, CorticalSource] = {
    # head coordinates: +x anterior (nasion), +y left, +z superior
    "V1": CorticalSource(
        "V1", (-0.030, 0.004, -0.040), (-0.60, 0.00, -0.80), 10.0, 20.0, "radial"
    ),
    "V4": CorticalSource(
        "V4", (-0.030, 0.028, -0.024), (-0.50, 0.50, -0.7071), 8.0, 12.0, "oblique"
    ),
    "OCCIPITAL_ALPHA": CorticalSource(
        "OCCIPITAL_ALPHA", (-0.030, 0.015, -0.034), (0.0, 1.0, 0.0), 10.0, 15.0, "tangential"
    ),
    "MOTOR_MU": CorticalSource(
        "MOTOR_MU", (-0.008, 0.040, 0.030), (0.7071, 0.0, 0.7071), 10.0, 25.0, "tangential"
    ),
}

V1 = CORTICAL_SOURCES["V1"]
V4 = CORTICAL_SOURCES["V4"]
OCCIPITAL_ALPHA = CORTICAL_SOURCES["OCCIPITAL_ALPHA"]
MOTOR_MU = CORTICAL_SOURCES["MOTOR_MU"]


# ---------------------------------------------------------------------------
# Sensor geometry
# ---------------------------------------------------------------------------

def _spherical(azimuth_deg: float, elevation_deg: float, radius: float) -> np.ndarray:
    """Position on a sphere: azimuth about +z (toward +x), elevation from
    the horizontal plane (toward +z)."""
    az, el = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    return radius * np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    )


def _electrode_set(radius: float) -> dict[str, np.ndarray]:
    """16-channel montage (subset of the 10-20 system), posterior-dense.
    azimuth: from +x (nasion) toward +y (left); elevation: from the
    horizontal plane toward +z (vertex). Posterior = azimuth 180 deg."""
    spec = {
        # posterior visual/parietal (the modalities of interest)
        "O1": (155.0, -5.0), "Oz": (180.0, -12.0), "O2": (205.0, -5.0),
        "PO3": (145.0, 15.0), "PO4": (215.0, 15.0),
        "P3": (140.0, 40.0), "Pz": (180.0, 42.0), "P4": (220.0, 40.0),
        # central (motor mu)
        "C3": (125.0, 55.0), "Cz": (180.0, 62.0), "C4": (235.0, 55.0),
        # frontal (EOG artifact proxy)
        "F3": (45.0, 48.0), "Fz": (0.0, 48.0), "F4": (315.0, 48.0),
        "Fp1": (20.0, 38.0), "Fp2": (340.0, 38.0),
    }
    return {name: _spherical(az, el, radius) for name, (az, el) in spec.items()}


TMR_SENSOR_NAMES = [f"TMG{i+1}" for i in range(8)]


def _tmr_sensor_set(radius: float) -> tuple[np.ndarray, np.ndarray]:
    """8-sensor TMR array over occipito-parietal cortex (magnetic module),
    each magnetometer pointing at the sphere center."""
    az_el = [(168.0, -8.0), (192.0, -8.0), (150.0, 12.0), (210.0, 12.0),
             (160.0, 32.0), (200.0, 32.0), (180.0, 0.0), (180.0, 22.0)]
    pos = np.stack([_spherical(az, el, radius) for az, el in az_el])
    nrm = -pos / np.linalg.norm(pos, axis=1, keepdims=True)
    return pos, nrm


# ---------------------------------------------------------------------------
# Sarvas magnetic forward solution (exact)
# ---------------------------------------------------------------------------

def sarvas_field(
    sensor_pos: np.ndarray,
    sensor_normal: np.ndarray,
    dipole_pos: np.ndarray,
    moment: np.ndarray,
    r0: np.ndarray | None = None,
) -> float:
    """B * n at the sensor for a current dipole inside a sphere.

    Exact Sarvas (1987) solution. ``sensor_pos``/``sensor_normal`` describe
    a point magnetometer; ``dipole_pos``/``moment`` the current dipole
    (A*m); ``r0`` the sphere center. Returns the field component along the
    sensor normal in Tesla. A dipole at the sphere center radiates nothing
    (all directions are radial there), matching the physics.
    """
    r0 = np.zeros(3) if r0 is None else np.asarray(r0, dtype=float)
    rr = np.asarray(dipole_pos, dtype=float) - r0
    p = np.asarray(sensor_pos, dtype=float) - r0
    q = np.asarray(moment, dtype=float)
    n = np.asarray(sensor_normal, dtype=float)
    if np.linalg.norm(rr) <= 1e-10:
        return 0.0
    a_vec = p - rr
    a = float(np.linalg.norm(a_vec))
    r = float(np.linalg.norm(p))
    ar = r * r - float(np.dot(p, rr))
    ar0 = ar / a
    f = a * (r * a + ar)
    g0 = a + 2.0 * r + ar0
    gr = a * a / r + ar0 + 2.0 * (a + r)
    g = (g0 * float(np.dot(rr, n)) - gr * float(np.dot(p, n))) / (f * f)
    q_x_rr = np.cross(q, rr)
    return MU0_OVER_4PI * (float(np.dot(q_x_rr, n)) / f + g * float(np.dot(q_x_rr, p)))


# ---------------------------------------------------------------------------
# Head model
# ---------------------------------------------------------------------------

@dataclass
class HeadModel:
    """Spherical head model with domain-randomizable anatomy."""

    brain_r: float = 0.075          # inner skull (brain) radius, m
    skull_r: float = 0.080          # skull radius, m
    scalp_r: float = 0.087          # scalp radius, m
    sigma_brain: float = 0.33       # S/m
    sigma_skull: float = 0.012      # S/m (domain-randomized)
    sigma_scalp: float = 0.33      # S/m
    electrode_r: float = 0.090      # electrodes sit just off the scalp
    tmr_r: float = 0.100            # TMR array standoff (10 mm air gap)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # -- magnetic forward (exact, radius-independent) ----------------------
    def mag_leadfield(
        self, source: CorticalSource, sensor_pos: np.ndarray, sensor_nrm: np.ndarray
    ) -> np.ndarray:
        """(n_sensors,) magnetic gain in T per A*m for a fixed source."""
        amp = 1e-9 * np.array(source.ori)  # unit-strength moment (1 nA*m)
        gain = np.array(
            [
                sarvas_field(p, n, source.pos, amp)
                for p, n in zip(sensor_pos, sensor_nrm, strict=True)
            ]
        )
        return gain / 1e-9  # T per A*m

    def tmr_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        return _tmr_sensor_set(self.tmr_r)

    # -- EEG forward via MNE three-shell sphere ------------------------------
    def _sphere_bem(self):
        import mne

        # MNE sphere layers list shells from INNER to OUTER; the outermost
        # shell is the head itself (relative radius 1.0)
        return mne.make_sphere_model(
            r0=(0.0, 0.0, 0.0),
            head_radius=self.scalp_r,
            relative_radii=(self.brain_r / self.scalp_r, self.skull_r / self.scalp_r, 1.0),
            sigmas=(self.sigma_brain, self.sigma_skull, self.sigma_scalp),
        )

    def eeg_leadfield(self, source: CorticalSource) -> dict[str, float]:
        """EEG gain per electrode in V per A*m, using MNE's three-shell
        sphere model (automated synthetic BEM — no downloads needed)."""
        key = ("eeg", source.name, round(self.brain_r, 6), round(self.skull_r, 6),
               round(self.scalp_r, 6), round(self.sigma_skull, 5))
        if key in self._cache:
            return self._cache[key]
        import mne

        electrodes = _electrode_set(self.electrode_r)
        info = mne.create_info(list(electrodes), 250.0, "eeg")
        montage = mne.channels.make_dig_montage(
            ch_pos=dict(electrodes), coord_frame="head"
        )
        info.set_montage(montage)
        dip = mne.Dipole(
            np.array([0.0]),
            np.asarray(source.pos).reshape(1, 3),
            np.array([1e-9]),
            np.asarray(source.ori).reshape(1, 3),
            np.array([1.0]),
        )
        fwd, _ = mne.make_forward_dipole(dip, self._sphere_bem(), info)
        gain = {
            name: float(v)
            for name, v in zip(electrodes, fwd["sol"]["data"][:, 0], strict=True)
        }
        self._cache[key] = gain
        return gain

    def eeg_leadfield_matrix(self) -> tuple[list[str], dict[str, np.ndarray]]:
        """(electrode names, {source_name: (n_elec,) V/A*m gains})."""
        names = list(_electrode_set(self.electrode_r))
        gains = {
            s.name: np.array([self.eeg_leadfield(s)[n] for n in names])
            for s in CORTICAL_SOURCES.values()
        }
        return names, gains


@lru_cache(maxsize=8)
def default_head_model() -> HeadModel:
    return HeadModel()
