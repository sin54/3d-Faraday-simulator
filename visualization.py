"""3-D numerical model of the electromagnetic-induction apparatus.

The model consists of two finite permanent magnets facing each other across a
gap, and a rectangular coil rotating about the z axis at the centre of the
gap.  Magnet dimensions, gap, coil dimensions, number of turns, magnet shape,
and angular speed are ordinary variables in the CONFIGURATION section.

Physics model
-------------
Each uniformly magnetised magnet is approximated by many small magnetic-pole
patches on its two end faces.  The magnetic field is evaluated in 3-D, then
the flux through a finite rotating coil is evaluated numerically:

    Phi(theta) = integral_surface B(r) dot n(theta) dA

This is substantially closer to the apparatus than a centre-field or 2-D
model, but it is still an approximation: it is not a finite-element solution
for a measured real magnet.

Run with
--------
    python three_dimensional_flux_simulator.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ---------------------------------------------------------------------------
# CONFIGURATION: replace these placeholder dimensions with measurements.
# All lengths are metres, magnetisation is A/m, and angular speed is rad/s.
# ---------------------------------------------------------------------------
MU0_OVER_4PI = 1.0e-7
NUMBER_OF_TURNS = 300
ANGULAR_SPEED = 170.0

# The experiment's coil is represented as a vertical rectangular loop that
# rotates around the vertical z axis.  At 0 deg its area normal points +x.
COIL_WIDTH = 0.020          # horizontal side of coil plane; must be smaller than MAGNET_GAP
COIL_HEIGHT = 0.020         # vertical side of coil plane
COIL_GRID_WIDTH = 15        # numerical surface samples; increase for accuracy
COIL_GRID_HEIGHT = 17

DISPLAY_MAGNET_KIND = "wide"  # 3-D scene: "wide", "narrow", or "round"
COMPARE_MAGNET_KINDS = ("wide", "round")
MAGNET_GAP = 0.025         # separation between the two facing magnet faces
MAGNETISATION = 2.0e3       # effective value; calibrate this with a measured field or E0
MAGNET_FACE_GRID = 13       # source patches per transverse direction
ANGLE_SAMPLES = 180         # flux curve points over one full turn (periodic grid)


@dataclass(frozen=True)
class MagnetGeometry:
    kind: str                 # "box" or "cylinder"
    length_x: float           # dimension along the N-to-S direction
    width_y: float            # transverse width for a box
    height_z: float           # transverse height for a box
    radius: float | None = None


# Placeholder dimensions: edit after measuring the actual magnets.
MAGNETS = {
    "wide": MagnetGeometry("box", length_x=0.010, width_y=0.03, height_z=0.03),
    "narrow": MagnetGeometry("box", length_x=0.010, width_y=0.005, height_z=0.005),
    "round": MagnetGeometry("cylinder", length_x=0.010, width_y=0.0, height_z=0.0, radius=0.005),
}


def box_face_patches(x_face: float, sign: float, geometry: MagnetGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Magnetic-pole patches on one y-z face of a rectangular magnet."""
    n = MAGNET_FACE_GRID
    dy = geometry.width_y / n
    dz = geometry.height_z / n
    y = np.linspace(-geometry.width_y / 2 + dy / 2, geometry.width_y / 2 - dy / 2, n)
    z = np.linspace(-geometry.height_z / 2 + dz / 2, geometry.height_z / 2 - dz / 2, n)
    yy, zz = np.meshgrid(y, z)
    positions = np.column_stack([np.full(yy.size, x_face), yy.ravel(), zz.ravel()])
    charges = np.full(positions.shape[0], sign * MAGNETISATION * dy * dz)
    return positions, charges


def cylinder_face_patches(x_face: float, sign: float, geometry: MagnetGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Magnetic-pole patches on one circular y-z face of a cylindrical magnet."""
    assert geometry.radius is not None
    n = MAGNET_FACE_GRID
    step = 2 * geometry.radius / n
    y = np.linspace(-geometry.radius + step / 2, geometry.radius - step / 2, n)
    z = np.linspace(-geometry.radius + step / 2, geometry.radius - step / 2, n)
    yy, zz = np.meshgrid(y, z)
    inside = yy**2 + zz**2 <= geometry.radius**2
    positions = np.column_stack([
        np.full(np.count_nonzero(inside), x_face), yy[inside], zz[inside]
    ])
    charges = np.full(positions.shape[0], sign * MAGNETISATION * step**2)
    return positions, charges


def one_magnet_sources(x_centre: float, geometry: MagnetGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Return source patches for a magnet magnetised in the +x direction.

    A +x end face has positive magnetic-pole charge (N) and a -x end face has
    negative charge (S).  Both magnets use +x magnetisation, so the left inner
    face is N and the right inner face is S, as in the experimental gap.
    """
    face_builder = box_face_patches if geometry.kind == "box" else cylinder_face_patches
    pos_minus, q_minus = face_builder(x_centre - geometry.length_x / 2, -1.0, geometry)
    pos_plus, q_plus = face_builder(x_centre + geometry.length_x / 2, +1.0, geometry)
    return np.vstack([pos_minus, pos_plus]), np.concatenate([q_minus, q_plus])


def build_magnet_sources(geometry: MagnetGeometry) -> tuple[np.ndarray, np.ndarray]:
    separation = MAGNET_GAP / 2 + geometry.length_x / 2
    left_pos, left_q = one_magnet_sources(-separation, geometry)
    right_pos, right_q = one_magnet_sources(+separation, geometry)
    return np.vstack([left_pos, right_pos]), np.concatenate([left_q, right_q])


def field_at(points: np.ndarray, source_positions: np.ndarray, source_charges: np.ndarray) -> np.ndarray:
    """Evaluate B at N points from all finite-face magnetic-pole patches."""
    displacement = points[:, None, :] - source_positions[None, :, :]
    distance_squared = np.sum(displacement**2, axis=2)
    distance_squared = np.maximum(distance_squared, 1.0e-12)
    scale = MU0_OVER_4PI * source_charges[None, :] / distance_squared**1.5
    return np.einsum("ps,psd->pd", scale, displacement)


def coil_surface(angle_rad: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return finite coil quadrature points, its normal, and each cell's area."""
    normal = np.array([np.cos(angle_rad), np.sin(angle_rad), 0.0])
    horizontal_in_plane = np.array([-np.sin(angle_rad), np.cos(angle_rad), 0.0])
    vertical_in_plane = np.array([0.0, 0.0, 1.0])

    dw = COIL_WIDTH / COIL_GRID_WIDTH
    dh = COIL_HEIGHT / COIL_GRID_HEIGHT
    widths = np.linspace(-COIL_WIDTH / 2 + dw / 2, COIL_WIDTH / 2 - dw / 2, COIL_GRID_WIDTH)
    heights = np.linspace(-COIL_HEIGHT / 2 + dh / 2, COIL_HEIGHT / 2 - dh / 2, COIL_GRID_HEIGHT)
    ww, hh = np.meshgrid(widths, heights)
    points = ww[..., None] * horizontal_in_plane + hh[..., None] * vertical_in_plane
    return points.reshape(-1, 3), normal, dw * dh


def flux_per_turn(angle_rad: float, source_positions: np.ndarray, source_charges: np.ndarray) -> float:
    points, normal, d_area = coil_surface(angle_rad)
    b_values = field_at(points, source_positions, source_charges)
    return float(np.sum(b_values @ normal) * d_area)


def coil_corners(angle_rad: float) -> np.ndarray:
    """Four corners of the rectangular coil for the 3-D drawing."""
    horizontal = np.array([-np.sin(angle_rad), np.cos(angle_rad), 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    return np.array([
        -COIL_WIDTH / 2 * horizontal - COIL_HEIGHT / 2 * vertical,
        +COIL_WIDTH / 2 * horizontal - COIL_HEIGHT / 2 * vertical,
        +COIL_WIDTH / 2 * horizontal + COIL_HEIGHT / 2 * vertical,
        -COIL_WIDTH / 2 * horizontal + COIL_HEIGHT / 2 * vertical,
    ])


def add_box(ax, x_centre: float, geometry: MagnetGeometry, colour: str) -> None:
    x0, x1 = x_centre - geometry.length_x / 2, x_centre + geometry.length_x / 2
    y0, y1 = -geometry.width_y / 2, geometry.width_y / 2
    z0, z1 = -geometry.height_z / 2, geometry.height_z / 2
    vertices = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    ax.add_collection3d(Poly3DCollection([[vertices[i] for i in face] for face in faces],
                                          facecolors=colour, edgecolors="0.28", alpha=0.62))


def add_cylinder(ax, x_centre: float, geometry: MagnetGeometry, colour: str) -> None:
    assert geometry.radius is not None
    x = np.linspace(x_centre - geometry.length_x / 2, x_centre + geometry.length_x / 2, 12)
    phi = np.linspace(0, 2 * np.pi, 34)
    xx, pp = np.meshgrid(x, phi)
    yy = geometry.radius * np.cos(pp)
    zz = geometry.radius * np.sin(pp)
    ax.plot_surface(xx, yy, zz, color=colour, alpha=0.60, linewidth=0, shade=True)


def draw_scene(ax, angle_rad: float, magnet_kind: str, geometry: MagnetGeometry,
               source_positions: np.ndarray, source_charges: np.ndarray) -> None:
    ax.clear()
    centre_offset = MAGNET_GAP / 2 + geometry.length_x / 2
    add_magnet = add_box if geometry.kind == "box" else add_cylinder
    add_magnet(ax, -centre_offset, geometry, "#d95f5f")
    add_magnet(ax, +centre_offset, geometry, "#507fca")

    # Labels identify the faces facing the coil, rather than colouring all
    # faces as N/S; this makes the gap polarity clear in the 3-D view.
    ax.text(-MAGNET_GAP / 2 - 0.004, 0, 0, "N", ha="right", va="center", weight="bold")
    ax.text(+MAGNET_GAP / 2 + 0.004, 0, 0, "S", ha="left", va="center", weight="bold")

    corners = coil_corners(angle_rad)
    coil = Poly3DCollection([corners], facecolors="#f1c453", edgecolors="black", alpha=0.38, linewidths=2.0)
    ax.add_collection3d(coil)
    ax.plot(*np.vstack([corners, corners[0]]).T, color="black", lw=2.0)

    # Field arrows in the central y-z plane show the 3-D field sampled in the
    # region swept by the coil.  Their direction is physical; lengths are
    # normalised only to keep the scene readable.
    yy, zz = np.meshgrid(np.linspace(-COIL_WIDTH / 2, COIL_WIDTH / 2, 5),
                         np.linspace(-COIL_HEIGHT / 2, COIL_HEIGHT / 2, 5))
    arrow_points = np.column_stack([np.zeros(yy.size), yy.ravel(), zz.ravel()])
    b_arrows = field_at(arrow_points, source_positions, source_charges)
    lengths = np.linalg.norm(b_arrows, axis=1)
    directions = b_arrows / np.maximum(lengths[:, None], 1e-16)
    ax.quiver(arrow_points[:, 0], arrow_points[:, 1], arrow_points[:, 2],
              directions[:, 0], directions[:, 1], directions[:, 2],
              length=0.014, normalize=True, color="#2e7d66", linewidth=0.8)

    extent_y = max(geometry.width_y if geometry.kind == "box" else 2 * geometry.radius, COIL_WIDTH) * 0.75
    extent_z = max(geometry.height_z if geometry.kind == "box" else 2 * geometry.radius, COIL_HEIGHT) * 0.75
    extent_x = MAGNET_GAP / 2 + geometry.length_x + 0.012
    ax.set_xlim(-extent_x, extent_x)
    ax.set_ylim(-extent_y, extent_y)
    ax.set_zlim(-extent_z, extent_z)
    ax.set_box_aspect([2 * extent_x, 2 * extent_y, 2 * extent_z])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(f"3-D model: {magnet_kind} magnets and rotating coil")
    ax.view_init(elev=22, azim=-55)


def waveform_data(magnet_kind: str) -> dict[str, np.ndarray | MagnetGeometry]:
    """Calculate periodic flux and emf curves for one magnet geometry."""
    geometry = MAGNETS[magnet_kind]
    source_positions, source_charges = build_magnet_sources(geometry)
    angles = np.linspace(0, 2 * np.pi, ANGLE_SAMPLES, endpoint=False)
    fluxes = np.array([flux_per_turn(angle, source_positions, source_charges) for angle in angles])
    delta_angle = angles[1] - angles[0]
    dflux_dtheta = (np.roll(fluxes, -1) - np.roll(fluxes, 1)) / (2 * delta_angle)
    emfs = -NUMBER_OF_TURNS * ANGULAR_SPEED * dflux_dtheta
    return {
        "geometry": geometry,
        "positions": source_positions,
        "charges": source_charges,
        "degrees": np.rad2deg(np.append(angles, 2 * np.pi)),
        "fluxes": np.append(fluxes, fluxes[0]),
        "emfs": np.append(emfs, emfs[0]),
    }


def main() -> None:
    requested_kinds = (DISPLAY_MAGNET_KIND, *COMPARE_MAGNET_KINDS)
    invalid = [kind for kind in requested_kinds if kind not in MAGNETS]
    if invalid:
        raise ValueError(f"Unknown magnet kind(s): {invalid}. Choose from {list(MAGNETS)}")

    comparison = {kind: waveform_data(kind) for kind in dict.fromkeys(COMPARE_MAGNET_KINDS)}
    displayed = waveform_data(DISPLAY_MAGNET_KIND)
    styles = {
        "wide": ("#4c78a8", "Wide magnet"),
        "round": ("#ef7d32", "Round magnet"),
        "narrow": ("#3d9872", "Narrow magnet"),
    }

    fig = plt.figure(figsize=(13, 7.6))
    layout = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1, 1],
                              left=0.06, right=0.96, top=0.92, bottom=0.20, wspace=0.30, hspace=0.35)
    ax_scene = fig.add_subplot(layout[:, 0], projection="3d")
    ax_flux = fig.add_subplot(layout[0, 1])
    ax_emf = fig.add_subplot(layout[1, 1])

    flux_markers = {}
    emf_markers = {}
    for kind, data in comparison.items():
        colour, label = styles[kind]
        degrees = data["degrees"]
        ax_flux.plot(degrees, data["fluxes"] * 1e6, color=colour, lw=2.0, label=label)
        ax_emf.plot(degrees, data["emfs"], color=colour, lw=2.0, label=label)
        (flux_markers[kind],) = ax_flux.plot([], [], "o", color=colour, ms=6)
        (emf_markers[kind],) = ax_emf.plot([], [], "o", color=colour, ms=6)

    for axis in (ax_flux, ax_emf):
        axis.axhline(0, color="0.35", lw=0.8)
        axis.set_xlim(0, 360)
        axis.set_xticks([0, 90, 180, 270, 360])
        axis.grid(alpha=0.24)
        axis.legend(frameon=False)
    ax_flux.set(xlabel="coil-normal angle (degrees)", ylabel=r"flux per turn $\Phi$ ($\mu$Wb)",
                title="3-D integrated flux: wide vs round")
    ax_emf.set(xlabel="coil-normal angle (degrees)", ylabel="induced emf (V)",
               title=rf"Compare")

    fig.legend(handles=[
        Patch(facecolor="#d95f5f", edgecolor="0.28", label="left magnet; N faces the gap"),
        Patch(facecolor="#507fca", edgecolor="0.28", label="right magnet; S faces the gap"),
        Patch(facecolor="#f1c453", edgecolor="black", label="rotating coil surface"),
    ], loc="upper center", ncol=3, frameon=False)

    text = fig.text(0.06, 0.10, "", fontsize=10.5)
    slider_axis = fig.add_axes([0.36, 0.055, 0.48, 0.030])
    angle_slider = Slider(slider_axis, "coil-normal angle (degrees)", 0, 360, valinit=0, valstep=1)

    def update(angle_degrees: float) -> None:
        angle_rad = np.deg2rad(angle_degrees)
        parts = [f"angle = {angle_degrees:5.1f}°"]
        for kind, data in comparison.items():
            current_flux = flux_per_turn(angle_rad, data["positions"], data["charges"])
            current_emf = float(np.interp(angle_degrees, data["degrees"], data["emfs"]))
            flux_markers[kind].set_data([angle_degrees], [current_flux * 1e6])
            emf_markers[kind].set_data([angle_degrees], [current_emf])
            parts.append(f"{kind}: Φ = {current_flux * 1e6:7.3f} μWb, E = {current_emf:7.3f} V")
        draw_scene(ax_scene, angle_rad, DISPLAY_MAGNET_KIND, displayed["geometry"],
                   displayed["positions"], displayed["charges"])
        text.set_text("    ".join(parts))
        fig.canvas.draw_idle()

    angle_slider.on_changed(update)
    update(0)
    plt.show()


if __name__ == "__main__":
    main()
