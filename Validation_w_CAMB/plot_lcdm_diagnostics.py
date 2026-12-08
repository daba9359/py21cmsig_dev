"""Demonstrate the public scientific plotting interface."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import py21cmsig as sig


frequencies = np.linspace(
    1.5,
    50.,
    971,
)

model = sig.LambdaCDM()

result = model.evaluate(frequencies)

output_dir = (
    Path(__file__).resolve().parent
    / "LambdaCDM_Diagnostics"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


def save_plot(ax, filename):

    ax.figure.tight_layout()

    ax.figure.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )


# ---------------------------------------------------------
# Global signal
# ---------------------------------------------------------

ax = result.plot()

save_plot(
    ax,
    "01_Global_Signal.png",
)


# ---------------------------------------------------------
# Thermal evolution
# ---------------------------------------------------------

ax = result.plot_temperatures(
    quantities=[
        "T_k",
        "T_s",
        "T_CMB",
    ],
)

save_plot(
    ax,
    "02_Thermal_Histories.png",
)


# ---------------------------------------------------------
# Thermal evolution versus redshift
# ---------------------------------------------------------

ax = result.plot_temperatures(
    x_axis="redshift",
    x_scale="log",
    quantities=[
        "T_k",
        "T_s",
        "T_CMB",
    ],
)

save_plot(
    ax,
    "03_Thermal_Histories_Redshift.png",
)


# ---------------------------------------------------------
# Individual spin coupling contributions
# ---------------------------------------------------------

ax = result.plot_couplings()

ax.axhline(
    1.,
    color="black",
    linestyle=":",
    label="Unity",
)

ax.legend()

save_plot(
    ax,
    "04_Spin_Couplings.png",
)


# ---------------------------------------------------------
# Competition between collisions and radiation
# ---------------------------------------------------------

ax = result.plot_couplings(
    quantities=[
        "x_c",
        "x_rad",
    ],
)

ax.axhline(
    1.,
    color="black",
    linestyle=":",
)

save_plot(
    ax,
    "05_Collisional_Radiative_Competition.png",
)


# ---------------------------------------------------------
# Ionization history
# ---------------------------------------------------------

ax = result.plot_ionization()

save_plot(
    ax,
    "06_Ionization_Histories.png",
)


# ---------------------------------------------------------
# Residual ionization
# ---------------------------------------------------------

ax = result.plot_ionization(
    quantities=[
        "x_e",
        "x_HII",
    ],
)

save_plot(
    ax,
    "07_Residual_Ionization.png",
)


# ---------------------------------------------------------
# Optical depth
# ---------------------------------------------------------

ax = result.plot_optical_depth()

save_plot(
    ax,
    "08_Optical_Depth.png",
)


print("\nSCIENTIFIC DIAGNOSTICS GENERATED")
print("=" * 65)

for path in sorted(output_dir.glob("*.png")):

    print(path.name)

print(f"\nSaved to: {output_dir}")

plt.show()
