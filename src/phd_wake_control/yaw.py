import matplotlib.pyplot as plt
import numpy as np

from floris import FlorisModel
from floris.flow_visualization import visualize_cut_plane

from phd_wake_control import TWO_TURBINE_INPUT_FILE

# =====================================================
# Load the FLORIS model
# =====================================================

fmodel = FlorisModel(str(TWO_TURBINE_INPUT_FILE))

# =====================================================
# Define the wind farm
# =====================================================

fmodel.set(
    layout_x=[0.0, 500.0],
    layout_y=[0.0, 0.0],
    wind_directions=[270.0],
    wind_speeds=[8.0],
    turbulence_intensities=[0.06],
    yaw_angles=np.array([[30.0, 0.0]])   # Turbine 0 yawed by 30°
)

# ===================================================== 
# Run FLORIS
# =====================================================

fmodel.run()

# =====================================================
# Get power outputs
# =====================================================

farm_power = fmodel.get_farm_power() / 1e6
turbine_power = fmodel.get_turbine_powers() / 1e6

print(f"Farm Power = {farm_power[0]:.3f} MW")
print(f"Turbine 0 = {turbine_power[0,0]:.3f} MW")
print(f"Turbine 1 = {turbine_power[0,1]:.3f} MW")

# =====================================================
# Calculate horizontal wake plane
# =====================================================

horizontal_plane = fmodel.calculate_horizontal_plane(
    height=90.0,
    x_resolution=300,
    y_resolution=150,
    x_bounds=(-250.0, 1750.0),
    y_bounds=(-250.0, 250.0)
)

# =====================================================
# Plot wake field
# =====================================================

fig, ax = plt.subplots(figsize=(12, 4))

visualize_cut_plane(
    horizontal_plane,
    ax=ax
)

# -----------------------------------------------------
# Draw turbine rotors
# -----------------------------------------------------

rotor_radius = 63

for x in [0, 500]:
    ax.plot(
        [x, x],
        [-rotor_radius, rotor_radius],
        color="black",
        linewidth=3
    )

# -----------------------------------------------------
# Label turbines
# -----------------------------------------------------

ax.text(
    0,
    rotor_radius + 15,
    "0",
    ha="center",
    fontsize=11,
    fontweight="bold"
)

ax.text(
    500,
    rotor_radius + 15,
    "1",
    ha="center",
    fontsize=11,
    fontweight="bold"
)

# -----------------------------------------------------
# Wind condition label
# -----------------------------------------------------

ax.text(
    0.05,
    0.15,
    "270° | 8.0 m/s | Yaw = 30°",
    transform=ax.transAxes,
    fontsize=10,
    color="white",
    bbox=dict(
        facecolor="black",
        alpha=0.75,
        edgecolor="none",
        boxstyle="round"
    )
)

# -----------------------------------------------------
# Titles and axis labels
# -----------------------------------------------------

ax.set_title(
    f"Total Farm Power = {farm_power[0]:.2f} MW",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Distance (m)", fontsize=12)
ax.set_ylabel("Distance (m)", fontsize=12)

# -----------------------------------------------------
# Figure caption
# -----------------------------------------------------

caption = (
    f"(b) Yaw control (30° upstream yaw). Turbine 0 produces "
    f"{turbine_power[0,0]:.2f} MW and turbine 1 produces "
    f"{turbine_power[0,1]:.2f} MW. The upstream turbine is intentionally "
    f"yawed to deflect its wake away from the downstream turbine, improving "
    f"the overall farm power."
)

fig.text(
    0.5,
    0.01,
    caption,
    ha="center",
    fontsize=11
)

plt.tight_layout(rect=[0, 0.05, 1, 1])

plt.show()