import matplotlib.pyplot as plt
import numpy as np

from floris import FlorisModel
from floris.flow_visualization import visualize_cut_plane

from phd_wake_control import TWO_TURBINE_INPUT_FILE


# =====================================================
# Fixed model settings
# =====================================================

FLORIS_INPUT_FILE = str(TWO_TURBINE_INPUT_FILE)

LAYOUT_X = [0.0, 500.0]
LAYOUT_Y = [0.0, 0.0]

# Wind direction is fixed at 270°.
# The wind comes from the west and travels towards the east.
WIND_DIRECTION = 270.0

# For this layout and wind direction:
# Turbine 0 is upstream and Turbine 1 is downstream.
UPSTREAM_TURBINE = 0
DOWNSTREAM_TURBINE = 1

MIN_YAW_ANGLE = -30.0
MAX_YAW_ANGLE = 30.0
YAW_STEP = 1.0

ROTOR_RADIUS = 63.0
HUB_HEIGHT = 90.0

X_BOUNDS = (-250.0, 1750.0)
Y_BOUNDS = (-250.0, 250.0)


# =====================================================
# Function for validated user input
# =====================================================

def get_float_input(message, minimum=None, maximum=None):
    """
    Ask the user to enter a numerical value and ensure
    that it falls within the permitted range.
    """

    while True:
        try:
            value = float(input(message))

            if minimum is not None and value < minimum:
                print(
                    f"Enter a value greater than or equal to {minimum}."
                )
                continue

            if maximum is not None and value > maximum:
                print(
                    f"Enter a value less than or equal to {maximum}."
                )
                continue

            return value

        except ValueError:
            print("Enter a valid numerical value.")


# =====================================================
# Ask the user to enter the operating conditions
# =====================================================

print("\nEnter the wind-farm operating conditions")
print("-----------------------------------------")
print("Wind direction is fixed at 270°.")

WIND_SPEED = get_float_input(
    "Wind speed (m/s): ",
    minimum=0.0
)

TURBULENCE_INTENSITY = get_float_input(
    "Turbulence intensity, for example 0.06: ",
    minimum=0.0,
    maximum=1.0
)


# =====================================================
# Load the FLORIS model
# =====================================================

fmodel = FlorisModel(FLORIS_INPUT_FILE)

number_of_turbines = len(LAYOUT_X)

if number_of_turbines != 2:
    raise ValueError(
        "This demonstration is designed for exactly two turbines."
    )


# =====================================================
# Define the layout and atmospheric conditions
# =====================================================

zero_yaw_angles = np.zeros(
    (1, number_of_turbines)
)

fmodel.set(
    layout_x=LAYOUT_X,
    layout_y=LAYOUT_Y,
    wind_directions=[WIND_DIRECTION],
    wind_speeds=[WIND_SPEED],
    turbulence_intensities=[TURBULENCE_INTENSITY],
    yaw_angles=zero_yaw_angles
)


# =====================================================
# Calculate the zero-yaw baseline
# =====================================================

fmodel.run()

baseline_farm_power_watts = float(
    np.asarray(
        fmodel.get_farm_power()
    ).flatten()[0]
)

baseline_turbine_power_watts = np.asarray(
    fmodel.get_turbine_powers()
)[0].copy()


# =====================================================
# Define candidate yaw angles
# =====================================================

yaw_candidates = np.arange(
    MIN_YAW_ANGLE,
    MAX_YAW_ANGLE + YAW_STEP,
    YAW_STEP
)


# =====================================================
# Search for the optimal upstream yaw angle
# =====================================================

best_yaw_angle = 0.0
best_farm_power_watts = -np.inf

yaw_search_results = []

for yaw_angle in yaw_candidates:

    # Start with both turbines at zero yaw
    yaw_angles = np.zeros(
        (1, number_of_turbines)
    )

    # Apply the candidate yaw angle only to Turbine 0
    yaw_angles[
        0,
        UPSTREAM_TURBINE
    ] = yaw_angle

    fmodel.set(
        yaw_angles=yaw_angles
    )

    fmodel.run()

    farm_power_watts = float(
        np.asarray(
            fmodel.get_farm_power()
        ).flatten()[0]
    )

    yaw_search_results.append(
        {
            "yaw_angle": yaw_angle,
            "farm_power_watts": farm_power_watts
        }
    )

    if farm_power_watts > best_farm_power_watts:
        best_farm_power_watts = farm_power_watts
        best_yaw_angle = yaw_angle


# =====================================================
# Apply the optimal yaw configuration
# =====================================================

optimal_yaw_angles = np.zeros(
    (1, number_of_turbines)
)

optimal_yaw_angles[
    0,
    UPSTREAM_TURBINE
] = best_yaw_angle

fmodel.set(
    yaw_angles=optimal_yaw_angles
)

fmodel.run()


# =====================================================
# Retrieve the optimised power outputs
# =====================================================

optimised_farm_power_watts = float(
    np.asarray(
        fmodel.get_farm_power()
    ).flatten()[0]
)

optimised_turbine_power_watts = np.asarray(
    fmodel.get_turbine_powers()
)[0].copy()


# Convert power from watts to megawatts
baseline_farm_power_mw = (
    baseline_farm_power_watts / 1e6
)

baseline_turbine_power_mw = (
    baseline_turbine_power_watts / 1e6
)

optimised_farm_power_mw = (
    optimised_farm_power_watts / 1e6
)

optimised_turbine_power_mw = (
    optimised_turbine_power_watts / 1e6
)


# =====================================================
# Calculate the improvement
# =====================================================

power_improvement_mw = (
    optimised_farm_power_mw
    - baseline_farm_power_mw
)

if baseline_farm_power_mw > 0:
    power_improvement_percent = (
        power_improvement_mw
        / baseline_farm_power_mw
    ) * 100.0
else:
    power_improvement_percent = 0.0


# =====================================================
# Print the optimisation results
# =====================================================

print(
    "\n================ YAW OPTIMISATION RESULTS ================\n"
)

print("Operating conditions:")
print(f"Wind direction       = {WIND_DIRECTION:.1f}°")
print(f"Wind speed           = {WIND_SPEED:.1f} m/s")
print(f"Turbulence intensity = {TURBULENCE_INTENSITY:.3f}")

print("\nTurbine arrangement:")
print(f"Upstream turbine     = Turbine {UPSTREAM_TURBINE}")
print(f"Downstream turbine   = Turbine {DOWNSTREAM_TURBINE}")

print("\nBaseline case:")
print("Turbine 0 yaw angle  = 0.0°")
print("Turbine 1 yaw angle  = 0.0°")
print(f"Farm power           = {baseline_farm_power_mw:.3f} MW")
print(
    f"Turbine 0 power      = "
    f"{baseline_turbine_power_mw[0]:.3f} MW"
)
print(
    f"Turbine 1 power      = "
    f"{baseline_turbine_power_mw[1]:.3f} MW"
)

print("\nOptimal yaw-control case:")
print(
    f"Turbine 0 yaw angle  = "
    f"{optimal_yaw_angles[0, 0]:.1f}°"
)
print(
    f"Turbine 1 yaw angle  = "
    f"{optimal_yaw_angles[0, 1]:.1f}°"
)
print(
    f"Farm power           = "
    f"{optimised_farm_power_mw:.3f} MW"
)
print(
    f"Turbine 0 power      = "
    f"{optimised_turbine_power_mw[0]:.3f} MW"
)
print(
    f"Turbine 1 power      = "
    f"{optimised_turbine_power_mw[1]:.3f} MW"
)

print("\nImprovement:")
print(
    f"Power increase       = "
    f"{power_improvement_mw:.3f} MW"
)
print(
    f"Percentage increase  = "
    f"{power_improvement_percent:.2f}%"
)

print(
    "\n==========================================================\n"
)


# =====================================================
# Calculate the horizontal wake plane
# =====================================================

horizontal_plane = fmodel.calculate_horizontal_plane(
    height=HUB_HEIGHT,
    x_resolution=300,
    y_resolution=150,
    x_bounds=X_BOUNDS,
    y_bounds=Y_BOUNDS
)


# =====================================================
# Plot the wake field
# =====================================================

fig, ax = plt.subplots(
    figsize=(12, 5)
)

visualize_cut_plane(
    horizontal_plane,
    ax=ax
)

# Keep the plot frame fixed and rectangular
ax.set_xlim(X_BOUNDS)
ax.set_ylim(Y_BOUNDS)


# =====================================================
# Draw the turbine rotor orientations
# =====================================================

for turbine_index, (turbine_x, turbine_y) in enumerate(
    zip(LAYOUT_X, LAYOUT_Y)
):

    turbine_yaw_angle = optimal_yaw_angles[
        0,
        turbine_index
    ]

    # At a 270° wind direction, an aligned rotor is vertical
    # on the x-y plot. Only the yawed turbine is rotated.
    rotor_angle_radians = np.radians(
        90.0 + turbine_yaw_angle
    )

    rotor_dx = (
        ROTOR_RADIUS
        * np.cos(rotor_angle_radians)
    )

    rotor_dy = (
        ROTOR_RADIUS
        * np.sin(rotor_angle_radians)
    )

    ax.plot(
        [
            turbine_x - rotor_dx,
            turbine_x + rotor_dx
        ],
        [
            turbine_y - rotor_dy,
            turbine_y + rotor_dy
        ],
        color="black",
        linewidth=4,
        zorder=10
    )


# =====================================================
# Label the turbines
# =====================================================

for turbine_index, (turbine_x, turbine_y) in enumerate(
    zip(LAYOUT_X, LAYOUT_Y)
):

    if turbine_index == UPSTREAM_TURBINE:
        position_label = "upstream"
    else:
        position_label = "downstream"

    turbine_yaw = optimal_yaw_angles[
        0,
        turbine_index
    ]

    ax.text(
        turbine_x,
        turbine_y + ROTOR_RADIUS + 25,
        (
            f"Turbine {turbine_index} "
            f"({position_label})\n"
            f"Yaw = {turbine_yaw:.1f}°"
        ),
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        zorder=11
    )


# =====================================================
# Add the operating-condition label
# =====================================================

condition_label = (
    f"Wind direction = {WIND_DIRECTION:.0f}°\n"
    f"Wind speed = {WIND_SPEED:.1f} m/s\n"
    f"Turbulence intensity = "
    f"{TURBULENCE_INTENSITY:.3f}\n"
    f"Optimal upstream yaw = "
    f"{best_yaw_angle:.1f}°"
)

ax.text(
    0.04,
    0.08,
    condition_label,
    transform=ax.transAxes,
    fontsize=9,
    color="white",
    verticalalignment="bottom",
    bbox=dict(
        facecolor="black",
        alpha=0.75,
        edgecolor="none",
        boxstyle="round"
    ),
    zorder=12
)


# =====================================================
# Add the title and axis labels
# =====================================================

ax.set_title(
    (
        "Optimal Wake-Steering Case: "
        f"Total Farm Power = "
        f"{optimised_farm_power_mw:.2f} MW"
    ),
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel(
    "Downwind distance (m)",
    fontsize=12
)

ax.set_ylabel(
    "Crosswind distance (m)",
    fontsize=12
)


# =====================================================
# Add the figure caption
# =====================================================

caption = (
    f"At a fixed wind direction of {WIND_DIRECTION:.0f}°, "
    f"Turbine 0 is the upstream turbine. The yaw-angle search "
    f"selected an optimal upstream yaw angle of "
    f"{best_yaw_angle:.1f}°. Turbine 1 remained at zero yaw. "
    f"Total farm power increased from "
    f"{baseline_farm_power_mw:.2f} MW to "
    f"{optimised_farm_power_mw:.2f} MW, representing an "
    f"improvement of {power_improvement_percent:.2f}% relative "
    f"to the zero-yaw baseline."
)

fig.text(
    0.5,
    0.01,
    caption,
    ha="center",
    va="bottom",
    fontsize=10,
    wrap=True
)

plt.tight_layout(
    rect=[0, 0.14, 1, 1]
)

plt.show()