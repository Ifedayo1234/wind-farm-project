#this is a test script to demonstrate the use of floris on two turbines 

from floris import FlorisModel

from phd_wake_control import TWO_TURBINE_INPUT_FILE

fmodel = FlorisModel(str(TWO_TURBINE_INPUT_FILE))

fmodel.set(
    layout_x=[0.0, 500.0],
    layout_y=[0.0, 0.0],
    wind_directions=[270.0],
    wind_speeds=[8.0],
    turbulence_intensities=[0.06],
    yaw_angles=[[25.0, 0.0]]

)

fmodel.run()

print("Farm power with yaw:")
print(fmodel.get_farm_power())

print("Turbine powers with yaw:")
print(fmodel.get_turbine_powers())