# Scalable Wind Farm Wake Control with LLM Assistance

This project investigates wind farm wake control using FLORIS and Python.

The work currently begins with a two-turbine wind farm, allowing the basic wake interaction and yaw-control behaviour to be tested clearly. The number of turbines will be increased incrementally as the project develops.

The long-term aim is to investigate whether a Large Language Model (LLM) can interpret wind farm conditions and provide useful control guidance. Reinforcement learning is not included at the current stage.

## Project Objectives

The main objectives of this project are to:

- Simulate wake interactions between wind turbines
- Evaluate the effect of turbine yaw angles on farm power
- Compare baseline and yaw-controlled performance
- Increase the number of turbines incrementally
- Test different wind speeds and wind directions
- Introduce an LLM-based guidance layer
- Assess whether LLM recommendations can support wind farm control
- Develop a foundation for future multi-agent and reinforcement learning research

## Current Stage

The current model uses two turbines positioned in a row.

For the initial test case:

- Wind direction is fixed at 270 degrees
- Turbine 0 is the upstream turbine
- Turbine 1 is the downstream turbine
- The upstream turbine yaw angle is varied
- Farm power is calculated for each yaw setting
- The best-performing yaw angle is identified
- Baseline and controlled farm power are compared

The two-turbine case is being used to validate the simulation and control logic before expanding to larger wind farm layouts.

## LLM Integration

The proposed LLM component will be introduced as an experimental decision-support or guidance layer.

The LLM may receive information such as:

- Wind speed
- Wind direction
- Turbine positions
- Current yaw angles
- Individual turbine power
- Total farm power
- Wake interaction information

Using this information, the LLM will interpret the overall operating conditions and generate guidance aimed at improving wind farm performance. Depending on the experimental design, this guidance may include:

Identification of turbines most affected by wake interactions
Suggested turbines for yaw adjustment
Candidate yaw angle recommendations or adjustment ranges
Explanations supporting the proposed recommendations

At this stage, the objective is not to replace existing optimisation methods, but to investigate whether an LLM can provide meaningful strategic guidance that could support future autonomous wind farm control systems.

The project currently focuses on validating the underlying concept using FLORIS simulations. Reinforcement learning and multi-agent coordination will be investigated in later stages of the research.

I also like to distinguish between inputs, reasoning, and outputs, even at this early stage.

Inputs
Wind speed
Wind direction
Turbine positions
Current yaw angles
Individual turbine power
Total farm power
Wake interaction information

↓

LLM reasoning

The LLM analyses the current operating conditions, interprets wake interactions across the farm, and identifies potential opportunities to improve overall performance through coordinated yaw control.

↓

Outputs
Turbines requiring adjustment
Suggested yaw angle(s) or adjustment ranges
Expected objective (e.g., reduce wake losses or improve farm power)
Explanation for the recommendation

## Technologies

- Python
- FLORIS
- NumPy
- Matplotlib
- YAML configuration files
- Large Language Models

## Project Structure

```text
src/
└── phd_wake_control/
    ├── __init__.py
    ├── floris_inputs/
    │   └── two_turbine.yaml
    ├── main.py
    ├── plot.py
    ├── test.py
    └── yaw.py
pyproject.toml
README.md
.gitignore
```

## Installation

The project is an installable Python package (Python 3.12 or newer):

```bash
pip install -e .
```

Or, with uv:

```bash
uv sync
```

## Running

The scripts resolve `floris_inputs/two_turbine.yaml` relative to the installed
package, so they can be run from any working directory:

```bash
python -m phd_wake_control.main
python -m phd_wake_control.yaw
python -m phd_wake_control.plot
```
