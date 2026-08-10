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

## Setup

The project is an installable Python package and requires Python 3.12 or newer.
Dependencies are managed with [uv](https://docs.astral.sh/uv/).

### 1. Install uv

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

macOS with Homebrew:

```bash
brew install uv
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart the terminal afterwards, then confirm the installation:

```bash
uv --version
```

### 2. Clone the repository

```bash
git clone https://github.com/Ifedayo1234/wind-farm-project.git
cd wind-farm-project
```

### 3. Create the environment and install the dependencies

```bash
uv sync
```

This single command downloads Python 3.12 if it is not already available,
creates a `.venv/` directory in the project root, installs FLORIS, NumPy and
Matplotlib, and installs `phd_wake_control` itself in editable mode. It also
writes a `uv.lock` file so the exact dependency versions can be reproduced.

### 4. Activate the virtual environment

macOS and Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Deactivate it again with `deactivate`.

Activation is optional if commands are prefixed with `uv run`, which uses the
project environment automatically:

```bash
uv run python -m phd_wake_control.main
```

### 5. Configure the environment variables

The repository contains a committed template, `.env_sample`, which lists every
environment variable the project expects. It holds placeholder values only and
must never contain a real credential.

Copy it to `.env` and fill in the production values:

```bash
cp .env_sample .env
```

Then open `.env` and replace each placeholder with the real value:

| Variable       | Purpose                                          | Where to obtain it                                     |
| -------------- | ------------------------------------------------ | ------------------------------------------------------ |
| `GROQ_API_KEY` | Authenticates requests to the Groq inference API | [console.groq.com/keys](https://console.groq.com/keys) |

`.env` is listed in `.gitignore` and is never committed. Keep
your own local copy. When a new variable is introduced, add it to `.env_sample`
with a placeholder value and commit that file.

## Running

The scripts resolve `floris_inputs/two_turbine.yaml` relative to the installed
package, so they can be run from any working directory once the environment is
active:

```bash
python -m phd_wake_control.main
python -m phd_wake_control.yaw
python -m phd_wake_control.plot
```

`main.py` prompts for a wind speed and a turbulence intensity, then reports the
baseline and yaw-optimised farm power.
