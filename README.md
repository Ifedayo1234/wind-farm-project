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
- Reflex (the web interface)
- YAML configuration files
- Large Language Models

## Project Structure

The repository contains two packages. `phd_wake_control` holds the original standalone scripts and is kept unchanged as the reference implementation. `agentic_wind_farm` is the layered rewrite that the LLM guidance layer is built on.

```text
src/
├── phd_wake_control/          # original scripts, unchanged
│   ├── floris_inputs/
│   │   └── two_turbine.yaml
│   ├── main.py
│   ├── plot.py
│   ├── test.py
│   └── yaw.py
└── agentic_wind_farm/
    ├── domain/                # pure models, yaw limits, port definitions
    │   ├── models.py
    │   ├── ports.py
    │   └── constraints.py
    ├── application/           # orchestration built only on the domain
    │   ├── observation.py
    │   ├── sweep_optimiser.py
    │   ├── serial_refine.py   # near-optimal search that scales past 3 turbines
    │   ├── selection.py       # which of two equally good settings to prefer
    │   └── evaluation.py
    ├── infrastructure/        # adapters onto FLORIS, Groq, the environment
    │   ├── config.py
    │   ├── floris_simulator.py
    │   ├── analytic_simulator.py   # fast stand-in for FLORIS, drives the UI
    │   ├── groq_advisor.py
    │   └── stub_advisor.py         # stand-in for the LLM, no key needed
    ├── interface/             # command line, plotting and the web app
    │   ├── cli.py
    │   ├── visualisation.py
    │   └── web/               # the Wake Control Workbench (Reflex)
    │       ├── app.py         # routes and the stylesheet
    │       ├── state.py       # one root state, nine panel substates
    │       ├── engine.py      # the simulator the interface runs against
    │       ├── search.py      # chunked exhaustive search
    │       ├── sweep.py       # solving a range of conditions
    │       ├── geometry.py    # data to SVG coordinates
    │       ├── wake_canvas.jsx / wake_model.js   # client-side canvas
    │       ├── components/
    │       └── pages/
    └── config/
        └── gch.yaml
assets/wcw.css                 # the design's tokens, light and dark
rxconfig.py
tests/
pyproject.toml
README.md
.gitignore
```

### Architecture

Dependencies point inward only: `interface` depends on `application`, which depends on `domain`. `infrastructure` implements the protocols declared in `domain/ports.py`, and concrete adapters are constructed in one place only, `interface/cli.py`.

Nothing in `domain` or `application` imports FLORIS, the Groq client or the environment, so the control logic can be tested without a solver, an API key or a network connection.

`interface/__init__.py` and `infrastructure/__init__.py` resolve their names lazily, through a module-level `__getattr__`. Importing them eagerly cost 1.3 seconds because it pulled in FLORIS, pydantic-ai and matplotlib; the web app re-imports its app module on every hot reload and needs none of them. Attribute access behaves exactly as before -- `from agentic_wind_farm.infrastructure import Settings` still works -- but only the submodule that owns the name is loaded.

Two protocols carry the design:

- **`WakeSimulator`** evaluates a *batch* of yaw configurations. FLORIS vectorises across operating conditions, so solving a 61-angle sweep in one call is bit-identical to looping and roughly 35 times faster. A one-at-a-time interface would forfeit that.
- **`YawAdvisor`** proposes a yaw configuration for an observed farm state. Both the exhaustive sweep and the LLM implement it, which is what makes them directly comparable. Every recommendation is simulated before any gain is reported, so an advisor cannot claim an improvement it did not achieve.

### The LLM advisor

The Groq adapter is a [Pydantic AI](https://ai.pydantic.dev/) `Agent` whose `output_type` is the `YawProposal` model. The schema the model must satisfy is derived from that class and enforced by the framework, so the JSON contract lives in one typed place rather than as prose in the prompt.

An output validator checks the two things a schema cannot express: that the number of angles matches the farm, and that every angle lies within the structural yaw limit. A failure raises `ModelRetry`, which hands the model a specific correction and asks again.

An inadmissible angle is deliberately *not* clamped. Silently folding an 85° proposal down to the 30° limit would turn a nonsense recommendation into the optimal one and inflate the advisor's score, which would defeat the purpose of measuring it. If the model cannot produce an admissible answer within its retry budget, the run fails instead.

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

| Variable       | Purpose                                          | Where to obtain it                                       |
| -------------- | ------------------------------------------------ | -------------------------------------------------------- |
| `GROQ_API_KEY` | Authenticates requests to the Groq inference API | [console.groq.com/keys](https://console.groq.com/keys)   |
| `GROQ_MODEL`   | Which Groq-hosted model advises on yaw settings  | [console.groq.com/docs/models](https://console.groq.com/docs/models) |

`.env` is listed in `.gitignore` and is never committed. Keep
your own local copy. When a new variable is introduced, add it to `.env_sample`
with a placeholder value and commit that file.

The file is read by pydantic-settings, so no separate loading step is needed. Real environment variables take precedence over `.env`, which lets CI or a shell export override a local file.

## Running

### The `awf` command

`agentic_wind_farm` installs a command line entry point. Every subcommand accepts `--wind-speed`, `--wind-direction`, `--ti`, `--layout-x`, `--layout-y` and the yaw limits `--min-yaw` / `--max-yaw` / `--yaw-step`.

```bash
awf observe                      # farm state with every rotor aligned
awf sweep                        # best yaw setting by exhaustive search
awf advise                       # ask the LLM for a recommendation
awf compare                      # score the LLM against the search
awf visualise --save wake.png    # plot the wake field
```

Only `advise` and `compare` need a `GROQ_API_KEY`; everything else runs offline.

`--adjustable` restricts which turbines are allowed to yaw. The search is exponential in that count, so at the default one-degree resolution one turbine is 61 candidates, two are about 3,700, and three are about 226,000. Above a ceiling the sweep refuses to start rather than running indefinitely, which is the gap the LLM layer exists to explore.

For the two-turbine case at 8 m/s, `awf compare` reports the exhaustive optimum, the LLM's recommendation, and a scorecard giving the share of the achievable gain the LLM captured.

Note that the optimum for this case falls on the +30° yaw limit, so it is reported as sitting on a bound: the true optimum may lie beyond the admissible range.

### The Wake Control Workbench

The web interface. It answers the thing the command line cannot: what the wake
actually looks like, and how the LLM's advice compares with the best available
setting across a *range* of conditions rather than at one point.

```bash
reflex run          # then open http://localhost:3000
```

No API key is needed, and no FLORIS either. Both are stubbed:

- **`AnalyticWakeSimulator`** replaces FLORIS. A closed-form Gaussian wake model,
  calibrated so the two-turbine validation case comes out right -- 1.754 MW and
  0.355 MW at 8 m/s, a farm total of 2.109 MW, and a +30° optimum worth +3.37%.
  It runs in microseconds where FLORIS takes about a second, which is what makes a
  61-point curve behind a slider possible. Away from that operating point it drifts
  by up to ten per cent, and `test_analytic_floris_cross_check.py` records exactly
  where the two models part company.
- **`StubYawAdvisor`** replaces Groq. It produces a *plausibly imperfect* answer --
  near-optimal, pulled back and rounded to multiples of 5° the way a model proposes
  round numbers -- and claims more than it achieved, so the panel that separates a
  claim from a measurement has something real to separate. Its failure modes are
  selectable from a scaffolding row, because a live model will not produce them on
  demand.

Both sit behind the `WakeSimulator` and `YawAdvisor` protocols, so swapping in the
real thing is a line in `interface/web/engine.py`.

Two screens. **Workbench** is one operating point: place and drag turbines on a live
wake field, set the wind, run either search, ask the advisor, and read the scorecard.
**Sweep** holds the layout and walks one condition across its range, so advisor
performance becomes a curve rather than an anecdote.

The canvas is a wrapped local JSX component rather than Python, because placing and
dragging a turbine is a per-frame interaction and a websocket round trip inside a
drag loop is not one. It paints and handles pointers locally and reports to Python on
release. It carries its own copy of the wake model to shade the field, which is kept
honest by a parity test that runs both halves over 1,176 inputs and requires them to
agree to 1e-9 -- and bounded by a rule: no number the user reads is computed in the
browser.

### The original scripts

`phd_wake_control` is unchanged and still runs directly. It resolves `floris_inputs/two_turbine.yaml` relative to the installed package, so it works from any working directory:

```bash
python -m phd_wake_control.main
python -m phd_wake_control.yaw
python -m phd_wake_control.plot
```

`main.py` prompts for a wind speed and a turbulence intensity, then reports the baseline and yaw-optimised farm power.

## Tests

```bash
uv run pytest              # everything
uv run pytest -m "not slow"  # skip the tests that run the FLORIS solver
```

The domain and application layers are tested against an analytic fake simulator, and the LLM advisor against Pydantic AI's `FunctionModel`, so the bulk of the suite needs neither FLORIS, nor an API key, nor a network connection. The tests marked `slow` run the real solver and pin the reference figures for the two-turbine case.

The web interface follows the same rule: no component does arithmetic, so everything worth checking sits in a state var or a pure function and is tested without a browser. Two files are worth knowing about.

`test_analytic_floris_cross_check.py` records how far the fast stand-in can be trusted -- exact at the calibration point, and up to ten per cent out away from it. It also pins the *direction* of wake deflection against FLORIS on an off-axis layout. That test exists because the design prototype had the sign inverted, and the two-turbine reference case cannot see it: with the downstream rotor dead in line the deficit is even in yaw, so ±30° tie exactly.

`test_wake_model_parity.py` runs the browser's copy of the wake model through `node` over 1,176 inputs and requires it to match the Python one to 1e-9. Skipped when `node` is unavailable.

What genuinely needs a browser -- drag, the colour-mode swap, background progress and cancellation -- is not tested and is listed as such rather than pretended about.
