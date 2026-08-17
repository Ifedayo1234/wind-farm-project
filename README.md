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
    │   ├── groq_advisor.py         # the live advisor, behind the workbench panel
    │   └── stub_advisor.py         # stand-in for the LLM, no key needed
    ├── interface/             # command line, plotting and the web app
    │   ├── cli.py
    │   ├── visualisation.py
    │   └── web/               # the Wake Control Workbench (Reflex)
    │       ├── app.py         # routes and the stylesheet
    │       ├── state.py       # one root state, eight panel substates
    │       ├── engine.py      # the simulator and advisor the interface runs against
    │       ├── search.py      # chunked exhaustive search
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

A correction is otherwise invisible -- it happens inside the agent's own loop, and the caller only ever sees the answer that finally passed. So the validator takes an optional `on_retry` callback and announces the rejection before raising, which is how the workbench can show *correcting* as a stage while it is still happening rather than as a badge after the fact.

The proposal also carries the model's `expected_gain_percent`: its own estimate of what its advice is worth. It is asked for, never required, and never substituted for a measurement. The interface prints it beside the simulated figure and says which is which -- on a two-turbine farm at 8 m/s the model has claimed +15.0% for a setting the wake model measures at +1.48%, and that gap is the point.

### Observing the advisor

The wake model is deterministic and its numbers are reproducible from the inputs. The advisor is neither: what it was asked, what it proposed, how long the round trip took, what it cost in tokens, and how often the output validator sent it back are facts that exist only at run time. Pydantic AI emits them as OpenTelemetry spans, and `infrastructure/telemetry.py` points those at [Logfire](https://logfire.pydantic.dev).

Set `LOGFIRE_TOKEN` and every advisor call is traced. Without it the instrumentation is inert -- `send_to_logfire="if-token-present"` -- so nothing about the CLI or the workbench depends on having an account. `LOGFIRE_CONSOLE=true` prints the same traces to the terminal, which is the one way to read one without signing up:

```
16:32:27.859 agent run
16:32:27.860   chat openai/gpt-oss-120b
16:32:27.867   chat openai/gpt-oss-120b
```

Two `chat` spans under one `agent run` is a correction: the first proposal failed the output validator and the model was asked again. That is the retry the workbench surfaces as its *correcting* stage, and in a trace it is visible after the fact, with both attempts recorded.

Instrumentation is switched on by the entry points only -- `interface.cli.main` and the Reflex `app` module. No test imports either, so a scripted `FunctionModel` run never emits a span and the suite cannot fill a dashboard with fixtures. `test_telemetry.py` asserts that boundary directly.

## Setup

Start to finish on a clean machine: about ten minutes, most of it waiting for
downloads. The only account you need is Groq, and only for the LLM advisor --
the wake model, the searches, the workbench and the whole test suite run offline
with no credentials at all.

### What must already be on the machine

| Tool | Why | Check |
| ---- | --- | ----- |
| `git` | cloning the repository | `git --version` |
| [`uv`](https://docs.astral.sh/uv/) | Python, the virtual environment, and every dependency | `uv --version` |

That is the whole list. In particular:

- **You do not need to install Python.** `uv` downloads 3.12 if the machine has
  no suitable interpreter. The project requires 3.12 or newer.
- **You do not need to install Node, npm or bun yourself.** Reflex compiles the
  frontend with its own copy of bun, which it fetches on first run into
  `~/Library/Application Support/reflex/` (macOS) or `~/.local/share/reflex/`
  (Linux). If Reflex does fall back to a system Node on your platform it wants
  22.12 or newer, but on a normal macOS or Linux machine bun handles it and no
  JavaScript toolchain of your own is involved.
- **You do not need to install FLORIS separately.** It is an ordinary Python
  dependency and the wake-model configuration it solves against, `gch.yaml`,
  ships inside the package.

Allow roughly 2 GB of disk for the virtual environment and the bun toolchain.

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

Restart the terminal afterwards, then confirm:

```bash
uv --version
```

### 2. Clone the repository

```bash
git clone https://github.com/Ifedayo1234/wind-farm-project.git
cd wind-farm-project
```

### 3. Install the dependencies

```bash
uv sync
```

This downloads Python 3.12 if it is not already available, creates `.venv/` in
the project root, installs every dependency at the exact version recorded in
`uv.lock` -- FLORIS, NumPy, Matplotlib, Reflex, Pydantic AI and Logfire -- and
installs the project's own two packages, `agentic_wind_farm` and
`phd_wake_control`, in editable mode.

Use `uv sync --locked` in CI, which fails rather than silently updating the lock
file.

### 4. Activate the environment (optional)

macOS and Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Deactivate with `deactivate`. Activation is optional: prefixing a command with
`uv run` uses the project environment automatically, and every example in this
README works either way.

### 5. Check that it works, before any credentials

Everything here runs offline. If these pass, the install is sound and anything
that fails later is a credential or a network problem, not a broken environment.

```bash
uv run pytest -q          # the full suite: no API key, no network, no FLORIS solver
uv run awf observe        # the two-turbine farm with every rotor aligned
```

`awf observe` should report a farm total of **2.109 MW** with turbine 1 losing
79.8% of its power to turbine 0's wake. That number is the project's validation
case; if it appears, FLORIS is installed and solving correctly.

### 6. Set up the Groq console and key

Groq hosts the model that plays the advisor. Required for the workbench's
advisor panel, `awf advise` and `awf compare`; nothing else.

1. Sign up at **[console.groq.com](https://console.groq.com)**. A free tier is
   enough for this project -- one advisor call is a few thousand tokens.
2. Go to **[console.groq.com/keys](https://console.groq.com/keys)** and choose
   *Create API Key*. Copy it immediately: the console shows the value once. Keys
   begin `gsk_`.
3. Pick a model from
   **[console.groq.com/docs/models](https://console.groq.com/docs/models)** if
   you want something other than the default `openai/gpt-oss-120b`. It must be a
   model that supports tool calling — the advisor's answer is a structured
   object, not prose, and a model without tool support will fail every attempt.
4. Check your account's rate limits under *Settings → Limits* in the console.
   They are per-minute and they matter if you script many calls in a row.

Then create your `.env`:

```bash
cp .env_sample .env
```

Open `.env` and paste the key in:

```ini
GROQ_API_KEY=gsk_your_real_key_here
```

Verify it end to end:

```bash
uv run awf advise
```

You should get a recommendation, its simulated gain, and the model's own
reasoning. `Missing credentials` (exit code 3) means the key is not being read;
`LLM advisor failed` (exit code 4) means it was read and Groq rejected it.

### 7. Set up the Logfire console (optional)

Logfire is Pydantic's OpenTelemetry backend, and it is where an advisor call
becomes inspectable: the exact prompt, the proposal, the token cost, the round
trip, and any output-validator retry. Skip this section entirely if you do not
want it — with no token the instrumentation is inert and nothing else changes.

**Without an account.** Set one variable and traces print to the terminal:

```ini
LOGFIRE_CONSOLE=true
```

```
16:32:27.859 agent run
16:32:27.860   chat openai/gpt-oss-120b
16:32:27.867   chat openai/gpt-oss-120b
```

Two `chat` spans under one `agent run` is a correction: the first proposal
failed the output validator and the model was asked again.

**With an account**, for history, search and token accounting:

1. Sign up at **[logfire.pydantic.dev](https://logfire.pydantic.dev)**. Note
   which **region** you land in — US or EU. It is baked into the token, so an EU
   token starts `pylf_v1_eu_` and a US one `pylf_v1_us_`.
2. Authenticate this machine, then create a project:

   ```bash
   uv run logfire auth                    # opens a browser
   uv run logfire projects new wind-farm  # or: uv run logfire projects use <existing>
   ```

   `--region` is a *global* flag and goes before the subcommand, not after it —
   `uv run logfire --region eu auth`. It defaults to US, so pass it if you signed
   up in the EU.

   `uv run logfire whoami` confirms who you are and which project is current.
3. Take a **write token** from the console: your project → *Settings* → *Write
   tokens* → *Create write token*. Copy it once.
4. Put it in `.env`:

   ```ini
   LOGFIRE_TOKEN=pylf_v1_eu_your_real_token_here
   LOGFIRE_ENVIRONMENT=development
   ```

Verify by making one real call and watching it arrive:

```bash
uv run awf advise
```

Logfire prints the project URL on startup when a token is found. Open it and the
run appears as an `agent run` span with the prompt and the proposal attached.

`logfire auth` writes machine credentials to `~/.logfire`, and creating a project
from inside the repository can leave a `.logfire/` directory here. Both hold
tokens; the repository one is git-ignored.

### 8. Run the workbench

```bash
uv run reflex init     # first time only: fetches bun and scaffolds .web/
uv run reflex run      # then open http://localhost:3000
```

The first run takes a few minutes while bun is downloaded and the frontend is
compiled; later runs start in seconds. `.web/` is generated output and is
git-ignored — never edit it.

The frontend serves on port **3000** and the state backend on **8000**, both
pinned in `rxconfig.py` so the URL is the same every time.

### Every environment variable

All of them are optional except `GROQ_API_KEY`, and all are documented with
their defaults in `.env_sample`. They are read by pydantic-settings, so no
separate loading step is needed, and a real environment variable always beats
the file.

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `GROQ_API_KEY` | *(none)* | Authenticates the advisor. Without it the advisor panel says so and the rest of the app works. [console.groq.com/keys](https://console.groq.com/keys) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Which Groq-hosted model advises. Must support tool calling. |
| `GROQ_TEMPERATURE` | `0.0` | Zero so a control recommendation is reproducible. |
| `GROQ_TIMEOUT_S` | `30.0` | Seconds to wait for one completion. |
| `GROQ_MAX_RETRIES` | `1` | Extra attempts after the output validator rejects an answer. |
| `LOGFIRE_TOKEN` | *(none)* | Write token. Absent, tracing is inert. |
| `LOGFIRE_ENVIRONMENT` | `development` | Tags traces so a laptop's runs filter apart from a server's. |
| `LOGFIRE_CONSOLE` | `false` | Print traces to the terminal; needs no account. |
| `FLORIS_CONFIG` | packaged `gch.yaml` | The FLORIS setup the CLI solves against. |

`.env` is git-ignored and must never be committed. When you introduce a new
variable, add it to `.env_sample` with a placeholder and commit *that*.

### What talks to the internet

Worth knowing before running this on a metered connection or behind a proxy:

| When | Where to | Avoidable? |
| ---- | -------- | ---------- |
| `uv sync` | PyPI | No, once per lockfile change |
| First `reflex init` / `reflex run` | bun's release host | No, once per machine |
| Advisor calls | Groq API | Yes — every other feature is offline |
| Advisor calls, if `LOGFIRE_TOKEN` is set | Logfire | Yes — unset the token |
| `uv run pytest` | nothing | The suite never reaches the network, by design |

### Troubleshooting

**`Missing credentials: GROQ_API_KEY is not set` (exit code 3).** The key is not
reaching the process. Check that `.env` is in the repository root, that the line
is `GROQ_API_KEY=gsk_...` with no quotes or trailing spaces, and that no empty
`GROQ_API_KEY=` is exported in your shell — a real environment variable
overrides the file, including an empty one.

**`LLM advisor failed` (exit code 4).** The key was read and the call failed:
an invalid key, a model name your account cannot reach, a rate limit, or a model
that does not support tool calling. Set `LOGFIRE_CONSOLE=true` and run again to
see the failing request.

**`Search too large` (exit code 2).** The exhaustive search was asked for more
candidates than its ceiling allows. Widen `--yaw-step` or restrict
`--adjustable` to fewer turbines. Note that argparse also exits 2 on a usage
error, so if you are branching on exit codes in a script, read stderr too: a
mistyped subcommand and an oversized search are not distinguishable by code
alone.

**The advisor panel says the advisor is unavailable.** The app decides once at
startup whether a key exists, so a `.env` edited while the server is running has
no effect. Restart it.

**Port 3000 or 8000 already in use.** In dev mode Reflex moves to the next free
port and prints the URL it actually used; read the startup output rather than
assuming 3000.

**`reflex run` fails on first use.** Usually the bun download. Delete
`~/Library/Application Support/reflex/` (macOS) or `~/.local/share/reflex/`
(Linux) and run `uv run reflex init` again.

**`awf visualise` opens no window.** Matplotlib needs a display. Use
`--save wake.png` to write the figure to a file instead, which is also what you
want over SSH.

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

![The Wake Control Workbench: a 4×4 farm with wake plumes on the layout canvas, the conditions and search-budget rails on the left, and the farm summary, reference optimum and LLM advisor cards on the right](console.png)

```bash
uv run reflex run     # then open http://localhost:3000
```

Everything is live. There is no *apply* or *recalculate*: move a slider and the
canvas, the curve, the summary and the table all follow in the same frame.

The screen is one operating point, in three columns. The left rail is what you
set, the centre is what happens, the right rail is what to compare it against.

#### Header

Identity on the left, and on the right a running readout of the conditions every
number below is conditional on -- `8.0 m/s · 270.0° · TI 0.060 · 16 turbines`. A
figure read off the table without knowing the wind that produced it is not a
result, which is why it follows you down the page. `THEME` toggles light and
dark.

#### Left rail: what you set

**Conditions.** The atmosphere. *Wind speed* is annotated with the turbine's own
envelope -- cut-in 3, rated 11.4, cut-out 25 m/s -- because steering stops paying
above rated, where the machines already make everything they can. *Wind
direction* is degrees the wind blows **from**, with a compass dial, a plain
restatement (*"Wind from the west, blowing east"*) and −5/+5 buttons for stepping
through a sweep by hand. *Turbulence intensity* is a fraction of mean wind speed,
not a percentage, and the label says so because that is the easy mistake.

**Selected turbine.** Whichever machine is selected on the canvas. Its position
in rotor diameters, a yaw slider bounded by the ±30° structural limit, and its
three numbers: *power*, *clean air* (what it would make with no wake on it) and
*wake loss* (the gap between them). `Reset to aligned` returns it to 0°, `Delete`
removes it. With the canvas in view the arrow keys nudge the selected turbine's
yaw by 0.5°, or 5° with shift -- so you can walk a turbine through its range and
watch the farm total respond.

**Search budget.** What an exhaustive search would cost *before* you start one.
The candidate count is `angles ^ adjustable turbines`, so it explodes: at a 5°
step, three adjustable turbines is 2,197 candidates and four is 28,561. The chip
reads **feasible** or refuses, and the *yaw step* slider is the lever that makes
an intractable search tractable. *Adjustable turbines* picks which machines are
allowed to move -- both here and for the advisor -- with `All` and `None` for the
common cases.

#### Centre: what happens

**Layout canvas.** The farm from above, wind flowing left to right, distances in
rotor diameters. The blue plumes are the wake deficit field, shaded 0–95%, drawn
client-side so dragging a turbine is a per-frame interaction rather than a
network round trip. Click to select, drag to move, click empty space to place a
new machine. `Add turbine` appends one. The presets `Row`, `3×3` and `4×4` load
standard layouts — the grids deliberately staggered, since a perfectly aligned
grid is the one layout where steering has almost nothing to work with — and
`Reference` loads the two-turbine validation case *and* its operating point, 8.0
m/s from 270° at TI 0.06, which is the state every figure quoted in this README
was measured at. `per-turbine labels` toggles the power and wake-loss annotation
under each rotor. Sixteen turbines is the ceiling — beyond it the labels collide.

Read the screenshot's front row and the whole point of the exercise is visible.
T0 stands in clean air and makes 1.754 MW. Behind it, at five-diameter intervals,
T1 makes 0.493 MW, T2 makes 0.400 MW and T3 makes 0.370 MW — each sitting in the
accumulated wake of everything upstream, the last of them down 78.9%. The farm
summary's 57.0% wake loss is that pattern totalled over all sixteen machines.

**Power vs yaw.** Total farm power as the *selected* turbine sweeps its full
admissible range, 61 points, recomputed whenever anything changes. The dashed
line is the current farm total, the hollow marker is where the turbine is now,
and the filled marker is the best setting found along this one axis. It answers
"is this turbine worth yawing at all, and which way?" at a glance — and a curve
whose optimum sits hard against +30°, as here, is telling you the limit is
binding and the true optimum may lie outside what the machine can do.

Note this is a *one-turbine* slice. It holds every other rotor fixed, so it is a
guide rather than the answer; the answer is the reference optimum.

**Per-turbine results.** Below the fold, spanning both columns: one row per
machine — turbine, x and y in diameters, yaw, power, clean air, wake loss, and Δ
against the aligned baseline. Most columns sort, and clicking a row selects that
turbine. This is where a farm-level number becomes attributable to a particular
machine.

#### Right rail: what to compare against

**Farm summary.** The headline total, and immediately under it the only framing
that makes it meaningful: the change against the *aligned baseline* — the same
farm with every rotor facing the wind. `+0.00% unchanged` is the honest reading
of a farm nobody has steered yet. Below, *farm wake loss* against a clean-air
total, and the **most waked** bars: the machines currently paying for their
neighbours, worst first, each clickable to select it. That list is where to start
— the turbine to yaw is usually the one *upstream* of whatever tops it.

**Reference optimum.** The best setting actually achievable, and the yardstick
everything else is scored against. Two methods, and the card names the trade:
*exhaustive* is exact and dies past three adjustable turbines because it
evaluates every candidate; *serial refine* is near-optimal and scales, walking
one turbine at a time. Which one produced a result matters — capturing 90% of a
near-optimal reference is a weaker claim than 90% of the exact optimum — so the
scorecard labels whichever was used. The run streams its progress and can be
cancelled, and its answer can be applied to the farm.

**LLM advisor.** The panel the project exists for. It names the model that will
answer, and `Ask the advisor` sends it the farm state as prose — the same
observation you can read from the CLI — and asks for a yaw angle per turbine.

What comes back is shown in four parts, and the separation is the point:

- the **recommended angles**, and the farm power and gain the *wake model*
  measures when those angles are simulated;
- the **objective and rationale** the model wrote, in its own words;
- the model's **own estimate** of the gain, labelled *not measured* and printed
  beside the measured figure so the two can never be confused. On a two-turbine
  farm the model has claimed +15.0% for a setting worth +1.48%;
- a **scorecard**: what share of the reference optimum's available gain the
  advisor captured, its largest angle error, and whether it beat the baseline at
  all. Run the reference optimum first, or there is nothing to score against.

The wait is a real round trip. If the model proposes an inadmissible angle the
panel shows a *correcting* stage — that is the output validator rejecting the
answer and asking again, not a progress animation. Failures say so and leave the
previous result untouched rather than inventing a replacement. With no
`GROQ_API_KEY` the panel says that plainly and offers nothing to press; every
other part of the console still works.

**Run history.** A browser tab is not a lab notebook. `Keep run` freezes the
whole operating point — layout, conditions, which advisor answered, and its
scorecard — so runs stay comparable across conditions, and clicking one restores
it. `CSV` exports the lot for whatever comes after this console.

#### How it is put together

The workbench advisor is the **live model**. Set `GROQ_API_KEY` and the panel asks
Groq: the wait you see is the round trip, the *correcting* stage is a real
`ModelRetry` from the output validator, and the model's own estimate of its gain is
a field it filled in rather than a number the interface invented. Without a key the
panel says so and offers nothing to press -- everything else in the workbench works
regardless. Nothing falls back to a stand-in behind a real model's name.

FLORIS is still stubbed:

- **`AnalyticWakeSimulator`** replaces FLORIS. A closed-form Gaussian wake model,
  calibrated so the two-turbine validation case comes out right -- 1.754 MW and
  0.355 MW at 8 m/s, a farm total of 2.109 MW, and a +30° optimum worth +3.37%.
  It runs in microseconds where FLORIS takes about a second, which is what makes a
  61-point curve behind a slider possible. Away from that operating point it drifts
  by up to ten per cent, and `test_analytic_floris_cross_check.py` records exactly
  where the two models part company.
- **`StubYawAdvisor`** is no longer wired to any panel. It stays in the
  infrastructure layer as a keyless stand-in -- a *plausibly imperfect* answer that
  is near-optimal, pulled back and rounded to multiples of 5°, and claims more than
  it achieved.

It sits behind the `WakeSimulator` protocol, so the simulator swap is still a line
in `interface/web/engine.py` -- which is also where the advisor is built, and the
single place that decides whether there is one at all.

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
