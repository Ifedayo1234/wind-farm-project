// The analytic wake model, in JavaScript.
//
// This is a deliberate duplicate of AnalyticWakeSimulator. The canvas repaints
// the wake field while a turbine is being dragged, which means evaluating the
// deficit inside the frame loop -- so the browser needs its own copy.
//
// The duplication is bounded by an architectural rule: no number the user reads
// is computed here. Per-turbine power and loss arrive from the server as
// formatted strings, so drift in this file could only mis-shade the picture, and
// never corrupt a reported result.
//
// It is a plain .js module rather than part of the .jsx component so that the
// parity test can import it directly under node, with no bundler in the way.
// tests/interface/web/test_wake_model_parity.py runs both halves over a grid of
// inputs and requires them to agree to 1e-9.

export const D = 126.0; // NREL 5 MW rotor diameter, metres.

// ---------------------------------------------------------------------------
// Wake model. Mirrors AnalyticWakeSimulator; kept in step by a parity test that
// drives this function through node and compares it with the Python one.
// ---------------------------------------------------------------------------

const CT = 0.79;
const EPS = 0.28184;
export const MAX_DEFICIT = 0.95;
const MIN_DOWNSTREAM_D = 0.2;

function expansionRate(ti) {
  return 0.004 + 0.38 * ti;
}

// Downwind and crosswind unit vectors. Meteorological convention: the direction
// is where the wind comes FROM, so 270 degrees sends the flow towards +x.
export function flowVectors(windDirectionDeg) {
  const theta = (windDirectionDeg * Math.PI) / 180;
  const down = [-Math.sin(theta), -Math.cos(theta)];
  return [down, [-down[1], down[0]]];
}

export function singleWakeDeficit(downstream, crosswind, sourceYawDeg, ti) {
  if (downstream <= MIN_DOWNSTREAM_D * D) return 0;

  const gamma = (sourceYawDeg * Math.PI) / 180;
  const cosGamma = Math.cos(gamma);

  const width = expansionRate(ti) * (downstream / D) + EPS;
  const areaTerm = 8 * width * width;
  const thrust = CT * cosGamma * cosGamma;
  const peak =
    areaTerm <= thrust
      ? MAX_DEFICIT
      : Math.min(MAX_DEFICIT, 1 - Math.sqrt(1 - thrust / areaTerm));

  // Positive yaw pushes the wake towards negative crosswind. The sign is not
  // arbitrary and is pinned against FLORIS on the Python side.
  const safeCos = Math.abs(cosGamma) < 1e-9 ? 1e-9 : cosGamma;
  const skew =
    -0.3 * (gamma / safeCos) * (1 - Math.sqrt(Math.max(0, 1 - CT * cosGamma)));
  const correction = Math.min(1.1, Math.max(0.88, 1.0985 - 0.0061 * Math.abs(sourceYawDeg)));

  const offset = crosswind - skew * downstream * correction;
  const sigma = width * D;
  return peak * Math.exp(-(offset * offset) / (2 * sigma * sigma));
}

// Combined deficit at a point, from every turbine except `skip`.
export function combinedDeficit(px, py, turbines, down, cross, ti, skip) {
  let sumOfSquares = 0;
  for (let i = 0; i < turbines.length; i++) {
    if (i === skip) continue;
    const rx = px - turbines[i].x;
    const ry = py - turbines[i].y;
    const value = singleWakeDeficit(
      rx * down[0] + ry * down[1],
      rx * cross[0] + ry * cross[1],
      turbines[i].yaw,
      ti,
    );
    if (value > 0) sumOfSquares += value * value;
  }
  return Math.min(MAX_DEFICIT, Math.sqrt(sumOfSquares));
}
