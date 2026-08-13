// Client-side interaction for the workbench.
//
// Everything in this file exists because the interaction is per-frame: dragging
// a compass needle or a turbine hub at 60 fps through a websocket would put a
// server round trip inside the drag loop. Reflex's own guidance for wrapping a
// local component names exactly these cases -- "spammy events: keys, touch,
// mouse, scroll" and "using canvas, graphics".
//
// The division of labour is strict:
//   * this file owns pointer handling and painting, and nothing else,
//   * it commits to Python on release, never per frame,
//   * and no number rendered as text originates here. Power and loss arrive as
//     props, already computed and formatted by the server.
//
// The wake maths lives in ./wake_model.js -- a duplicate of the Python model,
// kept honest by a parity test.
import React from "react";

import {
  D,
  MAX_DEFICIT,
  combinedDeficit,
  flowVectors,
} from "./wake_model.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function cssVar(name, fallback) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

function useDrag(onMove, onRelease) {
  // One listener pair per drag, on window rather than the element, so the drag
  // survives the pointer leaving the element -- which it always does.
  return React.useCallback(
    (startEvent) => {
      startEvent.preventDefault();
      startEvent.stopPropagation();
      const move = (e) => onMove(e);
      const up = (e) => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("pointercancel", up);
        if (onRelease) onRelease(e);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
      window.addEventListener("pointercancel", up);
      onMove(startEvent);
    },
    [onMove, onRelease],
  );
}

// ---------------------------------------------------------------------------
// WindDial: a draggable compass needle showing where the wind comes from.
// ---------------------------------------------------------------------------

export function WindDial({ windDirection, onCommit }) {
  const ref = React.useRef(null);
  // The needle follows the pointer locally; Python hears about it on release.
  const [dragging, setDragging] = React.useState(null);
  const shown = dragging === null ? windDirection : dragging;

  const angleFrom = (e) => {
    const r = ref.current.getBoundingClientRect();
    const dx = ((e.clientX - r.left) / r.width) * 84 - 42;
    const dy = ((e.clientY - r.top) / r.height) * 84 - 42;
    const a = (Math.atan2(dx, -dy) * 180) / Math.PI;
    return Math.round(((a + 360) % 360) * 10) / 10;
  };

  const start = useDrag(
    (e) => setDragging(angleFrom(e)),
    (e) => {
      const final = angleFrom(e);
      setDragging(null);
      onCommit(final);
    },
  );

  const theta = (shown * Math.PI) / 180;
  const sin = Math.sin(theta);
  const cos = Math.cos(theta);
  // The needle runs from the upwind edge through the centre, so it reads as
  // "the wind arrives from here", not "points at a number".
  const fromX = 42 + sin * 26;
  const fromY = 42 - cos * 26;
  const toX = 42 - sin * 20;
  const toY = 42 + cos * 20;
  const headX = 42 - sin * 28;
  const headY = 42 + cos * 28;
  const perpX = cos * 4;
  const perpY = sin * 4;
  const head = [
    `${headX.toFixed(1)},${headY.toFixed(1)}`,
    `${(toX + perpX).toFixed(1)},${(toY + perpY).toFixed(1)}`,
    `${(toX - perpX).toFixed(1)},${(toY - perpY).toFixed(1)}`,
  ].join(" ");

  const flow = cssVar("--flow", "#17607d");
  const rule = cssVar("--rule", "#d3dbe1");

  return (
    <svg
      ref={ref}
      viewBox="0 0 84 84"
      onPointerDown={start}
      style={{
        width: "84px",
        height: "84px",
        flex: "none",
        cursor: dragging === null ? "grab" : "grabbing",
        touchAction: "none",
      }}
    >
      <circle cx="42" cy="42" r="33" fill={cssVar("--surface-2", "#f7f9fa")} stroke={rule} strokeWidth="1" />
      <circle cx="42" cy="42" r="24" fill="none" stroke={cssVar("--rule-soft", "#e4eaee")} strokeWidth="1" />
      <g fontFamily="var(--font-mono)" fontSize="7" fill={cssVar("--ink-3", "#7c8d99")} textAnchor="middle">
        <text x="42" y="10">N</text>
        <text x="78" y="45">E</text>
        <text x="42" y="81">S</text>
        <text x="6" y="45">W</text>
      </g>
      <line
        x1={fromX.toFixed(1)}
        y1={fromY.toFixed(1)}
        x2={toX.toFixed(1)}
        y2={toY.toFixed(1)}
        stroke={flow}
        strokeWidth="3"
        strokeLinecap="round"
      />
      <polygon points={head} fill={flow} />
      <circle cx={fromX.toFixed(1)} cy={fromY.toFixed(1)} r="3.2" fill={flow} opacity="0.45" />
      <circle cx="42" cy="42" r="3" fill={cssVar("--ink", "#101a22")} />
    </svg>
  );
}

// ---------------------------------------------------------------------------
// WakeCanvas: the layout canvas.
//
// Owns the world-to-screen mapping, the wake raster, and pointer handling for
// placing and dragging turbines. A drag updates a local draft position at frame
// rate and reports once on release, so nothing about the interaction depends on
// round-trip latency.
// ---------------------------------------------------------------------------

const MARGIN_D = 2.6; // Breathing room around the farm, in rotor diameters.
const MIN_VIEW_W_D = 9; // Never zoom in closer than this, or a lone turbine fills the frame.
const MIN_VIEW_H_D = 5;
const FINE = [300, 150]; // Raster resolution when settled...
const COARSE = [100, 50]; // ...and while dragging, where it is about to be redrawn anyway.
const RAMP = ["--seq-100", "--seq-250", "--seq-400", "--seq-550", "--seq-700"];

function hexToRgb(hex) {
  const s = hex.replace("#", "").trim();
  const full = s.length === 3 ? s.split("").map((c) => c + c).join("") : s;
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16) || 0);
}

// Fit the farm into the stage, with a floor on how far it will zoom in.
function mapping(turbines, box) {
  let x0 = -3 * D;
  let x1 = 3 * D;
  let y0 = -3 * D;
  let y1 = 3 * D;
  if (turbines.length) {
    const xs = turbines.map((t) => t.x);
    const ys = turbines.map((t) => t.y);
    x0 = Math.min(...xs) - MARGIN_D * D;
    x1 = Math.max(...xs) + MARGIN_D * D;
    y0 = Math.min(...ys) - MARGIN_D * D;
    y1 = Math.max(...ys) + MARGIN_D * D;
  }
  const worldW = Math.max(x1 - x0, MIN_VIEW_W_D * D);
  const worldH = Math.max(y1 - y0, MIN_VIEW_H_D * D);
  return {
    cx: (x0 + x1) / 2,
    cy: (y0 + y1) / 2,
    scale: Math.min(box.w / worldW, box.h / worldH),
    w: box.w,
    h: box.h,
  };
}

// Screen y is flipped: north is up.
function toScreen(m, x, y) {
  return [m.w / 2 + (x - m.cx) * m.scale, m.h / 2 - (y - m.cy) * m.scale];
}

function toWorld(m, px, py) {
  return [m.cx + (px - m.w / 2) / m.scale, m.cy - (py - m.h / 2) / m.scale];
}

export function WakeCanvas({
  turbines,
  windSpeed,
  windDirection,
  turbulenceIntensity,
  selectedId,
  showLabels,
  atCapacity,
  colourMode,
  onPlace,
  onMove,
  onSelect,
}) {
  const stageRef = React.useRef(null);
  const canvasRef = React.useRef(null);
  const [box, setBox] = React.useState({ w: 900, h: 470 });
  // While dragging, this position wins over the prop. Cleared on release, at
  // which point the server's value takes over again.
  const [draft, setDraft] = React.useState(null);

  React.useEffect(() => {
    const el = stageRef.current;
    if (!el || !window.ResizeObserver) return undefined;
    const measure = () => {
      const r = el.getBoundingClientRect();
      setBox((prev) =>
        Math.abs(r.width - prev.w) > 1 || Math.abs(r.height - prev.h) > 1
          ? { w: r.width, h: r.height }
          : prev,
      );
    };
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    measure();
    return () => observer.disconnect();
  }, []);

  const live = React.useMemo(
    () =>
      (turbines || []).map((t) =>
        draft && draft.id === t.id ? { ...t, x: draft.x, y: draft.y } : t,
      ),
    [turbines, draft],
  );

  const m = mapping(live, box);
  const [down, cross] = flowVectors(windDirection);
  // Screen rotation of the flow. The y flip is why down[1] is negated.
  const flowAngle = (Math.atan2(-down[1], down[0]) * 180) / Math.PI;

  // ---------------------------------------------------------------- painting

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !m.w || !m.h) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(m.w * dpr));
    canvas.height = Math.max(1, Math.round(m.h * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const surface = cssVar("--surface-2", "#f7f9fa");
    ctx.clearRect(0, 0, m.w, m.h);
    ctx.fillStyle = surface;
    ctx.fillRect(0, 0, m.w, m.h);

    if (live.length) {
      // Coarser while dragging: it is about to be thrown away next frame.
      const [rw, rh] = draft ? COARSE : FINE;
      const off = document.createElement("canvas");
      off.width = rw;
      off.height = rh;
      const octx = off.getContext("2d");
      const img = octx.createImageData(rw, rh);
      const ramp = RAMP.map((name) => hexToRgb(cssVar(name, "#888888")));
      const bg = hexToRgb(surface);

      for (let j = 0; j < rh; j++) {
        for (let i = 0; i < rw; i++) {
          const [wx, wy] = toWorld(m, ((i + 0.5) / rw) * m.w, ((j + 0.5) / rh) * m.h);
          const deficit = combinedDeficit(wx, wy, live, down, cross, turbulenceIntensity, -1);
          const t = Math.min(1, deficit / MAX_DEFICIT);
          const pos = t * (ramp.length - 1);
          const lo = Math.floor(pos);
          const hi = Math.min(ramp.length - 1, lo + 1);
          const frac = pos - lo;
          // Alpha rises faster than the value so a faint wake is still visible,
          // while clean air stays the surface colour rather than a pale wash.
          const a = Math.min(1, Math.pow(t, 0.55) * 1.25);
          const o = (j * rw + i) * 4;
          for (let k = 0; k < 3; k++) {
            const colour = ramp[lo][k] + (ramp[hi][k] - ramp[lo][k]) * frac;
            img.data[o + k] = colour * a + bg[k] * (1 - a);
          }
          img.data[o + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(off, 0, 0, m.w, m.h);
    }

    // Grid at one rotor diameter, emphasised every five, labelled in D. The
    // spacing is the scale bar: wake behaviour scales with D, not with metres.
    const step = m.scale * D;
    if (step > 2) {
      const [ox, oy] = toScreen(m, 0, 0);
      const draw = (spacing, colour, alpha) => {
        ctx.strokeStyle = colour;
        ctx.globalAlpha = alpha;
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let x = ox % spacing; x < m.w; x += spacing) {
          ctx.moveTo(Math.round(x) + 0.5, 0);
          ctx.lineTo(Math.round(x) + 0.5, m.h);
        }
        for (let y = oy % spacing; y < m.h; y += spacing) {
          ctx.moveTo(0, Math.round(y) + 0.5);
          ctx.lineTo(m.w, Math.round(y) + 0.5);
        }
        ctx.stroke();
      };
      draw(step, cssVar("--rule-soft", "#e4eaee"), 0.5);
      draw(step * 5, cssVar("--rule", "#d3dbe1"), 0.85);

      ctx.globalAlpha = 1;
      ctx.font = '10px ui-monospace, Menlo, monospace';
      ctx.fillStyle = cssVar("--ink-3", "#7c8d99");
      let n = Math.round(((ox % (step * 5)) - ox) / step);
      for (let x = ox % (step * 5); x < m.w; x += step * 5, n += 5) {
        if (x > 22) ctx.fillText(`${n}D`, x + 3, m.h - 5);
      }
    }
    ctx.globalAlpha = 1;
  }, [live, draft, windDirection, turbulenceIntensity, windSpeed, colourMode, m.w, m.h, m.cx, m.cy, m.scale]);

  // ---------------------------------------------------------------- pointers

  const worldAt = (e) => {
    const r = stageRef.current.getBoundingClientRect();
    return toWorld(mapping(live, { w: r.width, h: r.height }), e.clientX - r.left, e.clientY - r.top);
  };

  const onStageDown = (e) => {
    // Only bare stage clicks place a turbine; the marks stop propagation.
    if (e.target !== stageRef.current) return;
    if (atCapacity) return;
    const [x, y] = worldAt(e);
    onPlace({ x, y });
  };

  // A plain closure factory, not a hook: the turbine id is only known at render
  // time, so each mark gets its own handler and the window listeners are wired
  // by hand rather than through useDrag.
  function makeDragHandler(id) {
    return (startEvent) => {
      startEvent.preventDefault();
      startEvent.stopPropagation();
      onSelect(id);
      const source = live.find((t) => t.id === id);
      if (!source) return;

      let latest = { id, x: source.x, y: source.y };
      const move = (e) => {
        const [x, y] = worldAt(e);
        latest = { id, x, y };
        setDraft(latest);
      };
      const up = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("pointercancel", up);
        setDraft(null);
        onMove(latest);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
      window.addEventListener("pointercancel", up);
    };
  }

  // ------------------------------------------------------------------ render

  const rotorLength = Math.max(14, m.scale * D);
  const hitSize = Math.max(26, m.scale * D * 0.7);
  const steer = cssVar("--steer", "#b0620b");
  const ink = cssVar("--ink", "#101a22");

  const marks = live.map((t) => {
    const [px, py] = toScreen(m, t.x, t.y);
    const selected = t.id === selectedId;
    const drag = makeDragHandler(t.id);
    return (
      <div
        key={t.id}
        style={{
          position: "absolute",
          left: `${px.toFixed(1)}px`,
          top: `${py.toFixed(1)}px`,
          transform: "translate(-50%,-50%)",
          pointerEvents: "none",
        }}
      >
        {/* The rotor bar shows which way the machine faces: square to the flow,
            minus its yaw. This is the only place the yaw angle is visible as a
            physical thing rather than a number. */}
        <div
          style={{
            position: "absolute",
            left: "50%",
            top: "50%",
            width: `${rotorLength.toFixed(0)}px`,
            height: "3px",
            background: t.yaw !== 0 ? steer : ink,
            borderRadius: "2px",
            transform: `translate(-50%,-50%) rotate(${(flowAngle + 90 - t.yaw).toFixed(2)}deg)`,
          }}
        />
        <div
          onPointerDown={drag}
          style={{
            position: "absolute",
            left: "50%",
            top: "50%",
            width: `${hitSize.toFixed(0)}px`,
            height: `${hitSize.toFixed(0)}px`,
            transform: "translate(-50%,-50%)",
            borderRadius: "50%",
            pointerEvents: "auto",
            cursor: "grab",
            border: `2px solid ${selected ? steer : "transparent"}`,
          }}
        />
        <div
          onPointerDown={drag}
          style={{
            position: "absolute",
            left: "50%",
            top: "50%",
            width: "9px",
            height: "9px",
            borderRadius: "50%",
            background: selected ? steer : ink,
            border: `2px solid ${cssVar("--surface", "#ffffff")}`,
            transform: "translate(-50%,-50%)",
            pointerEvents: "auto",
            cursor: "grab",
          }}
        />
        <div
          style={{
            position: "absolute",
            left: "0px",
            top: `${(rotorLength / 2 + 6).toFixed(0)}px`,
            transform: "translate(-50%,0)",
            whiteSpace: "nowrap",
            textAlign: "center",
          }}
        >
          <div
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "10.5px",
              fontWeight: 600,
              color: selected ? steer : cssVar("--ink-2", "#4c5f6e"),
              letterSpacing: ".04em",
            }}
          >
            {t.name}
          </div>
          {showLabels && (
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: "10px",
                fontVariantNumeric: "tabular-nums",
                color: cssVar("--ink-2", "#4c5f6e"),
                background: "color-mix(in srgb, var(--surface) 78%, transparent)",
                borderRadius: "2px",
                padding: "0 3px",
                // Stale while dragging: these came from the server and the
                // machine has moved since.
                opacity: draft ? 0.45 : 1,
              }}
            >
              {t.readout}
            </div>
          )}
        </div>
      </div>
    );
  });

  // Rotors closer than one diameter are not a layout, they are a collision.
  const tooClose = [];
  for (let i = 0; i < live.length; i++) {
    for (let j = i + 1; j < live.length; j++) {
      const a = live[i];
      const b = live[j];
      const dist = Math.hypot(a.x - b.x, a.y - b.y);
      if (dist >= D) continue;
      const [px, py] = toScreen(m, (a.x + b.x) / 2, (a.y + b.y) / 2);
      tooClose.push(
        <div
          key={`${a.id}-${b.id}`}
          style={{
            position: "absolute",
            left: `${px.toFixed(1)}px`,
            top: `${(py - 26).toFixed(1)}px`,
            transform: "translate(-50%,-50%)",
            pointerEvents: "none",
            background: cssVar("--surface", "#fff"),
            border: `1px solid ${cssVar("--stat-crit", "#d03b3b")}`,
            borderRadius: "3px",
            padding: "1px 6px",
            fontFamily: "var(--font-mono)",
            fontSize: "10px",
            color: cssVar("--stat-crit", "#d03b3b"),
            whiteSpace: "nowrap",
          }}
        >
          {`${a.name}/${b.name} ${(dist / D).toFixed(2)} D apart — too close`}
        </div>,
      );
    }
  }

  const badge = {
    position: "absolute",
    display: "flex",
    alignItems: "center",
    background: cssVar("--surface", "#fff"),
    border: `1px solid ${cssVar("--rule", "#d3dbe1")}`,
    borderRadius: "3px",
    pointerEvents: "none",
  };

  return (
    <div
      ref={stageRef}
      onPointerDown={onStageDown}
      style={{
        position: "relative",
        width: "100%",
        height: "470px",
        border: `1px solid ${cssVar("--rule", "#d3dbe1")}`,
        borderRadius: "3px",
        overflow: "hidden",
        background: cssVar("--surface-2", "#f7f9fa"),
        touchAction: "none",
        cursor: atCapacity ? "not-allowed" : "crosshair",
      }}
    >
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          // Dimmed during a drag: the field is one frame behind the machine.
          opacity: draft ? 0.42 : 1,
        }}
      />
      {marks}
      {tooClose}

      <div style={{ ...badge, left: "10px", top: "10px", gap: "7px", padding: "3px 8px" }}>
        <svg viewBox="0 0 26 12" style={{ width: "26px", height: "12px", transform: `rotate(${flowAngle.toFixed(1)}deg)` }}>
          <path
            d="M1 6 H22 M18 2.5 L22 6 L18 9.5"
            fill="none"
            stroke={cssVar("--flow", "#17607d")}
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: "10.5px", color: cssVar("--ink-2", "#4c5f6e"), fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>
          {`${windDirection.toFixed(1)}° from the ${cardinalOf(windDirection)}`}
        </span>
      </div>

      {draft && (
        <div
          style={{
            ...badge,
            right: "10px",
            top: "10px",
            gap: "6px",
            padding: "3px 9px",
            background: cssVar("--steer-wash", "#f9efe0"),
            border: `1px solid ${steer}`,
          }}
        >
          <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: steer, animation: "wcw-pulse 1.1s ease-in-out infinite" }} />
          <span style={{ fontFamily: "var(--font-mono)", fontSize: "10.5px", letterSpacing: ".05em", textTransform: "uppercase", color: steer }}>
            wake image stale
          </span>
        </div>
      )}

      <div style={{ ...badge, right: "10px", bottom: "10px", gap: "6px", padding: "4px 8px" }}>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: "9.5px", color: cssVar("--ink-3", "#7c8d99") }}>deficit 0</span>
        <span style={{ display: "flex", width: "88px", height: "9px", border: `1px solid ${cssVar("--rule", "#d3dbe1")}`, borderRadius: "2px", overflow: "hidden" }}>
          {RAMP.map((name) => (
            <span key={name} style={{ flex: 1, background: `var(${name})` }} />
          ))}
        </span>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: "9.5px", color: cssVar("--ink-3", "#7c8d99") }}>95%</span>
      </div>

      {!live.length && (
        <div
          style={{
            position: "absolute",
            left: "10px",
            bottom: "10px",
            maxWidth: "300px",
            background: cssVar("--surface", "#fff"),
            border: `1px solid ${cssVar("--rule", "#d3dbe1")}`,
            borderRadius: "3px",
            padding: "10px 12px",
          }}
        >
          <p style={{ margin: "0 0 4px", fontFamily: "var(--font-display)", fontSize: "12.5px", fontWeight: 650 }}>
            No turbines placed
          </p>
          <p style={{ margin: 0, fontFamily: "var(--font-display)", fontSize: "11.5px", color: cssVar("--ink-2", "#4c5f6e"), lineHeight: 1.45 }}>
            Click anywhere to place one, or start from a preset: a row, a 3×3, a 4×4.
          </p>
        </div>
      )}
    </div>
  );
}

const CARDINALS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];

function cardinalOf(bearing) {
  return CARDINALS[Math.round((((bearing % 360) + 360) % 360) / 45) % 8];
}
