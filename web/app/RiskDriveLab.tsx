"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type Scenario =
  | "flow_easy"
  | "flow_light"
  | "flow_moderate"
  | "flow_challenge"
  | "hazard_mixed"
  | "rear_end_flow";

type Vehicle = {
  lane: number;
  offset: number;
  speed: number;
  color: string;
  length?: number;
};

const SCENARIOS: Record<
  Scenario,
  { label: string; eyebrow: string; description: string; density: number }
> = {
  flow_easy: {
    label: "Flow · Easy",
    eyebrow: "6 vehicles",
    description: "Wide gaps and similar forward speeds.",
    density: 6,
  },
  flow_light: {
    label: "Flow · Light",
    eyebrow: "10 vehicles",
    description: "Light one-way traffic with passing opportunities.",
    density: 10,
  },
  flow_moderate: {
    label: "Flow · Moderate",
    eyebrow: "14 vehicles",
    description: "Regular traffic with broader speed variation.",
    density: 14,
  },
  flow_challenge: {
    label: "Flow · Challenge",
    eyebrow: "22 vehicles",
    description: "Dense, varied traffic with narrow safe gaps.",
    density: 22,
  },
  hazard_mixed: {
    label: "Hazard Mixed",
    eyebrow: "2 rockfall modes",
    description: "Traffic behavior reveals a blocked lane before the ego arrives.",
    density: 18,
  },
  rear_end_flow: {
    label: "Rear End Flow",
    eyebrow: "26 vehicles",
    description: "Two ordinary NPCs collide inside a fuller, moving traffic flow.",
    density: 26,
  },
};

const COLORS = ["#f4a261", "#58a6ff", "#a78bfa", "#5ed7a1", "#f6c85f"];
const LANE_NAMES = ["left", "center", "right"];
const RUN_LENGTH = 30;

function mulberry32(seed: number) {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let next = value;
    next = Math.imul(next ^ (next >>> 15), next | 1);
    next ^= next + Math.imul(next ^ (next >>> 7), next | 61);
    return ((next ^ (next >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(value: number, low: number, high: number) {
  return Math.min(high, Math.max(low, value));
}

function smoothstep(value: number) {
  const t = clamp(value, 0, 1);
  return t * t * (3 - 2 * t);
}

function seededVehicles(seed: number, count: number): Vehicle[] {
  const random = mulberry32(seed + 901);
  const vehicles: Vehicle[] = [];
  for (let index = 0; index < count; index += 1) {
    const lane = Math.floor(random() * 3);
    const sign = index < count * 0.78 ? 1 : -1;
    const offset =
      sign *
      (42 + random() * 360 + Math.floor(index / 3) * (count > 16 ? 9 : 16));
    vehicles.push({
      lane,
      offset,
      speed: 20.5 + random() * 8.2,
      color: COLORS[index % COLORS.length],
      length: random() > 0.88 ? 8.2 : 5.2,
    });
  }
  return vehicles;
}

function rearEndFlowVehicles(seed: number, count: number): Vehicle[] {
  const random = mulberry32(seed + 1907);
  const accidentCluster = [
    [0, 110],
    [2, 130],
    [0, 165],
    [2, 185],
    [0, 235],
    [2, 255],
    [0, 290],
    [2, 310],
    [0, 345],
    [2, 365],
  ].map(([lane, offset], index) => ({
    lane,
    offset: offset + (random() - 0.5) * 5,
    speed: 23 + random() * 2.5,
    color: COLORS[(index + 1) % COLORS.length],
    length: 5.2,
  }));
  return [
    ...accidentCluster,
    ...seededVehicles(seed, count).slice(accidentCluster.length),
  ];
}

function vehicleShape(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  length: number,
  color: string,
  label?: string,
  braking = false,
  crashed = false,
) {
  context.save();
  context.translate(x, y);
  if (crashed) context.rotate(-0.08);
  context.shadowColor = "rgba(0,0,0,.35)";
  context.shadowBlur = 10;
  context.shadowOffsetY = 4;
  context.fillStyle = color;
  context.beginPath();
  context.roundRect(-length / 2, -12, length, 24, 7);
  context.fill();
  context.shadowColor = "transparent";
  context.fillStyle = "#13202d";
  context.beginPath();
  context.roundRect(-length * 0.2, -8, length * 0.43, 16, 4);
  context.fill();
  context.fillStyle = "rgba(165, 216, 255, .78)";
  context.fillRect(-length * 0.13, -6, length * 0.28, 12);
  context.fillStyle = braking ? "#ff4d5d" : "#9d2030";
  context.fillRect(-length / 2 - 1, -8, 3, 5);
  context.fillRect(-length / 2 - 1, 3, 3, 5);
  if (label) {
    context.font = "700 10px ui-monospace, SFMono-Regular, monospace";
    context.textAlign = "center";
    context.fillStyle = label === "AI" ? "#07131e" : "#dce8f2";
    context.fillText(label, 0, 4);
  }
  context.restore();
}

function rockShape(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  scale: number,
) {
  const rocks = [
    [-19, 4, 15],
    [2, -5, 19],
    [23, 6, 12],
    [5, 9, 10],
  ];
  context.save();
  context.translate(x, y);
  rocks.forEach(([rx, ry, radius], index) => {
    context.fillStyle = index % 2 ? "#9b765d" : "#765743";
    context.beginPath();
    context.moveTo((rx - radius) * scale, ry * scale);
    context.lineTo((rx - 6) * scale, (ry - radius) * scale);
    context.lineTo((rx + radius) * scale, (ry - 3) * scale);
    context.lineTo((rx + 8) * scale, (ry + radius) * scale);
    context.lineTo((rx - 9) * scale, (ry + radius - 2) * scale);
    context.closePath();
    context.fill();
  });
  context.restore();
}

export default function RiskDriveLab() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<number | null>(null);
  const lastFrameRef = useRef<number | null>(null);
  const [scenario, setScenario] = useState<Scenario>("rear_end_flow");
  const [seed, setSeed] = useState(50002);
  const [elapsed, setElapsed] = useState(0);
  const [running, setRunning] = useState(true);
  const [speed, setSpeed] = useState(1);

  const mode = seed % 2 === 0 ? "persistent_rockfall" : "sudden_rockfall";
  const hazardLane = Math.abs(seed * 17 + 3) % 3;
  const suddenAt = 8 + (Math.abs(seed) % 5);
  const crashAt = 5.85;
  const scene = SCENARIOS[scenario];
  const vehicles = useMemo(
    () =>
      scenario === "rear_end_flow"
        ? rearEndFlowVehicles(seed, scene.density)
        : seededVehicles(seed, scene.density),
    [scenario, seed, scene.density],
  );

  const reset = useCallback((play = true) => {
    setElapsed(0);
    setRunning(play);
    lastFrameRef.current = null;
  }, []);

  useEffect(() => {
    if (!running) {
      lastFrameRef.current = null;
      return;
    }
    const animate = (stamp: number) => {
      if (lastFrameRef.current !== null) {
        const delta = Math.min((stamp - lastFrameRef.current) / 1000, 0.05);
        setElapsed((current) => {
          const next = current + delta * speed;
          if (next >= RUN_LENGTH) {
            setRunning(false);
            return RUN_LENGTH;
          }
          return next;
        });
      }
      lastFrameRef.current = stamp;
      frameRef.current = requestAnimationFrame(animate);
    };
    frameRef.current = requestAnimationFrame(animate);
    return () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    };
  }, [running, speed]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(320, rect.width);
      const height = Math.max(360, rect.height);
      if (
        canvas.width !== Math.floor(width * ratio) ||
        canvas.height !== Math.floor(height * ratio)
      ) {
        canvas.width = Math.floor(width * ratio);
        canvas.height = Math.floor(height * ratio);
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);

      const horizon = 68;
      const roadTop = 112;
      const roadHeight = height - roadTop - 32;
      const laneHeight = roadHeight / 3;
      const egoX = Math.min(220, width * 0.23);
      const pixelsPerMeter = width > 850 ? 2.55 : 1.75;
      const egoBaseSpeed =
        scenario === "rear_end_flow" && elapsed > 4.8
          ? 24 - Math.min(8, (elapsed - 4.8) * 2.2)
          : 24;
      const egoWorld =
        elapsed <= 4.8 || scenario !== "rear_end_flow"
          ? 24 * elapsed
          : 24 * 4.8 +
            24 * (elapsed - 4.8) -
            Math.min(4 * (elapsed - 4.8) ** 2, 40);
      const baseEgoLane =
        scenario === "rear_end_flow" && elapsed > 4.7
          ? 1 - smoothstep((elapsed - 4.7) / 1.9)
          : scenario === "hazard_mixed" &&
              hazardLane === 1 &&
              ((mode === "persistent_rockfall" &&
                510 - egoWorld < 245) ||
                (mode === "sudden_rockfall" &&
                  elapsed > suddenAt + 0.65))
            ? 1 +
              -1 *
                smoothstep(
                  (elapsed -
                    (mode === "persistent_rockfall"
                      ? Math.max(0, (510 - 245) / 24)
                      : suddenAt + 0.65)) /
                    1.8,
                )
            : 1;

      const sky = context.createLinearGradient(0, 0, 0, roadTop);
      sky.addColorStop(0, "#08121c");
      sky.addColorStop(1, "#142635");
      context.fillStyle = sky;
      context.fillRect(0, 0, width, height);

      context.fillStyle = "#26333d";
      context.beginPath();
      context.moveTo(0, horizon + 18);
      for (let x = 0; x <= width; x += 70) {
        context.lineTo(x, horizon + Math.sin(x * 0.024) * 12);
      }
      context.lineTo(width, roadTop);
      context.lineTo(0, roadTop);
      context.closePath();
      context.fill();

      context.fillStyle = "#65717a";
      context.fillRect(0, roadTop - 7, width, 7);
      context.fillStyle = "#323c43";
      context.fillRect(0, roadTop, width, roadHeight);

      for (let lane = 1; lane < 3; lane += 1) {
        const y = roadTop + lane * laneHeight;
        context.strokeStyle = "rgba(238, 239, 220, .82)";
        context.lineWidth = 3;
        context.setLineDash([24, 19]);
        context.lineDashOffset = -((egoWorld * pixelsPerMeter) % 43);
        context.beginPath();
        context.moveTo(0, y);
        context.lineTo(width, y);
        context.stroke();
      }
      context.setLineDash([]);
      context.strokeStyle = "#e4c765";
      context.lineWidth = 4;
      context.beginPath();
      context.moveTo(0, roadTop + 2);
      context.lineTo(width, roadTop + 2);
      context.moveTo(0, roadTop + roadHeight - 2);
      context.lineTo(width, roadTop + roadHeight - 2);
      context.stroke();

      context.fillStyle = "rgba(7, 13, 19, .74)";
      context.fillRect(0, 0, width, 40);
      context.font = "600 11px ui-monospace, SFMono-Regular, monospace";
      context.fillStyle = "#8da1af";
      context.fillText("ROADSIDE CAMERA  ·  EASTBOUND  ·  LIVE", 18, 25);
      context.textAlign = "right";
      context.fillStyle = "#c7d4dc";
      context.fillText(
        `${elapsed.toFixed(1)} s  ·  ${egoBaseSpeed.toFixed(1)} m/s`,
        width - 18,
        25,
      );
      context.textAlign = "left";

      const laneY = (lane: number) =>
        roadTop + laneHeight * (lane + 0.5);
      const drawTrafficVehicle = (vehicle: Vehicle, index: number) => {
        let lane = vehicle.lane;
        const relative = vehicle.offset + (vehicle.speed - 24) * elapsed;
        if (scenario === "hazard_mixed") {
          const hazardRelative =
            mode === "persistent_rockfall"
              ? 510 - egoWorld
              : elapsed >= suddenAt
                ? 145 - 24 * (elapsed - suddenAt)
                : Number.POSITIVE_INFINITY;
          const nearHazard =
            lane === hazardLane &&
            relative < hazardRelative &&
            hazardRelative - relative < 185;
          if (nearHazard) {
            const direction = hazardLane === 0 ? 1 : -1;
            lane +=
              direction *
              smoothstep((185 - (hazardRelative - relative)) / 90);
          }
        }
        const x = egoX + relative * pixelsPerMeter;
        if (x < -80 || x > width + 80) return;
        vehicleShape(
          context,
          x,
          laneY(lane),
          (vehicle.length ?? 5.2) * 4.2,
          vehicle.color,
          undefined,
          false,
        );
        if (
          scenario === "hazard_mixed" &&
          index < 2 &&
          Math.abs(lane - vehicle.lane) > 0.15
        ) {
          context.strokeStyle = "rgba(94, 215, 161, .35)";
          context.lineWidth = 1;
          context.strokeRect(x - 18, laneY(lane) - 18, 36, 36);
        }
      };

      vehicles.forEach(drawTrafficVehicle);

      if (scenario === "hazard_mixed") {
        const visible =
          mode === "persistent_rockfall" || elapsed >= suddenAt;
        if (visible) {
          const hazardWorld =
            mode === "persistent_rockfall"
              ? 510
              : 24 * suddenAt + 145;
          const x = egoX + (hazardWorld - egoWorld) * pixelsPerMeter;
          if (x > -80 && x < width + 80) {
            context.fillStyle = "rgba(255, 187, 90, .11)";
            context.fillRect(
              x - 42,
              laneY(hazardLane) - laneHeight / 2 + 4,
              84,
              laneHeight - 8,
            );
            rockShape(context, x, laneY(hazardLane), 0.92);
          }
        }
      }

      if (scenario === "rear_end_flow") {
        const triggerAt = 4;
        const collisionAt = crashAt;
        let leadWorld: number;
        let followWorld: number;
        if (elapsed <= collisionAt) {
          const brakingTime = Math.max(0, elapsed - triggerAt);
          leadWorld = 210 + 24 * elapsed - 4 * brakingTime ** 2;
          followWorld = 196 + 24 * elapsed;
        } else {
          const slideTime = elapsed - collisionAt;
          const impactWorld =
            210 + 24 * collisionAt - 4 * (collisionAt - triggerAt) ** 2;
          const slideDistance = Math.min(
            19,
            10 * slideTime - 1.6 * slideTime ** 2,
          );
          leadWorld = impactWorld + Math.max(0, slideDistance);
          followWorld = leadWorld - 5.8;
        }
        const leadX = egoX + (leadWorld - egoWorld) * pixelsPerMeter;
        const followX = egoX + (followWorld - egoWorld) * pixelsPerMeter;
        if (leadX > -80 && leadX < width + 100) {
          vehicleShape(
            context,
            leadX,
            laneY(1) - (elapsed > collisionAt ? 4 : 0),
            24,
            "#58a6ff",
            undefined,
            elapsed >= triggerAt,
            elapsed > collisionAt,
          );
          vehicleShape(
            context,
            followX,
            laneY(1) + (elapsed > collisionAt ? 5 : 0),
            24,
            "#f4a261",
            undefined,
            elapsed > collisionAt - 0.35,
            elapsed > collisionAt,
          );
          if (elapsed >= collisionAt) {
            context.strokeStyle = "rgba(255, 91, 104, .72)";
            context.lineWidth = 2;
            context.beginPath();
            context.arc((leadX + followX) / 2, laneY(1), 27, 0, Math.PI * 2);
            context.stroke();
          }
        }
      }

      vehicleShape(
        context,
        egoX,
        laneY(baseEgoLane),
        28,
        "#5ed7a1",
        "AI",
        scenario === "rear_end_flow" && elapsed > 4.8,
      );

      context.fillStyle = "rgba(7, 16, 24, .86)";
      context.beginPath();
      context.roundRect(18, height - 71, 176, 42, 8);
      context.fill();
      context.fillStyle = "#778d9c";
      context.font = "600 9px ui-monospace, SFMono-Regular, monospace";
      context.fillText("AI DECISION", 31, height - 52);
      context.fillStyle = "#eaf3f7";
      context.font = "700 12px system-ui, sans-serif";
      const decision =
        scenario === "rear_end_flow" && elapsed >= 4.7
          ? elapsed > crashAt + 4
            ? "Hold safe lane"
            : "Brake · signal · evade"
          : scenario === "hazard_mixed" &&
              ((mode === "sudden_rockfall" && elapsed >= suddenAt) ||
                (mode === "persistent_rockfall" && 510 - egoWorld < 300))
            ? "Infer hazard · change lane"
            : "Monitor forward flow";
      context.fillText(decision, 31, height - 36);
    };

    draw();
    const resize = () => draw();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, [
    elapsed,
    hazardLane,
    mode,
    scenario,
    seed,
    suddenAt,
    vehicles,
  ]);

  const phase = (() => {
    if (scenario === "rear_end_flow") {
      if (elapsed < 4) return ["Monitoring", "Both NPCs move with normal flow"];
      if (elapsed < crashAt)
        return ["Lead vehicle braking", "Follower closes the gap"];
      if (elapsed < crashAt + 3)
        return ["Impact detected", "Wreck slides while traffic diverts"];
      return ["Safe avoidance", "AI holds a clear adjacent lane"];
    }
    if (scenario === "hazard_mixed") {
      const detected =
        mode === "persistent_rockfall"
          ? 510 - elapsed * 24 < 300
          : elapsed >= suddenAt;
      return detected
        ? ["Hazard response", "Traffic cues confirm blocked lane"]
        : ["Flow warm-up", "Scanning trajectories ahead"];
    }
    return ["Normal flow", "Necessary lane changes only"];
  })();

  const laneChanges =
    scenario === "rear_end_flow" && elapsed > 5
      ? 1
      : scenario === "hazard_mixed" &&
          hazardLane === 1 &&
          (mode === "persistent_rockfall"
            ? elapsed > 9
            : elapsed > suddenAt + 1)
        ? 1
        : 0;
  const selectedVariant =
    scenario === "hazard_mixed"
      ? mode.replaceAll("_", " ")
      : scenario === "rear_end_flow"
        ? "dense integrated flow"
        : scenario.replaceAll("_", " ");

  return (
    <main>
      <header className="topbar">
        <a className="brand" href="#top" aria-label="RiskDrive home">
          <span className="brand-mark" aria-hidden="true">
            R
          </span>
          <span>RiskDrive</span>
        </a>
        <div className="topbar-note">
          <span className="status-dot" />
          Simulation online
        </div>
        <a className="repo-link" href="#method">
          How it works <span>↘</span>
        </a>
      </header>

      <section className="hero" id="top">
        <div>
          <p className="kicker">AUTONOMOUS SAFETY RESEARCH · PHILADELPHIA</p>
          <h1>
            See risk early.
            <br />
            <em>Act before impact.</em>
          </h1>
        </div>
        <p className="hero-copy">
          A live browser replay of RiskDrive&apos;s highway scenarios. Watch the
          test vehicle read traffic motion, obey lane markings, and choose a
          minimum-risk path when the road changes.
        </p>
      </section>

      <section className="lab-shell" aria-label="Interactive scenario lab">
        <aside className="control-panel">
          <div className="panel-heading">
            <span>01</span>
            <div>
              <p>SCENARIO</p>
              <h2>Choose the drive</h2>
            </div>
          </div>
          <div className="scenario-list">
            {(Object.keys(SCENARIOS) as Scenario[]).map((key) => (
              <button
                className={scenario === key ? "scenario active" : "scenario"}
                key={key}
                onClick={() => {
                  setScenario(key);
                  reset(true);
                }}
              >
                <span>
                  <strong>{SCENARIOS[key].label}</strong>
                  <small>{SCENARIOS[key].description}</small>
                </span>
                <b>{SCENARIOS[key].eyebrow}</b>
              </button>
            ))}
          </div>
          <div className="seed-row">
            <label htmlFor="seed">Traffic seed</label>
            <input
              id="seed"
              type="number"
              min="0"
              value={seed}
              onChange={(event) => {
                setSeed(Math.max(0, Number(event.target.value) || 0));
                reset(true);
              }}
            />
          </div>
          <p className="seed-note">
            Change the seed to replay a different traffic arrangement.
          </p>
        </aside>

        <div className="simulation-panel">
          <div className="simulation-head">
            <div>
              <p className="section-label">LIVE REPLAY</p>
              <h2>{scene.label}</h2>
            </div>
            <div className="variant-pill">
              <span>Selected situation</span>
              <strong>{selectedVariant}</strong>
            </div>
          </div>

          <div className="canvas-wrap">
            <canvas
              ref={canvasRef}
              aria-label={`Animated simulation of ${scene.label}`}
            />
            <div className="canvas-legend">
              <span>
                <i className="ego-swatch" /> Test vehicle
              </span>
              <span>
                <i className="npc-swatch" /> Flow traffic
              </span>
              {(scenario === "hazard_mixed" ||
                scenario === "rear_end_flow") && (
                <span>
                  <i className="hazard-swatch" /> Dynamic hazard
                </span>
              )}
            </div>
          </div>

          <div className="transport">
            <button
              className="play"
              onClick={() => {
                if (elapsed >= RUN_LENGTH) reset(true);
                else setRunning((value) => !value);
              }}
              aria-label={running ? "Pause replay" : "Play replay"}
            >
              {running ? "Ⅱ" : "▶"}
            </button>
            <button className="reset" onClick={() => reset(false)}>
              Reset
            </button>
            <div className="scrubber">
              <input
                aria-label="Replay position"
                type="range"
                min="0"
                max={RUN_LENGTH}
                step="0.05"
                value={elapsed}
                onChange={(event) => {
                  setElapsed(Number(event.target.value));
                  setRunning(false);
                }}
                style={
                  {
                    "--progress": `${(elapsed / RUN_LENGTH) * 100}%`,
                  } as React.CSSProperties
                }
              />
              <div>
                <span>{elapsed.toFixed(1)} s</span>
                <span>{RUN_LENGTH} s</span>
              </div>
            </div>
            <button
              className="speed"
              onClick={() => setSpeed((value) => (value >= 2 ? 0.5 : value * 2))}
            >
              {speed}×
            </button>
          </div>
        </div>

        <aside className="telemetry">
          <div className="panel-heading">
            <span>02</span>
            <div>
              <p>TELEMETRY</p>
              <h2>Decision trace</h2>
            </div>
          </div>
          <div className="drive-state">
            <span className="pulse" />
            <div>
              <small>DRIVE STATE</small>
              <strong>{phase[0]}</strong>
              <p>{phase[1]}</p>
            </div>
          </div>
          <div className="metric-grid">
            <div>
              <small>AI speed</small>
              <strong>
                {scenario === "rear_end_flow" && elapsed > 4.8
                  ? Math.max(16, 24 - (elapsed - 4.8) * 2.2).toFixed(1)
                  : "24.0"}
                <em> m/s</em>
              </strong>
            </div>
            <div>
              <small>Lane changes</small>
              <strong>{laneChanges}</strong>
            </div>
            <div>
              <small>Near collisions</small>
              <strong>0</strong>
            </div>
            <div>
              <small>Safety status</small>
              <strong className="safe">SAFE</strong>
            </div>
          </div>

          <div className="event-log">
            <p className="section-label">EVENT LOG</p>
            <div className={elapsed >= 0 ? "event reached" : "event"}>
              <span>00.0</span>
              <p>Scenario initialized</p>
            </div>
            {scenario === "rear_end_flow" && (
              <>
                <div className={elapsed >= 4 ? "event reached" : "event"}>
                  <span>04.0</span>
                  <p>Lead NPC brakes sharply</p>
                </div>
                <div
                  className={elapsed >= crashAt ? "event danger reached" : "event"}
                >
                  <span>05.9</span>
                  <p>NPC-to-NPC impact</p>
                </div>
                <div className={elapsed >= 6.2 ? "event reached" : "event"}>
                  <span>06.2</span>
                  <p>AI commits to clear lane</p>
                </div>
              </>
            )}
            {scenario === "hazard_mixed" && (
              <>
                <div
                  className={
                    elapsed >=
                    (mode === "persistent_rockfall" ? 8.8 : suddenAt)
                      ? "event danger reached"
                      : "event"
                  }
                >
                  <span>
                    {mode === "persistent_rockfall"
                      ? "08.8"
                      : suddenAt.toFixed(1).padStart(4, "0")}
                  </span>
                  <p>Blocked {LANE_NAMES[hazardLane]} lane confirmed</p>
                </div>
                <div
                  className={
                    elapsed >=
                    (mode === "persistent_rockfall" ? 9.4 : suddenAt + 0.7)
                      ? "event reached"
                      : "event"
                  }
                >
                  <span>
                    {(mode === "persistent_rockfall"
                      ? 9.4
                      : suddenAt + 0.7
                    )
                      .toFixed(1)
                      .padStart(4, "0")}
                  </span>
                  <p>Traffic trajectories support avoidance</p>
                </div>
              </>
            )}
            {!["hazard_mixed", "rear_end_flow"].includes(scenario) && (
              <div className={elapsed >= 3.5 ? "event reached" : "event"}>
                <span>03.5</span>
                <p>Safe following gap maintained</p>
              </div>
            )}
          </div>
        </aside>
      </section>

      <section className="method" id="method">
        <div>
          <p className="kicker">WHAT THE REPLAY SHOWS</p>
          <h2>A hazard is part of traffic—not a separate road.</h2>
        </div>
        <div className="method-steps">
          <article>
            <span>01</span>
            <h3>Observe the flow</h3>
            <p>
              Every scenario starts with forward-moving vehicles. The AI reads
              gaps, speeds, lane boundaries, and the paths chosen by other cars.
            </p>
          </article>
          <article>
            <span>02</span>
            <h3>Infer the risk</h3>
            <p>
              Early diversions can reveal rockfall. Sudden braking and closing
              distance reveal a likely rear-end collision before impact.
            </p>
          </article>
          <article>
            <span>03</span>
            <h3>Choose minimum risk</h3>
            <p>
              Signal and cross one broken lane when a safe gap exists. Brake when
              it does not. Immediate collision risk can override lane markings.
            </p>
          </article>
        </div>
        <p className="implementation-note">
          This page is an interactive browser visualization of the current
          RiskDrive scenario logic. Model training and seeded evaluation remain in
          the Python environment.
        </p>
      </section>

      <footer>
        <span>RISKDRIVE / HAZARD LAB</span>
        <span>FORWARD TRAFFIC ONLY · SEEDED REPLAY</span>
      </footer>
    </main>
  );
}
