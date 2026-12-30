export type FolioPhase = "processing" | "completing";
export type QuietRect = readonly [cx: number, cy: number, rx: number, ry: number];
type RGB = readonly [number, number, number];
type Palette = { paper: RGB; ink: RGB; accent: RGB; method: RGB; result: RGB; dark: boolean };

export type FolioFrame = {
  width: number;
  height: number;
  dpr: number;
  progress: number;
  time: number;
  dt: number;
  reveal: number;
  seed: number;
  still: boolean;
  pointer: readonly [x: number, y: number, amount: number, age: number];
  quiet: readonly [title: QuietRect, index: QuietRect, colophon: QuietRect];
  palette: Palette;
};

export function folioSeed(key: string) {
  let hash = 0x811c9dc5;
  for (const char of key) hash = Math.imul(hash ^ char.codePointAt(0)!, 0x01000193);
  return hash >>> 0;
}

export function createFolioPaletteReader() {
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  if (!probe) return null;
  probe.canvas.width = probe.canvas.height = 1;
  const rgb = (color: string): RGB => {
    probe.clearRect(0, 0, 1, 1);
    probe.fillStyle = "#000";
    probe.fillStyle = color;
    probe.fillRect(0, 0, 1, 1);
    const { data } = probe.getImageData(0, 0, 1, 1);
    return [data[0]! / 255, data[1]! / 255, data[2]! / 255];
  };
  return (section: HTMLElement): Palette => {
    const style = getComputedStyle(section);
    const token = (name: string) => rgb(style.getPropertyValue(`--pf-${name}`).trim());
    return {
      paper: rgb(style.backgroundColor),
      ink: token("text-primary"),
      accent: token("accent"),
      method: token("sem-method"),
      result: token("sem-result"),
      dark: document.documentElement.dataset.theme === "dark",
    };
  };
}

const GRAINS = 19_200;
const SHEET_SCALE = 0.44;
const TITLE_QUIET = { padding: [68, 0], feather: [54, 34], opacity: 0.97 } as const;
const CORNER_QUIET = { padding: [12, 4], feather: [30, 20], opacity: 0.88 } as const;
const MODES = [
  [[1, 3], [2, 5], [3, 7]],
  [[1, 2], [2, 4], [3, 6]],
  [[1, 3], [3, 5], [4, 7]],
] as const;
const modeSet = (seed: number) => MODES[seed % MODES.length]!;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

const glsl = `#version 300 es
precision highp float;
precision highp int;
`;

const resonance = `
uniform vec2 uCss, uMode0, uMode1, uMode2;
uniform vec3 uMix;
uniform float uP, uSeed, uTime;
uniform vec4 uTitleQuiet, uIndexQuiet, uColophonQuiet;
const float PI = 3.14159265359;
const vec2 plateCenter = vec2(0.50, 0.47);

vec3 standingWave(vec2 q, vec2 mode) {
  vec2 k = PI * mode;
  vec2 cx = cos(k * q.x), cy = cos(k * q.y);
  vec2 sx = sin(k * q.x), sy = sin(k * q.y);
  return 0.5 * vec3(cx.y * cy.x + cx.x * cy.y,
    -k.y * sx.y * cy.x - k.x * sx.x * cy.y,
    -k.x * cx.y * sy.x - k.y * cx.x * sy.y);
}

vec3 fieldAt(vec2 uv) {
  vec2 stretch = uCss / (min(uCss.x, uCss.y) * ${SHEET_SCALE});
  vec2 q = (uv - plateCenter) * stretch;
  vec2 a = vec2(3.6, 2.5), b = vec2(-2.9, 4.1);
  vec2 phase = vec2(dot(q, a), dot(q, b)) + uSeed * vec2(7.8, 10.2) + uTime * vec2(0.29, -0.20);
  float disorder = mix(0.385, 0.056, smoothstep(0.09, 0.74, uP)) * (1.0 - smoothstep(0.74, 0.995, uP));
  vec2 warp = disorder * vec2(0.48, 0.39);
  vec2 z = q + warp * sin(phase);
  vec3 wave;
  if (uMix.z == 1.0) wave = standingWave(z, uMode2);
  else if (uMix.x == 1.0) wave = standingWave(z, uMode0);
  else {
    wave = uMix.y * standingWave(z, uMode1);
    if (uMix.x > 0.0) wave += uMix.x * standingWave(z, uMode0);
    if (uMix.z > 0.0) wave += uMix.z * standingWave(z, uMode2);
  }
  // The plotter and the grains share the chain-rule gradient of the distorted wave.
  vec2 d = wave.yz * warp * cos(phase);
  return vec3(wave.x, (wave.yz + d.x * a + d.y * b) * stretch);
}

float shelter(vec2 uv, vec4 rect, vec2 padding, vec2 feather) {
  vec2 d = max((abs(uv - rect.xy) - rect.zw) * uCss - padding, 0.0) / feather;
  return exp(-dot(d, d));
}

float titleShelter(vec2 uv) {
  return shelter(uv, uTitleQuiet, vec2(${TITLE_QUIET.padding.join(", ")}), vec2(${TITLE_QUIET.feather.join(", ")}));
}

float cornerShelter(vec2 uv, vec4 rect) {
  return shelter(uv, rect, vec2(${CORNER_QUIET.padding.join(", ")}), vec2(${CORNER_QUIET.feather.join(", ")}));
}

float pigmentWeight(vec2 uv) {
  vec2 d = uv - plateCenter;
  float breath = 1.0 - 0.38 * smoothstep(0.0, 0.50, dot(d, d));
  return breath * (1.0 - ${TITLE_QUIET.opacity} * titleShelter(uv))
    * (1.0 - ${CORNER_QUIET.opacity} * max(cornerShelter(uv, uIndexQuiet), cornerShelter(uv, uColophonQuiet)));
}
`;

const fullscreenVertex = `${glsl}
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const contours = `${glsl}${resonance}
uniform vec2 uSize;
uniform vec3 uPaper, uInk, uAccent, uMethod, uResult;
uniform float uDark, uReveal;
out vec4 color;

float fineHash(uvec2 p) {
  uint d = p.x * 1597334677u ^ p.y * 3812015801u;
  d = (d ^ (d >> 16u)) * 2246822519u;
  d = (d ^ (d >> 13u)) * 3266489917u;
  return float((d ^ (d >> 16u)) & 65535u) / 65535.0;
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y) / uSize;
  vec3 field = fieldAt(uv);
  float f = field.x;
  float stepSize = mix(0.184, 0.207, uP);
  float k = clamp(round(f / stepSize), -4.0, 4.0);
  float fw = max(fwidth(f), 0.00003);
  float isLine = 1.0 - smoothstep(0.19, 0.86, abs(f - k * stepSize) / fw);
  float nodal = 1.0 - smoothstep(0.22, 1.04, abs(f) / fw);
  float poised = smoothstep(0.94, 0.99, uP) * (0.5 + 0.5 * sin(uTime * 1.2 + uv.x * 7.0));
  float evolution = smoothstep(0.11, 0.75, uP);
  float weight = pigmentWeight(uv) * (1.0 - smoothstep(0.04, 0.90, uReveal));
  uvec2 px = uvec2(gl_FragCoord.xy);
  float tooth = fineHash(px) * 0.72 + fineHash(uvec2(px.x / 3u, px.y)) * 0.28;
  vec3 paper = uPaper * (1.0 + (tooth - 0.53) * 0.015);
  float secondary = isLine * (1.0 - nodal) * (0.069 + 0.123 * evolution);
  float spine = nodal * (0.16 + 0.44 * evolution + 0.06 * poised);
  float normalPx = abs(f) / max(length(field.yz / uCss), 0.00018);
  float nap = normalPx / mix(4.7, 2.45, evolution);
  float velvet = exp(-0.5 * nap * nap) * (0.031 + 0.097 * evolution) * (0.59 + 0.41 * tooth);
  paper = mix(paper, mix(uInk, uAccent, 0.37 + 0.13 * uDark), velvet * weight * mix(1.0, 0.78, uDark));
  paper = mix(paper, mix(uInk, uMethod, 0.20), secondary * weight * mix(1.0, 0.91, uDark));
  paper = mix(paper, mix(uAccent, uResult, smoothstep(0.0, 0.35, uReveal)), spine * weight);
  float dither = (fineHash(px) - fineHash(px + uvec2(171u, 893u))) * (0.75 / 255.0);
  color = vec4(clamp(paper + dither, 0.0, 1.0), 1.0);
}`;

const particleHeader = `${glsl}${resonance}
layout(location=0) in vec4 aState;

float grainHash(float x) {
  vec3 p = fract(vec3(x) * vec3(0.1031, 0.11369, 0.13787));
  p += dot(p, p.yzx + 19.19);
  return fract((p.x + p.y) * p.z);
}
`;

const moveGrain = `${particleHeader}
uniform vec4 uPointer;
uniform float uStep, uReset;
out vec4 vState;

float grainBand(float id, float order) {
  float bell = (grainHash(id + 113.0) + grainHash(id + 369.0) + grainHash(id + 581.0) - 1.5) * 2.0;
  return bell * mix(5.2, 2.75, order);
}

void main() {
  vec2 p = aState.xy, v = aState.zw;
  float id = float(gl_VertexID) + 1.0;
  float coherence = smoothstep(0.08, 0.86, uP);
  float offset = grainBand(id, coherence);
  if (uReset > 0.5) {
    vec2 projected = p;
    for (int i = 0; i < 6; i++) {
      vec3 f = fieldAt(projected);
      vec2 g = f.yz / uCss;
      vec2 jump = (f.x - offset * length(g)) * g / (dot(g, g) + 0.0000004);
      projected -= jump * min(1.0, 22.0 / max(length(jump), 1e-5)) / uCss;
    }
    float printed = smoothstep(0.85 - coherence, 1.08 - coherence, grainHash(id));
    p = mix(p, projected, printed * mix(0.73, 1.0, coherence));
  } else {
    vec3 f = fieldAt(p);
    vec2 g = f.yz / uCss;
    float nearLine = f.x / max(length(g), 1e-5) - offset;
    float readiness = smoothstep(0.0, 0.36, coherence - grainHash(id) * 0.57 + 0.16);
    vec2 force = -g / max(length(g), 1e-5) * clamp(nearLine * 0.013, -0.081, 0.081) * readiness;
    float drift = uTime * 0.42 + grainHash(id + 41.0) * 40.0;
    force += vec2(cos(drift), sin(drift * 0.83)) * mix(0.019, 0.0006, coherence);
    vec2 fromTitle = (p - uTitleQuiet.xy) * uCss / max(uTitleQuiet.zw * uCss, vec2(12.0));
    force += fromTitle / max(length(fromTitle), 1e-5) * titleShelter(p) * 0.12;
    if (uPointer.z > 0.0) {
      vec2 delta = (p - uPointer.xy) * uCss;
      float radius = length(delta);
      float crest = 14.0 + 95.0 * uPointer.w;
      float pulse = (radius - crest) / 34.0;
      float wave = exp(-pulse * pulse - uPointer.w * 1.55);
      force += delta / max(radius, 1.0) * wave * 0.17 * uPointer.z;
    }
    v = pow(0.922, uStep) * v + force * uStep;
    v *= min(1.0, 0.85 / max(length(v), 1e-5));
    p += v * uStep / uCss;
  }
  // Keep grains just outside the sheet rather than letting the nodal flow empty an edge.
  v *= 1.0 - step(vec2(0.525), abs(p - 0.5));
  vState = vec4(clamp(p, vec2(-0.025), vec2(1.025)), v);
  gl_Position = vec4(0.0);
}`;

const grainVertex = `${particleHeader}
uniform float uDpr, uReveal, uDark;
uniform vec3 uInk, uAccent, uResult;
out vec4 vPigment;
void main() {
  float id = float(gl_VertexID) + 1.0;
  vec2 p = aState.xy;
  vec3 f = fieldAt(p);
  float r = grainHash(id + 913.0);
  float departure = smoothstep(0.04, 1.0, uReveal);
  vec2 gradient = f.yz / uCss;
  vec2 normal = gradient / max(length(gradient), 1e-5);
  p += normal * (r > 0.5 ? 1.0 : -1.0) * (24.0 + r * 91.0) * departure / uCss;
  float distancePx = abs(f.x) / max(length(f.yz / uCss), 0.0001);
  float closeToSpine = 1.0 - smoothstep(1.6, 8.5, distancePx);
  float density = mix(0.42, 0.45, smoothstep(0.09, 0.81, uP));
  density *= mix(0.86, 1.06, closeToSpine) * mix(0.72, 1.02, r);
  density = mix(density, min(0.20, density * 0.56), uDark);
  vec3 accent = mix(uAccent, uResult, smoothstep(0.0, 0.35, uReveal));
  vec3 ink = mix(uInk, accent, 0.26 + (0.13 + 0.29 * r) * closeToSpine);
  vPigment = vec4(ink, density * pigmentWeight(p) * (1.0 - smoothstep(0.23, 0.99, uReveal)));
  gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
  gl_PointSize = mix(0.90, 1.50, r) * uDpr;
}`;

const grainFragment = `${glsl}
in vec4 vPigment;
out vec4 color;
void main() {
  vec2 q = 2.0 * gl_PointCoord - 1.0;
  float r = dot(q, q);
  color = vec4(vPigment.rgb, vPigment.a * exp(-2.58 * r) * (1.0 - smoothstep(0.45, 1.0, r)));
}`;

const feedbackFragment = `${glsl}out vec4 color;
void main() { color = vec4(0.0); }`;

function requireGL<T>(resource: T | null): T {
  if (resource === null) throw new Error("Unable to allocate a Chladni WebGL resource");
  return resource;
}

export function createFolioField(gl: WebGL2RenderingContext) {
  const releases: (() => void)[] = [];
  const dispose = () => {
    gl.useProgram(null);
    while (releases.length) releases.pop()!();
  };
  function program(label: string, vertex: string, fragment: string, transport = false) {
    const id = requireGL(gl.createProgram());
    releases.push(() => gl.deleteProgram(id));
    function attach(type: number, source: string) {
      const shader = requireGL(gl.createShader(type));
      try {
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          throw new Error(`${label} shader: ${gl.getShaderInfoLog(shader)}`);
        }
        gl.attachShader(id, shader);
      } finally {
        gl.deleteShader(shader);
      }
    }
    attach(gl.VERTEX_SHADER, vertex);
    attach(gl.FRAGMENT_SHADER, fragment);
    if (transport) gl.transformFeedbackVaryings(id, ["vState"], gl.INTERLEAVED_ATTRIBS);
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS)) throw new Error(`${label} link: ${gl.getProgramInfoLog(id)}`);
    const u: Record<string, WebGLUniformLocation | null> = Object.create(null);
    for (let i = 0; i < gl.getProgramParameter(id, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(id, i)!.name;
      u[name] = gl.getUniformLocation(id, name);
    }
    return { id, u };
  }

  function particleBuffer() {
    const buffer = requireGL(gl.createBuffer());
    releases.push(() => gl.deleteBuffer(buffer));
    const vao = requireGL(gl.createVertexArray());
    releases.push(() => gl.deleteVertexArray(vao));
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, GRAINS * 16, gl.DYNAMIC_COPY);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(0);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return { buffer, vao };
  }

  try {
    const sheet = program("Chladni contours", fullscreenVertex, contours);
    const move = program("Chladni transport", moveGrain, feedbackFragment, true);
    const paint = program("Chladni mezzotint", grainVertex, grainFragment);
    const original = particleBuffer();
    const states = [particleBuffer(), particleBuffer()] as const;
    const feedback = requireGL(gl.createTransformFeedback());
    releases.push(() => gl.deleteTransformFeedback(feedback));
    const initial = new Float32Array(GRAINS * 4);
    let state: 0 | 1 = 0;
    let seed = -1;
    let lastProgress = -1;
    let lastScale = 0;
    gl.disable(gl.DITHER); // The sheet applies its own triangular-PDF dither, once.

    function draw(frame: FolioFrame) {
      const { drawingBufferWidth: w, drawingBufferHeight: h } = gl;
      if (!w || !h) return;
      const { width, height, dpr, progress, time, reveal, palette, quiet } = frame;
      const changed = seed !== frame.seed;
      if (changed) {
        seed = frame.seed;
        let s = seed;
        const random = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 0x100000000;
        for (let i = 0; i < initial.length; i += 4) {
          initial[i] = random() * 1.04 - 0.02;
          initial[i + 1] = random() * 1.04 - 0.02;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, original.buffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, initial);
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
      }

      const [m0, m1, m2] = modeSet(seed);
      const first = smooth(0.17, 0.52, progress);
      const second = smooth(0.47, 0.73, progress);
      function bind({ id, u }: ReturnType<typeof program>) {
        gl.useProgram(id);
        gl.uniform2f(u.uCss ?? null, width, height);
        gl.uniform2fv(u.uMode0 ?? null, m0);
        gl.uniform2fv(u.uMode1 ?? null, m1);
        gl.uniform2fv(u.uMode2 ?? null, m2);
        gl.uniform3f(u.uMix ?? null, 1 - first, first - second, second);
        gl.uniform1f(u.uSeed ?? null, seed / 0x100000000);
        gl.uniform1f(u.uTime ?? null, time);
        gl.uniform1f(u.uP ?? null, progress);
        gl.uniform1f(u.uReveal ?? null, reveal);
        gl.uniform1f(u.uDark ?? null, Number(palette.dark));
        gl.uniform4fv(u.uTitleQuiet ?? null, quiet[0]);
        gl.uniform4fv(u.uIndexQuiet ?? null, quiet[1]);
        gl.uniform4fv(u.uColophonQuiet ?? null, quiet[2]);
      }

      const scale = Math.min(width, height) / Math.max(width, height);
      const reset = changed || (frame.still && (lastProgress !== progress || lastScale !== scale));
      lastProgress = progress;
      lastScale = scale;
      if (reset || (!frame.still && frame.dt > 0 && reveal === 0)) {
        bind(move);
        gl.uniform1f(move.u.uStep ?? null, Math.min(frame.dt * 60, 1));
        gl.uniform1f(move.u.uReset ?? null, Number(reset));
        gl.uniform4fv(move.u.uPointer ?? null, frame.pointer);
        gl.bindVertexArray(reset ? original.vao : states[state].vao);
        state = state === 0 ? 1 : 0;
        gl.enable(gl.RASTERIZER_DISCARD);
        gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, feedback);
        gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, states[state].buffer);
        gl.beginTransformFeedback(gl.POINTS);
        gl.drawArrays(gl.POINTS, 0, GRAINS);
        gl.endTransformFeedback();
        gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
        gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
        gl.disable(gl.RASTERIZER_DISCARD);
      }

      gl.viewport(0, 0, w, h);
      gl.bindVertexArray(null);
      bind(sheet);
      gl.uniform2f(sheet.u.uSize ?? null, w, h);
      gl.uniform3fv(sheet.u.uPaper ?? null, palette.paper);
      gl.uniform3fv(sheet.u.uInk ?? null, palette.ink);
      gl.uniform3fv(sheet.u.uAccent ?? null, palette.accent);
      gl.uniform3fv(sheet.u.uMethod ?? null, palette.method);
      gl.uniform3fv(sheet.u.uResult ?? null, palette.result);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      bind(paint);
      gl.uniform1f(paint.u.uDpr ?? null, dpr);
      gl.uniform3fv(paint.u.uInk ?? null, palette.ink);
      gl.uniform3fv(paint.u.uAccent ?? null, palette.accent);
      gl.uniform3fv(paint.u.uResult ?? null, palette.result);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(states[state].vao);
      gl.drawArrays(gl.POINTS, 0, GRAINS);
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
    }

    return { draw, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}

export function createFolioFallback(ctx: CanvasRenderingContext2D) {
  const step = 4;
  const levels = [-0.4, -0.2, 0, 0.2, 0.4];
  const corners = [[0, 0], [step, 0], [step, step], [0, step]] as const;
  const opacitySteps = 8;
  const color = (rgb: RGB) => `rgb(${rgb.map((c) => Math.round(255 * c)).join(" ")})`;
  let lastKey: string | undefined;

  return ({ width, height, dpr, palette, quiet, progress, seed, reveal }: FolioFrame) => {
    const band = progress < 0.42 ? 0 : progress < 0.65 ? 1 : 2;
    const revealed = Boolean(reveal);
    const paletteKey = [palette.paper, palette.ink, palette.accent, palette.method, palette.result, palette.dark].join(",");
    const quietKey = quiet.join(",");
    const key = `${width}/${height}/${dpr}/${band}/${revealed}/${seed}/${paletteKey}/${quietKey}`;
    if (key === lastKey) return;

    const [m, n] = modeSet(seed)[band];
    const scale = Math.PI / (Math.min(width, height) * SHEET_SCALE);
    const cols = Math.ceil(width / step) + 1, rows = Math.ceil(height / step) + 1;
    const grid = new Float64Array(cols * rows);
    for (let row = 0; row < rows; row++) {
      const b = (row * step - 0.47 * height) * scale;
      const mb = Math.cos(m * b), nb = Math.cos(n * b);
      for (let col = 0; col < cols; col++) {
        const a = (col * step - 0.50 * width) * scale;
        grid[row * cols + col] = 0.5 * (Math.cos(n * a) * mb + Math.cos(m * a) * nb);
      }
    }

    const nodal: Path2D[] = [], ink: Path2D[] = [];
    const values = new Float64Array(4), points = new Float64Array(8);
    const shelter = (x: number, y: number, [cx, cy, rx, ry]: QuietRect, config: typeof TITLE_QUIET | typeof CORNER_QUIET) => {
      const dx = Math.max(Math.abs(x - cx * width) - rx * width - config.padding[0], 0) / config.feather[0];
      const dy = Math.max(Math.abs(y - cy * height) - ry * height - config.padding[1], 0) / config.feather[1];
      return config.opacity * Math.exp(-dx * dx - dy * dy);
    };
    // March the cached grid once and keep one path per pigment and opacity.
    for (let row = 0; row < rows - 1; row++) for (let col = 0; col < cols - 1; col++) {
      const i = row * cols + col, x = col * step, y = row * step;
      values[0] = grid[i]!;
      values[1] = grid[i + 1]!;
      values[2] = grid[i + cols + 1]!;
      values[3] = grid[i + cols]!;
      const lo = Math.min(...values), hi = Math.max(...values);
      if (!levels.some((level) => level > lo && level <= hi)) continue;
      const cx = x + step / 2, cy = y + step / 2;
      const weight = (1 - shelter(cx, cy, quiet[0], TITLE_QUIET)) *
        (1 - Math.max(shelter(cx, cy, quiet[1], CORNER_QUIET), shelter(cx, cy, quiet[2], CORNER_QUIET)));
      const opacity = Math.round(weight * opacitySteps);
      if (!opacity) continue;

      for (const level of levels) {
        if (level <= lo || level > hi) continue;
        const paths = level === 0 ? nodal : ink;
        const path = paths[opacity] ??= new Path2D();
        let count = 0;
        for (let k = 0; k < 4; k++) {
          const next = (k + 1) % 4, a = values[k]!, b = values[next]!;
          if ((a < level) === (b < level)) continue;
          const [sx, sy] = corners[k]!, [ex, ey] = corners[next]!, t = (level - a) / (b - a);
          points[count++] = x + sx + (ex - sx) * t;
          points[count++] = y + sy + (ey - sy) * t;
        }
        for (let k = 0; k < count; k += 4) {
          path.moveTo(points[k]!, points[k + 1]!);
          path.lineTo(points[k + 2]!, points[k + 3]!);
        }
      }
    }

    ctx.setTransform(ctx.canvas.width / width, 0, 0, ctx.canvas.height / height, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = color(palette.paper);
    ctx.fillRect(0, 0, width, height);
    ctx.lineWidth = 0.75;
    const stroke = (paths: Path2D[], pigment: RGB, alpha: number) => {
      ctx.strokeStyle = color(pigment);
      paths.forEach((path, opacity) => {
        ctx.globalAlpha = alpha * opacity / opacitySteps;
        ctx.stroke(path);
      });
    };
    stroke(ink, palette.ink, 0.10);
    stroke(nodal, revealed ? palette.result : palette.accent, 0.25);
    lastKey = key;
  };
}
