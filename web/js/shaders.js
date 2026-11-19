// GLSL for the journey viewer. Mirrors src/worldwalk/render.py — keep in sync.
//
// Conventions (see src/worldwalk/geometry.py):
//   direction = (cos p sin y, sin p, cos p cos y), y = yaw (right-positive), p = pitch (up-positive)
//   equirect u = 0.5 + yaw/360, v = 0.5 - pitch/180 (v = 0 is the top row)
//   a panorama's levelling matrix R (row-major in JSON) is uploaded as-is, so
//   GLSL sees R^T and `R^T * d` gives the direction in the original image.

export const MAX_SEG = 5;
export const MAX_TR = 4;
export const SEAM_N = 33;

export const VERT = `#version 300 es
in vec2 aPos;
out vec2 vNdc;
void main() {
  vNdc = aPos;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

export const FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;

in vec2 vNdc;
out vec4 fragColor;

#define MAX_SEG ${MAX_SEG}
#define MAX_TR ${MAX_TR}
#define SEAM_N ${SEAM_N}

uniform sampler2DArray uPanos;
uniform sampler2D uFlow0;
uniform sampler2D uFlow1;
uniform sampler2D uFlow2;
uniform sampler2D uFlow3;

uniform float uYaw;
uniform float uPitch;
uniform vec2 uTan;
uniform float uLod;

uniform int uNumSeg;
uniform float uSegOffset[MAX_SEG];
uniform float uSegLayer[MAX_SEG];
uniform mat3 uSegLevel[MAX_SEG];

uniform int uNumTr;
uniform float uTrCenter[MAX_TR];
uniform float uTrWidth[MAX_TR];
uniform float uTrYawA[MAX_TR];
uniform float uTrYawB[MAX_TR];
uniform vec2 uTrAlign[MAX_TR];
uniform vec3 uTrMuA[MAX_TR];
uniform vec3 uTrSdA[MAX_TR];
uniform vec3 uTrMuB[MAX_TR];
uniform vec3 uTrSdB[MAX_TR];
uniform float uTrSeam[MAX_TR * SEAM_N];
uniform vec2 uTrSeamPitch[MAX_TR];
uniform vec4 uTrFlow[MAX_TR];   // x_half, pitch_lo, pitch_hi, has_flow

uniform int uMethod;    // 0 cut 1 linear 2 cosine 3 multiband 4 seam 5 seam+multiband
uniform int uAlign;     // 0 none 1 similarity 2 flow
uniform bool uColor;
uniform bool uLinear;
uniform float uWidthScale;
uniform float uColorWindow;
uniform float uSeamWidth;
uniform int uBands;
uniform bool uShowSeams;

const float PI = 3.141592653589793;
const float DEG = PI / 180.0;

vec3 toLinear(vec3 c) {
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec3 toSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

vec3 rawSample(int s, float yawDeg, float pitchDeg, float lod) {
  float layer = uSegLayer[s];
  if (layer < 0.0) {
    // Not loaded yet: quiet placeholder with a horizon hint.
    return pitchDeg > 0.0 ? vec3(0.16, 0.18, 0.22) : vec3(0.10, 0.10, 0.11);
  }
  float y = yawDeg * DEG;
  float p = clamp(pitchDeg, -90.0, 90.0) * DEG;
  vec3 d = vec3(cos(p) * sin(y), sin(p), cos(p) * cos(y));
  d = uSegLevel[s] * d;
  vec2 uv = vec2(fract(0.5 + atan(d.x, d.z) / (2.0 * PI)), 0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI);
  return textureLod(uPanos, vec3(uv, layer), lod).rgb;
}

// Colour correction of segment s at global yaw phi (input/output linear RGB).
vec3 correctSide(vec3 c, int j, bool sideA, float phi) {
  float wc = uTrWidth[j] * uWidthScale * uColorWindow * 0.5;
  float x = phi - uTrCenter[j];
  float k = sideA ? clamp((x + wc) / wc, 0.0, 1.0) : clamp((wc - x) / wc, 0.0, 1.0);
  if (k <= 0.0) return c;
  vec3 muS = sideA ? uTrMuA[j] : uTrMuB[j];
  vec3 sdS = sideA ? uTrSdA[j] : uTrSdB[j];
  vec3 muM = 0.5 * (uTrMuA[j] + uTrMuB[j]);
  vec3 sdM = sqrt(uTrSdA[j] * uTrSdB[j]);
  vec3 gain = clamp(sdM / max(sdS, vec3(1e-4)), 0.5, 2.0);
  return (c - muS) * (1.0 + k * (gain - 1.0)) + muS + k * (muM - muS);
}

vec3 correct(vec3 lin, int s, float phi) {
  if (!uColor) return lin;
  if (s < uNumTr) lin = correctSide(lin, s, true, phi);
  if (s >= 1) lin = correctSide(lin, s - 1, false, phi);
  return lin;
}

// Sample segment s and return colour in the blending space.
vec3 segSample(int s, float yawDeg, float pitchDeg, float lod, float phi) {
  vec3 lin = toLinear(rawSample(s, yawDeg, pitchDeg, lod));
  lin = correct(lin, s, phi);
  return uLinear ? lin : toSrgb(lin);
}

vec2 flowAt(int j, float x, float y) {
  vec4 f = uTrFlow[j];
  if (f.w < 0.5) return vec2(0.0);
  vec2 uv = vec2((x + f.x) / (2.0 * f.x), (f.z - y) / (f.z - f.y));
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) return vec2(0.0);
  if (j == 0) return texture(uFlow0, uv).rg;
  if (j == 1) return texture(uFlow1, uv).rg;
  if (j == 2) return texture(uFlow2, uv).rg;
  return texture(uFlow3, uv).rg;
}

vec2 displacement(int j, float x, float y) {
  if (uAlign == 0) return vec2(0.0);
  vec2 p = vec2(x, y);
  if (uAlign == 2) p += flowAt(j, x, y);
  float s = uTrAlign[j].x;
  return vec2(s * p.x - x, s * p.y + uTrAlign[j].y - y);
}

float seamAt(int j, float pitch) {
  vec2 r = uTrSeamPitch[j];
  float f = clamp((pitch - r.x) / (r.y - r.x), 0.0, 1.0) * float(SEAM_N - 1);
  int i0 = int(floor(f));
  int i1 = min(i0 + 1, SEAM_N - 1);
  return mix(uTrSeam[j * SEAM_N + i0], uTrSeam[j * SEAM_N + i1], fract(f));
}

vec3 renderTransition(int j, float phi, float pitch) {
  float W = uTrWidth[j] * uWidthScale;
  float x = phi - uTrCenter[j];
  float y = pitch;
  float tg = 0.5 - 0.5 * cos(PI * clamp(x / W + 0.5, 0.0, 1.0));
  vec2 D = displacement(j, x, y);
  vec2 pa = vec2(x, y) + tg * D;
  vec2 pb = vec2(x, y) - (1.0 - tg) * D;
  float yawA = uTrYawA[j] + pa.x;
  float yawB = uTrYawB[j] + pb.x;
  int sa = j;
  int sb = j + 1;
  float seam = (uMethod >= 4) ? seamAt(j, y) : 0.0;

  vec3 res;
  if (uMethod == 3 || uMethod == 5) {
    // Band-limited blend using mip levels as the Gaussian pyramid.
    res = vec3(0.0);
    vec3 ga = segSample(sa, yawA, pa.y, uLod, phi);
    vec3 gb = segSample(sb, yawB, pb.y, uLod, phi);
    for (int k = 0; k < 8; k++) {
      if (k >= uBands) break;
      float lod = uLod + float(k + 1);
      vec3 na = segSample(sa, yawA, pa.y, lod, phi);
      vec3 nb = segSample(sb, yawB, pb.y, lod, phi);
      float wk = W * exp2(float(k - uBands + 1));
      float w = smoothstep(0.0, 1.0, (x - seam) / wk + 0.5);
      res += mix(ga - na, gb - nb, w);
      ga = na;
      gb = nb;
    }
    float w = smoothstep(0.0, 1.0, (x - seam) / W + 0.5);
    res += mix(ga, gb, w);
  } else {
    vec3 A = segSample(sa, yawA, pa.y, uLod, phi);
    vec3 B = segSample(sb, yawB, pb.y, uLod, phi);
    float w;
    if (uMethod == 0) w = x > 0.0 ? 1.0 : 0.0;
    else if (uMethod == 1) w = clamp(x / W + 0.5, 0.0, 1.0);
    else if (uMethod == 2) w = tg;
    else w = smoothstep(0.0, 1.0, (x - seam) / uSeamWidth + 0.5);
    res = mix(A, B, w);
  }
  vec3 outc = uLinear ? toSrgb(res) : clamp(res, 0.0, 1.0);
  if (uShowSeams) {
    float edge = 1.0 - smoothstep(0.0, 0.35, abs(abs(x) - W * 0.5));
    float sm = (uMethod >= 4) ? 1.0 - smoothstep(0.0, 0.35, abs(x - seam)) : 0.0;
    outc = mix(outc, vec3(1.0, 0.71, 0.33), 0.85 * max(edge, sm));
  }
  return outc;
}

void main() {
  vec3 r = normalize(vec3(vNdc.x * uTan.x, vNdc.y * uTan.y, 1.0));
  float cp = cos(uPitch * DEG);
  float sp = sin(uPitch * DEG);
  vec3 d = vec3(r.x, r.y * cp + r.z * sp, -r.y * sp + r.z * cp);
  float phi = uYaw + atan(d.x, d.z) / DEG;
  float pitch = asin(clamp(d.y, -1.0, 1.0)) / DEG;

  if (uNumTr == 0) {
    vec3 c = segSample(0, phi + uSegOffset[0], pitch, uLod, phi);
    fragColor = vec4(uLinear ? toSrgb(c) : c, 1.0);
    return;
  }
  int ti = 0;
  float best = 1e9;
  for (int j = 0; j < MAX_TR; j++) {
    if (j >= uNumTr) break;
    float dd = abs(phi - uTrCenter[j]);
    if (dd < best) { best = dd; ti = j; }
  }
  fragColor = vec4(renderTransition(ti, phi, pitch), 1.0);
}`;
