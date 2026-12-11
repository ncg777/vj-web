#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform int uMedusaCount;
uniform int uBellRibs;
uniform int uTentacles;
uniform float uBellSize;
uniform float uPulse;
uniform float uRiseSpeed;
uniform float uTentacleLength;
uniform float uTentacleSway;
uniform float uTransparency;
uniform float uGlow;
uniform float uMarineSnow;
uniform float uHue;
uniform float uSeed;

const float TAU = 6.28318530718;

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

float hash11(float value) {
  return fract(sin(value * 127.17 + uSeed * 0.000019) * 43758.5453);
}

float hash21(vec2 point) {
  point += fract(uSeed * 0.000001) * 17.31;
  vec3 p = fract(vec3(point.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float noise(vec2 point) {
  vec2 cell = floor(point);
  vec2 local = fract(point);
  local = local * local * (3.0 - 2.0 * local);
  return mix(
    mix(hash21(cell), hash21(cell + vec2(1.0, 0.0)), local.x),
    mix(hash21(cell + vec2(0.0, 1.0)), hash21(cell + vec2(1.0)), local.x),
    local.y
  );
}

float fbm(vec2 point) {
  float value = 0.0;
  float amplitude = 0.52;
  for (int octave = 0; octave < 5; octave++) {
    value += amplitude * noise(point);
    point = rotate2d(0.61) * point * 2.03 + vec2(1.7, -2.1);
    amplitude *= 0.49;
  }
  return value;
}

vec3 medusaPalette(float phase) {
  vec3 spectrum = 0.5 + 0.5 * cos(TAU * (phase + vec3(0.0, 0.33, 0.67)));
  return 0.08 + 0.92 * spectrum * spectrum;
}

float plasmaSparks(float angle, float radius, float time, float id) {
  const float sectors = 27.0;
  float sweptAngle = angle / TAU + radius * 0.18 - time * 0.045;
  float sector = fract(sweptAngle) * sectors;
  float seed = hash21(vec2(floor(sector), id + 13.0));
  float sectorOffset = fract(sector);
  float flight = fract(time * (0.52 + 0.65 * seed) + seed * 13.0);
  float sparkRadius = 0.245 + flight * (0.26 + seed * 0.22);
  float along = (radius - sparkRadius) * (75.0 - 35.0 * flight);
  float across = (sectorOffset - mix(0.28, 0.72, seed)) * 10.0;
  vec2 sparkPoint = vec2(along, across);
  float spark = exp(-dot(sparkPoint, sparkPoint));
  return spark * smoothstep(0.0, 0.12, flight) * (1.0 - smoothstep(0.45, 1.0, flight))
    * smoothstep(0.0, 0.18, sectorOffset) * (1.0 - smoothstep(0.82, 1.0, sectorOffset));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;
  float aspect = uResolution.x / uResolution.y;
  float pixelSize = 2.0 * uZoom / uResolution.y;

  float depthNoise = fbm(point * 1.25 + vec2(time * 0.018, -time * 0.025));
  float verticalDepth = clamp(gl_FragCoord.y / uResolution.y, 0.0, 1.0);
  vec3 color = mix(vec3(0.001, 0.004, 0.016), vec3(0.004, 0.032, 0.055), verticalDepth);
  color += vec3(0.005, 0.025, 0.04) * depthNoise;

  float causticA = pow(1.0 - abs(sin(point.x * 2.8 + depthNoise * 5.0 + time * 0.12)), 10.0);
  float causticB = pow(1.0 - abs(sin(point.x * 4.1 - depthNoise * 4.0 - time * 0.09)), 12.0);
  float surfaceFade = smoothstep(-0.7, 1.25, point.y);
  color += vec3(0.02, 0.12, 0.16) * (causticA + causticB) * surfaceFade * 0.28;

  vec3 medusaLight = vec3(0.0);
  float medusaMask = 0.0;

  for (int medusaIndex = 0; medusaIndex < 8; medusaIndex++) {
    if (medusaIndex >= uMedusaCount) {
      break;
    }

    float fi = float(medusaIndex);
    float randomA = hash11(fi + 3.0);
    float randomB = hash11(fi + 27.0);
    float randomC = hash11(fi + 61.0);
    float phase = fi * 2.399963 + randomA * 1.5;
    float swimRate = 0.83 + randomB * 0.69;
    float dartRate = 1.85 + randomC * 0.9;
    float sweep = time * swimRate + phase;
    float dart = time * dartRate - phase * 1.7;
    float riseCycle = fract((time * uRiseSpeed * (0.58 + randomA * 0.32) + phase) / TAU);
    float rise = smoothstep(0.0, 0.72, riseCycle) - smoothstep(0.72, 1.0, riseCycle);
    float crossCurrent = cos(sweep) * 0.68 * swimRate + cos(dart) * 0.19 * dartRate;
    vec2 center = vec2(
      clamp(aspect, 0.45, 3.0) * (0.68 * sin(sweep) + 0.19 * sin(dart)),
      0.1 + 0.92 * (rise - 0.5) + 0.35 * cos(dart + randomB * TAU)
    );
    float depth = 0.87 + 0.18 * randomC + 0.23 * cos(sweep * 0.67 + phase);
    float scale = uBellSize * depth;
    float breathing = sin(time * (2.7 + randomB * 1.6) * uPulse + phase);
    float bank = -crossCurrent * 0.7 + sin(dart + phase) * 0.34;
    vec2 local = rotate2d(bank) * ((point - center) / scale);
    local *= vec2(1.0 + breathing * 0.16, 1.0 - breathing * 0.21);

    // Both the corona and the longest possible sweep of the tendrils fit inside this bound.
    float tailWidth = 0.32 + uTentacleSway * 0.45;
    if (abs(local.x) > max(0.85, tailWidth) || local.y > 0.88 || local.y < -uTentacleLength) {
      continue;
    }

    float plasmaTime = time * (1.0 + randomB * 0.7);
    float eruption = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(plasmaTime * 2.1 + phase), 3.0);
    float antialias = max(pixelSize / scale, 0.0015);

    float radius = length(vec2(local.x, (local.y - 0.025) * 0.9));
    float skirtY = -0.075
      + 0.018 * cos(local.x * 68.0 + phase)
      + breathing * 0.012;
    float domeDistance = radius - 0.235;
    float dome = 1.0 - smoothstep(-antialias, antialias, domeDistance);
    float aboveSkirt = smoothstep(skirtY - antialias, skirtY + antialias, local.y);
    float bellBody = dome * aboveSkirt;
    float domeEdge = exp(-abs(domeDistance) / (0.012 + antialias)) * aboveSkirt;
    float skirtEdge = exp(-abs(local.y - skirtY) / (0.008 + antialias))
      * (1.0 - smoothstep(0.19, 0.245, abs(local.x)));

    vec2 bellPoint = local - vec2(0.0, 0.025);
    float bellAngle = atan(bellPoint.y, bellPoint.x);
    float ribs = pow(1.0 - abs(sin(bellAngle * float(uBellRibs) + phase + radius * 3.0)), 12.0);
    ribs *= bellBody * smoothstep(0.035, 0.22, radius);
    float organRing = exp(-abs(length(local * vec2(0.82, 1.55)) - 0.082) * 95.0) * bellBody;
    float organCore = exp(-length(local * vec2(0.75, 1.5)) * 52.0) * bellBody;

    float hue = uHue + randomA * 0.55 + time * 0.018;
    vec3 coldColor = medusaPalette(hue + 0.38);
    vec3 hotColor = medusaPalette(hue) * 0.82 + vec3(0.18, 0.025, 0.055);
    vec3 whiteHeat = mix(hotColor, vec3(1.0, 0.91, 0.82), 0.78);
    float intensity = mix(0.75, 1.15, randomC);
    float membrane = bellBody * (0.09 + depthNoise * 0.14) * uTransparency;
    vec3 light = coldColor * (ribs * 0.46 + organRing * 0.85);
    light += whiteHeat * organCore * (1.3 + eruption);
    light += mix(hotColor, whiteHeat, eruption * 0.75) * (domeEdge + skirtEdge * 0.9);

    if (radius < 0.76 && local.y > -0.24) {
      vec2 flamePoint = bellPoint * 18.0 - vec2(0.45, 2.6) * plasmaTime;
      float turbulence = noise(flamePoint + phase) * 0.72
        + noise(flamePoint * 2.3 + vec2(plasmaTime, -phase)) * 0.28;
      float tongue = 0.5 + 0.5 * sin(bellAngle * 11.0 - radius * 24.0 + plasmaTime * 3.4 + turbulence * 5.0);
      float reach = (0.12 + 0.24 * eruption) * (0.32 + 0.68 * tongue) * (0.45 + turbulence);
      float outsideBell = smoothstep(-0.02, 0.018, domeDistance);
      float aboveRim = smoothstep(-0.24, 0.015, local.y);
      float corona = outsideBell * aboveRim * (1.0 - smoothstep(0.0, reach, domeDistance));
      float filament = 1.0 - abs(sin(bellAngle * 19.0 + radius * 31.0 - plasmaTime * 4.2 + turbulence * 7.0));
      float veins = bellBody * filament * filament * smoothstep(0.02, 0.2, radius);
      float heat = pow(filament, 4.0) * (0.45 + turbulence);
      float sparks = plasmaSparks(bellAngle, radius, plasmaTime, fi) * aboveRim;
      float halo = exp(-max(domeDistance, 0.0) * 8.5) * aboveRim
        * (1.0 - smoothstep(0.49, 0.76, radius));

      light += coldColor * (halo * 0.14 + veins * 0.45);
      light += hotColor * (corona * (0.36 + turbulence * 0.62) + halo * eruption * 0.16);
      light += whiteHeat * (corona * heat * (0.55 + eruption * 1.2) + veins * 0.22);
      light += mix(hotColor, whiteHeat, 0.65) * sparks * (0.9 + eruption * 1.75);
    }

    float tentacleGlow = 0.0;
    if (local.y < -0.015 && local.y > -uTentacleLength && abs(local.x) < tailWidth) {
      float tailProgress = clamp((-local.y - 0.065) / (uTentacleLength - 0.065), 0.0, 1.0);
      float sway = uTentacleSway * tailProgress;
      float wake = (-crossCurrent * 0.12 + sin(tailProgress * 5.0 - dart) * 0.105) * sway;
      float fade = (1.0 - smoothstep(-0.055, -0.015, local.y)) * (1.0 - tailProgress * 0.4);
      float chargeGlow = 0.0;
      float tailHalo = 0.0;
      for (int tentacleIndex = 0; tentacleIndex < 10; tentacleIndex++) {
        if (tentacleIndex >= uTentacles) {
          break;
        }
        float fj = float(tentacleIndex);
        float strandPhase = phase + fj * 1.73;
        float anchor = fj / max(float(uTentacles - 1), 1.0) - 0.5;
        float strandX = anchor * (0.34 + tailProgress * 0.13) + wake;
        strandX += sway * (sin(local.y * 13.0 + plasmaTime * 4.0 + strandPhase) * 0.13
          + sin(local.y * 32.0 - plasmaTime * 5.7 + strandPhase) * 0.036);
        float tip = 0.79 + 0.21 * sin(strandPhase) * sin(strandPhase);
        float strandFade = fade * (1.0 - smoothstep(tip - 0.20, tip, tailProgress));
        float distance = abs(local.x - strandX);
        float strand = exp(-distance / (0.005 + antialias)) * strandFade;
        float charge = pow(0.5 + 0.5 * sin(tailProgress * 29.0 - plasmaTime * 9.4 + strandPhase), 8.0);
        tentacleGlow += strand;
        chargeGlow += strand * charge;
        tailHalo += exp(-distance * 38.0) * strandFade * (0.075 + charge * 0.19);
      }
      light += coldColor * tailHalo;
      light += mix(hotColor, coldColor, 0.25) * tentacleGlow * 0.57;
      light += whiteHeat * chargeGlow * (0.85 + eruption);
    }

    medusaLight += (light * uGlow + coldColor * membrane) * intensity;
    medusaMask += bellBody * 0.18 + tentacleGlow * 0.06;
  }

  vec2 snowPoint = point * vec2(15.0, 11.0) + vec2(0.0, time * (0.18 + uRiseSpeed * 0.12));
  vec2 snowCell = floor(snowPoint);
  vec2 snowLocal = fract(snowPoint) - 0.5;
  vec2 snowOffset = vec2(hash21(snowCell), hash21(snowCell + 7.13)) - 0.5;
  float snowDistance = length(snowLocal - snowOffset * 0.72);
  float snow = exp(-snowDistance * 48.0) * step(0.58, hash21(snowCell + 19.7));
  snow *= 0.55 + 0.45 * sin(time * 1.7 + hash21(snowCell) * TAU);

  color *= 1.0 - clamp(medusaMask, 0.0, 0.42);
  color += medusaLight;
  color += vec3(0.42, 0.78, 1.0) * snow * uMarineSnow * 0.65;
  color *= 1.0 - smoothstep(0.65, 1.75, length(point * vec2(1.0 / max(1.0, aspect), 1.0))) * 0.3;
  color = 1.0 - exp(-color * 1.3);
  color = pow(max(color, 0.0), vec3(0.86));
  outColor = vec4(color, 1.0);
}
