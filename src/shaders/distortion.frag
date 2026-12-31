#version 300 es
precision highp float;
uniform sampler2D uScene, uHistory, uSpectrum, uMotion;
uniform float uImpact;
uniform vec2 uResolution;
uniform float uTime, uAmount, uScale, uColor, uPersistence, uSensitivity, uDelta;
uniform int uMode, uHasAudio;
out vec4 fragColor;
float band(float x) { return min(1.5, texture(uSpectrum, vec2(x, 0.5)).r * uSensitivity); }
vec2 mirrorUV(vec2 uv) { return 1.0 - abs(mod(uv, 2.0) - 1.0); }

// Red, green, blue and alpha carry bass, mids, highs and attack. Delay is
// measured in seconds. With no track, preview the same geometry on a pulse.
vec4 motion(float delay) {
  vec4 m;
  if (uHasAudio == 1) {
    m = texture(uMotion, vec2((delay * 60.0 + 0.5) / 64.0, 0.5));
  } else {
    float t = uTime - delay;
    float pulse = exp(-6.0 * fract(t * 1.4));
    m = vec4(0.15 + 0.38 * pulse, 0.28 + 0.14 * sin(t * 2.1),
             0.13 + 0.2 * exp(-8.0 * fract(t * 2.8)), pulse);
  }
  m *= uSensitivity;
  m.a *= uImpact;
  // A soft knee keeps peaks responsive on dense or heavily mastered tracks.
  return m / (0.65 + m);
}

mat2 turn(float a) {
  float c = cos(a), s = sin(a);
  return mat2(c, s, -s, c);
}

vec3 refractScene(vec2 point, vec2 fringe, vec2 aspect) {
  vec2 uv = 0.5 + point / aspect;
  vec2 shift = fringe * uAmount * uColor / aspect;
  return vec3(texture(uScene, mirrorUV(uv + shift)).r,
              texture(uScene, mirrorUV(uv)).g,
              texture(uScene, mirrorUV(uv - shift)).b);
}

vec3 reactive(vec2 p, vec2 aspect) {
  vec4 now = motion(0.0);
  float bass = now.r, mid = now.g, high = now.b, hit = now.a;
  float r = length(p);
  // Fade directional offsets at the origin, where a radial normal is undefined.
  vec2 dir = p * inversesqrt(dot(p, p) + 0.0025);
  vec2 tangent = vec2(-dir.y, dir.x);
  float a = r > 0.0 ? atan(p.y, p.x) : 0.0;
  float reach = r / (0.5 * length(aspect));
  float memory = mix(0.15, 0.95, uPersistence);
  vec2 q, fringe;
  float light = 0.0;

  if (uMode == 3) {
    // Shockwave. Successive attacks coexist at different distances from the
    // centre. A signed pressure gradient compresses then releases the image.
    float delay = reach * memory;
    vec4 wave = motion(delay);
    vec4 outer = motion(delay + 0.065);
    float slope = wave.a - outer.a;
    float crest = wave.a * (1.0 - 0.55 * reach);
    float rings = sin(r * uScale * 9.0 - wave.r * 5.0 + mid * 3.0);
    float lift = 0.38 * bass + 0.34 * hit;
    q = p * (1.0 - uAmount * lift);
    q += uAmount * (dir * (0.19 * slope + 0.045 * rings * (wave.r + high))
         + tangent * (0.12 * mid * sin(r * uScale * 3.0 + wave.g * 6.0)));
    fringe = dir * (0.065 * crest + 0.026 * high) + tangent * 0.012 * mid;
    light = crest * 0.65;
  } else if (uMode == 4) {
    // Resonant silk. Two travelling, cross-coupled waves bend the scene
    // like a membrane. High frequencies put fine pleats in the fabric.
    vec2 travel = vec2(p.x / aspect.x, -p.y) + 0.5;
    travel += 0.055 * sin(p.yx * 6.0 + vec2(mid, bass) * 2.0);
    vec4 x = motion(clamp(travel.x, 0.0, 1.0) * memory);
    vec4 y = motion(clamp(travel.y, 0.0, 1.0) * memory);
    float k = uScale * 2.5;
    float row = sin(k * p.y + 4.0 * y.g + 2.0 * bass + uTime * 0.54);
    float col = sin(k * p.x + 2.5 * row * mid - 4.0 * x.r - uTime * 0.42);
    vec2 bend = vec2(row, col) * vec2(0.20 * (mid + y.a), 0.24 * (bass + x.a));
    vec2 pleat = sin(k * 3.0 * (p.yx + bend) + 5.0 * vec2(y.b, x.b));
    q = p + uAmount * (bend + 0.038 * high * pleat + 0.15 * hit * vec2(col, -row));
    fringe = bend * 0.19 + pleat * high * 0.032;
    light = 0.30 * high * abs(pleat.x - pleat.y);
  } else if (uMode == 5) {
    // Prism fault. A staggered field of glass tiles hinges at each centre.
    // Stable cell IDs keep the cuts still until the music moves them.
    float density = 1.8 * uScale;
    vec2 grid = turn(0.48) * p * density;
    grid.x += 0.5 * mod(floor(grid.y), 2.0);
    vec2 id = floor(grid);
    vec2 local = fract(grid) - 0.5;
    float seed = fract(52.982 * fract(dot(id, vec2(0.06711, 0.00584))));
    vec4 echo = motion(seed * memory);
    float note = uHasAudio == 1 ? band(seed) : echo.g;
    float hinge = (seed - 0.5) * (2.5 * mid + 3.0 * echo.a + 1.8 * note);
    vec2 piece = (turn(hinge) * local - local) / density;
    float slide = (seed - 0.5) * (0.38 * hit + 0.25 * high + 0.22 * note);
    q = p * (1.0 - 0.32 * bass * uAmount) + uAmount * turn(-0.48) * (piece + vec2(slide, 0.13 * (echo.r - bass)));
    fringe = turn(-0.48) * vec2(slide * 0.48, 0.025 * (high + echo.a));
    light = (echo.a + high) * 0.38 * smoothstep(0.43, 0.5, max(abs(local.x), abs(local.y)));
  } else {
    // Gravity well. A spiralling lens throws a second, counter-rotating
    // image along its rim, using an earlier instant of the same soundtrack.
    vec4 echo = motion((1.0 - reach) * memory);
    float lens = 1.0 / (1.0 + r * r * uScale * 4.0);
    float orbit = sin(a * 7.0 + r * uScale * 3.0 + 4.0 * echo.g);
    float twist = lens * (3.6 * mid + 2.5 * echo.a + 0.65 * high * orbit);
    float pull = (bass * 1.45 + hit) * lens - 0.42 * echo.r;
    q = turn(twist * uAmount) * p * (1.0 + pull * uAmount);
    fringe = tangent * 0.065 * (high + hit) + dir * 0.045 * echo.a;
    float rim = exp(-18.0 * abs(lens - 0.45 + 0.12 * orbit * mid));
    vec3 glow = refractScene(turn(-twist * uAmount) * p * (1.0 - 0.5 * bass), -fringe, aspect);
    vec3 base = refractScene(q, fringe, aspect);
    return base + (1.0 - base) * glow * rim * uAmount * (echo.a + high);
  }
  return refractScene(q, fringe, aspect) * (1.0 + light * uAmount);
}

void main() {
  vec2 uv = gl_FragCoord.xy / uResolution;
  vec2 aspect = vec2(uResolution.x / uResolution.y, 1.0);
  vec2 p = (uv - 0.5) * aspect;
  if (uMode >= 3) {
    fragColor = vec4(reactive(p, aspect), 1.0);
    return;
  }
  float radius = length(p), angle = atan(p.y, p.x);
  float bass = (band(0.08) + band(0.18)) * 0.5;
  float energy = (bass + band(0.45) + band(0.75)) / 3.0;
  float drive = uHasAudio == 1 ? energy : 0.45;
  float spectral = uHasAudio == 1 ? band(fract(radius * 0.6 + angle / 6.28318)) : 0.3;
  float t = uTime;
  vec2 flow = vec2(sin(p.y * uScale + t * 0.7 + spectral * 5.0), cos(p.x * uScale - t * 0.6 + bass * 4.0));
  float ripple = sin(radius * uScale * 8.0 - t * 3.0 + spectral * 8.0);
  vec2 warped = uv + (flow * 0.055 * drive + normalize(p + 0.0001) * ripple * 0.025 * spectral) * uAmount / aspect;
  if (uMode == 1) {
    float sectors = max(3.0, floor(uScale * 2.0));
    float wedge = 6.28318 / sectors;
    float a = abs(mod(angle + t * 0.08 + bass * 0.4, wedge) - wedge * 0.5);
    vec2 folded = vec2(cos(a), sin(a)) * radius * (1.0 + drive * 0.15);
    warped = mix(warped, folded / aspect + 0.5, uAmount);
  }
  vec2 split = (flow + p) * uColor * uAmount * (0.002 + drive * 0.018) / aspect;
  vec3 color = vec3(texture(uScene, mirrorUV(warped + split)).r, texture(uScene, mirrorUV(warped)).g, texture(uScene, mirrorUV(warped - split)).b);
  if (uMode == 2) {
    float rotation = uDelta * (0.12 + bass * 0.3);
    mat2 rot = mat2(cos(rotation), -sin(rotation), sin(rotation), cos(rotation));
    vec2 historyUV = rot * p * (1.0 - uDelta * (0.12 + drive * 0.2)) / aspect + 0.5;
    vec4 history = texture(uHistory, mirrorUV(historyUV));
    float retention = pow(uPersistence * 0.97, max(0.001, uDelta) * 60.0);
    color = mix(color, history.rgb, retention * uAmount * history.a);
  }
  fragColor = vec4(color, 1.0);
}
