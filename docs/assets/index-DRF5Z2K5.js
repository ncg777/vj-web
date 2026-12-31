var Dn=Object.defineProperty;var Mn=(e,t,n)=>t in e?Dn(e,t,{enumerable:!0,configurable:!0,writable:!0,value:n}):e[t]=n;var C=(e,t,n)=>Mn(e,typeof t!="symbol"?t+"":t,n);(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const i of document.querySelectorAll('link[rel="modulepreload"]'))a(i);new MutationObserver(i=>{for(const o of i)if(o.type==="childList")for(const l of o.addedNodes)l.tagName==="LINK"&&l.rel==="modulepreload"&&a(l)}).observe(document,{childList:!0,subtree:!0});function n(i){const o={};return i.integrity&&(o.integrity=i.integrity),i.referrerPolicy&&(o.referrerPolicy=i.referrerPolicy),i.crossOrigin==="use-credentials"?o.credentials="include":i.crossOrigin==="anonymous"?o.credentials="omit":o.credentials="same-origin",o}function a(i){if(i.ep)return;i.ep=!0;const o=n(i);fetch(i.href,o)}})();class En{constructor(){C(this,"player",new Audio);C(this,"buffer");C(this,"url");C(this,"frames",new Float32Array);C(this,"motion",new Float32Array(0));C(this,"history",new Uint8Array(64*4));C(this,"generation",0);C(this,"context");C(this,"destination");C(this,"gain");C(this,"bands",new Float32Array(64));this.player.loop=!0}async load(t){const n=++this.generation,a=this.context??(this.context=new AudioContext),i=await a.decodeAudioData(await t.arrayBuffer());if(i.duration>3600)throw new Error("Choose an audio file no longer than one hour.");const o=await Gn(i);if(n!==this.generation)return!1;if(this.player.pause(),this.url&&URL.revokeObjectURL(this.url),this.url=URL.createObjectURL(t),this.player.src=this.url,this.buffer=i,this.frames=o,this.motion=zn(o),!this.destination){const l=a.createMediaElementSource(this.player);this.destination=a.createMediaStreamDestination(),this.gain=a.createGain(),l.connect(this.gain),this.gain.connect(a.destination),l.connect(this.destination)}return!0}clear(){this.generation++,this.player.pause(),this.player.removeAttribute("src"),this.player.load(),this.url&&URL.revokeObjectURL(this.url),this.url=void 0,this.buffer=void 0,this.frames=new Float32Array,this.motion=new Float32Array(0)}async play(){var t;await((t=this.context)==null?void 0:t.resume()),await this.player.play()}set volume(t){this.gain&&(this.gain.gain.value=t)}get stream(){var t;return(t=this.destination)==null?void 0:t.stream}sample(t){if(this.bands.fill(0),this.history.fill(0),!this.buffer)return this.bands;const n=this.buffer.duration;if(t>=n&&!this.player.loop)return this.bands;const a=(t%n+n)%n*60,i=this.frames.length/64,o=Math.min(i-1,Math.floor(a)),l=Math.min(i-1,o+1),s=a-Math.floor(a);for(let c=0;c<64;c++)this.bands[c]=this.frames[o*64+c]*(1-s)+this.frames[l*64+c]*s;for(let c=0;c<64&&c<=o;c++){const m=(o-c)*4,f=Math.min(i-1,o-c+1)*4;for(let p=0;p<4;p++)this.history[c*4+p]=Math.round(255*(this.motion[m+p]*(1-s)+this.motion[f+p]*s))}return this.bands}}function zn(e){const t=new Float32Array(e.length/64*4),n=[0,18,45,64],a=[0,0,0];let i=0;for(let o=0,l=0;o<e.length;o+=64,l+=4){let s=0;for(let c=0;c<3;c++){let m=0,f=0,p=0;for(let x=n[c];x<n[c+1];x++){const R=e[o+x];m+=R*R,f=Math.max(f,R);const F=Math.max(0,R-(o>=192?e[o+x-192]:0));p+=F*F}const v=n[c+1]-n[c],S=.6*Math.sqrt(m/v)+.4*f;a[c]+=(S-a[c])*.035,t[l+c]=Math.min(1,S+.8*Math.max(0,S-a[c])),s=Math.max(s,Math.sqrt(p/v))}i=Math.max(i*.8,Math.min(1,3.5*Math.max(0,s-.012))),t[l+3]=i}return t}async function Gn(e){const n=Math.ceil(e.duration*60),a=new Float32Array(n*64),i=Array.from({length:e.numberOfChannels},(s,c)=>e.getChannelData(c)),o=new Float32Array(2048),l=new Float32Array(2048);for(let s=0;s<n;s++){const c=Math.round(s*e.sampleRate/60)-1024;l.fill(0);for(let m=0;m<2048;m++){let f=0;for(const p of i)f+=p[c+m]??0;o[m]=f/i.length*(.5-.5*Math.cos(2*Math.PI*m/2047))}for(let m=1,f=0;m<2048;m++){let p=1024;for(;f&p;p>>=1)f^=p;f^=p,m<f&&([o[m],o[f]]=[o[f],o[m]])}for(let m=2;m<=2048;m<<=1){const f=-2*Math.PI/m,p=Math.cos(f),v=Math.sin(f);for(let S=0;S<2048;S+=m){let x=1,R=0;for(let F=0;F<m/2;F++){const q=S+F,V=q+m/2,g=x*o[V]-R*l[V],M=x*l[V]+R*o[V];o[V]=o[q]-g,l[V]=l[q]-M,o[q]+=g,l[q]+=M;const W=x*p-R*v;R=x*v+R*p,x=W}}}for(let m=0;m<64;m++){const f=Math.max(1,Math.floor(30*Math.pow(600,m/64)*2048/e.sampleRate)),p=Math.min(2048/2,Math.max(f+1,Math.ceil(30*Math.pow(600,(m+1)/64)*2048/e.sampleRate)));let v=0;for(let x=f;x<p;x++)v=Math.max(v,Math.hypot(o[x],l[x])*4/2048);const S=Math.min(1,Math.log1p(v*30)/Math.log(31));a[s*64+m]=Math.max(S,s?a[(s-1)*64+m]*.88:0)}s%120===0&&await new Promise(m=>setTimeout(m,0))}return a}function Yt(e,t,n){const a=e.createShader(t);if(!a)throw new Error("Failed to create shader");if(e.shaderSource(a,n),e.compileShader(a),!e.getShaderParameter(a,e.COMPILE_STATUS)){const i=e.getShaderInfoLog(a)||"Unknown shader error";throw e.deleteShader(a),new Error(i)}return a}function ht(e,t,n){const a=Yt(e,e.VERTEX_SHADER,t),i=Yt(e,e.FRAGMENT_SHADER,n),o=e.createProgram();if(!o)throw new Error("Failed to create program");if(e.attachShader(o,a),e.attachShader(o,i),e.linkProgram(o),e.deleteShader(a),e.deleteShader(i),!e.getProgramParameter(o,e.LINK_STATUS)){const l=e.getProgramInfoLog(o)||"Unknown program error";throw e.deleteProgram(o),new Error(l)}return o}function vt(e,t,n){const a={};for(const i of n)a[i]=e.getUniformLocation(t,i);return a}function In(e,t=2){const n=Math.min(window.devicePixelRatio||1,t),a=Math.max(1,Math.floor(e.clientWidth*n)),i=Math.max(1,Math.floor(e.clientHeight*n));return(e.width!==a||e.height!==i)&&(e.width=a,e.height=i),{width:a,height:i,dpr:n}}function Un(e){const t=e.createVertexArray();if(!t)throw new Error("Failed to create VAO");return e.bindVertexArray(t),t}const yt=`#version 300 es
precision highp float;

const vec2 verts[3] = vec2[](
  vec2(-1.0, -1.0),
  vec2(3.0, -1.0),
  vec2(-1.0, 3.0)
);

void main() {
  gl_Position = vec4(verts[gl_VertexID], 0.0, 1.0);
}
`,Wn=`#version 300 es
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
`;class Nn{constructor(t,n){C(this,"enabled",!1);C(this,"mode",3);C(this,"impact",1);C(this,"amount",.65);C(this,"scale",4);C(this,"color",.35);C(this,"persistence",.65);C(this,"sensitivity",1.5);C(this,"program");C(this,"copyProgram");C(this,"copyUniforms");C(this,"uniforms");C(this,"targets",[]);C(this,"width",0);C(this,"height",0);C(this,"index",0);C(this,"lastTime",-1);C(this,"motion");C(this,"spectrum");this.gl=t,this.vao=n,this.program=ht(t,yt,Wn),this.copyProgram=ht(t,yt,`#version 300 es
      precision highp float;
      uniform sampler2D uImage;
      uniform vec2 uResolution;
      out vec4 color;
      void main() { color = texture(uImage, gl_FragCoord.xy / uResolution); }
    `),this.copyUniforms=vt(t,this.copyProgram,["uImage","uResolution"]),this.uniforms=vt(t,this.program,["uScene","uHistory","uSpectrum","uMotion","uImpact","uResolution","uTime","uAmount","uScale","uColor","uPersistence","uSensitivity","uMode","uHasAudio","uDelta"]),this.motion=t.createTexture(),t.bindTexture(t.TEXTURE_2D,this.motion),this.configureTexture(),t.texImage2D(t.TEXTURE_2D,0,t.RGBA8,64,1,0,t.RGBA,t.UNSIGNED_BYTE,null),this.spectrum=t.createTexture(),t.bindTexture(t.TEXTURE_2D,this.spectrum),this.configureTexture(),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MIN_FILTER,t.NEAREST),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MAG_FILTER,t.NEAREST),t.texImage2D(t.TEXTURE_2D,0,t.R32F,64,1,0,t.RED,t.FLOAT,new Float32Array(64))}configureTexture(){const t=this.gl;t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MIN_FILTER,t.LINEAR),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MAG_FILTER,t.LINEAR),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_WRAP_S,t.CLAMP_TO_EDGE),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_WRAP_T,t.CLAMP_TO_EDGE)}reset(){this.lastTime=-1}begin(t,n){if(!this.enabled||this.amount===0)return this.reset(),null;const a=this.gl;if(this.width!==t||this.height!==n){for(const i of this.targets)a.deleteTexture(i.texture),a.deleteFramebuffer(i.fbo);this.targets=[],this.width=t,this.height=n;for(let i=0;i<3;i++){const o=a.createTexture(),l=a.createFramebuffer();if(a.bindTexture(a.TEXTURE_2D,o),this.configureTexture(),a.texImage2D(a.TEXTURE_2D,0,a.RGBA8,t,n,0,a.RGBA,a.UNSIGNED_BYTE,null),a.bindFramebuffer(a.FRAMEBUFFER,l),a.framebufferTexture2D(a.FRAMEBUFFER,a.COLOR_ATTACHMENT0,a.TEXTURE_2D,o,0),a.checkFramebufferStatus(a.FRAMEBUFFER)!==a.FRAMEBUFFER_COMPLETE)throw new Error("Unable to allocate distortion render target.");this.targets.push({texture:o,fbo:l})}this.reset()}return a.bindFramebuffer(a.FRAMEBUFFER,this.targets[0].fbo),this.targets[0].fbo}finish(t,n,a,i){const o=this.gl,l=this.uniforms,s=this.lastTime<0?1/60:Math.max(0,t-this.lastTime);if(this.lastTime<0||s>.25||t<this.lastTime)for(const f of this.targets.slice(1))o.bindFramebuffer(o.FRAMEBUFFER,f.fbo),o.clearColor(0,0,0,0),o.clear(o.COLOR_BUFFER_BIT);this.lastTime=t;const c=this.targets[1+this.index],m=this.targets[2-this.index];o.bindFramebuffer(o.FRAMEBUFFER,c.fbo),o.viewport(0,0,this.width,this.height),o.useProgram(this.program),o.bindVertexArray(this.vao),[this.targets[0].texture,m.texture,this.spectrum].forEach((f,p)=>{o.activeTexture(o.TEXTURE0+p),o.bindTexture(o.TEXTURE_2D,f)}),o.texSubImage2D(o.TEXTURE_2D,0,0,0,64,1,o.RED,o.FLOAT,n),o.activeTexture(o.TEXTURE3),o.bindTexture(o.TEXTURE_2D,this.motion),this.mode>=3&&i&&o.texSubImage2D(o.TEXTURE_2D,0,0,0,64,1,o.RGBA,o.UNSIGNED_BYTE,a),o.uniform1i(l.uMotion,3),o.uniform1f(l.uImpact,this.impact),o.uniform1i(l.uScene,0),o.uniform1i(l.uHistory,1),o.uniform1i(l.uSpectrum,2),o.uniform2f(l.uResolution,this.width,this.height),o.uniform1f(l.uTime,t),o.uniform1f(l.uAmount,this.amount),o.uniform1f(l.uScale,this.scale),o.uniform1f(l.uColor,this.color),o.uniform1f(l.uPersistence,this.persistence),o.uniform1f(l.uSensitivity,this.sensitivity),o.uniform1f(l.uDelta,Math.min(s,.1)),o.uniform1i(l.uMode,this.mode),o.uniform1i(l.uHasAudio,i?1:0),o.drawArrays(o.TRIANGLES,0,3),o.bindFramebuffer(o.FRAMEBUFFER,null),o.useProgram(this.copyProgram),o.activeTexture(o.TEXTURE0),o.bindTexture(o.TEXTURE_2D,c.texture),o.uniform1i(this.copyUniforms.uImage,0),o.uniform2f(this.copyUniforms.uResolution,this.width,this.height),o.drawArrays(o.TRIANGLES,0,3),s>0&&(this.index=1-this.index)}}function Hn(e,t,n){const a=document.createElement("div");a.className="panel-section audio-panel",a.innerHTML=`
    <div class="section-title">Psychedelic distortion</div>
    <label class="audio-check"><input id="distortion-enabled" type="checkbox"> Enable distortion</label>
    <div id="distortion-options" hidden>
    <label>Style <select id="distortion-mode" class="scene-select">
      <optgroup label="Sound reactive">
        <option value="3">Shockwave</option>
        <option value="4">Resonant silk</option>
        <option value="5">Prism fault</option>
        <option value="6">Gravity well</option>
      </optgroup>
      <optgroup label="Classic">
        <option value="0">Liquid warp</option>
        <option value="1">Spectral kaleidoscope</option>
        <option value="2">Psychedelic feedback</option>
      </optgroup>
    </select></label>
    <p id="distortion-note" class="audio-note"></p>
    <div id="motion-levels" hidden>
      ${["Bass","Mids","Highs","Attack"].map(g=>`<span>${g}<i></i></span>`).join("")}
    </div>
    <div id="distortion-sliders"></div>
    </div>
    <details id="soundtrack-controls"><summary class="section-title">Soundtrack · optional</summary>
    <input id="audio-file" type="file" accept="audio/*" aria-label="Load soundtrack">
    <div id="audio-status" role="status">Works without audio. Files stay on this device.</div>
    <div class="panel-actions"><button id="audio-play" class="ghost small" disabled>Play</button><button id="audio-clear" class="ghost small" disabled>Remove</button></div>
    <input id="audio-seek" type="range" min="0" max="1" step="0.01" value="0" aria-label="Soundtrack position" disabled>
    <output id="audio-time">0:00 / 0:00</output>
    <label class="audio-check"><input id="audio-loop" type="checkbox" checked> Loop soundtrack</label>
    <label>Preview volume <input id="audio-volume" type="range" min="0" max="1" step="0.01" value="1"></label>
    <label class="audio-check"><input id="audio-include" type="checkbox" checked> Include soundtrack in video</label>
    <button id="audio-duration" class="ghost small" disabled>Use track length for export</button>
    <p class="audio-note">Generate exports from the start of the track at its original volume. Short tracks loop when Loop is enabled; otherwise the remainder is silent. Seeking restarts fluid and feedback history.</p>
    </details>
  `,document.querySelector(".panel").insertBefore(a,document.querySelector(".panel").children[1]);const i=g=>a.querySelector(`#${g}`),o=g=>a.querySelector(`#${g}`),l=a.querySelector("#audio-status"),s=o("audio-play"),c=o("audio-clear"),m=o("audio-duration"),f=i("audio-seek");let p=!1;const v=a.querySelector("#distortion-mode"),S=a.querySelector("#distortion-note"),x=a.querySelector("#motion-levels"),R=x.querySelectorAll("i"),F=["Flowing ripples follow local frequencies.","Bass rotates the mirrored wedges.","Earlier frames spiral into the scene.","Bass punches in. Each attack sends a pressure wave out to the edges.","Bass and mids pull in opposite directions. Highs ripple through the folds.","Each glass tile listens to a different frequency. Attacks slide them apart.","Bass pulls the image inward. Mids twist the lens and highs light up its rim."];for(const[g,M,W,be,Be]of[["amount","Intensity / mix",0,1,.01],["scale","Pattern scale",1,12,.1],["color","Color separation",0,1,.01],["persistence","Trail persistence",0,.98,.01],["impact","Attack impact",0,3,.05],["sensitivity","Audio sensitivity",0,4,.05]]){const ee=document.createElement("label"),Fe=document.createElement("span");Fe.textContent=M,ee.append(Fe);const O=document.createElement("input");O.id=`distortion-${g}`,O.type="range",O.min=String(W),O.max=String(be),O.step=String(Be),O.value=String(t[g]);const B=document.createElement("output");B.textContent=O.value,O.oninput=()=>{t[g]=Number(O.value),B.textContent=O.value},ee.append(O,B),a.querySelector("#distortion-sliders").append(ee)}i("distortion-enabled").onchange=()=>{t.enabled=i("distortion-enabled").checked,a.querySelector("#distortion-options").hidden=!t.enabled,t.reset()},v.value=String(t.mode);function q(){t.mode=Number(v.value);const g=t.mode>=3;S.textContent=F[t.mode],i("distortion-impact").parentElement.hidden=!g;const M=i("distortion-persistence").parentElement;M.hidden=!g&&t.mode!==2,M.firstElementChild.textContent=g?"Wave memory":"Trail persistence",t.reset()}v.onchange=q,q(),i("audio-file").onchange=async()=>{var M;const g=(M=i("audio-file").files)==null?void 0:M[0];if(g){p=!0,s.disabled=c.disabled=m.disabled=f.disabled=!0,i("audio-file").disabled=!0,l.textContent="Analyzing soundtrack.";try{await e.load(g)&&(f.max=String(e.buffer.duration),e.volume=Number(i("audio-volume").value),l.textContent=g.name,n())}catch(W){l.textContent=`Could not load audio: ${W instanceof Error?W.message:W}`}finally{p=!1,i("audio-file").disabled=!1,s.disabled=c.disabled=m.disabled=f.disabled=!e.buffer}}},s.onclick=async()=>{try{e.player.paused?await e.play():e.player.pause()}catch(g){l.textContent=`Playback failed: ${g instanceof Error?g.message:g}`}},c.onclick=()=>{e.clear(),i("audio-file").value="",s.disabled=c.disabled=m.disabled=f.disabled=!0,f.value="0",l.textContent="Works without audio. Files stay on this device.",n()},f.oninput=()=>{e.player.currentTime=Number(f.value),n()},i("audio-loop").onchange=()=>{e.player.loop=i("audio-loop").checked},i("audio-volume").oninput=()=>{e.volume=Number(i("audio-volume").value)},m.onclick=()=>{e.buffer&&(document.querySelector("#offline-duration").value=String(Math.min(3600,Math.max(1,e.buffer.duration))))};const V=g=>`${Math.floor(g/60)}:${String(Math.floor(g%60)).padStart(2,"0")}`;return{get loading(){return p},get includeAudio(){return i("audio-include").checked},update(){var g;x.hidden=!e.buffer||!t.enabled||t.mode<3,x.hidden||R.forEach((M,W)=>{const be=e.history[W]/255*t.sensitivity*(W===3?t.impact:1);M.style.transform=`scaleX(${be/(.65+be)})`}),s.textContent=e.player.paused?"Play":"Pause",e.buffer&&(f.value=String(e.player.currentTime)),a.querySelector("#audio-time").textContent=`${V(e.player.currentTime)} / ${V(((g=e.buffer)==null?void 0:g.duration)??0)}`}}}const On=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;
uniform vec2 uResolution;
uniform vec2 uGridSize;
uniform sampler2D uState;
uniform int uPass;
uniform int uStyle;
uniform int uSymmetry;
uniform int uDetail;
uniform float uTime;
uniform float uSpeed;
uniform float uTurbulence;
uniform float uScale;
uniform float uTwist;
uniform float uPersistence;
uniform float uInjection;
uniform float uHue;
uniform float uGlow;
uniform float uSeed;

const float TAU = 6.28318530718;
mat2 rotate(float a) { return mat2(cos(a), -sin(a), sin(a), cos(a)); }

vec3 palette(float h) {
  return 0.52 + 0.48 * cos(TAU * (h + vec3(0.0, 0.33, 0.67)));
}

// A periodic multiscale stream function. Its perpendicular gradient gives
// divergence-free stirring without a separate pressure texture/solver.
float stream(vec2 p, float t) {
  float field = 0.0;
  float amplitude = 1.0;
  float frequency = 1.0;
  float seed = mod(uSeed, 997.0) * 0.031;
  for (int i = 0; i < 5; ++i) {
    float f = float(i);
    vec2 q = TAU * p * frequency;
    field += amplitude * sin(q.x + sin(t * 0.31 + f + seed))
      * cos(q.y + cos(t * 0.27 - f + seed));
    frequency *= 2.0;
    amplitude *= 0.32;
  }
  if (uStyle == 1) field += 0.7 * sin(TAU * p.y + t * 0.4);
  if (uStyle == 2) field += 0.45 * sin(TAU * p.x * 3.0) * sin(TAU * p.y * 3.0);
  return field;
}

vec2 velocity(vec2 p, float t) {
  float e = 0.002;
  vec2 gradient = vec2(stream(p + vec2(e, 0), t) - stream(p - vec2(e, 0), t),
    stream(p + vec2(0, e), t) - stream(p - vec2(0, e), t)) / (2.0 * e);
  vec2 flow = vec2(gradient.y, -gradient.x) * (0.0015 * uTurbulence);
  if (uStyle == 0 || uStyle == 3) {
    vec2 d = p - 0.5;
    flow += vec2(-d.y, d.x) * (uStyle == 3 ? 0.08 : 0.035)
      * exp(-dot(d, d) * 5.0);
  }
  return flow;
}

// Float targets use nearest filtering; interpolate explicitly for smooth
// semi-Lagrangian dye transport and full-resolution display.
vec4 sampleDye(vec2 uv) {
  vec2 p = uv * uGridSize - 0.5;
  vec2 base = floor(p);
  vec2 f = fract(p);
  vec2 texel = 1.0 / uGridSize;
  vec2 a = (base + 0.5) * texel;
  return mix(mix(texture(uState, a), texture(uState, a + vec2(texel.x, 0)), f.x),
    mix(texture(uState, a + vec2(0, texel.y)), texture(uState, a + texel), f.x), f.y);
}

vec4 source(vec2 p, float t) {
  vec4 dye = vec4(0);
  float seed = mod(uSeed, 997.0) * 0.017;
  for (int i = 0; i < 6; ++i) {
    float f = float(i);
    float angle = TAU * f / 6.0 + t * 0.19 + seed;
    float radius = 0.25 + 0.08 * sin(t * 0.37 + f * 2.0);
    vec2 center = 0.5 + radius * vec2(cos(angle), sin(angle));
    if (uStyle == 1) center = vec2(fract(f / 6.0 + t * 0.025), 0.5 + 0.28 * sin(f + t * 0.3));
    vec2 d = p - center;
    d -= floor(d + 0.5);
    float ink = exp(-dot(d, d) / (uStyle == 2 ? 0.0018 : 0.0035));
    dye += vec4(palette(f / 6.0 + t * 0.025 + seed), 1.0) * ink;
  }
  return dye;
}

void main() {
  float t = uTime * uSpeed;
  if (uPass == 2) {
    vec2 p = gl_FragCoord.xy / uGridSize;
    vec3 base = palette(p.x + p.y + mod(uSeed, 997.0) * 0.01);
    outColor = vec4(base * 0.18, 0.18) + source(p, t) * 0.7;
    return;
  }
  if (uPass == 0) {
    vec2 p = gl_FragCoord.xy / uGridSize;
    // Fixed simulation step matches the application's one update per frame.
    float dt = uSpeed / 60.0;
    vec2 v = velocity(p, t);
    vec2 midpoint = p - 0.5 * dt * v;
    vec2 back = p - dt * velocity(midpoint, t);
    vec4 dye = sampleDye(back);
    vec2 pixel = 1.0 / uGridSize;
    vec4 neighbors = (sampleDye(back + vec2(pixel.x, 0)) + sampleDye(back - vec2(pixel.x, 0))
      + sampleDye(back + vec2(0, pixel.y)) + sampleDye(back - vec2(0, pixel.y))) * 0.25;
    dye = mix(dye, neighbors, 0.035 * min(uSpeed, 1.0));
    dye *= pow(uPersistence, uSpeed);
    dye += source(p, t) * (0.045 * uInjection * uSpeed);
    outColor = clamp(dye, 0.0, 4.0);
    return;
  }

  vec2 p = (2.0 * gl_FragCoord.xy - uResolution) / min(uResolution.x, uResolution.y);
  float radius = length(p);
  float angle = atan(p.y, p.x) + t * 0.045 + uTwist * radius;
  float wedge = TAU / float(uSymmetry);
  angle = abs(mod(angle + 0.5 * wedge, wedge) - 0.5 * wedge);
  vec2 q = radius * vec2(cos(angle), sin(angle)) * uScale;
  // Recursive folds make nested fluid petals while retaining mirror symmetry.
  float weight = 0.3;
  for (int i = 0; i < 5; ++i) {
    if (i >= uDetail) break;
    q += weight * sin(rotate(float(i) * 0.73) * q * 3.1 + vec2(t * 0.08, -t * 0.06));
    q = abs(q) - vec2(0.28, 0.19);
    weight *= 0.55;
  }
  vec4 dye = sampleDye(q * 0.37 + 0.5);
  vec3 pigment = dye.rgb / max(dye.a, 0.08);
  // Rotate RGB around its neutral axis for a continuous hue control.
  vec3 axis = normalize(vec3(1));
  float hue = TAU * uHue;
  pigment = pigment * cos(hue) + cross(axis, pigment) * sin(hue)
    + axis * dot(axis, pigment) * (1.0 - cos(hue));
  pigment = max(pigment, 0.0);
  float density = 1.0 - exp(-dye.a * 2.3);
  vec3 color = pigment * (0.2 + 1.2 * density);
  float veins = pow(0.5 + 0.5 * sin(dye.a * 22.0 + dot(dye.rgb, vec3(8, 13, 21))), 12.0);
  color += uGlow * veins * pigment * density * 0.4;
  color = 1.0 - exp(-color * 1.7);
  outColor = vec4(pow(color, vec3(0.85)), 1.0);
}
`,_n=[{id:"fluid-vortex-mandala",name:"Fluid Vortex Mandala",description:"Rainbow dye swept through turbulent vortices and nested mirrored petals.",symmetry:8,detail:3,twist:.7,scale:1.4,turbulence:1.8},{id:"fluid-prismatic-ribbons",name:"Fluid Prismatic Ribbons",description:"Silky streams of prismatic ink stretched into recursive kaleidoscopic ribbons.",symmetry:6,detail:2,twist:-.5,scale:1.9,turbulence:1.2},{id:"fluid-cellular-jewel",name:"Fluid Cellular Jewel",description:"Colorful cellular eddies mixing inside an intricate fractal jewel.",symmetry:12,detail:4,twist:.2,scale:2.3,turbulence:2.5},{id:"fluid-spiral-bloom",name:"Fluid Spiral Bloom",description:"Swirling liquid pigments blooming along twisting fractal spiral arms.",symmetry:5,detail:3,twist:2.4,scale:1.2,turbulence:2}];function Z(e,t,n,a,i,o,l,s="float"){return{id:e,label:t,uniform:n,type:s,value:a,min:i,max:o,step:l}}const Ln=_n.map((e,t)=>({id:e.id,name:e.name,description:e.description,fragment:On.replace("uniform int uStyle;",`const int uStyle = ${t};`),resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",stateful:!0,bufferSize:384,params:[Z("speed","Flow Speed","uSpeed",1,0,3,.05),Z("turbulence","Turbulence","uTurbulence",e.turbulence,0,5,.05),Z("symmetry","Kaleidoscope Sectors","uSymmetry",e.symmetry,2,24,1,"int"),Z("detail","Fractal Folds","uDetail",e.detail,0,5,1,"int"),Z("scale","Pattern Scale","uScale",e.scale,.3,4,.05),Z("twist","Spiral Twist","uTwist",e.twist,-4,4,.05),Z("persistence","Dye Persistence","uPersistence",.992,.95,.999,.001),Z("injection","Dye Injection","uInjection",1,0,3,.05),Z("hue","Hue Shift","uHue",0,0,1,.01),Z("glow","Liquid Vein Glow","uGlow",.7,0,3,.05),{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]})),qn=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;
uniform vec2 uResolution;
uniform vec2 uGridSize;
uniform sampler2D uState;
uniform int uPass;
uniform int uStyle;
uniform float uTime;
uniform float uSpeed;
uniform float uTurbulence;
uniform float uEddyScale;
uniform float uBuoyancy;
uniform float uWind;
uniform float uEmission;
uniform float uWidth;
uniform float uPersistence;
uniform float uDensity;
uniform float uHue;
uniform float uGlow;
uniform float uSeed;

const float TAU = 6.28318530718;

// Saturated emissive pigments; RGB is transported premultiplied by density.
vec3 palette(float h) {
  vec3 c = 0.5 + 0.5 * cos(TAU * (h + uHue + vec3(0.0, 0.333, 0.667)));
  return 0.025 + 0.975 * c * c;
}

// Analytic curl of a multiscale stream function produces smooth eddies.
// Prescribed stirring plus density buoyancy is a visual gas approximation,
// not a pressure-projected Navier-Stokes solver.
vec2 velocity(vec2 p, float t, float density) {
  vec2 curl = vec2(0);
  float frequency = 1.0;
  float amplitude = 1.0;
  float seed = mod(uSeed, 997.0) * 0.071;
  for (int i = 0; i < 5; ++i) {
    float f = float(i);
    float a = f * 1.618 + seed;
    vec2 k = vec2(cos(a), sin(a));
    vec2 l = vec2(-k.y, k.x);
    vec2 q = vec2(dot(p, k), dot(p, l)) * (TAU * frequency * uEddyScale);
    q += vec2(sin(t * 0.29 + f + seed), cos(t * 0.23 - f));
    vec2 gradient = k * cos(q.x) * cos(q.y) - l * sin(q.x) * sin(q.y);
    curl += amplitude * vec2(gradient.y, -gradient.x);
    frequency *= 2.03;
    amplitude *= 0.56;
  }
  vec2 v = curl * (0.055 * uTurbulence);
  v += vec2(uWind * 0.12, uBuoyancy * (0.065 + 0.055 * min(density, 2.0)));
  vec2 d = p - 0.5;
  if (uStyle == 1) {
    v.x += -0.24 * tanh(d.x * 7.0) * exp(-d.y * d.y * 16.0);
    v.y += 0.16 * tanh(d.y * 10.0) * exp(-d.x * d.x * 22.0);
  }
  if (uStyle == 2) {
    v += vec2(-d.y, d.x) * 0.65 * exp(-dot(d, d) * 3.0) - d * 0.025;
  }
  if (uStyle == 3) {
    v.x += 0.13 + 0.055 * sin(p.y * 18.0 + t * 0.3);
    v.y += 0.025 * sin(p.x * 12.0 - t * 0.5);
  }
  if (uStyle == 4) v += vec2(d.y, -d.x) * 0.12;
  return v;
}

// Manual bilinear interpolation supports nearest-filtered floating targets.
// Open boundaries let smoke escape instead of wrapping to the other edge.
vec4 sampleGas(vec2 uv) {
  if (any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1)))) return vec4(0);
  uv = clamp(uv, 0.5 / uGridSize, 1.0 - 0.5 / uGridSize);
  vec2 p = uv * uGridSize - 0.5;
  vec2 f = fract(p);
  vec2 pixel = 1.0 / uGridSize;
  vec2 a = (floor(p) + 0.5) * pixel;
  return mix(mix(texture(uState, a), texture(uState, a + vec2(pixel.x, 0)), f.x),
    mix(texture(uState, a + vec2(0, pixel.y)), texture(uState, a + pixel), f.x), f.y);
}

vec4 source(vec2 p, float t) {
  vec4 gas = vec4(0);
  float seed = mod(uSeed, 997.0) * 0.017;
  for (int i = 0; i < 6; ++i) {
    float f = float(i);
    float angle = TAU * f / 6.0 + seed;
    vec2 center = vec2(0.12 + f * 0.152 + 0.015 * sin(t + f), 0.085);
    vec2 size = vec2(0.022, 0.027);
    if (uStyle == 1) {
      center = vec2(i < 3 ? 0.08 : 0.92, 0.3 + mod(f, 3.0) * 0.2);
      size = vec2(0.028, 0.036);
    }
    if (uStyle == 2) {
      center = 0.5 + 0.32 * vec2(cos(angle + t * 0.08), sin(angle + t * 0.08));
      size = vec2(0.038);
    }
    if (uStyle == 3) {
      center = vec2(0.07 + f * 0.15, 0.16 + 0.055 * sin(t * 0.5 + f));
      size = vec2(0.05, 0.025);
    }
    if (uStyle == 4) {
      angle += t * 0.35;
      center = 0.5 + (0.23 + 0.07 * sin(t * 0.4 + f)) * vec2(cos(angle), sin(angle));
      size = vec2(0.018);
    }
    vec2 d = (p - center) / (size * uWidth);
    float amount = exp(-dot(d, d) * 0.5) * (0.75 + 0.25 * sin(t * 1.7 + f * 2.3));
    gas += vec4(palette(f / 6.0 + seed + t * 0.012), 1) * amount;
  }
  return gas * uEmission;
}

void main() {
  float t = uTime * uSpeed;
  if (uPass == 2) {
    // Small emitter puffs appear immediately; the rest of the domain is clear.
    outColor = source(gl_FragCoord.xy / uGridSize, t) * 0.8;
    return;
  }
  if (uPass == 0) {
    vec2 p = gl_FragCoord.xy / uGridSize;
    float dt = uSpeed / 60.0;
    float density = texture(uState, p).a;
    vec2 midpoint = p - 0.5 * dt * velocity(p, t, density);
    vec2 back = p - dt * velocity(midpoint, t, density);
    vec4 gas = sampleGas(back);
    vec2 pixel = 1.0 / uGridSize;
    vec4 neighbors = (sampleGas(back + vec2(pixel.x, 0)) + sampleGas(back - vec2(pixel.x, 0))
      + sampleGas(back + vec2(0, pixel.y)) + sampleGas(back - vec2(0, pixel.y))) * 0.25;
    gas = mix(gas, neighbors, 0.025 * min(uSpeed, 1.0));
    gas *= pow(uPersistence, uSpeed);
    gas += source(p, t) * (0.065 * uSpeed);
    outColor = clamp(gas, 0.0, 6.0);
    return;
  }

  // Fill the screen; rendering and transport use the same normalized domain.
  vec2 uv = gl_FragCoord.xy / uResolution;
  vec4 gas = sampleGas(uv);
  vec3 pigment = gas.rgb / max(gas.a, 0.0001);
  vec2 pixel = 1.5 / uGridSize;
  float dx = sampleGas(uv + vec2(pixel.x, 0)).a - sampleGas(uv - vec2(pixel.x, 0)).a;
  float dy = sampleGas(uv + vec2(0, pixel.y)).a - sampleGas(uv - vec2(0, pixel.y)).a;
  vec3 normal = normalize(vec3(-dx * 5.0, -dy * 5.0, 0.65));
  float light = 0.55 + 0.65 * max(dot(normal, normalize(vec3(-0.5, 0.7, 1))), 0.0);
  float opacity = 1.0 - exp(-gas.a * uDensity * 1.7);
  float wisps = pow(max(gas.a, 0.0), 0.55) * exp(-gas.a * 0.8);
  vec3 color = pigment * (opacity * light * 1.7 + wisps * uGlow * 0.65);
  vec3 background = vec3(0.006, 0.009, 0.022);
  color += background * (1.0 - opacity);
  color = 1.0 - exp(-color * 1.4);
  outColor = vec4(pow(color, vec3(0.85)), 1);
}
`,Vn=[{id:"smoke-rainbow-plumes",name:"Smoke Rainbow Plumes",description:"Hot pink, cyan and golden smoke billowing upward from rainbow vents.",turbulence:1.2,buoyancy:1,lifetime:.993},{id:"gas-chromatic-collision",name:"Gas Chromatic Collision",description:"Opposing multicolored gas jets collide and roll into turbulent mixing clouds.",turbulence:1.5,buoyancy:.15,lifetime:.992},{id:"smoke-nebula-vortex",name:"Smoke Nebula Vortex",description:"Luminous violet, turquoise and orange gases spiral into a cosmic vortex.",turbulence:1,buoyancy:0,lifetime:.996},{id:"gas-neon-fog",name:"Gas Neon Fog",description:"Low banks of electric rainbow fog tumble in rolling crosswinds.",turbulence:1.8,buoyancy:.25,lifetime:.995},{id:"smoke-orbital-trails",name:"Smoke Orbital Trails",description:"Orbiting emitters leave curling ribbons of vivid smoke that disperse into wisps.",turbulence:1.3,buoyancy:.1,lifetime:.991}];function X(e,t,n,a,i,o,l){return{id:e,label:t,uniform:n,type:"float",value:a,min:i,max:o,step:l}}const jn=Vn.map((e,t)=>({id:e.id,name:e.name,description:e.description,fragment:qn.replace("uniform int uStyle;",`const int uStyle = ${t};`),resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",stateful:!0,bufferSize:384,params:[X("speed","Flow Speed","uSpeed",1,0,3,.05),X("turbulence","Turbulence","uTurbulence",e.turbulence,0,4,.05),X("eddyScale","Eddy Scale","uEddyScale",1,.4,3,.05),X("buoyancy","Buoyancy","uBuoyancy",e.buoyancy,-1,2,.05),X("wind","Crosswind","uWind",0,-1,1,.05),X("emission","Gas Emission","uEmission",1,0,3,.05),X("width","Emitter Width","uWidth",1,.4,2.5,.05),X("persistence","Smoke Persistence","uPersistence",e.lifetime,.97,.999,.001),X("density","Optical Density","uDensity",1.3,.2,3,.05),X("hue","Hue Shift","uHue",0,0,1,.01),X("glow","Scattering Glow","uGlow",.8,0,2,.05),{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]})),Xn=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform int uStyle;
uniform float uSpeed;
uniform float uFrequency;
uniform float uScale;
uniform float uSeparation;
uniform float uAngle;
uniform float uMismatch;
uniform int uSources;
uniform int uModeX;
uniform int uModeY;
uniform float uPhase;
uniform float uMotion;
uniform float uContrast;
uniform float uHue;
uniform float uGlow;
uniform float uSeed;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

mat2 rotate(float angle) {
  float c = cos(angle), s = sin(angle);
  return mat2(c, -s, s, c);
}

// Filter each wave before superposition to suppress subpixel grating shimmer.
vec2 wave(float phase) {
  vec2 gradient = vec2(dFdx(phase), dFdy(phase));
  float visibility = exp(-0.5 * dot(gradient, gradient));
  return vec2(cos(phase), sin(phase)) * visibility;
}

vec3 spectrum(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase + vec3(0.02, 0.35, 0.68)));
}

void main() {
  vec2 point = (2.0 * gl_FragCoord.xy - uResolution) / min(uResolution.x, uResolution.y);
  point *= uScale;
  float time = uTime * uSpeed;
  // Keep seed arithmetic small so neighboring seeds remain distinct at highp precision.
  float seed = fract(sin(uSeed * 0.01371 + 0.123) * 43758.5453);
  float orientation = seed * TAU;
  float motion = time * uMotion;
  float k = TAU * uFrequency;
  float carrierTime = time * 2.4;
  float intensity;
  float carrier;
  float colorPhase;
  float nodes = 0.0;

  if (uStyle == 0) {
    vec2 axis = rotate(orientation + 0.16 * motion) * vec2(uSeparation, 0.0);
    vec2 drift = 0.12 * uMotion * vec2(sin(time * 0.31 + orientation), cos(time * 0.27));
    float distanceA = length(point - axis - drift);
    float distanceB = length(point + axis - drift);
    float phaseA = k * distanceA - carrierTime;
    float phaseB = k * distanceB - carrierTime + uPhase;
    vec2 amplitude = 0.5 * (wave(phaseA) + wave(phaseB));
    // Squaring the summed complex amplitudes preserves true cancellation fringes.
    intensity = dot(amplitude, amplitude);
    carrier = 0.5 + 0.5 * amplitude.x;
    colorPhase = (distanceA - distanceB) * uFrequency * 0.12 + length(point) * 0.13;
  } else if (uStyle == 1) {
    float angle = radians(uAngle) + 0.12 * sin(motion * 0.19 + orientation);
    vec2 directionA = vec2(cos(orientation + motion * 0.035), sin(orientation + motion * 0.035));
    vec2 directionB = rotate(angle) * directionA;
    float phaseA = k * dot(point, directionA) - carrierTime * 0.4;
    float phaseB = k * (1.0 + uMismatch) * dot(point, directionB) + uPhase + carrierTime * 0.28;
    vec2 amplitude = 0.5 * (wave(phaseA) + wave(phaseB));
    intensity = dot(amplitude, amplitude);
    carrier = 0.5 + 0.5 * amplitude.x;
    colorPhase = (phaseA - phaseB) / TAU * 0.16 + dot(point, directionA) * 0.08;
  } else if (uStyle == 2) {
    vec2 p = rotate((seed - 0.5) * 0.35 + 0.06 * sin(motion * 0.3)) * point;
    vec2 amplitude = vec2(0.0);
    for (int slit = 0; slit < 8; slit++) {
      if (slit >= uSources) break;
      float offset = float(slit) - 0.5 * float(uSources - 1);
      vec2 source = vec2(offset * uSeparation, -1.15);
      float distance = length(p - source);
      float phase = k * distance - carrierTime + offset * (uPhase + 0.7 * sin(motion * 0.4));
      amplitude += wave(phase);
    }
    amplitude /= float(uSources);
    intensity = dot(amplitude, amplitude);
    carrier = 0.5 + 0.5 * amplitude.x;
    colorPhase = p.x * 0.22 + length(p - vec2(0.0, -1.15)) * 0.17 + seed * 0.2;
  } else {
    vec2 p = rotate((seed - 0.5) * 0.4 + 0.08 * sin(motion * 0.2)) * point;
    float x = k * p.x * 0.25;
    float y = k * p.y * 0.25;
    // Independent even/odd modes also avoid a blank field when mode numbers match.
    float modeA = wave(float(uModeX) * x).x * wave(float(uModeY) * y).x;
    float modeB = wave(float(uModeY) * x).y * wave(float(uModeX) * y).y;
    float blend = 0.65 * sin(motion * 0.55 + orientation) + uPhase;
    float field = modeA * cos(blend) + modeB * sin(blend);
    intensity = field * field;
    carrier = 0.5 + 0.5 * field * cos(carrierTime);
    float width = max(fwidth(field), 0.012);
    nodes = 1.0 - smoothstep(width, width * 2.5 + 0.025, abs(field));
    // Fade nodal lines when the modes are too fine for the output resolution.
    nodes *= smoothstep(0.005, 0.08, abs(modeA) + abs(modeB));
    colorPhase = (modeA - modeB) * 0.27 + length(p) * 0.15;
  }

  float energy = pow(clamp(intensity, 0.0, 1.0), uContrast);
  float crest = pow(clamp(carrier, 0.0, 1.0), 4.0);
  vec3 pigment = spectrum(colorPhase + uHue + seed * 0.25 + time * 0.012);
  vec3 complementary = spectrum(colorPhase + uHue + seed * 0.25 + 0.21);
  vec3 color = vec3(0.004, 0.007, 0.018);
  color += pigment * energy * (0.38 + 1.7 * crest);
  color += complementary * energy * energy * uGlow * 0.65;
  color += mix(pigment, vec3(0.65, 0.9, 1.0), 0.6) * nodes * (0.12 + uGlow * 0.65);
  float vignette = 1.0 - 0.22 * smoothstep(0.3, 1.5, length(point / uScale));
  color = 1.0 - exp(-color * vignette * 1.65);
  outColor = vec4(pow(max(color, 0.0), vec3(0.9)), 1.0);
}
`;function N(e,t,n,a,i,o,l,s="float"){return{id:e,label:t,uniform:n,type:s,value:a,min:i,max:o,step:l}}const Zn=[{id:"interference-ripple-duet",name:"Interference Ripple Duet",description:"Orbiting wave sources weave luminous ripples through dark cancellation fringes.",frequency:8,controls:[N("separation","Source Separation","uSeparation",.85,.1,2,.01)]},{id:"interference-moire-weave",name:"Interference Moiré Weave",description:"Two rotating line gratings beat against one another in flowing spectral moiré bands.",frequency:18,controls:[N("angle","Crossing Angle","uAngle",12,0,90,.5),N("mismatch","Grating Mismatch","uMismatch",.04,0,.3,.005)]},{id:"interference-spectral-slits",name:"Interference Spectral Slits",description:"A phased row of wave sources fans into prismatic diffraction lobes and fine fringes.",frequency:9,controls:[N("sources","Slit Count","uSources",5,2,8,1,"int"),N("separation","Slit Spacing","uSeparation",.3,.08,.7,.01)]},{id:"interference-standing-lattice",name:"Interference Standing Lattice",description:"Crossed standing waves exchange energy across glowing, Chladni-inspired nodal lattices.",frequency:2,controls:[N("modeX","Horizontal Mode","uModeX",3,1,12,1,"int"),N("modeY","Vertical Mode","uModeY",4,1,12,1,"int")]}],$n=Zn.map((e,t)=>({id:e.id,name:e.name,description:e.description,fragment:Xn.replace("uniform int uStyle;",`const int uStyle = ${t};`),resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[N("speed","Animation Speed","uSpeed",1,0,3,.05),N("frequency","Wave Frequency","uFrequency",e.frequency,.5,32,.1),N("scale","Pattern Scale","uScale",1,.4,3,.05),...e.controls,N("phase","Relative Phase","uPhase",0,-3.14,3.14,.01),N("motion","Pattern Motion","uMotion",.5,0,1.5,.05),N("contrast","Fringe Contrast","uContrast",1.25,.5,3,.05),N("hue","Hue Shift","uHue",0,0,1,.01),N("glow","Wave Glow","uGlow",.8,0,2,.05),{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]})),Yn=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uPhase;
uniform int uComponents;
uniform int uIsoBands;
uniform float uLineThickness;
uniform float uNoiseAmount;
uniform float uSeed;

float hash11(float n) {
  return fract(sin(n) * 43758.5453123);
}

float randI(int i, float s, float ch) {
  return hash11(float(i) * 17.0 + s * 251.0 + ch * 0.61803);
}

int randint(int i, float s, float ch, int lo, int hiInclusive) {
  float r = randI(i, s, ch);
  return lo + int(floor(r * float(hiInclusive - lo + 1)));
}

float randUniform(int i, float s, float ch, float lo, float hi) {
  float r = randI(i, s, ch);
  return mix(lo, hi, r);
}

vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0 / 6.0, 4.0 / 6.0)) * 6.0 - 3.0);
  vec3 rgb = clamp(p - 1.0, 0.0, 1.0);
  return c.z * mix(vec3(1.0), rgb, c.y);
}

void main() {
  float minDim = min(uResolution.x, uResolution.y);
  vec2 p = (2.0 * gl_FragCoord.xy - uResolution) / minDim;

  float rn = length(p) / sqrt(2.0);
  float th = atan(p.y, p.x);

  int fMin = 1;
  int fMax = 4;
  float aMin = 0.20;
  float aMax = 0.85;
  int tCyclesMin = 0;
  int tCyclesMax = 2;
  int nThetaMin = 1;
  int nThetaMax = 4;
  int nTimeMin = 1;
  int nTimeMax = 2;
  int nRadMin = 0;
  int nRadMax = 2;

  float s = 0.0;
  float ampSum = 0.0;
  float twoPI = 6.283185307179586;

  for (int i = 0; i < 64; ++i) {
    if (i >= uComponents) {
      break;
    }

    int f = randint(i, uSeed, 11.0, fMin, fMax);
    float amp = randUniform(i, uSeed, 13.0, aMin, aMax);
    float phi0 = randUniform(i, uSeed, 17.0, 0.0, twoPI);
    int tCyc = randint(i, uSeed, 19.0, tCyclesMin, tCyclesMax);
    int nTh = randint(i, uSeed, 23.0, nThetaMin, nThetaMax);
    int nTi = randint(i, uSeed, 29.0, nTimeMin, nTimeMax);
    int nRa = randint(i, uSeed, 31.0, nRadMin, nRadMax);
    float nPhi = randUniform(i, uSeed, 37.0, 0.0, twoPI);

    amp *= 1.0 / max(1.0, sqrt(float(uComponents)));
    ampSum += abs(amp);

    float tTerm = twoPI * (float(tCyc) * uPhase);
    float angNoise = sin(float(nTh) * th + twoPI * float(nTi) * uPhase + nPhi);
    float radNoise = sin(twoPI * (float(nRa) * rn + float(nTi + 1) * uPhase) + 0.37 * nPhi);
    float noise = uNoiseAmount * (rn * angNoise + 0.4 * radNoise);

    s += amp * sin(twoPI * (float(f) * rn) + phi0 + tTerm + noise);
  }

  float ampNorm = (ampSum > 1e-9) ? ampSum : 1.0;
  float v = s / ampNorm;

  float line = abs(sin(3.141592653589793 * float(uIsoBands) * v));
  float lt = clamp(uLineThickness, 0.01, 0.75);

  float core = pow(max(0.0, 1.0 - (line / lt)), 1.5);
  float glow = pow(max(0.0, 1.0 - (line / (lt * 2.8))), 2.2);
  float intensity = min(1.0, core + 0.45 * glow);

  if (rn > 0.985) {
    float t = clamp((rn - 0.985) / (1.0 - 0.985), 0.0, 1.0);
    intensity *= (1.0 - t);
  }

  float t1 = sin(twoPI * (1.0 * uPhase));
  float t2 = cos(twoPI * (2.0 * uPhase));
  float hue = 0.24 * rn
    + 0.18 * v
    + 0.12 * sin(th)
    + 0.08 * cos(2.0 * th)
    + 0.06 * sin(3.0 * th)
    + 0.07 * t1
    + 0.05 * t2
    + 0.06 * sin(twoPI * (0.25 * rn + 1.0 * uPhase));
  hue = hue - floor(hue);

  float sat = min(1.0, 0.9 + 0.1 * intensity);
  float bri = min(1.0, 0.95 * intensity + 0.35 * glow);

  vec3 rgb = hsv2rgb(vec3(hue, sat, bri));
  outColor = vec4(rgb, 1.0);
}
`,Kn=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uPhase;
uniform float uScale;
uniform int uOctaves;
uniform float uLacunarity;
uniform float uGain;
uniform int uIsoBands;
uniform float uLineThickness;
uniform float uSeed;
uniform float uBubbleAmp;
uniform float uBubbleFreq;
uniform float uBubbleDetail;

const float PI = 3.14159265358979323846;
const float TAU = 6.28318530717958647692;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float h11(float n) {
  return fract(sin(n) * 43758.5453123);
}

vec2 h21(float n) {
  return vec2(h11(n * 19.0 + 0.73), h11(n * 23.0 + 1.91));
}

float fbm(vec2 p, int octaves, float lac, float gain) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  vec2 pp = p;
  for (int i = 0; i < 12; ++i) {
    if (i >= octaves) {
      break;
    }
    sum += amp * noise(pp);
    norm += amp;
    pp *= lac;
    amp *= gain;
  }
  return (norm > 1e-6) ? sum / norm : 0.0;
}

vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0 / 6.0, 4.0 / 6.0)) * 6.0 - 3.0);
  vec3 rgb = clamp(p - 1.0, 0.0, 1.0);
  return c.z * mix(vec3(1.0), rgb, c.y);
}

void main() {
  float minDim = min(uResolution.x, uResolution.y);
  vec2 p = (gl_FragCoord.xy - 0.5 * uResolution) / minDim;

  vec2 seedShift = (h21(uSeed * 0.137) - 0.5) * 1024.0;
  vec2 timeShift = vec2(cos(TAU * uPhase), sin(TAU * uPhase)) * (0.75 * uScale);
  vec2 world = p * uScale + seedShift + timeShift;

  vec2 warpOff = vec2(cos(TAU * (uPhase + 0.27)), sin(TAU * (uPhase + 0.27))) * (0.33 * uScale);
  float base0 = fbm(world + warpOff, max(1, uOctaves), max(1.01, uLacunarity), clamp(uGain, 0.01, 0.99));
  float signed0 = base0 * 2.0 - 1.0;
  float tanh0 = tanh(1.35 * signed0);

  vec2 swirl = vec2(-p.y, p.x);
  vec2 warp = (0.18 * uScale) * (swirl * tanh0)
    + (0.12 * uScale) * vec2(sin(world.y * 0.8), cos(world.x * 0.8)) * tanh0;
  vec2 world2 = world + warp;

  float base1 = fbm(world2 + warpOff * 0.6, max(1, uOctaves), max(1.01, uLacunarity), clamp(uGain, 0.01, 0.99));
  float signed1 = base1 * 2.0 - 1.0;
  float h = 0.5 + 0.5 * tanh(1.25 * signed1);
  float hCurve = h * h * (3.0 - 2.0 * h);
  float hFinal = mix(h, hCurve, 0.6);

  float bubbleDet = max(0.25, uBubbleDetail);
  vec2 bubbleTimeShift = vec2(cos(TAU * (uPhase + 0.43)), sin(TAU * (uPhase + 0.43))) * (0.55 * bubbleDet);
  float bubbleNoise = fbm(world2 * bubbleDet + bubbleTimeShift, max(1, uOctaves), max(1.01, uLacunarity), clamp(uGain, 0.01, 0.99));
  float bubbleWave = sin(TAU * (uBubbleFreq * uPhase) + bubbleNoise * PI + 1.5 * tanh0);
  float hBubbled = hFinal + uBubbleAmp * bubbleWave * (0.35 + 0.65 * bubbleNoise);
  hBubbled = clamp(hBubbled, 0.0, 1.0);

  float e = 1.25 / minDim;
  float hx = fbm(world2 + vec2(e, 0.0), uOctaves, uLacunarity, uGain)
    - fbm(world2 - vec2(e, 0.0), uOctaves, uLacunarity, uGain);
  float hy = fbm(world2 + vec2(0.0, e), uOctaves, uLacunarity, uGain)
    - fbm(world2 - vec2(0.0, e), uOctaves, uLacunarity, uGain);
  float slope = length(vec2(hx, hy));

  int bands = max(1, uIsoBands);
  float line = abs(sin(PI * float(bands) * hBubbled));
  float lt = clamp(uLineThickness, 0.02, 0.75);

  float core = pow(max(0.0, 1.0 - (line / lt)), 1.35);
  float glow = pow(max(0.0, 1.0 - (line / (lt * 3.0))), 2.2);
  float intensity = clamp(core + 0.5 * glow, 0.0, 1.0);

  float r = length(p) / 0.9;
  float vignette = smoothstep(1.0, 0.6, r);
  intensity *= vignette;

  float hue = fract(0.62 * hBubbled + 0.18 * slope + 0.1 * sin(TAU * uPhase));
  float sat = mix(0.65, 1.0, intensity);
  float bri = mix(0.12, 1.0, intensity);
  hue = fract(hue + 0.05 * tanh0 + 0.04 * sin(TAU * (uPhase + hBubbled)));

  vec3 rgb = hsv2rgb(vec3(hue, sat, bri));
  outColor = vec4(rgb, 1.0);
}
`,Qn=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 iResolution;
uniform float iTime;

uniform float uLoopDuration;
uniform float uSpeed;
uniform float uTwist;
uniform float uNoiseScale;
uniform float uNoiseAmp;
uniform float uColorCycle;
uniform float uFogDensity;
uniform vec3 uBaseColor;

const float TAU = 6.28318530718;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float fbm(vec2 p) {
  float sum = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 5; i++) {
    sum += amp * noise(p);
    p *= 2.0;
    amp *= 0.5;
  }
  return sum;
}

vec3 tunnelPalette(float t) {
  return 0.5 + 0.5 * cos(TAU * (t + vec3(0.0, 0.17, 0.36)));
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * iResolution.xy) / iResolution.y;

  float phase = mod(iTime, uLoopDuration) / max(uLoopDuration, 0.001);
  float theta = phase * TAU;
  vec2 loopA = vec2(cos(theta), sin(theta));
  vec2 loopB = vec2(cos(2.0 * theta + 0.7), sin(3.0 * theta - 0.5));

  float baseR = length(uv);
  float a = atan(uv.y, uv.x);
  float twist = uTwist * (0.65 + 0.35 * loopA.x);
  a += twist * baseR + 0.25 * loopB.y;

  vec2 dir = vec2(cos(a), sin(a));
  vec2 flow = loopA * (0.7 + 0.3 * uSpeed) + loopB * (0.25 + 0.2 * uSpeed);
  vec2 np = dir * (0.9 * uNoiseScale) + uv * (2.2 * uNoiseScale) + flow * (0.75 * uNoiseScale);
  float n = fbm(np);
  float n2 = fbm(np * 1.9 + loopB * 3.0 + loopA.yx * 1.7);

  float r = baseR + uNoiseAmp * ((n - 0.5) * 1.4 + (n2 - 0.5) * 0.8);
  float lane = 0.5 + 0.5 * sin(a * 9.0 + n * 4.0 + 2.8 * loopB.x);
  float rings = 0.5 + 0.5 * cos(r * 22.0 - n2 * 5.5 + 2.2 * loopA.y);
  float tunnel = smoothstep(0.28, 0.92, lane * 0.75 + rings * 0.95);

  float huePhase = a / TAU + 0.25 * n + 0.12 * n2 + 0.12 * uColorCycle * loopA.y;
  vec3 dynamicHue = tunnelPalette(huePhase);
  vec3 oilHue = tunnelPalette(huePhase + 0.12 * loopB.x + 0.08 * loopA.y);
  vec3 col = mix(uBaseColor, dynamicHue, 0.45);
  col = mix(col, oilHue, 0.45 + 0.25 * lane);
  col = mix(col, vec3(1.0), 0.55 * tunnel);

  float fogBase = exp(-baseR * uFogDensity);
  float glowBase = pow(fogBase, 1.8);
  float e = 0.003 * max(0.5, uNoiseScale);
  vec2 grad;
  grad.x = fbm(np + vec2(e, 0.0)) - fbm(np - vec2(e, 0.0));
  grad.y = fbm(np + vec2(0.0, e)) - fbm(np - vec2(0.0, e));
  vec2 normal2D = normalize(grad + vec2(1e-6));
  vec2 uvR = uv + normal2D * (0.028 + 0.02 * glowBase);

  float rR = length(uvR);
  float aR = atan(uvR.y, uvR.x) + twist * rR + 0.25 * loopB.x;
  vec2 dirR = vec2(cos(aR), sin(aR));
  vec2 npR = dirR * (0.9 * uNoiseScale) + uvR * (2.2 * uNoiseScale) + flow * (0.75 * uNoiseScale);
  float nR = fbm(npR);
  float nR2 = fbm(npR * 1.9 + loopB * 3.0 + loopA.yx * 1.7);
  float laneR = 0.5 + 0.5 * sin(aR * 9.0 + nR * 4.0 + 2.8 * loopA.x);
  float ringsR = 0.5 + 0.5 * cos(rR * 22.0 - nR2 * 5.5 + 2.2 * loopB.y);
  vec3 colR = mix(uBaseColor, tunnelPalette(aR / TAU + 0.25 * nR + 0.12 * nR2 + 0.12 * uColorCycle * loopB.x), 0.45);
  colR = mix(colR, tunnelPalette(aR / TAU + 0.14 * loopA.x + 0.08 * nR), 0.45 + 0.25 * laneR);
  colR = mix(colR, vec3(1.0), 0.45 * smoothstep(0.28, 0.92, laneR * 0.75 + ringsR * 0.95));

  col = mix(col, colR, 0.58);
  col *= mix(0.55, 1.7, fogBase);
  col += glowBase * 0.32 * (0.5 * dynamicHue + 0.5 * oilHue);

  col = clamp(col, 0.0, 1.0);
  outColor = vec4(col, 1.0);
}
`,Jn=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform int uIterations;
uniform float uScale;
uniform float uRotation;
uniform float uGlowIntensity;
uniform vec3 uColorPrimary;
uniform vec3 uColorSecondary;

float sdSegment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a;
  vec2 ba = b - a;
  float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * h);
}

vec2 rotate(vec2 p, float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

float kochSegmentDistanceIter(vec2 p, vec2 a, vec2 b, int iterations) {
  vec2 ab = b - a;
  float len = max(length(ab), 1e-6);
  vec2 dir = ab / len;
  vec2 nrm = vec2(-dir.y, dir.x);
  vec2 pl = vec2(dot(p - a, dir) / len, dot(p - a, nrm) / len);

  const float c60 = 0.5;
  const float s60 = 0.8660254037844386;
  mat2 invRotPlus = mat2(c60, s60, -s60, c60);
  mat2 invRotMinus = mat2(c60, -s60, s60, c60);

  const int MAX_ITERS = 8;
  int it = min(iterations, MAX_ITERS);
  float scaleAccum = 1.0;

  for (int i = 0; i < MAX_ITERS; ++i) {
    if (i >= it) {
      break;
    }
    pl *= 3.0;
    float region = floor(pl.x);

    if (region == 1.0) {
      vec2 c = vec2(1.5, 0.0);
      vec2 pr = pl - c;
      vec2 pr1 = invRotPlus * pr;
      vec2 pr2 = invRotMinus * pr;
      vec2 p1 = pr1 + c;
      vec2 p2 = pr2 + c;
      pl = (abs(p1.y) < abs(p2.y)) ? p1 : p2;
    }

    pl.x -= region;
    scaleAccum *= (1.0 / 3.0);
  }

  float dLocal = sdSegment(pl, vec2(0.0, 0.0), vec2(1.0, 0.0));
  return dLocal * len * scaleAccum;
}

float kochSnowflakeDistance(vec2 p, float size, int iterations) {
  float h = size * sqrt(3.0) / 2.0;
  vec2 v1 = vec2(0.0, h * 2.0 / 3.0);
  vec2 v2 = vec2(-size / 2.0, -h / 3.0);
  vec2 v3 = vec2(size / 2.0, -h / 3.0);

  float d1 = kochSegmentDistanceIter(p, v1, v2, iterations);
  float d2 = kochSegmentDistanceIter(p, v2, v3, iterations);
  float d3 = kochSegmentDistanceIter(p, v3, v1, iterations);
  return min(min(d1, d2), d3);
}

float trianglePerimeterDistance(vec2 p, float size) {
  float h = size * sqrt(3.0) / 2.0;
  vec2 v1 = vec2(0.0, h * 2.0 / 3.0);
  vec2 v2 = vec2(-size / 2.0, -h / 3.0);
  vec2 v3 = vec2(size / 2.0, -h / 3.0);
  float d1 = sdSegment(p, v1, v2);
  float d2 = sdSegment(p, v2, v3);
  float d3 = sdSegment(p, v3, v1);
  return min(min(d1, d2), d3);
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uResolution.xy) / min(uResolution.x, uResolution.y);
  float angle = uTime * uRotation;
  uv = rotate(uv, angle);

  float distKoch = kochSnowflakeDistance(uv, uScale, uIterations);
  float distTri = trianglePerimeterDistance(uv, uScale);
  float dist = min(distKoch, distTri * 0.75);

  const float lineWidth = 0.004;
  const float lineOuterMult = 1.5;
  const float lineInnerMult = 0.5;
  const float distanceScale = 15.0;
  const float timeScale = 2.0;
  const float glowMix = 0.4;
  const float edgeGlowMult = 0.3;

  float line = smoothstep(lineWidth * lineOuterMult, lineWidth * lineInnerMult, dist);
  float glow = exp(-dist * distanceScale * uGlowIntensity);
  float colorMix = sin(dist * distanceScale - uTime * timeScale) * 0.5 + 0.5;
  vec3 color = mix(uColorPrimary, uColorSecondary, colorMix);

  vec3 finalColor = color * (line + glow * glowMix);
  vec3 edgeGlowColor = vec3(0.2, 0.3, 0.5);
  finalColor += edgeGlowColor * glow * uGlowIntensity * edgeGlowMult;

  outColor = vec4(finalColor, 1.0);
}
`,ea=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform int uIterations;
uniform float uScale;
uniform float uRotation;
uniform float uGlowIntensity;
uniform vec3 uColorPrimary;
uniform vec3 uColorSecondary;

mat2 rot2(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat2(c, -s, s, c);
}

float sdSegment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a;
  vec2 ba = b - a;
  float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * h);
}

float quasi(vec2 p, int waves) {
  float A = 0.0;
  for (int i = 0; i < 16; ++i) {
    if (i >= waves) {
      break;
    }
    float ang = 6.2831853 * float(i) * 0.5 * (sqrt(5.0) - 1.0);
    vec2 k = vec2(cos(ang), sin(ang));
    A += cos(dot(k, p) * 3.0);
  }
  return A / float(max(1, waves));
}

float kochSegmentIter(vec2 p, vec2 a, vec2 b, int it) {
  vec2 ex = normalize(b - a);
  vec2 ey = vec2(-ex.y, ex.x);
  float L = length(b - a);

  vec2 v = vec2(dot(p - a, ex), dot(p - a, ey));
  vec2 w = v / L;

  float s = 1.0;
  for (int k = 0; k < 8; ++k) {
    if (k >= it) {
      break;
    }
    w *= 3.0;
    s /= 3.0;
    if (w.x > 1.0 && w.x < 2.0) {
      w = rot2(-3.14159265 / 3.0) * (w - vec2(1.0, 0.0));
    } else if (w.x >= 2.0) {
      w.x -= 2.0;
    }
  }

  float d = sdSegment(w, vec2(0.0), vec2(1.0, 0.0));
  return d * L * s;
}

float kochSnowflakeDist(vec2 p, float size, int it) {
  float r = size;
  vec2 v0 = r * vec2(cos(0.0), sin(0.0));
  vec2 v1 = r * vec2(cos(2.094395102), sin(2.094395102));
  vec2 v2 = r * vec2(cos(4.188790205), sin(4.188790205));

  float d0 = kochSegmentIter(p, v0, v1, it);
  float d1 = kochSegmentIter(p, v1, v2, it);
  float d2 = kochSegmentIter(p, v2, v0, it);
  return min(d0, min(d1, d2));
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uResolution) / uResolution.y;

  float r = length(uv);
  float vig = smoothstep(1.2, 0.2, r);
  vec3 bg = mix(uColorSecondary * 0.06, uColorSecondary * 0.22, vig);

  vec2 p = uv * uScale;
  p *= rot2(uRotation);
  float q1 = quasi(p * 2.8 + 0.3 * vec2(cos(uTime * 0.17), sin(uTime * 0.21)), 9);
  float q2 = quasi(p.yx * 3.1 + 0.2 * vec2(sin(uTime * 0.13), cos(uTime * 0.19)), 7);
  float warpAmp = 0.06 + 0.045 * (0.5 + 0.5 * sin(uTime * 0.57));
  vec2 pWarp = p + warpAmp * vec2(q1, q2);

  float maxIt = float(clamp(uIterations, 1, 8));
  float minIt = max(1.0, maxIt - 3.0);
  float iAnim = mix(minIt, maxIt, 0.5 + 0.5 * sin(uTime * 0.27));
  int i0 = int(floor(iAnim));
  int i1 = min(i0 + 1, 8);
  float itMix = fract(iAnim);

  float radius = 0.70 + 0.12 * sin(uTime * 0.41);
  float d0 = kochSnowflakeDist(pWarp, radius, i0);
  float d1 = kochSnowflakeDist(pWarp, radius, i1);
  float d = mix(d0, d1, itMix);

  float lineWidth = 0.0035 + 0.0015 * (0.5 + 0.5 * sin(uTime * 0.77));
  float edge = smoothstep(lineWidth, 0.0, d);
  float glow = exp(-14.0 * d) * uGlowIntensity;

  vec3 snow = mix(uColorSecondary, uColorPrimary, edge) + glow * uColorPrimary;
  vec3 col = bg + snow;

  outColor = vec4(col, 1.0);
}
`,ta=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform vec2 uGridSize;
uniform sampler2D uState;
uniform int uPass;
uniform float uTime;
uniform float uSelfWeight;
uniform float uNeighborWeight;
uniform float uDecay;
uniform float uRotate;
uniform float uInjectAmp;
uniform float uInjectRadius;
uniform float uValueGain;
uniform float uSeed;

float hash11(float n) {
  return fract(sin(n) * 43758.5453123);
}

vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0 / 6.0, 4.0 / 6.0)) * 6.0 - 3.0);
  vec3 rgb = clamp(p - 1.0, 0.0, 1.0);
  return c.z * mix(vec3(1.0), rgb, c.y);
}

vec2 sampleState(vec2 uv) {
  vec2 gridUV = uv * uGridSize - 0.5;
  vec2 base = floor(gridUV);
  vec2 f = fract(gridUV);
  vec2 invGrid = 1.0 / uGridSize;
  vec2 p00 = (base + vec2(0.5, 0.5)) * invGrid;
  vec2 p10 = (base + vec2(1.5, 0.5)) * invGrid;
  vec2 p01 = (base + vec2(0.5, 1.5)) * invGrid;
  vec2 p11 = (base + vec2(1.5, 1.5)) * invGrid;
  vec2 v00 = texture(uState, p00).rg;
  vec2 v10 = texture(uState, p10).rg;
  vec2 v01 = texture(uState, p01).rg;
  vec2 v11 = texture(uState, p11).rg;
  vec2 v0 = mix(v00, v10, f.x);
  vec2 v1 = mix(v01, v11, f.x);
  return mix(v0, v1, f.y);
}

vec2 diffuseVec2(vec2 uv, vec2 texel) {
  vec2 c = texture(uState, uv).rg;
  vec2 sum = c * uSelfWeight;
  sum += texture(uState, uv + vec2(texel.x, 0.0)).rg * uNeighborWeight;
  sum += texture(uState, uv - vec2(texel.x, 0.0)).rg * uNeighborWeight;
  sum += texture(uState, uv + vec2(0.0, texel.y)).rg * uNeighborWeight;
  sum += texture(uState, uv - vec2(0.0, texel.y)).rg * uNeighborWeight;
  float norm = max(1e-4, uSelfWeight + 4.0 * uNeighborWeight);
  return sum / norm;
}

void main() {
  if (uPass == 2) {
    vec2 uv = (gl_FragCoord.xy + 0.5) / uGridSize;
    vec2 ab = vec2(0.0);
    float seed = uSeed * 0.001;
    float radius = 0.08;
    for (int i = 0; i < 3; ++i) {
      float fi = float(i);
      vec2 pos = vec2(hash11(seed + fi * 3.1 + 1.0), hash11(seed + fi * 4.7 + 2.0));
      float ang = hash11(seed + fi * 5.3 + 3.0) * 6.2831853;
      float d = distance(uv, pos);
      float g = exp(-d * d / (radius * radius));
      ab += g * vec2(cos(ang), sin(ang));
    }
    outColor = vec4(ab, 0.0, 1.0);
    return;
  }

  if (uPass == 0) {
    vec2 texel = 1.0 / uGridSize;
    vec2 uv = (gl_FragCoord.xy + 0.5) / uGridSize;
    vec2 ab = diffuseVec2(uv, texel);

    float ang = uRotate;
    float ca = cos(ang);
    float sa = sin(ang);
    ab = mat2(ca, -sa, sa, ca) * ab;
    ab *= uDecay;

    float seed = uSeed * 0.001;
    float t = uTime * 0.6 + seed * 3.0;
    vec2 pos = 0.5 + 0.32 * vec2(sin(t * 1.1 + seed), cos(t * 1.4 + seed * 1.7));
    float injectAng = t * 1.7 + seed * 5.0;
    float dist = distance(uv, pos);
    float sigma = max(1e-4, uInjectRadius);
    float g = exp(-dist * dist / (sigma * sigma));
    ab += uInjectAmp * g * vec2(cos(injectAng), sin(injectAng));

    outColor = vec4(ab, 0.0, 1.0);
    return;
  }

  vec2 uv = gl_FragCoord.xy / uResolution;
  vec2 ab = sampleState(uv);
  float angle = atan(ab.y, ab.x);
  float mag = length(ab);
  float hue = (angle + 3.14159265) / 6.2831853;
  float value = clamp(mag * uValueGain, 0.0, 1.0);
  vec3 rgb = hsv2rgb(vec3(hue, 1.0, value));
  outColor = vec4(rgb, 1.0);
}
`,na=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform vec2 uGridSize;
uniform sampler2D uState;
uniform int uPass;
uniform float uTime;
uniform float uSelfWeight;
uniform float uNeighborWeight;
uniform float uDecay;
uniform float uBlobAmp;
uniform float uBlobRadius;
uniform float uSpeed;
uniform float uFlowGain;
uniform float uFlowThreshold;
uniform float uSeed;

float hash11(float n) {
  return fract(sin(n) * 43758.5453123);
}

vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0 / 6.0, 4.0 / 6.0)) * 6.0 - 3.0);
  vec3 rgb = clamp(p - 1.0, 0.0, 1.0);
  return c.z * mix(vec3(1.0), rgb, c.y);
}

float sampleState(vec2 uv) {
  vec2 gridUV = uv * uGridSize - 0.5;
  vec2 base = floor(gridUV);
  vec2 f = fract(gridUV);
  vec2 invGrid = 1.0 / uGridSize;
  vec2 p00 = (base + vec2(0.5, 0.5)) * invGrid;
  vec2 p10 = (base + vec2(1.5, 0.5)) * invGrid;
  vec2 p01 = (base + vec2(0.5, 1.5)) * invGrid;
  vec2 p11 = (base + vec2(1.5, 1.5)) * invGrid;
  float v00 = texture(uState, p00).r;
  float v10 = texture(uState, p10).r;
  float v01 = texture(uState, p01).r;
  float v11 = texture(uState, p11).r;
  float v0 = mix(v00, v10, f.x);
  float v1 = mix(v01, v11, f.x);
  return mix(v0, v1, f.y);
}

float diffuseScalar(vec2 uv, vec2 texel) {
  float c = texture(uState, uv).r;
  float sum = c * uSelfWeight;
  sum += texture(uState, uv + vec2(texel.x, 0.0)).r * uNeighborWeight;
  sum += texture(uState, uv - vec2(texel.x, 0.0)).r * uNeighborWeight;
  sum += texture(uState, uv + vec2(0.0, texel.y)).r * uNeighborWeight;
  sum += texture(uState, uv - vec2(0.0, texel.y)).r * uNeighborWeight;
  float norm = max(1e-4, uSelfWeight + 4.0 * uNeighborWeight);
  return sum / norm;
}

void main() {
  if (uPass == 2) {
    outColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  if (uPass == 0) {
    vec2 texel = 1.0 / uGridSize;
    vec2 uv = (gl_FragCoord.xy + 0.5) / uGridSize;
    float x = diffuseScalar(uv, texel);
    x *= uDecay;

    float seed = uSeed * 0.001;
    float t = uTime * uSpeed + seed * 2.0;
    vec2 c1 = 0.5 + 0.34 * vec2(sin(t * 1.2 + seed), cos(t * 1.6 + seed * 1.3));
    vec2 c2 = 0.5 + 0.30 * vec2(sin(t * 0.8 + seed * 2.1), cos(t * 1.1 + seed * 0.7));
    float sigma = max(1e-4, uBlobRadius);
    float g1 = exp(-distance(uv, c1) * distance(uv, c1) / (sigma * sigma));
    float g2 = exp(-distance(uv, c2) * distance(uv, c2) / (sigma * sigma));
    x += uBlobAmp * (g1 + 0.8 * g2);

    x = clamp(x, 0.0, 1.0);
    outColor = vec4(x, 0.0, 0.0, 1.0);
    return;
  }

  vec2 uv = gl_FragCoord.xy / uResolution;
  vec2 texel = 1.0 / uGridSize;
  float xL = sampleState(uv - vec2(texel.x, 0.0));
  float xR = sampleState(uv + vec2(texel.x, 0.0));
  float xD = sampleState(uv - vec2(0.0, texel.y));
  float xU = sampleState(uv + vec2(0.0, texel.y));

  vec2 grad = vec2(xR - xL, xU - xD);
  float mag = length(grad) * uFlowGain;
  float threshold = max(0.0, uFlowThreshold);
  float edge = smoothstep(threshold, threshold + 0.05, mag);

  float hue = (atan(grad.y, grad.x) + 3.14159265) / 6.2831853;
  float value = clamp(mag, 0.0, 1.0) * edge;
  vec3 rgb = hsv2rgb(vec3(hue, 0.9, value));
  outColor = vec4(rgb, 1.0);
}
`,aa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform vec2 uGridSize;
uniform sampler2D uState;
uniform int uPass;
uniform float uTime;
uniform float uSelfWeight;
uniform float uNeighborWeight;
uniform float uDecay;
uniform float uThreshold;
uniform float uSharpness;
uniform float uNoiseAmp;
uniform float uTurbulence;
uniform float uInjectAmp;
uniform float uInjectRadius;
uniform float uSpeed;
uniform float uSeed;

float hash11(float n) {
  return fract(sin(n) * 43758.5453123);
}

float hash21(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float diffuseScalar(vec2 uv, vec2 texel) {
  float c = texture(uState, uv).r;
  float sum = c * uSelfWeight;
  sum += texture(uState, uv + vec2(texel.x, 0.0)).r * uNeighborWeight;
  sum += texture(uState, uv - vec2(texel.x, 0.0)).r * uNeighborWeight;
  sum += texture(uState, uv + vec2(0.0, texel.y)).r * uNeighborWeight;
  sum += texture(uState, uv - vec2(0.0, texel.y)).r * uNeighborWeight;
  float norm = max(1e-4, uSelfWeight + 4.0 * uNeighborWeight);
  return sum / norm;
}

float sigmoid(float z) {
  return 1.0 / (1.0 + exp(-z));
}

vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0 / 6.0, 4.0 / 6.0)) * 6.0 - 3.0);
  vec3 rgb = clamp(p - 1.0, 0.0, 1.0);
  return c.z * mix(vec3(1.0), rgb, c.y);
}

float sampleState(vec2 uv) {
  vec2 gridUV = uv * uGridSize - 0.5;
  vec2 base = floor(gridUV);
  vec2 f = fract(gridUV);
  vec2 invGrid = 1.0 / uGridSize;
  vec2 p00 = (base + vec2(0.5, 0.5)) * invGrid;
  vec2 p10 = (base + vec2(1.5, 0.5)) * invGrid;
  vec2 p01 = (base + vec2(0.5, 1.5)) * invGrid;
  vec2 p11 = (base + vec2(1.5, 1.5)) * invGrid;
  float x00 = texture(uState, p00).r;
  float x10 = texture(uState, p10).r;
  float x01 = texture(uState, p01).r;
  float x11 = texture(uState, p11).r;
  float x0 = mix(x00, x10, f.x);
  float x1 = mix(x01, x11, f.x);
  return mix(x0, x1, f.y);
}

vec2 flowField(vec2 uv, float t) {
  float s1 = sin(uv.y * 6.0 + t);
  float s2 = cos(uv.x * 6.0 - t * 1.1);
  float n1 = hash21(uv * uGridSize + t * 0.7);
  float n2 = hash21(uv * uGridSize + t * 0.7 + vec2(12.3, 45.6));
  vec2 flow = vec2(s1 + (n1 - 0.5) * 1.2, s2 + (n2 - 0.5) * 1.2);
  return normalize(flow + vec2(1e-3));
}

void main() {
  if (uPass == 2) {
    vec2 uv = (gl_FragCoord.xy + 0.5) / uGridSize;
    float seed = uSeed * 0.001;
    float x = hash21(uv * uGridSize + seed) * 0.25;
    outColor = vec4(x, 0.0, 0.0, 1.0);
    return;
  }

  if (uPass == 0) {
    vec2 texel = 1.0 / uGridSize;
    vec2 uv = (gl_FragCoord.xy + 0.5) / uGridSize;
    float t = uTime * uSpeed + uSeed * 0.001;
    float advect = 0.02 + 0.04 * clamp(uNoiseAmp, 0.0, 1.0);
    vec2 flow = flowField(uv, t);
    vec2 uvAdv = uv + flow * advect * max(0.0, uTurbulence);
    float x = diffuseScalar(uvAdv, texel);

    x = sigmoid(uSharpness * (x - uThreshold));
    x *= uDecay;

    float seed = uSeed * 0.001;
    float injectT = uTime * uSpeed + seed * 4.0;
    vec2 pos = 0.5 + 0.33 * vec2(sin(injectT * 1.1 + seed), cos(injectT * 1.4 + seed * 1.9));
    float sigma = max(1e-4, uInjectRadius);
    float g = exp(-distance(uv, pos) * distance(uv, pos) / (sigma * sigma));
    x += uInjectAmp * g;

    float noise = (hash21(uv * uGridSize + uTime * 2.0 + seed) - 0.5) * uNoiseAmp;
    x = clamp(x + noise, 0.0, 1.0);
    outColor = vec4(x, 0.0, 0.0, 1.0);
    return;
  }

  vec2 uv = gl_FragCoord.xy / uResolution;
  float x = sampleState(uv);
  float hue = fract(0.6 + 0.1 * sin(uTime * 0.25) + x * 1.2);
  float sat = clamp(0.5 + x * 0.8, 0.0, 1.0);
  float val = clamp(0.15 + x * 1.1, 0.0, 1.0);
  vec3 rgb = hsv2rgb(vec3(hue, sat, val));
  outColor = vec4(rgb, 1.0);
}
`,oa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform float uTime;
uniform vec2 uResolution;
uniform int uIterations;
uniform float uRotateSpeed;
uniform float uFoldOffset;
uniform float uStepScale;
uniform float uGlow;
uniform float uCameraDistance;
uniform float uCameraSpin;
uniform vec3 uColorPrimary;
uniform vec3 uColorSecondary;
uniform float uColorMix;
uniform float uAlphaGain;

vec3 palette(float d) {
    vec3 base = mix(uColorPrimary, uColorSecondary, clamp(d, 0.0, 1.0));
    return mix(base, base * base, uColorMix);
}

vec2 rotate2D(vec2 p, float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, s, -s, c) * p;
}

float mapFunc(vec3 p) {
    float t = uTime * uRotateSpeed;
    for (int i = 0; i < 64; ++i) {
        if (i >= uIterations) break;
        p.xz = rotate2D(p.xz, t);
        p.xy = rotate2D(p.xy, t * 1.89);
        p.xz = abs(p.xz);
        p.xz -= vec2(uFoldOffset);
    }
    return dot(sign(p), p) / uStepScale;
}

vec4 rm(vec3 ro, vec3 rd) {
    float t = 0.0;
    vec3 col = vec3(0.0);
    float d = 1.0;

    for (int i = 0; i < 72; ++i) {
        vec3 p = ro + rd * t;
        d = mapFunc(p) * 0.5;

        if (d < 0.02) break;
        if (d > 120.0) break;

        float shade = length(p) * 0.08;
        col += palette(shade) * uGlow / (400.0 * d);
        t += d;
    }

    float alpha = 1.0 / (max(d, 0.01) * 100.0);
    return vec4(col, clamp(alpha * uAlphaGain, 0.0, 1.0));
}

void main() {
    vec2 fragCoord = gl_FragCoord.xy;
    vec2 uv = (fragCoord - (uResolution * 0.5)) / uResolution.x;

    vec3 ro = vec3(0.0, 0.0, -uCameraDistance);
    ro.xz = rotate2D(ro.xz, uTime * uCameraSpin);

    vec3 cf = normalize(-ro);
    vec3 cs = normalize(cross(cf, vec3(0.0, 1.0, 0.0)));
    vec3 cu = normalize(cross(cf, cs));

    vec3 uuv = ro + cf * 3.0 + uv.x * cs + uv.y * cu;
    vec3 rd = normalize(uuv - ro);

    outColor = rm(ro, rd);
}
`,ia=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uSeaHeight;
uniform float uSeaChoppy;
uniform float uSeaSpeed;
uniform float uSeaFreq;
uniform float uCamHeight;
uniform float uCamDistance;
uniform float uCamYaw;
uniform float uCamPitch;
uniform float uSkyBoost;
uniform float uWaterBrightness;
uniform vec3 uWaterTint;

const int NUM_STEPS = 32;
const int ITER_GEOMETRY = 3;
const int ITER_FRAGMENT = 5;
const float PI = 3.141592;
const float EPSILON = 1e-3;
#define EPSILON_NRM (0.1 / uResolution.x)
const mat2 octave_m = mat2(1.6, 1.2, -1.2, 1.6);

mat3 fromEuler(vec3 ang) {
  vec2 a1 = vec2(sin(ang.x), cos(ang.x));
  vec2 a2 = vec2(sin(ang.y), cos(ang.y));
  vec2 a3 = vec2(sin(ang.z), cos(ang.z));
  mat3 m;
  m[0] = vec3(a1.y * a3.y + a1.x * a2.x * a3.x, a1.y * a2.x * a3.x + a3.y * a1.x, -a2.y * a3.x);
  m[1] = vec3(-a2.y * a1.x, a1.y * a2.y, a2.x);
  m[2] = vec3(a3.y * a1.x * a2.x + a1.y * a3.x, a1.x * a3.x - a1.y * a3.y * a2.x, a2.y * a3.y);
  return m;
}

float hash(vec2 p) {
  float h = dot(p, vec2(127.1, 311.7));
  return fract(sin(h) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return -1.0 + 2.0 * mix(
    mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float diffuse(vec3 n, vec3 l, float p) {
  return pow(dot(n, l) * 0.4 + 0.6, p);
}

float specular(vec3 n, vec3 l, vec3 e, float s) {
  float nrm = (s + 8.0) / (PI * 8.0);
  return pow(max(dot(reflect(e, n), l), 0.0), s) * nrm;
}

vec3 getSkyColor(vec3 e) {
  e.y = (max(e.y, 0.0) * 0.8 + 0.2) * 0.8;
  return vec3(pow(1.0 - e.y, 2.0), 1.0 - e.y, 0.6 + (1.0 - e.y) * 0.4) * uSkyBoost;
}

float sea_octave(vec2 uv, float choppy) {
  uv += noise(uv);
  vec2 wv = 1.0 - abs(sin(uv));
  vec2 swv = abs(cos(uv));
  wv = mix(wv, swv, wv);
  return pow(1.0 - pow(wv.x * wv.y, 0.65), choppy);
}

float map(vec3 p, float seaTime) {
  float freq = uSeaFreq;
  float amp = uSeaHeight;
  float choppy = uSeaChoppy;
  vec2 uv = p.xz;
  uv.x *= 0.75;

  float d;
  float h = 0.0;
  for (int i = 0; i < ITER_GEOMETRY; i++) {
    d = sea_octave((uv + seaTime) * freq, choppy);
    d += sea_octave((uv - seaTime) * freq, choppy);
    h += d * amp;
    uv *= octave_m;
    freq *= 1.9;
    amp *= 0.22;
    choppy = mix(choppy, 1.0, 0.2);
  }
  return p.y - h;
}

float map_detailed(vec3 p, float seaTime) {
  float freq = uSeaFreq;
  float amp = uSeaHeight;
  float choppy = uSeaChoppy;
  vec2 uv = p.xz;
  uv.x *= 0.75;

  float d;
  float h = 0.0;
  for (int i = 0; i < ITER_FRAGMENT; i++) {
    d = sea_octave((uv + seaTime) * freq, choppy);
    d += sea_octave((uv - seaTime) * freq, choppy);
    h += d * amp;
    uv *= octave_m;
    freq *= 1.9;
    amp *= 0.22;
    choppy = mix(choppy, 1.0, 0.2);
  }
  return p.y - h;
}

vec3 getSeaColor(vec3 p, vec3 n, vec3 l, vec3 eye, vec3 dist) {
  float fresnel = clamp(1.0 - dot(n, -eye), 0.0, 1.0);
  fresnel = min(fresnel * fresnel * fresnel, 0.5);

  vec3 seaBase = uWaterTint * 0.2;
  vec3 seaWater = mix(vec3(0.8, 0.9, 0.6), uWaterTint, 0.5) * uWaterBrightness;

  vec3 reflected = getSkyColor(reflect(eye, n));
  vec3 refracted = seaBase + diffuse(n, l, 80.0) * seaWater * 0.12;

  vec3 color = mix(refracted, reflected, fresnel);

  float atten = max(1.0 - dot(dist, dist) * 0.001, 0.0);
  color += seaWater * (p.y - uSeaHeight) * 0.18 * atten;

  color += specular(n, l, eye, 600.0 * inversesqrt(dot(dist, dist)));

  return color;
}

vec3 getNormal(vec3 p, float eps, float seaTime) {
  vec3 n;
  n.y = map_detailed(p, seaTime);
  n.x = map_detailed(vec3(p.x + eps, p.y, p.z), seaTime) - n.y;
  n.z = map_detailed(vec3(p.x, p.y, p.z + eps), seaTime) - n.y;
  n.y = eps;
  return normalize(n);
}

float heightMapTracing(vec3 ori, vec3 dir, out vec3 p, float seaTime) {
  float tm = 0.0;
  float tx = 1000.0;
  float hx = map(ori + dir * tx, seaTime);
  if (hx > 0.0) {
    p = ori + dir * tx;
    return tx;
  }
  float hm = map(ori, seaTime);
  for (int i = 0; i < NUM_STEPS; i++) {
    float tmid = mix(tm, tx, hm / (hm - hx));
    p = ori + dir * tmid;
    float hmid = map(p, seaTime);
    if (hmid < 0.0) {
      tx = tmid;
      hx = hmid;
    } else {
      tm = tmid;
      hm = hmid;
    }
    if (abs(hmid) < EPSILON) break;
  }
  return mix(tm, tx, hm / (hm - hx));
}

vec3 getPixel(vec2 coord, float time, float seaTime) {
  vec2 uv = coord / uResolution.xy;
  uv = uv * 2.0 - 1.0;
  uv.x *= uResolution.x / uResolution.y;

  vec3 ang = vec3(sin(time * 3.0) * 0.1 + uCamPitch, sin(time) * 0.2 + 0.3, time + uCamYaw);
  vec3 ori = vec3(0.0, uCamHeight, time * uCamDistance);
  vec3 dir = normalize(vec3(uv.xy, -2.0));
  dir.z += length(uv) * 0.14;
  dir = normalize(dir) * fromEuler(ang);

  vec3 p;
  heightMapTracing(ori, dir, p, seaTime);
  vec3 dist = p - ori;
  vec3 n = getNormal(p, dot(dist, dist) * EPSILON_NRM, seaTime);
  vec3 light = normalize(vec3(0.0, 1.0, 0.8));

  return mix(
    getSkyColor(dir),
    getSeaColor(p, n, light, dir, dist),
    pow(smoothstep(0.0, -0.02, dir.y), 0.2)
  );
}

void main() {
  vec2 fragCoord = gl_FragCoord.xy;
  float time = uTime * uTimeScale;
  float seaTime = 1.0 + time * uSeaSpeed;

  vec3 color = getPixel(fragCoord, time, seaTime);
  outColor = vec4(pow(color, vec3(0.65)), 1.0);
}
`,la=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uSeaHeight;
uniform float uSeaChoppy;
uniform float uSeaSpeed;
uniform float uSeaFreq;
uniform float uCamHeight;
uniform float uCamDistance;
uniform float uCamYaw;
uniform float uCamPitch;
uniform float uSkyBoost;
uniform float uWaterBrightness;
uniform float uFilmThickness;
uniform float uDiffraction;
uniform float uOilScale;
uniform float uOilWarp;
uniform float uPlasmaDensity;
uniform float uDischargeSpeed;
uniform float uSpectralContrast;
uniform float uPlasmaGlow;
uniform float uAcidSky;
uniform float uHueShift;
uniform float uSeed;

const int NUM_STEPS = 32;
const int ITER_GEOMETRY = 3;
const int ITER_FRAGMENT = 5;
const float PI = 3.141592;
const float TAU = 6.28318530718;
const float EPSILON = 1e-3;
#define EPSILON_NRM (0.1 / uResolution.x)
const mat2 octave_m = mat2(1.6, 1.2, -1.2, 1.6);

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

mat3 fromEuler(vec3 angle) {
  vec2 a1 = vec2(sin(angle.x), cos(angle.x));
  vec2 a2 = vec2(sin(angle.y), cos(angle.y));
  vec2 a3 = vec2(sin(angle.z), cos(angle.z));
  mat3 matrix;
  matrix[0] = vec3(a1.y * a3.y + a1.x * a2.x * a3.x, a1.y * a2.x * a3.x + a3.y * a1.x, -a2.y * a3.x);
  matrix[1] = vec3(-a2.y * a1.x, a1.y * a2.y, a2.x);
  matrix[2] = vec3(a3.y * a1.x * a2.x + a1.y * a3.x, a1.x * a3.x - a1.y * a3.y * a2.x, a2.y * a3.y);
  return matrix;
}

float hash(vec2 point) {
  float value = dot(point + fract(uSeed * 0.000001) * 19.17, vec2(127.1, 311.7));
  return fract(sin(value) * 43758.5453123);
}

float signedNoise(vec2 point) {
  vec2 cell = floor(point);
  vec2 local = fract(point);
  vec2 curve = local * local * (3.0 - 2.0 * local);
  return -1.0 + 2.0 * mix(
    mix(hash(cell), hash(cell + vec2(1.0, 0.0)), curve.x),
    mix(hash(cell + vec2(0.0, 1.0)), hash(cell + vec2(1.0)), curve.x),
    curve.y
  );
}

float fbm(vec2 point) {
  float value = 0.0;
  float amplitude = 0.52;
  for (int octave = 0; octave < 5; octave++) {
    value += amplitude * signedNoise(point);
    point = rotate2d(0.57) * point * 2.03 + vec2(1.7, -2.4);
    amplitude *= 0.49;
  }
  return value;
}

float diffuse(vec3 normal, vec3 light, float power) {
  return pow(dot(normal, light) * 0.4 + 0.6, power);
}

float specular(vec3 normal, vec3 light, vec3 eye, float shininess) {
  float normalization = (shininess + 8.0) / (PI * 8.0);
  return pow(max(dot(reflect(eye, normal), light), 0.0), shininess) * normalization;
}

vec3 spectralPalette(float phase) {
  return 0.5 + 0.5 * cos(TAU * (
    phase * vec3(1.0, 1.29, 1.63)
      + vec3(0.02, 0.31, 0.68)
      + uHueShift * vec3(1.0, 0.83, 1.17)
  ));
}

vec3 getSkyColor(vec3 eye) {
  eye.y = (max(eye.y, 0.0) * 0.8 + 0.2) * 0.8;
  float horizon = 1.0 - eye.y;
  vec3 naturalSky = vec3(horizon * horizon, horizon, 0.6 + horizon * 0.4);
  vec3 acidSky = mix(
    spectralPalette(eye.y * 0.35 + 0.08),
    spectralPalette(0.62 - eye.y * 0.22),
    horizon
  ) * vec3(0.62, 0.72, 0.82);
  return mix(naturalSky, acidSky, uAcidSky) * uSkyBoost;
}

float seaOctave(vec2 uv, float choppy) {
  uv += signedNoise(uv);
  vec2 wave = 1.0 - abs(sin(uv));
  vec2 smoothWave = abs(cos(uv));
  wave = mix(wave, smoothWave, wave);
  return pow(1.0 - pow(wave.x * wave.y, 0.65), choppy);
}

float map(vec3 point, float seaTime) {
  float frequency = uSeaFreq;
  float amplitude = uSeaHeight;
  float choppy = uSeaChoppy;
  vec2 uv = point.xz;
  uv.x *= 0.75;
  float height = 0.0;

  for (int octave = 0; octave < ITER_GEOMETRY; octave++) {
    float wave = seaOctave((uv + seaTime) * frequency, choppy);
    wave += seaOctave((uv - seaTime) * frequency, choppy);
    height += wave * amplitude;
    uv *= octave_m;
    frequency *= 1.9;
    amplitude *= 0.22;
    choppy = mix(choppy, 1.0, 0.2);
  }
  return point.y - height;
}

float mapDetailed(vec3 point, float seaTime) {
  float frequency = uSeaFreq;
  float amplitude = uSeaHeight;
  float choppy = uSeaChoppy;
  vec2 uv = point.xz;
  uv.x *= 0.75;
  float height = 0.0;

  for (int octave = 0; octave < ITER_FRAGMENT; octave++) {
    float wave = seaOctave((uv + seaTime) * frequency, choppy);
    wave += seaOctave((uv - seaTime) * frequency, choppy);
    height += wave * amplitude;
    uv *= octave_m;
    frequency *= 1.9;
    amplitude *= 0.22;
    choppy = mix(choppy, 1.0, 0.2);
  }
  return point.y - height;
}

vec3 getAcidSeaColor(
  vec3 point,
  vec3 normal,
  vec3 light,
  vec3 eye,
  vec3 distance,
  float time
) {
  float fresnel = clamp(1.0 - dot(normal, -eye), 0.0, 1.0);
  fresnel = min(fresnel * fresnel * fresnel, 0.58);

  vec2 oilPoint = point.xz * uOilScale;
  vec2 drift = vec2(time * 0.045, -time * 0.037);
  vec2 warpA = vec2(
    fbm(oilPoint * 0.72 + drift),
    fbm(oilPoint * 0.72 + vec2(5.2, -3.4) - drift.yx)
  );
  vec2 warpB = vec2(
    fbm(oilPoint * 1.65 + warpA * 1.4 - drift * 0.6),
    fbm(oilPoint * 1.65 - warpA.yx * 1.3 + drift * 0.5 + 8.7)
  );
  vec2 fluidPoint = oilPoint + (warpA * 0.72 + warpB * 0.28) * uOilWarp;

  float broadFilm = fbm(fluidPoint * 0.85 - drift * 0.7);
  float fineFilm = fbm(fluidPoint * 2.6 + warpB * 1.8 + drift);
  float crestFilm = dot(normal.xz, vec2(0.7, -0.5)) * 0.65;
  float thickness = uFilmThickness * (
    broadFilm * 2.5 + fineFilm * 0.72 + crestFilm + point.y * 0.22
  );

  vec3 film = spectralPalette(thickness * uDiffraction);
  film = smoothstep(vec3(0.06), vec3(0.94), film);
  film = pow(max(film, 0.0), vec3(max(uSpectralContrast, 0.1)));
  vec3 shiftedFilm = spectralPalette((thickness + fineFilm * 0.34) * uDiffraction + 0.17);

  float diffractionRidge = pow(
    1.0 - abs(sin((thickness + broadFilm * 0.28) * uDiffraction * TAU)),
    8.0
  );
  float plasmaPhase = fineFilm * uPlasmaDensity * 7.5
    + broadFilm * 4.0
    + dot(normal.xz, vec2(2.7, -2.1))
    - time * uDischargeSpeed;
  float plasmaVein = pow(1.0 - abs(sin(plasmaPhase)), 13.0);
  float crest = pow(max(0.0, 1.0 - normal.y), 2.2);
  float travelingCharge = pow(
    1.0 - abs(sin(point.x * 0.11 + point.z * 0.08 - time * uDischargeSpeed * 1.6)),
    16.0
  );

  vec3 reflected = getSkyColor(reflect(eye, normal));
  vec3 acidBase = film * (0.14 + 0.26 * uWaterBrightness);
  acidBase += shiftedFilm * diffractionRidge * (0.16 + 0.18 * uWaterBrightness);
  acidBase += diffuse(normal, light, 70.0) * film * 0.09;
  vec3 color = mix(acidBase, reflected * (0.7 + film * 0.45), fresnel);

  float attenuation = max(1.0 - dot(distance, distance) * 0.001, 0.0);
  color += film * (point.y - uSeaHeight) * 0.12 * attenuation;
  color += mix(film, vec3(0.78, 0.9, 1.0), 0.68)
    * plasmaVein * uPlasmaGlow * (0.34 + crest * 0.9);
  color += shiftedFilm * travelingCharge * plasmaVein * uPlasmaGlow * 0.75;
  color += vec3(0.92, 0.98, 1.0)
    * specular(normal, light, eye, 520.0 * inversesqrt(dot(distance, distance)));
  return color;
}

vec3 getNormal(vec3 point, float epsilon, float seaTime) {
  vec3 normal;
  normal.y = mapDetailed(point, seaTime);
  normal.x = mapDetailed(vec3(point.x + epsilon, point.y, point.z), seaTime) - normal.y;
  normal.z = mapDetailed(vec3(point.x, point.y, point.z + epsilon), seaTime) - normal.y;
  normal.y = epsilon;
  return normalize(normal);
}

float heightMapTracing(vec3 origin, vec3 direction, out vec3 point, float seaTime) {
  float nearDistance = 0.0;
  float farDistance = 1000.0;
  float farHeight = map(origin + direction * farDistance, seaTime);
  if (farHeight > 0.0) {
    point = origin + direction * farDistance;
    return farDistance;
  }
  float nearHeight = map(origin, seaTime);
  for (int stepIndex = 0; stepIndex < NUM_STEPS; stepIndex++) {
    float midpoint = mix(nearDistance, farDistance, nearHeight / (nearHeight - farHeight));
    point = origin + direction * midpoint;
    float midpointHeight = map(point, seaTime);
    if (midpointHeight < 0.0) {
      farDistance = midpoint;
      farHeight = midpointHeight;
    } else {
      nearDistance = midpoint;
      nearHeight = midpointHeight;
    }
    if (abs(midpointHeight) < EPSILON) {
      break;
    }
  }
  return mix(nearDistance, farDistance, nearHeight / (nearHeight - farHeight));
}

vec3 getPixel(vec2 coordinate, float time, float seaTime) {
  vec2 uv = coordinate / uResolution.xy;
  uv = uv * 2.0 - 1.0;
  uv.x *= uResolution.x / uResolution.y;

  vec3 angle = vec3(sin(time * 3.0) * 0.1 + uCamPitch, sin(time) * 0.2 + 0.3, time + uCamYaw);
  vec3 origin = vec3(0.0, uCamHeight, time * uCamDistance);
  vec3 direction = normalize(vec3(uv.xy, -2.0));
  direction.z += length(uv) * 0.14;
  direction = normalize(direction) * fromEuler(angle);

  vec3 point;
  heightMapTracing(origin, direction, point, seaTime);
  vec3 distance = point - origin;
  vec3 normal = getNormal(point, dot(distance, distance) * EPSILON_NRM, seaTime);
  vec3 light = normalize(vec3(0.0, 1.0, 0.8));

  return mix(
    getSkyColor(direction),
    getAcidSeaColor(point, normal, light, direction, distance, time),
    pow(smoothstep(0.0, -0.02, direction.y), 0.2)
  );
}

void main() {
  float time = uTime * uTimeScale;
  float seaTime = 1.0 + time * uSeaSpeed;
  vec3 color = getPixel(gl_FragCoord.xy, time, seaTime);
  outColor = vec4(pow(max(color, 0.0), vec3(0.68)), 1.0);
}`,ra=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uSeed;

uniform float uSeaHeight;
uniform float uSeaChoppy;
uniform float uSeaSpeed;
uniform float uSeaFreq;
uniform float uCamHeight;
uniform float uCamDistance;
uniform float uCamYaw;
uniform float uCamPitch;
uniform float uReflection;

uniform float uWaterScale;
uniform float uWaterSpeed;
uniform int uFractalIters;
uniform float uFoldScale;
uniform float uFoldOffset;
uniform float uRotSpeed;
uniform float uDetailLevel;
uniform float uSmoothBlend;
uniform float uWaterHue;
uniform float uHueSpeed;
uniform float uSaturation;
uniform float uWaterBrightness;
uniform float uWaterContrast;
uniform float uWaterGlow;

uniform float uSkyScale;
uniform float uSkySpeed;
uniform float uSkyBoost;
uniform float uFilmThickness;
uniform float uDiffraction;
uniform float uFluidWarp;
uniform float uDropletScale;
uniform float uPlasmaDensity;
uniform float uDischargeSpeed;
uniform float uSpectralContrast;
uniform float uPlasmaGlow;
uniform float uSkyHue;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;
const mat2 OCTAVE_MATRIX = mat2(1.6, 1.2, -1.2, 1.6);

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

float seaHash(vec2 point) {
  float value = dot(point + fract(uSeed * 0.000001) * 19.17, vec2(127.1, 311.7));
  return fract(sin(value) * 43758.5453123);
}

float seaNoise(vec2 point) {
  vec2 cell = floor(point);
  vec2 local = fract(point);
  vec2 curve = local * local * (3.0 - 2.0 * local);
  return -1.0 + 2.0 * mix(
    mix(seaHash(cell), seaHash(cell + vec2(1.0, 0.0)), curve.x),
    mix(seaHash(cell + vec2(0.0, 1.0)), seaHash(cell + vec2(1.0)), curve.x),
    curve.y
  );
}

float seaOctave(vec2 point, float choppy) {
  point += seaNoise(point);
  vec2 wave = 1.0 - abs(sin(point));
  wave = mix(wave, abs(cos(point)), wave);
  return pow(max(1.0 - pow(wave.x * wave.y, 0.65), 0.0), choppy);
}

// The same multiscale wave surface used by Seascape and Acidscape.
float seaMap(vec3 point, float seaTime, bool detailed) {
  vec2 uv = point.xz * vec2(0.75, 1.0);
  float frequency = uSeaFreq;
  float amplitude = uSeaHeight;
  float choppy = uSeaChoppy;
  float height = 0.0;
  for (int octave = 0; octave < 5; octave++) {
    if (!detailed && octave >= 3) break;
    float wave = seaOctave((uv + seaTime) * frequency, choppy);
    wave += seaOctave((uv - seaTime) * frequency, choppy);
    height += wave * amplitude;
    uv *= OCTAVE_MATRIX;
    frequency *= 1.9;
    amplitude *= 0.22;
    choppy = mix(choppy, 1.0, 0.2);
  }
  return point.y - height;
}

bool traceSea(vec3 origin, vec3 direction, float seaTime, out vec3 point) {
  float nearDistance = 0.0;
  float farDistance = 450.0;
  point = origin + direction * farDistance;
  float nearHeight = seaMap(origin, seaTime, false);
  float farHeight = seaMap(point, seaTime, false);
  if (farHeight > 0.0) return false;

  for (int stepIndex = 0; stepIndex < 32; stepIndex++) {
    float fraction = nearHeight / max(nearHeight - farHeight, 0.00001);
    float midpoint = mix(nearDistance, farDistance, fraction);
    point = origin + direction * midpoint;
    float midpointHeight = seaMap(point, seaTime, false);
    if (abs(midpointHeight) < 0.001) return true;
    if (midpointHeight < 0.0) {
      farDistance = midpoint;
      farHeight = midpointHeight;
    } else {
      nearDistance = midpoint;
      nearHeight = midpointHeight;
    }
  }
  return true;
}

vec3 seaNormal(vec3 point, float distanceSquared, float seaTime) {
  float epsilon = clamp(distanceSquared * 0.1 / uResolution.x, 0.002, 35.0);
  float height = seaMap(point, seaTime, true);
  return normalize(vec3(
    seaMap(point + vec3(epsilon, 0.0, 0.0), seaTime, true) - height,
    epsilon,
    seaMap(point + vec3(0.0, 0.0, epsilon), seaTime, true) - height
  ));
}

// Fractal Reverie's noise, nested domain warps, and four color palettes.
float reverieHash(vec2 point) {
  point = fract(point * vec2(234.34, 435.45));
  point += dot(point, point + 34.23 + fract(uSeed * 0.000001));
  return fract(point.x * point.y);
}

float reverieNoise(vec2 point) {
  vec2 cell = floor(point);
  vec2 local = fract(point);
  vec2 curve = local * local * local * (local * (local * 6.0 - 15.0) + 10.0);
  return mix(
    mix(reverieHash(cell), reverieHash(cell + vec2(1.0, 0.0)), curve.x),
    mix(reverieHash(cell + vec2(0.0, 1.0)), reverieHash(cell + vec2(1.0)), curve.x),
    curve.y
  );
}

float reverieFbm(vec2 point, float footprint) {
  float value = 0.0;
  float amplitude = 0.55;
  float normalization = 0.0;
  int octaves = clamp(uFractalIters + 3, 3, 8);
  for (int octave = 0; octave < 8; octave++) {
    if (octave >= octaves) break;
    // Blend unresolved octaves to their mean instead of aliasing near the horizon.
    float detail = 1.0 - smoothstep(0.25, 0.8, footprint);
    value += amplitude * mix(0.5, reverieNoise(point), detail);
    normalization += amplitude;
    point = rotate2d(0.45 + 0.03 * float(octave)) * point * 2.02 + vec2(0.31, -0.27);
    footprint *= 2.02;
    amplitude *= mix(0.46, 0.60, uSmoothBlend);
  }
  return value / max(normalization, 0.0001);
}

vec3 palNeon(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(1.0, 0.8, 0.6) + vec3(0.00, 0.33, 0.67)));
}

vec3 palLava(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(0.7, 0.9, 1.3) + vec3(0.00, 0.18, 0.55)));
}

vec3 palFire(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(1.3, 0.5, 0.8) + vec3(0.25, 0.00, 0.55)));
}

vec3 palIce(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(0.6, 0.9, 1.2) + vec3(0.55, 0.70, 0.85)));
}

vec2 reverieWarp(vec2 point, float time, float footprint) {
  float drift = time * (0.05 + uRotSpeed * 0.12);
  float scale = 0.75 + uFoldScale * 0.35;
  vec2 q = vec2(
    reverieFbm(point * scale + vec2(0.0, drift), footprint * scale),
    reverieFbm(point * scale + vec2(4.8, -drift * 0.8), footprint * scale)
  );
  vec2 r = vec2(
    reverieFbm(point * (scale + 0.6) + (q - 0.5) * 2.0 + vec2(1.7, -2.6) + drift * 0.4, footprint * (scale + 0.6)),
    reverieFbm(point * (scale + 0.4) + (q - 0.5) * 2.0 + vec2(-3.1, 0.9) - drift * 0.3, footprint * (scale + 0.4))
  );
  return point + (q + r - 1.0) * (0.22 + uFoldOffset * 0.25);
}

vec3 reverieWater(vec3 point, vec3 normal, float time, float footprint) {
  vec2 uv = point.xz * uWaterScale;
  vec2 p = uv * 2.174 + vec2(time * 0.0108, 0.066);
  // A small normal offset lets the color fields bend over the wave crests.
  p += normal.xz * 0.12;
  vec2 q = reverieWarp(p, time, footprint);
  vec2 r = reverieWarp(q * 1.35 + vec2(2.4, -1.8), time * 0.7, footprint * 1.35);
  float field = reverieFbm(q, footprint);
  float filaments = reverieFbm(r * 1.7 + vec2(time * 0.03, -time * 0.025), footprint * 2.295);
  float mist = reverieFbm(p * 0.65 - vec2(time * 0.02, time * 0.015), footprint * 0.65);
  float ridgeScale = 1.4 + 0.2 * uDetailLevel;
  float ridges = 1.0 - abs(2.0 * reverieFbm(q * ridgeScale, footprint * ridgeScale) - 1.0);
  float glowMask = smoothstep(0.30, 0.88, mix(field, ridges, 0.55));
  float veil = smoothstep(0.18, 0.82, mix(mist, filaments, 0.4));
  float colorTime = uWaterHue + time * uHueSpeed * 0.25 + fract(uSeed * 0.000001);
  float horizon = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
  // Bounded radial variation avoids rapid palette flicker in distant water.
  float radial = length(uv) / (1.0 + length(uv));
  vec3 cool = mix(
    palIce(colorTime + field * 0.45 + mist * 0.2),
    palNeon(colorTime + filaments * 0.35 + horizon * 0.15),
    0.45 + 0.25 * horizon
  );
  vec3 warm = mix(
    palLava(colorTime + ridges * 0.50 + 0.08 * radial),
    palFire(colorTime + glowMask * 0.65 + filaments * 0.15),
    glowMask
  );
  vec3 color = mix(cool * (0.22 + 0.18 * horizon), warm, veil);
  color += palFire(colorTime + filaments + radial * 0.1) * glowMask * glowMask
    * (0.10 + 0.05 * uWaterGlow);
  color += palNeon(colorTime + mist * 0.6 + 0.12 * radial)
    * pow(max(1.0 - radial * 0.75, 0.0), 2.0) * 0.095;
  float haze = smoothstep(0.25, 1.35, radial + (1.0 - horizon) * 0.35);
  color = mix(color, cool * 0.35, haze * 0.35);
  color *= 0.75 + 0.25 * uWaterBrightness;
  float luma = dot(color, vec3(0.299, 0.587, 0.114));
  color = mix(vec3(luma), color, uSaturation);
  color = max(mix(vec3(0.5), color, uWaterContrast), 0.0);
  return color / (color + 0.35);
}

// Plasma Oil Diffraction projected onto a sky dome, also sampled by reflections.
float oilHash(vec2 point) {
  point += fract(uSeed * 0.000001) * 17.73;
  vec3 p = fract(vec3(point.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

vec2 oilHash22(vec2 point) {
  float value = oilHash(point);
  return vec2(value, oilHash(point + value + 19.19));
}

float oilNoise(vec2 point) {
  vec2 cell = floor(point);
  vec2 local = fract(point);
  local = local * local * (3.0 - 2.0 * local);
  return mix(
    mix(oilHash(cell), oilHash(cell + vec2(1.0, 0.0)), local.x),
    mix(oilHash(cell + vec2(0.0, 1.0)), oilHash(cell + vec2(1.0)), local.x),
    local.y
  );
}

float oilFbm(vec2 point) {
  float value = 0.0;
  float amplitude = 0.52;
  for (int octave = 0; octave < 6; octave++) {
    value += amplitude * oilNoise(point);
    point = rotate2d(0.58) * point * 2.03 + vec2(1.7, -2.4);
    amplitude *= 0.49;
  }
  return value;
}

float cellularEdge(vec2 point, float time, out float cellDistance) {
  vec2 base = floor(point);
  vec2 local = fract(point);
  float nearest = 10.0;
  float secondNearest = 10.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 offset = vec2(float(x), float(y));
      vec2 random = oilHash22(base + offset);
      vec2 center = offset + 0.5
        + 0.34 * sin(time * vec2(0.23, 0.19) + random * TAU) - local;
      float distanceSquared = dot(center, center);
      if (distanceSquared < nearest) {
        secondNearest = nearest;
        nearest = distanceSquared;
      } else if (distanceSquared < secondNearest) {
        secondNearest = distanceSquared;
      }
    }
  }
  cellDistance = sqrt(nearest);
  return sqrt(secondNearest) - sqrt(nearest);
}

vec3 thinFilm(float thickness, float contrast) {
  vec3 phase = TAU * (thickness * vec3(1.0, 1.29, 1.63) * uDiffraction
    + uSkyHue * vec3(1.0, 0.83, 1.17));
  vec3 reflected = 0.5 + 0.5 * cos(phase + vec3(0.0, 0.45, 0.9));
  reflected = smoothstep(vec3(0.08), vec3(0.92), reflected);
  return pow(max(reflected, 0.0), vec3(max(contrast, 0.1)));
}

vec3 plasmaSky(vec3 direction, float time) {
  vec2 point = direction.xz / (0.65 + max(direction.y, 0.0));
  point *= uSkyScale;
  vec2 drift = vec2(time * 0.055, -time * 0.041);
  vec2 warpA = vec2(
    oilFbm(point * 1.15 + drift),
    oilFbm(point * 1.15 + vec2(5.4, -3.1) - drift.yx)
  ) - 0.5;
  vec2 warpB = vec2(
    oilFbm(point * 2.05 + warpA * 1.7 - drift * 0.6),
    oilFbm(point * 2.05 - warpA.yx * 1.5 + drift * 0.45 + 8.2)
  ) - 0.5;
  vec2 fluidPoint = point + (warpA * 0.75 + warpB * 0.35) * uFluidWarp;
  float cellDistance;
  float cellGap = cellularEdge(fluidPoint * uDropletScale, time, cellDistance);
  float oilBoundary = exp(-cellGap * 38.0);
  float dropletInterior = 1.0 - smoothstep(0.08, 0.62, cellDistance);
  float broadFilm = oilFbm(fluidPoint * 1.7 - drift * 0.8);
  float fineFilm = oilFbm(fluidPoint * 4.6 + warpB * 2.1 + drift);
  float radialFilm = sin(length(fluidPoint + warpA * 0.3) * 8.0 - time * 0.36) * 0.5 + 0.5;
  float thickness = uFilmThickness * (
    broadFilm * 2.8 + fineFilm * 0.85 + radialFilm * 0.4 + cellDistance * 1.25
  );
  vec3 diffractionColor = thinFilm(thickness, uSpectralContrast);
  vec3 shiftedFilm = thinFilm(thickness + cellGap * 2.5 + 0.11, uSpectralContrast * 0.85);
  float diffractionRings = pow(
    1.0 - abs(sin((thickness + fineFilm * 0.3) * uDiffraction * TAU)), 7.0
  );
  float gradientField = oilFbm(fluidPoint * 3.2 + warpA * 2.0 - time * 0.09);
  float plasmaPhase = gradientField * uPlasmaDensity * 8.0
    + broadFilm * 5.0 + cellGap * 7.0 - time * uDischargeSpeed;
  float plasma = pow(1.0 - abs(sin(plasmaPhase)), 12.0);
  float boundaryPlasma = oilBoundary * pow(
    1.0 - abs(sin(thickness * 4.0 - time * uDischargeSpeed * 1.3)), 5.0
  );
  float sparks = pow(
    1.0 - abs(sin((fluidPoint.x - fluidPoint.y) * 11.0 + warpB.x * 9.0 - time * 1.7)), 18.0
  ) * plasma;
  vec3 color = vec3(0.004, 0.006, 0.012);
  color += diffractionColor * (0.13 + dropletInterior * 0.24);
  color += shiftedFilm * oilBoundary * 0.42;
  color += diffractionColor * diffractionRings * (0.2 + uPlasmaGlow * 0.18);
  color += mix(diffractionColor, vec3(0.72, 0.88, 1.0), 0.62) * plasma * uPlasmaGlow * 0.92;
  color += mix(shiftedFilm, vec3(1.0), 0.7) * boundaryPlasma * uPlasmaGlow * 1.25;
  color += vec3(0.72, 0.86, 1.0) * sparks * uPlasmaGlow * 1.4;
  float oilySpecular = pow(max(0.0, 1.0 - length(warpB) * 1.35), 6.0);
  color += shiftedFilm * oilySpecular * dropletInterior * 0.24;
  return (1.0 - exp(-color * 1.42)) * uSkyBoost;
}

void main() {
  float time = uTime * uTimeScale;
  float seaTime = 1.0 + time * uSeaSpeed;
  float skyTime = time * uSkySpeed;
  vec2 uv = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  vec3 origin = vec3(0.0, max(uCamHeight, uSeaHeight * 2.6 + 0.2), time * uCamDistance);
  vec3 direction = normalize(vec3(uv, -2.0));
  direction.z += length(uv) * 0.14;
  direction.yz = rotate2d(uCamPitch + sin(time * 0.16) * 0.018) * direction.yz;
  direction.xy = rotate2d(sin(time * 0.11) * 0.012) * direction.xy;
  direction.xz = rotate2d(uCamYaw + time * 0.035) * direction.xz;
  direction = normalize(direction);
  vec3 sky = plasmaSky(direction, skyTime);
  vec3 color = sky;
  vec3 point;
  bool hitSea = traceSea(origin, direction, seaTime, point);
  // Evaluate derivatives before the branch so neighboring sky pixels stay defined.
  float footprint = max(length(dFdx(point.xz)), length(dFdy(point.xz))) * uWaterScale * 2.174;
  if (hitSea) {
    vec3 distance = point - origin;
    float distanceSquared = max(dot(distance, distance), 0.001);
    vec3 normal = seaNormal(point, distanceSquared, seaTime);
    vec3 light = normalize(vec3(0.0, 1.0, 0.8));
    vec3 water = reverieWater(point, normal, time * uWaterSpeed, footprint);
    water *= 0.55 + 0.45 * max(dot(normal, light), 0.0);
    float fresnel = pow(clamp(1.0 - dot(normal, -direction), 0.0, 1.0), 3.0);
    vec3 reflected = plasmaSky(reflect(direction, normal), skyTime);
    water = mix(water, reflected, fresnel * uReflection);
    float crest = pow(max(1.0 - normal.y, 0.0), 2.0);
    water += palNeon(uWaterHue + point.y * 0.2) * crest * uWaterGlow * 0.045;
    float shininess = 520.0 * inversesqrt(distanceSquared);
    float specular = pow(max(dot(reflect(direction, normal), light), 0.0), shininess);
    water += vec3(0.86, 0.94, 1.0) * specular * (shininess + 8.0) / (PI * 8.0) * 0.35;
    float haze = 1.0 - exp(-sqrt(distanceSquared) * 0.012);
    water = mix(water, sky, haze * 0.72);
    float horizonBlend = pow(1.0 - smoothstep(-0.025, 0.0, direction.y), 0.2);
    color = mix(sky, water, horizonBlend);
  }
  outColor = vec4(pow(max(color, 0.0), vec3(0.85)), 1.0);
}
`,sa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uTileScale;
uniform float uIntensity;
uniform float uContrast;
uniform float uWaveShift;
uniform vec3 uTint;
uniform float uSwirlStrength;
uniform float uSwirlGridScale;
uniform float uSwirlRadius;
uniform float uSwirlWobble;
uniform float uSwirlWobbleSpeed;
uniform float uSwirlSpin;
uniform float uSwirlDesync;
uniform float uSwirlPulse;
uniform float uSwirlColorTwist;
uniform float uRainbowStrength;
uniform float uRainbowScale;
uniform float uRainbowSpeed;
uniform float uRainbowContrast;

const float TAU = 6.28318530718;
const int MAX_ITER = 5;

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

mat2 rot(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat2(c, -s, s, c);
}

// Loose wobbly lattice of out-of-sync whirlpools: each cell hosts a
// breathing vortex whose radius pulses and whose spin waxes and wanes on
// its own clock. Warps \`uv\` in place and returns the net swirl amount.
float whirlpoolField(inout vec2 uv, float time) {
  float grid = max(uSwirlGridScale, 0.01);
  vec2 gp = uv * grid;
  vec2 cell = floor(gp);
  float swirlSum = 0.0;
  vec2 warped = uv;
  for (int oy = -1; oy <= 1; oy++) {
    for (int ox = -1; ox <= 1; ox++) {
      vec2 id = cell + vec2(float(ox), float(oy));
      vec2 rnd = hash22(id + 41.7);
      float phase = (rnd.x + rnd.y) * TAU * uSwirlDesync;
      vec2 wobble = vec2(
        cos(time * uSwirlWobbleSpeed * (0.5 + rnd.y) + phase),
        sin(time * uSwirlWobbleSpeed * (0.6 + rnd.x) + phase * 2.3)
      ) * uSwirlWobble;
      vec2 center = (id + 0.5 + (rnd - 0.5) * 0.9 + wobble) / grid;
      vec2 d = warped - center;
      float dist = length(d);
      // Breathing radius: each whirlpool inhales and exhales out of sync.
      float breath = 1.0 + uSwirlPulse * sin(time * (0.4 + rnd.x * 0.7) + phase);
      float radius = max(uSwirlRadius, 0.01) * breath / grid;
      float falloff = smoothstep(radius, 0.0, dist);
      falloff *= falloff * (3.0 - 2.0 * falloff);
      // Alternate spin direction on a checkerboard for counter-rotation.
      float dir = mod(id.x + id.y, 2.0) < 1.0 ? 1.0 : -1.0;
      float spin = sin(time * uSwirlSpin * (0.8 + rnd.y * 0.5) + phase) * 0.6 + 0.7;
      float angle = uSwirlStrength * dir * spin * falloff;
      warped = center + rot(angle) * (warped - center);
      swirlSum += angle;
    }
  }
  uv = warped;
  return swirlSum;
}

void main() {
  float time = uTime * uTimeScale + 23.0;
  vec2 uv = gl_FragCoord.xy / uResolution.xy;

  float swirl = whirlpoolField(uv, time);

  vec2 p = mod(uv * TAU * uTileScale, TAU) - 250.0;
  vec2 i = p;
  float c = 1.0;
  float inten = 0.005;

  for (int n = 0; n < MAX_ITER; n++) {
    float t = time * (1.0 - (3.5 / float(n + 1))) + uWaveShift;
    i = p + vec2(cos(t - i.x) + sin(t + i.y), sin(t - i.y) + cos(t + i.x));
    vec2 denom = vec2(p.x / (sin(i.x + t) / inten), p.y / (cos(i.y + t) / inten));
    c += 1.0 / length(denom);
  }

  c /= float(MAX_ITER);
  c = 1.17 - pow(c, 1.4);
  float cAdj = pow(clamp(c, 0.0, 1.0), max(0.1, uContrast));
  vec3 color = vec3(pow(abs(cAdj), 8.0)) * uIntensity;
  color = clamp(color + uTint, 0.0, 1.0);

  // Twist hue channels inside the whirlpools.
  if (abs(uSwirlColorTwist) > 0.0001) {
    float twist = swirl * uSwirlColorTwist;
    color.rg = rot(twist) * color.rg;
    color.gb = rot(twist * 0.7) * color.gb;
    color = abs(color);
  }

  // Oil-slick interference sheen: film thickness rides the water caustic
  // brightness and the swirl field, refracting into a spectral gradient.
  if (uRainbowStrength > 0.0001) {
    float thickness = cAdj * uRainbowScale + swirl * 2.0 + time * uRainbowSpeed * 0.1;
    thickness += sin(uv.x * 9.0 + time * 0.3) * 0.3 + cos(uv.y * 7.0 - time * 0.23) * 0.3;
    vec3 sheen = 0.5 + 0.5 * cos(TAU * (thickness * vec3(1.0, 1.3, 1.7) + vec3(0.0, 0.33, 0.67)));
    sheen = pow(sheen, vec3(max(uRainbowContrast, 0.1)));
    float lum = clamp(dot(color, vec3(0.299, 0.587, 0.114)) * 1.8, 0.0, 1.0);
    color = mix(color, color * (0.4 + 1.2 * sheen) + sheen * lum * 0.5, uRainbowStrength);
  }

  outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
`,ua=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uTurbulence;
uniform float uCloudHeight;
uniform float uStepBase;
uniform float uStepScale;
uniform float uHueShift;
uniform float uHueSpeed;
uniform float uIntensity;

void main() {
  vec2 I = gl_FragCoord.xy;
  float t = uTime * uTimeScale;
  float i = 0.0;
  float z = 0.0;
  float d = 0.0;
  float s = 0.0;
  vec4 O = vec4(0.0);

  for (O *= i; i++ < 100.0;) {
    vec3 p = z * normalize(vec3(I + I, 0.0) - uResolution.xyy);

    for (d = 5.0; d < 200.0; d += d) {
      p += uTurbulence * 0.6 * sin(p.yzx * d - 0.2 * t) / d;
    }

    float height = max(0.05, uCloudHeight);
    s = height - abs(p.y);
    z += d = uStepBase + max(s, -s * 0.2) / uStepScale;

    vec4 phase = vec4(3.0, 4.0, 5.0, 0.0) + uHueShift + uHueSpeed * t;
    O += (cos(s / 0.07 + p.x + 0.5 * t - phase) + 1.5) * exp(s / 0.1) / d;
  }

  O = tanh(O * O / 4e8);
  outColor = vec4(O.rgb * uIntensity, 1.0);
}
`,ca=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2  uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uTurbulence;
uniform float uCloudHeight;
uniform float uStepBase;
uniform float uStepScale;
uniform float uHueShift;
uniform float uHueSpeed;
uniform float uIntensity;

// --- new degrees of freedom ---
uniform float uWarpAmp;       // amplitude of horizon sine warp
uniform float uWarpFreq;      // spatial frequency of the warp
uniform float uWarpSpeed;     // temporal speed of the warp animation
uniform float uWarpHarmonics; // add harmonic overtones for richer shape
uniform float uOrbitRadius;   // radius of circular horizon orbit
uniform float uOrbitSpeed;    // angular speed of the orbit
uniform float uOrbitEcc;      // eccentricity (ellipse stretch)
uniform float uTiltAngle;     // tilt the horizon plane
uniform float uCloudDensity;  // per-step density multiplier
uniform float uFogFalloff;    // controls exponential fog rolloff
uniform float uColorSep;      // chromatic separation between RGB channels

/*
   Smooth periodic horizon function.
   The horizon is no longer a single flat plane at y=0.
   Instead it follows a warped surface whose height varies with (x,z)
   and is additionally orbited in the (y, z) plane over time.
*/
float horizonHeight(vec3 p, float t) {
    // Base warp: sum of harmonics of a spatial sine wave
    float h = 0.0;
    float amp = uWarpAmp;
    float freq = uWarpFreq;
    for (float k = 1.0; k <= 5.0; k += 1.0) {
        if (k > uWarpHarmonics) break;
        // phase varies with time, direction alternates each harmonic
        float phase = uWarpSpeed * t * (0.7 + 0.3 * k) + k * 1.37;
        h += amp * sin(freq * p.x + phase)
           * cos(freq * 0.6 * p.z + phase * 0.8);
        amp  *= 0.55;   // each harmonic is weaker
        freq *= 1.8;    // and higher frequency
    }

    // Orbit: translate the center of the horizon along an elliptical path
    float orbitAngle = uOrbitSpeed * t;
    float oy = uOrbitRadius * sin(orbitAngle);
    float oz = uOrbitRadius * uOrbitEcc * cos(orbitAngle);

    // Tilt: rotate horizon normal by uTiltAngle around the x-axis
    float ct = cos(uTiltAngle);
    float st = sin(uTiltAngle);
    float tiltedY = ct * (p.y - oy) - st * (p.z - oz);

    return h - tiltedY;   // positive = inside clouds
}

void main() {
    vec2 I = gl_FragCoord.xy;
    float t = uTime * uTimeScale;
    float z = 0.0;
    float d = 0.0;
    float s = 0.0;
    vec4 O = vec4(0.0);

    vec3 rd = normalize(vec3(I + I, 0.0) - uResolution.xyy);

    for (float i = 0.0; i < 100.0; i++) {
        vec3 p = z * rd;

        // Volumetric turbulence (same family as sunset_plus)
        for (d = 5.0; d < 200.0; d += d) {
            p += uTurbulence * 0.6 * sin(p.yzx * d - 0.2 * t) / d;
        }

        float height = max(0.05, uCloudHeight);

        // Sample the periodic horizon surface
        s = horizonHeight(p, t);
        s = height - abs(s);            // cloud shell thickness

        // Adaptive ray step
        z += d = uStepBase + max(s, -s * 0.2) / uStepScale;

        // Colour with per-channel separation for richer sunsets
        vec4 phaseR = vec4(3.0, 4.0, 5.0, 0.0) + uHueShift + uHueSpeed * t;
        vec4 phaseG = phaseR + uColorSep;
        vec4 phaseB = phaseR - uColorSep;

        float envelope = exp(s / 0.1) / d;
        float density  = uCloudDensity * envelope;

        float fogAtt = exp(-z * uFogFalloff);

        vec4 cR = (cos(s / 0.07 + p.x + 0.5 * t - phaseR) + 1.5) * density;
        vec4 cG = (cos(s / 0.07 + p.x + 0.5 * t - phaseG) + 1.5) * density;
        vec4 cB = (cos(s / 0.07 + p.x + 0.5 * t - phaseB) + 1.5) * density;

        O.r += cR.r * fogAtt;
        O.g += cG.g * fogAtt;
        O.b += cB.b * fogAtt;
    }

    O = tanh(O * O / 4e8);
    outColor = vec4(O.rgb * uIntensity, 1.0);
}
`,fa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uZoom;
uniform float uTimeScale;
uniform float uTwist;
uniform float uWarp;
uniform float uPulse;
uniform float uIterLimit;
uniform float uGlow;
uniform float uOffsetX;
uniform float uOffsetY;
uniform float uColorShift;

void main() {
  vec2 frag = gl_FragCoord.xy;
  vec2 res = uResolution.xy;
  vec2 uv = frag;
  vec2 v = res;
  vec2 offset = vec2(uOffsetX, uOffsetY) * res;

  uv = uZoom * (uv + uv - v + offset) / v.y;

  vec4 z = vec4(1.0, 2.0, 3.0, 0.0);
  vec4 o = z;
  float a = 0.5;
  float t = uTime * uTimeScale;

  for (int i = 0; i < 19; ++i) {
    float fi = float(i) + 1.0;
    float mask = step(fi, uIterLimit);
    float denom = length(
      (1.0 + fi * dot(v, v))
        * sin(1.5 * uv / (0.5 - dot(uv, uv)) - uTwist * 9.0 * uv.yx + t)
    );
    o += mask * (1.0 + cos(z + t + uColorShift)) / max(1e-3, denom);

    a += 0.03;
    float ap = pow(a, fi);
    t += 1.0;
    v = cos(t - uPulse * 7.0 * uv * ap) - 5.0 * uv;

    uv *= mat2(cos(fi + 0.02 * t - vec4(0.0, 11.0, 33.0, 0.0)));
    vec2 warp = tanh(uWarp * 40.0 * dot(uv, uv) * cos(100.0 * uv.yx + t)) / 200.0;
    uv += warp
      + 0.2 * a * uv
      + cos(4.0 / exp(dot(o, o) / 100.0) + t) / 300.0;
  }

  vec4 mapped = (25.6 * uGlow) / (min(o, 13.0) + 164.0 / o);
  mapped -= dot(uv, uv) / 250.0;
  outColor = vec4(mapped.rgb, 1.0);
}
`,ma=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2  uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform float uCloudScale;
uniform float uCloudSpeed;
uniform float uCloudDensity;
uniform float uCloudDetail;
uniform float uBoltLengthMin;
uniform float uBoltLengthMax;
uniform float uBoltWidth;
uniform float uBoltWiggle;
uniform float uBoltNoiseScale;
uniform float uBoltNoiseSpeed;
uniform float uBoltBranching;
uniform float uBoltIntensity;
uniform float uFlickerSpeed;
uniform float uCloudIllumination;
uniform float uSeed;
uniform int   uBoltCount;
uniform int   uNoiseOctaves;
uniform vec3  uCloudColor;
uniform vec3  uLightningColor;

const float TAU = 6.28318530718;

float hash(vec2 point) {
  vec3 hashed = fract(vec3(point.xyx) * 0.1031);
  hashed += dot(hashed, hashed.yzx + 33.33);
  return fract((hashed.x + hashed.y) * hashed.z);
}

float noise(vec2 point) {
  vec2 cell = floor(point);
  vec2 blend = fract(point);
  blend = blend * blend * (3.0 - 2.0 * blend);
  return mix(mix(hash(cell), hash(cell + vec2(1.0, 0.0)), blend.x),
             mix(hash(cell + vec2(0.0, 1.0)), hash(cell + 1.0), blend.x), blend.y);
}

float fbm(vec2 point, int octaves) {
  float value = 0.0;
  float amplitude = 0.5;
  float total = 0.0;
  for (int octave = 0; octave < 8; octave++) {
    if (octave >= octaves) break;
    value += noise(point) * amplitude;
    total += amplitude;
    point = mat2(1.6, 1.2, -1.2, 1.6) * point + vec2(1.7, 9.2);
    amplitude *= 0.5;
  }
  return value / max(total, 0.001);
}

float segmentDistance(vec2 point, vec2 start, vec2 end) {
  vec2 direction = end - start;
  float along = clamp(dot(point - start, direction) / max(dot(direction, direction), 1e-10), 0.0, 1.0);
  return length(point - start - direction * along);
}

float jaggedNoise(float position, float seed) {
  float cell = floor(position);
  return mix(hash(vec2(cell, seed)), hash(vec2(cell + 1.0, seed)), fract(position)) * 2.0 - 1.0;
}

vec2 channelPoint(vec2 start, vec2 end, float progress, float seed) {
  vec2 direction = end - start;
  vec2 perpendicular = vec2(-direction.y, direction.x);
  float frequency = uBoltNoiseScale;
  float displacement = jaggedNoise(progress * 3.0, seed) * 0.55
                     + jaggedNoise(progress * frequency, seed + 13.0) * 0.30
                     + jaggedNoise(progress * frequency * 2.7, seed + 29.0) * 0.15;
  float envelope = pow(max(sin(progress * 3.14159265), 0.0), 0.45);
  return mix(start, end, progress) + perpendicular * displacement * uBoltWiggle * 4.0 * envelope;
}

vec3 channelLight(float distanceToChannel, float width, float energy, float pixelSize) {
  float core = (1.0 - smoothstep(width * 0.35, width + pixelSize, distanceToChannel))
             * width / max(width, pixelSize * 0.65);
  float corona = exp(-distanceToChannel / max(width * 3.0, pixelSize)) * 0.32;
  float bloom = exp(-distanceToChannel / max(width * 18.0, pixelSize * 2.0)) * 0.035;
  vec3 hotColor = mix(uLightningColor, vec3(max(max(uLightningColor.r, uLightningColor.g), uLightningColor.b)), 0.88);
  return energy * (hotColor * core * 4.5 + uLightningColor * (corona + bloom));
}

vec3 discharge(vec2 point, vec2 start, vec2 end, float seed, float growth,
               float energy, float branchEnergy, float pixelSize, out float channelDistance) {
  channelDistance = 100.0;
  float nearestProgress = 0.0;
  vec2 previous = start;
  for (int segment = 1; segment <= 8; segment++) {
    float progress = min(float(segment) / 8.0, growth);
    vec2 current = channelPoint(start, end, progress, seed);
    channelDistance = min(channelDistance, segmentDistance(point, previous, current));
    previous = current;
    if (float(segment) / 8.0 >= growth) break;
  }

  vec3 light = vec3(0.0);
  vec2 direction = end - start;
  vec2 perpendicular = vec2(-direction.y, direction.x);
  float haloRadius = max(uBoltWidth * 120.0, pixelSize * 12.0);
  if (segmentDistance(point, start, end) < length(direction) * uBoltWiggle * 4.0 + haloRadius) {
    float coreDistance = 100.0;
    previous = start;
    for (int segment = 1; segment <= 64; segment++) {
      float progress = min(float(segment) / 64.0, growth);
      vec2 current = channelPoint(start, end, progress, seed);
      float distanceToSegment = segmentDistance(point, previous, current);
      if (distanceToSegment < coreDistance) {
        coreDistance = distanceToSegment;
        nearestProgress = progress;
      }
      previous = current;
      if (float(segment) / 64.0 >= growth) break;
    }
    float width = uBoltWidth * mix(1.15, 0.55, nearestProgress);
    light = channelLight(coreDistance, width, energy, pixelSize);
  }

  for (int branch = 0; branch < 7; branch++) {
    float branchIndex = float(branch);
    float branchSeed = seed + branchIndex * 17.31 + 71.0;
    if (hash(vec2(branchSeed, 4.0)) >= uBoltBranching) continue;
    float attachment = 0.12 + branchIndex * 0.105 + hash(vec2(branchSeed, 5.0)) * 0.06;
    attachment = floor(attachment * 64.0) / 64.0;
    if (growth <= attachment) continue;
    float side = hash(vec2(branchSeed, 6.0)) < 0.5 ? -1.0 : 1.0;
    float extent = mix(0.16, 0.44, hash(vec2(branchSeed, 7.0))) * (1.0 - attachment * 0.5);
    vec2 branchStart = channelPoint(start, end, attachment, seed);
    vec2 branchEnd = branchStart + (direction + perpendicular * side * mix(0.5, 1.5, hash(vec2(branchSeed, 8.0)))) * extent;
    float branchGrowth = clamp((growth - attachment) / extent, 0.0, 1.0);
    vec2 forkStart = channelPoint(branchStart, branchEnd, 0.5, branchSeed);
    vec2 forkEnd = forkStart + (direction * 0.5 - perpendicular * side * 0.7) * extent * 0.5;
    float branchBound = length(branchEnd - branchStart) * uBoltWiggle * 4.0 + haloRadius;
    float forkBound = length(forkEnd - forkStart) * uBoltWiggle * 4.0 + haloRadius;
    if (segmentDistance(point, branchStart, branchEnd) > branchBound
      && segmentDistance(point, forkStart, forkEnd) > forkBound) continue;
    float branchDistance = 100.0;
    float branchProgress = 0.0;
    previous = branchStart;
    for (int segment = 1; segment <= 16; segment++) {
      float progress = min(float(segment) / 16.0, branchGrowth);
      vec2 current = channelPoint(branchStart, branchEnd, progress, branchSeed);
      float distanceToSegment = segmentDistance(point, previous, current);
      if (distanceToSegment < branchDistance) {
        branchDistance = distanceToSegment;
        branchProgress = progress;
      }
      previous = current;
      if (float(segment) / 16.0 >= branchGrowth) break;
    }
    float branchWidth = uBoltWidth * mix(0.55, 0.08, branchProgress);
    light += channelLight(branchDistance, branchWidth, branchEnergy * (1.0 - branchProgress * 0.75), pixelSize);

    if (hash(vec2(branchSeed, 9.0)) < uBoltBranching && branchGrowth > 0.5) {
      float forkGrowth = clamp((branchGrowth - 0.5) * 2.5, 0.0, 1.0);
      float forkDistance = 100.0;
      previous = forkStart;
      for (int segment = 1; segment <= 8; segment++) {
        float progress = min(float(segment) / 8.0, forkGrowth);
        vec2 current = channelPoint(forkStart, forkEnd, progress, branchSeed + 53.0);
        forkDistance = min(forkDistance, segmentDistance(point, previous, current));
        previous = current;
        if (float(segment) / 8.0 >= forkGrowth) break;
      }
      light += channelLight(forkDistance, uBoltWidth * 0.18, branchEnergy * 0.22, pixelSize);
    }
  }
  return light;
}

float strokePulse(float age, float onset, float decay) {
  float elapsed = age - onset;
  return smoothstep(0.0, 0.002, elapsed) * exp(-max(elapsed, 0.0) / decay);
}

void main() {
  vec2 point = (gl_FragCoord.xy - 0.5 * uResolution.xy) / uResolution.y * uZoom;
  float pixelSize = uZoom / uResolution.y;
  float aspect = uResolution.x / uResolution.y;
  float time = uTime * uTimeScale;
  vec2 cloudUV = point * uCloudScale + time * uCloudSpeed * vec2(0.03, 0.02);
  float cloudBase = fbm(cloudUV, uNoiseOctaves);
  float cloudDetail = fbm(cloudUV * 3.1 + cloudBase * 2.0, max(uNoiseOctaves - 1, 1));
  float cloudMass = mix(cloudBase, cloudBase * 0.65 + cloudDetail * 0.35, uCloudDetail);
  float clouds = smoothstep(0.68 - uCloudDensity * 0.48, 0.88 - uCloudDensity * 0.30, cloudMass);
  float relief = fbm(cloudUV + vec2(0.07, 0.11), max(uNoiseOctaves - 1, 1)) - cloudBase;
  vec3 color = uCloudColor * (0.10 + clouds * 0.65) * clamp(0.75 + relief * 3.0, 0.3, 1.2);
  vec3 lightning = vec3(0.0);

  float rate = max(0.08, uFlickerSpeed * 0.6);
  float baseEvent = floor(time * rate);
  for (int lane = 0; lane < 12; lane++) {
    if (lane >= uBoltCount) break;
    float laneSeed = float(lane) * 19.19 + mod(uSeed, 10000.0) * 0.137;
    for (int candidate = 0; candidate < 4; candidate++) {
      float event = baseEvent - float(candidate);
      float eventSeed = hash(vec2(event, laneSeed + 11.0)) * 937.0;
      float eventTime = (event + hash(vec2(event, laneSeed + 23.0))) / rate;
      float age = time - eventTime;
      if (age < 0.0 || age > 0.52 || hash(vec2(event, laneSeed + 37.0)) < 0.52) continue;

      float leaderDuration = mix(0.018, 0.045, hash(vec2(eventSeed, 1.0)));
      float strokeAge = age - leaderDuration;
      float spacing = mix(0.11, 0.042, clamp(uBoltNoiseSpeed / 8.0, 0.0, 1.0));
      float primary = strokePulse(strokeAge, 0.0, 0.018);
      float secondary = strokePulse(strokeAge, spacing, 0.012) * 0.65;
      float tertiary = strokePulse(strokeAge, spacing * 2.3, 0.016) * 0.4;
      secondary *= step(0.3, hash(vec2(eventSeed, 2.0)));
      tertiary *= step(0.55, hash(vec2(eventSeed, 3.0)));
      float afterglow = strokePulse(strokeAge, 0.0, 0.065) * 0.08;
      float leader = strokeAge < 0.0 ? 0.045 : 0.0;
      float flash = primary + secondary + tertiary + afterglow;
      float energy = (flash + leader) * uBoltIntensity * 4.0;
      if (energy < 0.001) continue;

      vec2 start = (vec2(hash(vec2(eventSeed, 21.0)), hash(vec2(eventSeed, 25.0))) - 0.5)
                 * vec2(aspect * 0.85, 0.85);
      float channelLength = mix(min(uBoltLengthMin, uBoltLengthMax), max(uBoltLengthMin, uBoltLengthMax), hash(vec2(eventSeed, 37.0)));
      float angle = hash(vec2(eventSeed, 29.0)) * TAU;
      vec2 end = start + vec2(cos(angle), sin(angle)) * channelLength;
      float growth = strokeAge < 0.0 ? floor(clamp(age / leaderDuration, 0.0, 1.0) * 24.0) / 24.0 : 1.0;
      float branchEnergy = (primary + secondary * 0.22 + tertiary * 0.12 + afterglow + leader) * uBoltIntensity * 3.2;
      float channelDistance;
      vec3 channel = discharge(point, start, end, eventSeed, growth, energy, branchEnergy, pixelSize, channelDistance);
      float veil = smoothstep(0.40, 0.78, cloudMass) * 0.55;
      lightning += channel * (1.0 - veil);
      float scatter = exp(-channelDistance / (0.045 + clouds * 0.12));
      color += mix(uLightningColor, vec3(1.0), 0.3) * scatter * flash * uCloudIllumination
             * uBoltIntensity * (0.12 + clouds * 1.8) * (0.65 + cloudDetail * 0.7);
    }
  }

  color += lightning;
  color = vec3(1.0) - exp(-color);
  outColor = vec4(pow(max(color, vec3(0.0)), vec3(1.0 / 2.2)), 1.0);
}`,pa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uPower;
uniform float uBulbSpin;
uniform float uMaxRayLength;
uniform float uTolerance;
uniform float uNormOffset;
uniform float uInitStep;
uniform float uRotSpeedX;
uniform float uRotSpeedY;
uniform float uCamDistance;
uniform float uCamHeight;
uniform float uFov;
uniform float uSkyBoost;
uniform float uGlowBoost;
uniform float uGlowFalloff;
uniform float uDiffuseBoost;
uniform float uMatTransmit;
uniform float uMatReflect;
uniform float uRefractIndex;
uniform float uHueShift;
uniform float uGlowHueOffset;
uniform float uNebulaMix;
uniform float uNebulaHueShift;
uniform float uNebulaSat;
uniform float uNebulaVal;
uniform float uNebulaGlowHue;
uniform float uNebulaGlowBoost;
uniform float uSkySat;
uniform float uSkyVal;
uniform float uGlowSat;
uniform float uGlowVal;
uniform float uDiffuseSat;
uniform float uDiffuseVal;
uniform vec3 uBeerColor;
uniform vec3 uLightPos;
uniform int uLoops;
uniform int uRayMarches;
uniform int uBounces;

const float PI = 3.141592654;
const float TAU = 6.28318530718;

mat3 g_rot = mat3(1.0);

const vec4 hsv2rgb_K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + hsv2rgb_K.xyz) * 6.0 - hsv2rgb_K.www);
  return c.z * mix(hsv2rgb_K.xxx, clamp(p - hsv2rgb_K.xxx, 0.0, 1.0), c.y);
}

vec3 sRGB(vec3 t) {
  return mix(1.055 * pow(t, vec3(1.0 / 2.4)) - 0.055, 12.92 * t, step(t, vec3(0.0031308)));
}

vec3 aces_approx(vec3 v) {
  v = max(v, 0.0);
  v *= 0.6;
  float a = 2.51;
  float b = 0.03;
  float c = 2.43;
  float d = 0.59;
  float e = 0.14;
  return clamp((v * (a * v + b)) / (v * (c * v + d) + e), 0.0, 1.0);
}

float boxSDF(vec2 p, vec2 b) {
  vec2 d = abs(p) - b;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

float rayPlane(vec3 ro, vec3 rd, vec4 p) {
  return -(dot(ro, p.xyz) + p.w) / dot(rd, p.xyz);
}

float mandelBulb(vec3 p, float time) {
  vec3 z = p;
  float r = 0.0;
  float dr = 1.0;

  for (int i = 0; i < 6; ++i) {
    if (i >= uLoops) {
      break;
    }
    r = length(z);
    if (r > 2.0) {
      break;
    }
    r = max(r, 1e-6);
    float theta = atan(z.y, z.x);
    float phi = asin(clamp(z.z / r, -1.0, 1.0)) + time * uBulbSpin;

    dr = pow(r, uPower - 1.0) * dr * uPower + 1.0;
    r = pow(r, uPower);
    theta *= uPower;
    phi *= uPower;
    z = r * vec3(cos(theta) * cos(phi), sin(theta) * cos(phi), sin(phi)) + p;
  }

  return 0.5 * log(max(r, 1e-6)) * r / dr;
}

mat3 rot_z(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat3(
      c, s, 0.0,
     -s, c, 0.0,
      0.0, 0.0, 1.0
    );
}

mat3 rot_y(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat3(
      c, 0.0, s,
      0.0, 1.0, 0.0,
     -s, 0.0, c
    );
}

mat3 rot_x(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat3(
      1.0, 0.0, 0.0,
      0.0, c, s,
      0.0, -s, c
    );
}

vec3 skyColor(vec3 ro, vec3 rd, vec3 skyCol) {
  vec3 col = clamp(vec3(0.0025 / abs(rd.y)) * skyCol, 0.0, 1.0);

  float tp0 = rayPlane(ro, rd, vec4(vec3(0.0, 1.0, 0.0), 4.0));
  float tp1 = rayPlane(ro, rd, vec4(vec3(0.0, -1.0, 0.0), 6.0));
  float tp = max(tp0, tp1);
  if (tp > 0.0) {
    vec3 pos = ro + tp * rd;
    vec2 pp = pos.xz;
    float db = boxSDF(pp, vec2(6.0, 9.0)) - 1.0;
    col += vec3(4.0) * skyCol * rd.y * rd.y * smoothstep(0.25, 0.0, db);
    col += vec3(0.8) * skyCol * exp(-0.5 * max(db, 0.0));
  }

  if (tp0 > 0.0) {
    vec3 pos = ro + tp0 * rd;
    vec2 pp = pos.xz;
    float ds = length(pp) - 0.5;
    col += vec3(0.25) * skyCol * exp(-0.5 * max(ds, 0.0));
  }

  return clamp(col, 0.0, 10.0);
}

float df(vec3 p, float time) {
  p *= g_rot;
  const float z1 = 2.0;
  return mandelBulb(p / z1, time) * z1;
}

vec3 normal(vec3 pos, float time) {
  vec2 eps = vec2(uNormOffset, 0.0);
  vec3 nor;
  nor.x = df(pos + eps.xyy, time) - df(pos - eps.xyy, time);
  nor.y = df(pos + eps.yxy, time) - df(pos - eps.yxy, time);
  nor.z = df(pos + eps.yyx, time) - df(pos - eps.yyx, time);
  return normalize(nor);
}

float rayMarch(vec3 ro, vec3 rd, float dfactor, float time, out int ii) {
  float t = 0.0;
  float tol = dfactor * uTolerance;
  ii = uRayMarches;
  for (int i = 0; i < 96; ++i) {
    if (i >= uRayMarches) {
      break;
    }
    if (t > uMaxRayLength) {
      t = uMaxRayLength;
      break;
    }
    float d = dfactor * df(ro + rd * t, time);
    if (d < tol) {
      ii = i;
      break;
    }
    t += d;
  }
  return t;
}

vec3 render(vec3 ro, vec3 rd, float time) {
  vec3 agg = vec3(0.0);
  vec3 ragg = vec3(1.0);

  bool isInside = df(ro, time) < 0.0;

  vec3 baseSky = hsv2rgb(vec3(uHueShift + 0.6, uSkySat, uSkyVal)) * uSkyBoost;
  vec3 baseGlow = hsv2rgb(vec3(uHueShift + uGlowHueOffset, uGlowSat, uGlowVal)) * uGlowBoost;
  vec3 baseDiffuse = hsv2rgb(vec3(uHueShift + 0.6, uDiffuseSat, uDiffuseVal)) * uDiffuseBoost;

  vec3 nebulaSky = hsv2rgb(vec3(uNebulaHueShift + 0.18, uNebulaSat, uNebulaVal)) * (uSkyBoost * 0.9);
  vec3 nebulaGlow = hsv2rgb(vec3(uNebulaGlowHue, uNebulaSat, uNebulaVal * 1.5)) * uNebulaGlowBoost;
  vec3 nebulaDiffuse = hsv2rgb(vec3(uNebulaHueShift + 0.55, uNebulaSat * 0.8, uNebulaVal)) * uDiffuseBoost;

  float nebulaMix = clamp(uNebulaMix, 0.0, 1.0);
  vec3 skyCol = mix(baseSky, nebulaSky, nebulaMix);
  vec3 glowCol = mix(baseGlow, nebulaGlow, nebulaMix);
  vec3 diffuseCol = mix(baseDiffuse, nebulaDiffuse, nebulaMix);

  for (int bounce = 0; bounce < 5; ++bounce) {
    if (bounce >= uBounces) {
      break;
    }
    float dfactor = isInside ? -1.0 : 1.0;
    float mragg = max(max(ragg.x, ragg.y), ragg.z);
    if (mragg < 0.025) {
      break;
    }
    int iter;
    float st = rayMarch(ro, rd, dfactor, time, iter);
    if (st >= uMaxRayLength) {
      agg += ragg * skyColor(ro, rd, skyCol);
      break;
    }

    vec3 sp = ro + rd * st;
    vec3 sn = dfactor * normal(sp, time);

    float fre = 1.0 + dot(rd, sn);
    fre *= fre;
    fre = mix(0.1, 1.0, fre);

    vec3 ld = normalize(uLightPos - sp);
    float dif = max(dot(ld, sn), 0.0);
    vec3 ref = reflect(rd, sn);
    float re = uRefractIndex;
    float ire = 1.0 / re;
    vec3 refr = refract(rd, sn, !isInside ? re : ire);
    vec3 rsky = skyColor(sp, ref, skyCol);

    vec3 col = vec3(0.0);
    col += diffuseCol * dif * dif * (1.0 - uMatTransmit);
    float edge = smoothstep(1.0, 0.9, fre);
    col += rsky * uMatReflect * edge;
    col += glowCol * exp(-float(iter) * uGlowFalloff);

    if (isInside) {
      ragg *= exp(-(st + uInitStep) * uBeerColor);
    }
    agg += ragg * col;

    if (refr == vec3(0.0)) {
      rd = ref;
    } else {
      ragg *= uMatTransmit;
      isInside = !isInside;
      rd = refr;
    }
    ro = sp + uInitStep * rd;
  }

  return agg;
}

vec3 effect(vec2 p, float time) {
  g_rot = rot_x(uRotSpeedX * time) * rot_y(uRotSpeedY * time);
  vec3 ro = vec3(0.0, uCamHeight, uCamDistance);
  const vec3 la = vec3(0.0);
  const vec3 up = vec3(0.0, 1.0, 0.0);

  vec3 ww = normalize(la - ro);
  vec3 uu = normalize(cross(up, ww));
  vec3 vv = cross(ww, uu);
  float fov = tan(uFov);
  vec3 rd = normalize(-p.x * uu + p.y * vv + fov * ww);

  return render(ro, rd, time);
}

void main() {
  vec2 q = gl_FragCoord.xy / uResolution.xy;
  vec2 p = -1.0 + 2.0 * q;
  p.x *= uResolution.x / uResolution.y;
  float time = uTime * uTimeScale;
  vec3 col = effect(p, time);
  col = aces_approx(col);
  col = sRGB(col);
  outColor = vec4(col, 1.0);
}
`,da=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uAuroraSpeed;
uniform float uAuroraScale;
uniform float uAuroraWarp;
uniform float uAuroraBase;
uniform float uAuroraStride;
uniform float uAuroraCurve;
uniform float uAuroraIntensity;
uniform float uTrailBlend;
uniform float uTrailFalloff;
uniform float uTrailFade;
uniform float uDitherStrength;
uniform float uHorizonFade;
uniform float uCamYaw;
uniform float uCamPitch;
uniform float uCamWobble;
uniform float uCamDistance;
uniform float uCamHeight;
uniform float uSkyStrength;
uniform float uStarDensity;
uniform float uStarIntensity;
uniform float uReflectionStrength;
uniform float uReflectionTint;
uniform float uReflectionFog;
uniform float uColorBand;
uniform float uColorSpeed;
uniform vec3 uAuroraColorA;
uniform vec3 uAuroraColorB;
uniform vec3 uAuroraColorC;
uniform vec3 uBgColorA;
uniform vec3 uBgColorB;
uniform int uAuroraSteps;
uniform float uVortexStrength;
uniform float uVortexGridScale;
uniform float uVortexRadius;
uniform float uVortexWobble;
uniform float uVortexWobbleSpeed;
uniform float uVortexSpin;
uniform float uVortexDesync;
uniform float uVortexDrift;
uniform float uVortexColorShift;
uniform float uOilStrength;
uniform float uOilScale;
uniform float uOilSpeed;
uniform float uOilContrast;

const float TAU = 6.28318530718;
const float VORTEX_FADE_START = 1.0;
const float VORTEX_FADE_END = 1.5;

mat2 mm2(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat2(c, s, -s, c);
}

mat2 m2 = mat2(0.95534, 0.29552, -0.29552, 0.95534);

float tri(float x) {
  return clamp(abs(fract(x) - 0.5), 0.01, 0.49);
}

vec2 tri2(vec2 p) {
  return vec2(tri(p.x) + tri(p.y), tri(p.y + tri(p.x)));
}

float triNoise2d(vec2 p, float spd, float time) {
  float z = 1.8;
  float z2 = 2.5;
  float rz = 0.0;
  p *= mm2(p.x * 0.06);
  vec2 bp = p;
  for (float i = 0.0; i < 5.0; i++) {
    vec2 dg = tri2(bp * 1.85) * 0.75;
    dg *= mm2(time * spd);
    p -= dg / z2;

    bp *= 1.3;
    z2 *= 0.45;
    z *= 0.42;
    p *= 1.21 + (rz - 1.0) * 0.02;

    rz += tri(p.x + tri(p.y)) * z;
    p *= -m2;
  }
  return clamp(1.0 / pow(rz * 29.0, 1.3), 0.0, 0.55);
}

float hash21(vec2 n) {
  return fract(sin(dot(n, vec2(12.9898, 4.1414))) * 43758.5453);
}

vec4 aurora(vec3 ro, vec3 rd, float time) {
  vec4 col = vec4(0.0);
  vec4 avgCol = vec4(0.0);
  int steps = max(uAuroraSteps, 1);

  for (int i = 0; i < 64; i++) {
    if (i >= steps) {
      break;
    }
    float fi = float(i);
    float of = uDitherStrength * hash21(gl_FragCoord.xy) * smoothstep(0.0, 15.0, fi);
    float pt = ((uAuroraBase + pow(fi, uAuroraCurve) * uAuroraStride) - ro.y) / (rd.y * 2.0 + 0.4);
    pt -= of;
    vec3 bpos = ro + pt * rd;
    vec2 p = bpos.zx;
    float rzt = triNoise2d(p * uAuroraScale, uAuroraSpeed, time);
    rzt = mix(rzt, pow(rzt, 1.0 + uAuroraWarp), uAuroraWarp);

    vec3 wave = sin(vec3(0.0, 2.1, 4.2) + fi * uColorBand + time * uColorSpeed);
    vec3 palette = mix(uAuroraColorA, uAuroraColorB, 0.5 + 0.5 * wave);
    palette = mix(palette, uAuroraColorC, rzt);

    vec4 col2 = vec4(palette * rzt * uAuroraIntensity, rzt);
    avgCol = mix(avgCol, col2, uTrailBlend);
    col += avgCol * exp2(-fi * uTrailFalloff - uTrailFade) * smoothstep(0.0, 5.0, fi);
  }

  col *= clamp(rd.y * 15.0 + 0.4, 0.0, 1.0);
  return col;
}

vec3 nmzHash33(vec3 q) {
  uvec3 p = uvec3(ivec3(q));
  p = p * uvec3(374761393U, 1103515245U, 668265263U) + p.zxy + p.yzx;
  p = p.yzx * (p.zxy ^ (p >> 3U));
  return vec3(p ^ (p >> 16U)) * (1.0 / vec3(0xffffffffU));
}

vec3 stars(vec3 p) {
  vec3 c = vec3(0.0);
  float res = uResolution.x * 1.0;

  for (float i = 0.0; i < 4.0; i++) {
    vec3 q = fract(p * (0.15 * res)) - 0.5;
    vec3 id = floor(p * (0.15 * res));
    vec2 rn = nmzHash33(id).xy;
    float c2 = 1.0 - smoothstep(0.0, 0.6, length(q));
    c2 *= step(rn.x, uStarDensity + i * i * 0.001);
    c += c2 * (mix(vec3(1.0, 0.49, 0.1), vec3(0.75, 0.9, 1.0), rn.y) * 0.1 + 0.9);
    p *= 1.3;
  }
  return c * c * uStarIntensity;
}

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

// Loose wobbly grid of out-of-sync vortices. Warps \`p\` in place and
// returns the accumulated signed swirl amount for color effects.
float vortexField(inout vec2 p, float time) {
  float grid = max(uVortexGridScale, 0.01);
  vec2 gp = p * grid;
  vec2 cell = floor(gp);
  float swirlSum = 0.0;
  vec2 warped = p;
  for (int oy = -1; oy <= 1; oy++) {
    for (int ox = -1; ox <= 1; ox++) {
      vec2 id = cell + vec2(float(ox), float(oy));
      vec2 rnd = hash22(id + 17.31);
      // Each vortex wobbles around its jittered lattice point, out of sync.
      float phase = rnd.x * TAU * uVortexDesync;
      vec2 wobble = vec2(
        sin(time * uVortexWobbleSpeed * (0.6 + rnd.x * 0.8) + phase),
        cos(time * uVortexWobbleSpeed * (0.5 + rnd.y * 0.9) + phase * 1.7)
      ) * uVortexWobble;
      vec2 center = (id + 0.5 + (rnd - 0.5) * 0.8 + wobble) / grid;
      vec2 d = p - center;
      float dist = length(d);
      float radius = max(uVortexRadius, 0.01) / grid;
      vec2 cellDistance = abs(gp - (id + 0.5));
      vec2 cellFade = 1.0 - smoothstep(vec2(VORTEX_FADE_START), vec2(VORTEX_FADE_END), cellDistance);
      float falloff = exp(-(dist * dist) / (radius * radius)) * cellFade.x * cellFade.y;
      float dir = rnd.y > 0.5 ? 1.0 : -1.0;
      float spin = sin(time * uVortexSpin * (0.7 + rnd.y * 0.6) + phase) * 0.5 + 0.75;
      float angle = uVortexStrength * dir * spin * falloff;
      angle += uVortexDrift * dir * falloff;
      warped = center + mm2(angle) * (warped - center);
      swirlSum += angle;
    }
  }
  p = warped;
  return swirlSum;
}

// Thin-film "oil on water" interference rainbow driven by film thickness.
vec3 oilFilm(vec2 p, float swirl, float time) {
  float thickness = triNoise2d(p * uOilScale + vec2(time * uOilSpeed * 0.1, -time * uOilSpeed * 0.07), 0.03, time);
  thickness = thickness * 4.0 + swirl * 1.5;
  vec3 rainbow = 0.5 + 0.5 * cos(TAU * (thickness * vec3(1.0, 1.35, 1.8) + vec3(0.0, 0.33, 0.67)));
  return pow(rainbow, vec3(max(uOilContrast, 0.1)));
}

vec3 bg(vec3 rd) {
  float sd = dot(normalize(vec3(-0.5, -0.6, 0.9)), rd) * 0.5 + 0.5;
  sd = pow(sd, 5.0);
  vec3 col = mix(uBgColorA, uBgColorB, sd);
  return col * uSkyStrength;
}

void main() {
  vec2 q = gl_FragCoord.xy / uResolution.xy;
  vec2 p = q - 0.5;
  p.x *= uResolution.x / uResolution.y;

  float time = uTime * uTimeScale;

  float swirl = vortexField(p, time);

  vec3 ro = vec3(0.0, uCamHeight, -uCamDistance);
  vec3 rd = normalize(vec3(p, 1.3));
  rd.yz *= mm2(uCamPitch + sin(time * 0.05) * uCamWobble);
  rd.xz *= mm2(uCamYaw + sin(time * 0.05) * uCamWobble);

  vec3 col = vec3(0.0);
  float fade = smoothstep(0.0, uHorizonFade, abs(rd.y)) * 0.1 + 0.9;
  col = bg(rd) * fade;

  if (rd.y > 0.0) {
    vec4 aur = smoothstep(0.0, 1.5, aurora(ro, rd, time)) * fade;
    col += stars(rd);
    col = col * (1.0 - aur.a) + aur.rgb;
  } else {
    rd.y = abs(rd.y);
    col = bg(rd) * fade * uReflectionStrength;
    vec4 aur = smoothstep(0.0, 2.5, aurora(ro, rd, time));
    col += stars(rd) * 0.1;
    col = col * (1.0 - aur.a) + aur.rgb;
    vec3 pos = ro + ((0.5 - ro.y) / rd.y) * rd;
    float nz2 = triNoise2d(pos.xz * vec2(0.5, 0.7), 0.0, time);
    vec3 waterTint = mix(vec3(0.2, 0.25, 0.5) * 0.08, vec3(0.3, 0.3, 0.5) * 0.7, nz2 * 0.4);
    col += waterTint * uReflectionTint;
    col *= mix(1.0, exp(-abs(rd.y) * uReflectionFog), uReflectionStrength);
  }

  // Twist the colors in the vortex shapes, then wash them with an
  // iridescent oil-in-water interference film.
  if (abs(uVortexColorShift) > 0.0001) {
    float hueTwist = swirl * uVortexColorShift;
    vec3 twist = vec3(
      dot(col, vec3(0.6, 0.3, 0.1)),
      dot(col, vec3(0.1, 0.6, 0.3)),
      dot(col, vec3(0.3, 0.1, 0.6))
    );
    col = mix(col, twist, clamp(abs(hueTwist), 0.0, 1.0));
    col.rb = mm2(hueTwist) * col.rb;
    col = abs(col);
  }
  if (uOilStrength > 0.0001) {
    vec3 film = oilFilm(p, swirl, time);
    float lum = clamp(dot(col, vec3(0.299, 0.587, 0.114)) * 1.6, 0.0, 1.0);
    col = mix(col, col * (0.35 + 1.3 * film) + film * lum * 0.55, uOilStrength);
  }

  outColor = vec4(col, 1.0);
}
`,ha=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

// --- UNIFORMS ---
uniform float uTime;
uniform vec2 uResolution;
uniform float uZoom;
uniform float uColorShift;
uniform int uIterations;
uniform float uDistort;
uniform float uRotateSpeed;
uniform float uMaxSteps;

// --- MATH HELPERS ---

// Rotation Matrix
mat2 rot(float a) {
    float s = sin(a), c = cos(a);
    return mat2(c, -s, s, c);
}

// Palette function for coloring (IQ style)
vec3 palette(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return a + b * cos(6.28318 * (c * t + d));
}

// The SDF (Signed Distance Function) - The Core Math
// This function returns the distance from point 'p' to the fractal surface
float map(vec3 p, float time, float distort) {
    float scale = 1.0;
    float offset = 1.0;
    
    // Recursive Folding Loop - Menger-like fractal
    for (int i = 0; i < 8; i++) {
        if (i >= uIterations) break;
        
        // Rotate space
        p.xy *= rot(time);
        p.yz *= rot(time * 0.7);
        
        // Folding - creates symmetry
        p = abs(p);
        
        // Menger fold
        if (p.x < p.y) p.xy = p.yx;
        if (p.x < p.z) p.xz = p.zx;
        if (p.y < p.z) p.yz = p.zy;
        
        // Scale and translate
        p = p * distort - offset * (distort - 1.0);
        scale *= distort;
    }
    
    // Return distance to a box, scaled back
    float d = (length(p) - 1.5) / scale;
    return d;
}

void main() {
    vec2 fragCoord = gl_FragCoord.xy;
    
    // 1. Setup Camera
    vec2 uv = (fragCoord - uResolution * 0.5) / min(uResolution.x, uResolution.y);
    uv *= uZoom;

    vec3 ro = vec3(0.0, 0.0, -3.0); // Ray Origin
    vec3 rd = normalize(vec3(uv, 1.0)); // Ray Direction

    float time = uTime * uRotateSpeed;

    // 2. Raymarching Loop
    float t = 0.0; // Total distance traveled
    float d = 0.0; // Distance to surface
    int maxSteps = int(uMaxSteps);

    vec3 col = vec3(0.0);
    vec3 p = ro;
    float glow = 0.0;

    for (int i = 0; i < 200; i++) {
        if (i >= maxSteps) break;

        p = ro + rd * t;
        d = map(p, time, uDistort); // Get distance to fractal

        // Accumulate glow based on proximity
        glow += 0.02 / (0.1 + abs(d));

        // If we hit the surface
        if (abs(d) < 0.001) {
            // Calculate Normal
            vec2 e = vec2(0.001, 0.0);
            vec3 n = normalize(vec3(
                map(p + e.xyy, time, uDistort) - map(p - e.xyy, time, uDistort),
                map(p + e.yxy, time, uDistort) - map(p - e.yxy, time, uDistort),
                map(p + e.yyx, time, uDistort) - map(p - e.yyx, time, uDistort)
            ));

            // Lighting
            vec3 lightDir = normalize(vec3(1.0, 1.0, -1.0));
            float diff = max(dot(n, lightDir), 0.0);
            float spec = pow(max(dot(reflect(-lightDir, n), -rd), 0.0), 16.0);

            // Coloring based on position and normal
            float fresnel = pow(1.0 + dot(rd, n), 3.0);
            
            // Dynamic Palette
            vec3 paletteColor = palette(
                length(p) * 0.4 + uTime * 0.1 + uColorShift, 
                vec3(0.5), 
                vec3(0.5), 
                vec3(1.0), 
                vec3(0.263, 0.416, 0.557)
            );

            col = paletteColor * (diff * 0.8 + 0.2) + vec3(1.0) * spec * 0.5;
            col = mix(col, vec3(1.0), fresnel * 0.3);
            break;
        }

        // Move ray forward
        t += d * 0.5; // Use smaller steps for safety
        
        // Stop if too far
        if (t > 20.0) break;
    }

    // Add glow effect for missed rays
    col += glow * 0.02 * palette(
        uTime * 0.05 + uColorShift,
        vec3(0.5), 
        vec3(0.5), 
        vec3(1.0), 
        vec3(0.263, 0.416, 0.557)
    );

    // 3. Post-Processing (Vignette)
    vec2 vUv = fragCoord / uResolution;
    col *= 1.0 - length(vUv - 0.5) * 0.5;

    outColor = vec4(col, 1.0);
}
`,va=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2  uResolution;
uniform float uPhase;

// Structure
uniform int   uOrder;       // Hadamard order: matrix size = 2^order
uniform float uRotSpeed;    // rotations per loop cycle
uniform float uZoom;        // disk scale
uniform float uRadialPow;   // power curve on radial mapping
uniform float uSpiral;      // spiral twist amount

// Cell appearance
uniform float uSmooth;      // smoothing between cells (0 = crisp)
uniform float uGap;         // visible gap between cells
uniform float uFadeStart;   // edge fade begin (fraction of radius)
uniform float uFadeWidth;   // edge fade extent
uniform float uPulse;       // radial breathing amount

// Color
uniform float uBaseR;
uniform float uBaseG;
uniform float uBaseB;
uniform float uAmpR;        // red modulation amplitude (cos)
uniform float uAmpG;        // green modulation amplitude (sin)
uniform float uAmpB;        // blue modulation amplitude (sin)
uniform float uFreqR;       // red oscillation cycles per loop
uniform float uFreqG;       // green oscillation cycles per loop
uniform float uFreqB;       // blue oscillation cycles per loop

// Extra
uniform float uGlow;        // glow halo intensity
uniform float uBgBright;    // background brightness
uniform float uSeed;        // random angular offset

#define PI  3.14159265359
#define TAU 6.28318530718

/* ── Hadamard value (Sylvester / natural order) ────────────────
   H[row][col] = (-1)^popcount(row & col)
   Returns 1.0 for +1 entries, 0.0 for -1 entries. */
int popcount(int x) {
    int c = 0;
    int v = x;
    for (int i = 0; i < 16; i++) {
        c += v & 1;
        v >>= 1;
        if (v == 0) break;
    }
    return c;
}

float hadamard(int row, int col) {
    return float(1 - (popcount(row & col) & 1));
}

/* Simple hash for seed-based offset */
float hash(float n) {
    return fract(sin(n * 127.1) * 43758.5453);
}

void main() {
    float minDim = min(uResolution.x, uResolution.y);
    vec2 uv = (2.0 * gl_FragCoord.xy - uResolution) / minDim;

    // Zoom
    uv /= max(uZoom, 0.01);

    float r     = length(uv);
    float theta = atan(uv.y, uv.x);
    float t     = uPhase;                       // 0 → 1 per loop

    // Seed-based static angular offset
    theta += hash(uSeed * 13.37) * TAU;

    // Rotation
    theta += t * uRotSpeed * TAU;

    // Spiral warp: angle shifts proportionally to radius
    theta += uSpiral * r * TAU;

    // Radial pulse (breathing)
    float rAdj = r + uPulse * 0.08 * sin(t * TAU);

    // Matrix dimensions
    int   size  = 1 << clamp(uOrder, 1, 10);
    float fSize = float(size);

    // ── Map polar coords → matrix indices ─────────────────────
    // Radius  → row  (center = row 0, edge = last row)
    float rN   = clamp(rAdj, 0.0, 0.9999);
    rN         = pow(rN, uRadialPow);
    float rowF = rN * fSize;
    int   row  = clamp(int(floor(rowF)), 0, size - 1);

    // Angle → column (wraps)
    float aN   = fract(theta / TAU);
    float colF = aN * fSize;
    int   col  = clamp(int(floor(colF)), 0, size - 1);

    // ── Compute cell value ────────────────────────────────────
    float v;
    if (uSmooth > 0.001) {
        // Bilinear interpolation between neighbouring cells
        int row2 = min(row + 1, size - 1);
        int col2 = (col + 1) % size;          // wrap angularly

        float fr = fract(rowF);
        float fc = fract(colF);

        // Smoothstep the fractional parts for a tuneable blend
        float sf = uSmooth;
        fr = smoothstep(0.5 - 0.5 * sf, 0.5 + 0.5 * sf, fr);
        fc = smoothstep(0.5 - 0.5 * sf, 0.5 + 0.5 * sf, fc);

        v = mix(
            mix(hadamard(row, col),  hadamard(row2, col),  fr),
            mix(hadamard(row, col2), hadamard(row2, col2), fr),
            fc
        );
    } else {
        v = hadamard(row, col);
    }

    // ── Cell gap ──────────────────────────────────────────────
    if (uGap > 0.001) {
        float edgeR = min(fract(rowF), 1.0 - fract(rowF));
        float edgeC = min(fract(colF), 1.0 - fract(colF));
        float edge  = min(edgeR, edgeC);
        v *= smoothstep(0.0, uGap * 0.5 + 0.005, edge);
    }

    // ── Time-varying colour (matches original Java formula) ───
    float cr = (uBaseR + uAmpR * cos(uFreqR * TAU * t)) * v;
    float cg = (uBaseG + uAmpG * sin(uFreqG * TAU * t)) * v;
    float cb = (uBaseB + uAmpB * sin(uFreqB * TAU * t)) * v;

    // ── Edge fade ─────────────────────────────────────────────
    float fadeEnd = uFadeStart + max(uFadeWidth, 0.001);
    float alpha   = smoothstep(fadeEnd, uFadeStart, r);

    // ── Glow halo around disk edge ────────────────────────────
    vec3 glowCol = vec3(
        uBaseR + uAmpR * cos(uFreqR * TAU * t),
        uBaseG + uAmpG * sin(uFreqG * TAU * t),
        uBaseB + uAmpB * sin(uFreqB * TAU * t)
    );
    float glowFactor = uGlow * 0.35 * exp(-10.0 * max(r - uFadeStart, 0.0));

    // ── Compose ───────────────────────────────────────────────
    vec3 fg    = clamp(vec3(cr, cg, cb), 0.0, 1.0);
    vec3 bg    = vec3(uBgBright);
    vec3 color = mix(bg, fg, alpha) + glowFactor * glowCol;

    outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
`,ya=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uSeed;

uniform int uFractalIters;
uniform float uFoldScale;
uniform float uFoldOffset;
uniform float uRotSpeed;

uniform float uDetailLevel;

uniform float uLightIntensity;

uniform float uHueShift;
uniform float uHueSpeed;
uniform float uSaturation;
uniform float uBrightness;
uniform float uContrast;
uniform float uGlowIntensity;
uniform float uChromaShift;
uniform float uSmoothBlend;

uniform float uZoom;
uniform float uCamHeight;
uniform float uCamOrbit;

const float TAU = 6.28318530718;
const vec2 HASH_SCALE = vec2(234.34, 435.45);
const float HASH_BIAS = 34.23;

mat2 rot2(float a) {
    float s = sin(a);
    float c = cos(a);
    return mat2(c, -s, s, c);
}

float hash21(vec2 p) {
    p = fract(p * HASH_SCALE);
    p += dot(p, p + HASH_BIAS + fract(uSeed * 0.000001));
    return fract(p.x * p.y);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));

    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float sum = 0.0;
    float amp = 0.55;
    float norm = 0.0;
    int octaves = clamp(uFractalIters + 3, 3, 8);
    float persistence = mix(0.46, 0.60, uSmoothBlend);

    for (int i = 0; i < 8; i++) {
        if (i >= octaves) {
            break;
        }
        sum += amp * noise(p);
        norm += amp;
        p = rot2(0.45 + 0.03 * float(i)) * p * 2.02 + vec2(0.31, -0.27);
        amp *= persistence;
    }

    return sum / max(norm, 0.0001);
}

vec3 palNeon(float t) {
    return 0.5 + 0.5 * cos(TAU * (t * vec3(1.0, 0.8, 0.6) + vec3(0.00, 0.33, 0.67)));
}

vec3 palLava(float t) {
    return 0.5 + 0.5 * cos(TAU * (t * vec3(0.7, 0.9, 1.3) + vec3(0.00, 0.18, 0.55)));
}

vec3 palFire(float t) {
    return 0.5 + 0.5 * cos(TAU * (t * vec3(1.3, 0.5, 0.8) + vec3(0.25, 0.00, 0.55)));
}

vec3 palIce(float t) {
    return 0.5 + 0.5 * cos(TAU * (t * vec3(0.6, 0.9, 1.2) + vec3(0.55, 0.70, 0.85)));
}

vec2 warp(vec2 p, float time) {
    float drift = time * (0.05 + uRotSpeed * 0.12);
    float warpScale = 0.75 + uFoldScale * 0.35;
    float warpGain = 0.22 + uFoldOffset * 0.25;

    vec2 q = vec2(
        fbm(p * warpScale + vec2(0.0, drift)),
        fbm(p * warpScale + vec2(4.8, -drift * 0.8))
    );

    vec2 r = vec2(
        fbm(p * (warpScale + 0.6) + (q - 0.5) * 2.0 + vec2(1.7, -2.6) + drift * 0.4),
        fbm(p * (warpScale + 0.4) + (q - 0.5) * 2.0 + vec2(-3.1, 0.9) - drift * 0.3)
    );

    return p + (q + r - 1.0) * warpGain;
}

vec3 background(vec2 uv, vec3 rd, float time) {
    float colorT = uHueShift + time * uHueSpeed * 0.25 + fract(uSeed * 0.000001);
    vec2 p = uv * (1.8 + uZoom * 0.55);
    p += vec2(time * uCamOrbit * 0.6, uCamHeight * 0.22);

    vec2 q = warp(p, time);
    vec2 r = warp(q * 1.35 + vec2(2.4, -1.8), time * 0.7);

    float field = fbm(q);
    float filaments = fbm(r * 1.7 + vec2(time * 0.03, -time * 0.025));
    float mist = fbm(p * 0.65 - vec2(time * 0.02, time * 0.015));
    float ridges = 1.0 - abs(2.0 * fbm(q * (1.4 + 0.2 * uDetailLevel)) - 1.0);
    float glowMask = smoothstep(0.30, 0.88, mix(field, ridges, 0.55));
    float veil = smoothstep(0.18, 0.82, mix(mist, filaments, 0.4));

    float horizon = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    float radial = length(uv);

    vec3 cool = mix(
        palIce(colorT + field * 0.45 + mist * 0.2),
        palNeon(colorT + filaments * 0.35 + horizon * 0.15),
        0.45 + 0.25 * horizon
    );

    vec3 warm = mix(
        palLava(colorT + ridges * 0.50 + 0.08 * radial),
        palFire(colorT + glowMask * 0.65 + filaments * 0.15),
        glowMask
    );

    vec3 col = mix(cool * (0.22 + 0.18 * horizon), warm, veil);
    col += palFire(colorT + filaments + radial * 0.1) * glowMask * glowMask
        * (0.10 + 0.05 * uGlowIntensity);
    col += palNeon(colorT + mist * 0.6 + 0.12 * radial)
        * pow(max(1.0 - radial * 0.75, 0.0), 2.0)
        * (0.06 + 0.03 * uLightIntensity);

    float haze = smoothstep(0.25, 1.35, radial + (1.0 - horizon) * 0.35);
    col = mix(col, cool * 0.35, haze * 0.35);

    return col * (0.75 + 0.25 * uBrightness);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - uResolution * 0.5) / min(uResolution.x, uResolution.y);
    float time = uTime * uTimeScale;
    vec3 rd = normalize(vec3(uv, 1.9 + 0.25 * uZoom));

    vec3 col = background(uv, rd, time);

    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(luma), col, uSaturation);

    float ca = uChromaShift * 0.003;
    float r2 = dot(uv, uv);
    col.r *= 1.0 + ca * r2 * 1.7;
    col.b *= 1.0 - ca * r2 * 1.7;

    col = mix(vec3(0.5), col, uContrast);
    col = max(col, 0.0);
    col = col / (col + 0.35);

    vec2 vUv = gl_FragCoord.xy / uResolution;
    col *= 1.0 - length(vUv - 0.5) * 0.5;
    col = pow(max(col, 0.0), vec3(0.85));

    outColor = vec4(col, 1.0);
}
`,ga=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2  uResolution;     // pixels
uniform float uPhase;          // [0,1] loop time
uniform int   uSymmetry;       // rotational symmetry copies
uniform int   uSubdivisions;   // curve sample points per copy
uniform float uScale;          // overall radius scale (0.0 - 1.0)

uniform float uSinAmp;         // amplitude of the outer sine
uniform float uBaseFreq;       // base frequency term
uniform float uModAmp;         // amplitude modulator
uniform float uModFreq;        // inner modulation frequency
uniform float uModDiv;         // inner modulation divisor
uniform float uThetaScale;     // scale of theta

uniform float uLineWidth;      // antialiased line width in pixels
uniform float uHueCycles;      // hue cycles per loop

uniform float uSeed;           // random seed for variation

const float PI  = 3.14159265358979323846;
const float TAU = 6.28318530717958647692;

float dot2(vec2 v) { return dot(v, v); }

// Exact SDF to quadratic Bezier (Inigo Quilez), returns vec2(distance, closest_t)
// where closest_t in [0,1] is the parameter on the Bezier nearest to pos.
vec2 sdBezier(vec2 pos, vec2 A, vec2 B, vec2 C) {
  vec2 a = B - A;
  vec2 b = A - 2.0*B + C;
  if (dot(b, b) < 1e-10) {
    // Degenerate: line fallback — compute t along segment
    vec2 pa = pos - A, ba = C - A;
    float ht = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return vec2(length(pa - ba * ht), ht);
  }
  vec2 c = a * 2.0;
  vec2 d = A - pos;
  float kk = 1.0 / dot(b, b);
  float kx = kk * dot(a, b);
  float ky = kk * (2.0*dot(a,a) + dot(d,b)) / 3.0;
  float kz = kk * dot(d, a);
  float p  = ky - kx*kx;
  float p3 = p*p*p;
  float q  = kx*(2.0*kx*kx - 3.0*ky) + kz;
  float h  = q*q + 4.0*p3;
  float res;
  float bestT;
  if (h >= 0.0) {
    h = sqrt(h);
    vec2 x = (vec2(h, -h) - q) / 2.0;
    vec2 uv = sign(x) * pow(abs(x), vec2(1.0/3.0));
    bestT = clamp(uv.x + uv.y - kx, 0.0, 1.0);
    res = dot2(d + (c + b*bestT)*bestT);
  } else {
    float z = sqrt(-p);
    float v = acos(clamp(q/(p*z*2.0), -1.0, 1.0)) / 3.0;
    float m = cos(v);
    float n = sin(v) * 1.732050808;
    vec3  t = clamp(vec3(m+m, -n-m, n-m)*z - kx, 0.0, 1.0);
    float d0 = dot2(d + (c + b*t.x)*t.x);
    float d1 = dot2(d + (c + b*t.y)*t.y);
    if (d0 < d1) { res = d0; bestT = t.x; }
    else         { res = d1; bestT = t.y; }
  }
  return vec2(sqrt(res), bestT);
}

// The transformation function
float transformation(float t) {
  float inner = sin(t * uModFreq * PI);
  float outer = uBaseFreq + uModAmp * sin(TAU * inner / uModDiv);
  return (1.0 + uSinAmp * sin(outer * t * uThetaScale * PI)) * PI;
}

// Evaluate a point on the polar rose curve with symmetry rotation
vec2 curvePoint(float t, float cosR, float sinR) {
  float theta = transformation(t);
  float r = sin(t * TAU + uPhase * TAU) * uScale * 0.5;
  vec2 c = vec2(r * cos(theta), r * sin(theta));
  return vec2(cosR * c.x - sinR * c.y, sinR * c.x + cosR * c.y);
}

void main() {
  float minDim = min(uResolution.x, uResolution.y);
  vec2 px = (gl_FragCoord.xy - 0.5 * uResolution) / minDim;

  float dMin = 1e9;
  float closestT = 0.0;

  int N   = max(3, uSubdivisions);
  int sym = max(1, uSymmetry);

  // Bounding-box margin covers the glow radius
  float margin = uLineWidth * 3.0 / minDim;

  for (int s = 0; s < 128; ++s) {
    if (s >= sym) break;
    float rotAngle = float(s) * TAU / float(sym);
    float cosR = cos(rotAngle);
    float sinR = sin(rotAngle);

    // Closed-loop Catmull-Rom Bezier: N sample points, indices wrap mod N
    // so the curve forms a seamless loop with no dangling endpoints.
    vec2 Pprev = curvePoint(float(N - 1) / float(N), cosR, sinR);
    vec2 Pcurr = curvePoint(0.0, cosR, sinR);

    for (int i = 0; i < 8192; ++i) {
      if (i >= N) break;

      vec2 Pnext = curvePoint(float((i + 1) % N) / float(N), cosR, sinR);

      // Catmull-Rom midpoint Bezier: mid(prev,curr) → curr → mid(curr,next)
      // Gives C1-continuous joins — no sharp corners anywhere.
      vec2 A = 0.5 * (Pprev + Pcurr);
      vec2 B = Pcurr;
      vec2 C = 0.5 * (Pcurr + Pnext);

      // Bounding-box culling: skip the expensive sdBezier when far away.
      vec2 lo = min(A, min(B, C)) - margin;
      vec2 hi = max(A, max(B, C)) + margin;

      if (px.x >= lo.x && px.x <= hi.x && px.y >= lo.y && px.y <= hi.y) {
        vec2 db = sdBezier(px, A, B, C);  // .x = distance, .y = bezier param [0,1]
        if (db.x < dMin) {
          dMin = db.x;
          // Continuous curve parameter: segment i, interpolated by Bezier parameter
          closestT = (float(i) + db.y) / float(N);
        }
      }

      Pprev = Pcurr;
      Pcurr = Pnext;
    }
  }

  // --- Sharp core + soft bloom glow ---
  float lineHalf = uLineWidth * 0.5 / minDim;

  // Sharp antialiased core
  float core = 1.0 - smoothstep(lineHalf * 0.35, lineHalf, dMin);

  // Soft bloom glow extending beyond the core
  float glowR = lineHalf * 5.0;
  float glow  = exp(-dMin * dMin / (glowR * glowR * 0.18)) * 0.3;

  float alpha = max(core, glow);

  // Hue from curve parameter
  float hue = 0.5 + 0.5 * sin(closestT * TAU * uHueCycles);
  hue = fract(hue + 0.1 * sin(uPhase * TAU));

  // Glow is slightly desaturated; core is vivid
  float sat = mix(0.55, 0.9, core);
  float val = 0.99;

  // HSV → RGB
  vec3 rgb;
  {
    vec3 cv = vec3(hue, sat, val);
    vec3 q  = abs(fract(cv.xxx + vec3(0.0, 2.0/6.0, 4.0/6.0)) * 6.0 - 3.0);
    rgb = cv.z * mix(vec3(1.0), clamp(q - 1.0, 0.0, 1.0), cv.y);
  }

  outColor = vec4(rgb * alpha, alpha);
}
`,ba=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;

uniform int uLoopCount;
uniform float uCycleMin;
uniform float uCycleMax;
uniform float uRadiusMin;
uniform float uRadiusMax;
uniform float uCenterDrift;
uniform float uCenterDriftSpeed;
uniform int uHarmonicCount;
uniform float uWobbleAmount;
uniform float uWobbleFalloff;
uniform float uMorphSpeed;
uniform float uVibrationAmount;
uniform int uVibrationFreq;
uniform float uVibrationSpeed;
uniform float uStrokeWidthMin;
uniform float uStrokeWidthMax;
uniform float uWidthMod;
uniform float uInkTexture;
uniform float uDrawSoftness;
uniform float uBleedStrength;
uniform float uBleedSpread;
uniform float uSoakStrength;
uniform float uDryMix;
uniform float uWetMix;
uniform float uAbsorbStrength;
uniform float uHueShift;
uniform float uSaturationBoost;
uniform float uValueBoost;
uniform float uPastelMix;
uniform float uPaperGrainScale;
uniform float uPaperGrainAmount;
uniform float uPaperPulpAmount;
uniform float uPaperRingDensity;
uniform float uPaperRingWobble;
uniform float uPaperRingAmount;
uniform float uPaperFleckAmount;
uniform float uPaperBlotchAmount;
uniform float uVignetteStrength;

const float TAU = 6.28318530718;
const float EPSILON = 0.001;
const int MAX_LOOP_COUNT = 24;
const int MAX_HARMONICS = 8;

float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

mat2 rot(float a) {
  float s = sin(a);
  float c = cos(a);
  return mat2(c, -s, s, c);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);

  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));

  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float value = 0.0;
  float amplitude = 0.5;
  for (int i = 0; i < 5; i++) {
    value += amplitude * noise(p);
    p = rot(0.35) * p * 2.02 + vec2(11.7, 4.3);
    amplitude *= 0.52;
  }
  return value;
}

// Sample fbm in a domain that is continuous under theta -> theta + TAU by
// embedding the angle on a circle. angScale is the linear arc length of the
// full loop in noise-space (matching a former thetaNorm * angScale span).
float polarFbm(float theta, float radial, float angScale, float radScale, vec2 seed) {
  float r = angScale / TAU;
  return fbm(vec2(cos(theta), sin(theta)) * r + vec2(radial * radScale, 0.0) + seed);
}

// Smooth brush window along a 1D stroke parameter: fade in at the tail,
// hold, then fade out at the head. edge is clamped so short strokes still
// taper instead of inverting.
float strokeWindow(float u, float extent, float edge) {
  float e = min(max(edge, EPSILON), max(extent * 0.49, EPSILON));
  float fadeIn = smoothstep(0.0, e, u);
  float fadeOut = 1.0 - smoothstep(extent - e, extent, u);
  return clamp(fadeIn * fadeOut, 0.0, 1.0);
}

// Growing loop stroke on the unit circle [0,1). Both ends taper radially
// (angularly) so the origin is never a hard cut. Near closure the head
// overshoots past a full turn and overlaps the faded tail; max() of the
// two laps blends the join without a seam. When fully drawn the solid
// middles overlap and the ring is uniform.
float loopArcReveal(float thetaNorm, float arcLen, float soft) {
  float t = fract(thetaNorm);
  float edge = max(soft, EPSILON);
  float len = clamp(arcLen, 0.0, 1.0);

  // Early on: a little head runway for a soft brush tip.
  // Near the end: enough overshoot that the head's solid body covers the
  // tail fade, then the head fade settles across the join.
  float close = smoothstep(0.55, 0.98, len);
  float extent = len + edge * mix(0.55, 2.15, close);

  float reveal = strokeWindow(t, extent, edge);
  // Second lap: head wrapping over the origin / tail.
  reveal = max(reveal, strokeWindow(t + 1.0, extent, edge));
  return reveal;
}

vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(0.0, 0.6666667, 0.3333333)) * 6.0 - 3.0);
  return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

// Smooth wobbly closed-loop radius built from integer harmonics of the
// polar angle. Because every term is a whole multiple of theta the curve
// always closes perfectly and stays C-infinity smooth, while stacked
// harmonics plus a high-frequency vibration term keep it rich in detail.
float loopRadius(float theta, float fi, float time) {
  float r = 1.0;
  int harmonics = clamp(uHarmonicCount, 0, MAX_HARMONICS);
  for (int k = 0; k < MAX_HARMONICS; k++) {
    if (k >= harmonics) {
      break;
    }
    float n = float(k + 2);
    float amp = uWobbleAmount * (hash11(fi * 7.77 + n * 13.13) - 0.5) * 2.0 / pow(n, max(uWobbleFalloff, 0.1));
    float phase = hash11(fi * 3.33 + n * 21.7) * TAU;
    float drift = time * uMorphSpeed * (0.3 + hash11(fi * 5.11 + n * 9.19));
    r += amp * sin(n * theta + phase + drift);
  }
  int vibFreq = max(uVibrationFreq, 1);
  float vibPhase = hash11(fi * 91.3) * TAU;
  r += uVibrationAmount * sin(float(vibFreq) * theta + vibPhase + time * uVibrationSpeed);
  r += uVibrationAmount * 0.45 * sin(float(vibFreq * 2 + 1) * theta - vibPhase * 1.7 + time * uVibrationSpeed * 1.31);
  return r;
}

// Wobbly closed-ring paper texture: concentric harmonic loops around a
// handful of scattered centers replace the old straight linear fibers.
float paperRings(vec2 uv, float aspect) {
  float rings = 0.0;
  for (int i = 0; i < 3; i++) {
    float fi = float(i) + 1.0;
    vec2 center = vec2(hash11(fi * 27.7), hash11(fi * 63.1));
    vec2 d = (uv - center) * vec2(aspect, 1.0);
    float theta = atan(d.y, d.x);
    float wobble = uPaperRingWobble * (
      sin(theta * 3.0 + fi * 2.3) * 0.5 +
      sin(theta * 7.0 - fi * 4.1) * 0.3 +
      sin(theta * 13.0 + fi * 7.9) * 0.2
    );
    float band = sin((length(d) * (1.0 + wobble)) * uPaperRingDensity * TAU + fi * 11.0);
    rings += smoothstep(0.55, 0.95, band) / 3.0;
  }
  return rings;
}

void main() {
  vec2 uv = gl_FragCoord.xy / uResolution.xy;
  float aspect = uResolution.x / max(uResolution.y, 1.0);
  float time = uTime * uTimeScale;

  float grain = fbm(uv * vec2(18.0, 24.0) * max(uPaperGrainScale, 0.05));
  float pulp = fbm(uv * vec2(7.0, 10.0) + vec2(3.1, 8.7));
  float rings = paperRings(uv, aspect);
  float flecks = fbm(uv * vec2(90.0, 115.0) + vec2(12.0, 4.0));
  float blotches = fbm(uv * 4.0 + vec2(0.0, 7.3));
  float vignette = smoothstep(1.15, 0.15, length((uv - 0.5) * vec2(1.1, 0.95)));

  vec3 paper = vec3(0.955, 0.925, 0.875);
  paper += uPaperGrainAmount * (grain - 0.5);
  paper += vec3(0.035, 0.032, 0.026) * rings * uPaperRingAmount;
  paper += uPaperPulpAmount * (pulp - 0.5);
  paper -= uPaperFleckAmount * smoothstep(0.7, 0.92, flecks);
  paper -= uPaperBlotchAmount * smoothstep(0.45, 0.95, blotches);
  paper *= 1.0 - uVignetteStrength + uVignetteStrength * vignette;

  vec3 color = paper;

  int loopCount = clamp(uLoopCount, 1, MAX_LOOP_COUNT);

  for (int i = 0; i < MAX_LOOP_COUNT; i++) {
    if (i >= loopCount) {
      break;
    }

    float fi = float(i) + 1.0;
    vec2 center = vec2(
      mix(0.14, 0.86, hash11(fi * 7.13)),
      mix(0.14, 0.86, hash11(fi * 11.9))
    );
    float driftPhase = hash11(fi * 17.3) * TAU;
    center += uCenterDrift * vec2(
      sin(time * uCenterDriftSpeed * (0.5 + hash11(fi * 19.7) * 0.8) + driftPhase),
      cos(time * uCenterDriftSpeed * (0.4 + hash11(fi * 23.1) * 0.9) + driftPhase * 1.9)
    );

    vec2 d = (uv - center) * vec2(aspect, 1.0);
    float dist = length(d);
    float theta = atan(d.y, d.x);

    float baseR = mix(uRadiusMin, uRadiusMax, hash11(fi * 29.7));
    float radius = baseR * loopRadius(theta, fi, time);
    float signedDist = dist - radius;

    // Progressive painting: each stroke grows around its loop with faded
    // tail/head, overlaps itself as it closes, lingers as a solid ring, then
    // washes out before repaint. Start angle is hashed per loop.
    float cycle = mix(uCycleMin, uCycleMax, hash11(fi * 2.71));
    float phase = fract(time / max(cycle, EPSILON) + hash11(fi * 41.3));
    float paintOn = smoothstep(0.0, 0.06, phase) * (1.0 - smoothstep(0.86, 0.99, phase));
    float travel = smoothstep(0.02, 0.62, phase);
    float thetaNorm = fract(theta / TAU + hash11(fi * 47.9));
    float soft = max(uDrawSoftness, EPSILON);
    float reveal = loopArcReveal(thetaNorm, travel, soft);

    float width = baseR * mix(uStrokeWidthMin, uStrokeWidthMax, hash11(fi * 31.7));
    width *= 1.0 + uWidthMod * sin(theta * 3.0 + hash11(fi * 53.3) * TAU + time * uMorphSpeed * 0.4);
    width = max(width, EPSILON);

    // Angle must enter noise via cos/sin so ink/bleed are seamless on the loop.
    // Use the same per-loop angle origin as reveal so texture lines up with paint.
    float thetaStroke = thetaNorm * TAU;
    float ink = mix(
      1.0 - uInkTexture,
      1.0,
      polarFbm(thetaStroke, signedDist, 6.0, 18.0, vec2(fi * 0.7, fi * 1.3))
    );
    float strokeCore = smoothstep(width * 1.5, width * 0.35, abs(signedDist));
    float strokeMask = strokeCore * reveal * paintOn * ink;

    float bleedSpread = max(width * uBleedSpread, EPSILON);
    float bleed =
      exp(-pow(signedDist / bleedSpread, 2.0)) *
      (0.45 + 0.55 * polarFbm(thetaStroke, dist, 2.2 * TAU, 9.0, vec2(fi * 0.7, 3.1))) *
      reveal * paintOn * uBleedStrength;

    float soak =
      smoothstep(0.0, -baseR * 0.6, signedDist) *
      (0.35 + 0.65 * grain + 0.18 * pulp) *
      (0.3 + 0.7 * paintOn) *
      uSoakStrength;

    float dryGhost = strokeCore * ink * 0.6 * (1.0 - paintOn);

    float dryMask = clamp(dryGhost + bleed * 0.18 + soak * 0.2, 0.0, 1.0);
    float wetMask = clamp(strokeMask + bleed * 0.4 + soak * 0.5, 0.0, 1.0);

    float hue = fract(hash11(fi * 13.7) * 0.9 + 0.08 * sin(fi * 1.7) + uHueShift);
    float saturation = clamp(mix(0.45, 0.78, hash11(fi * 53.9)) + uSaturationBoost, 0.0, 1.0);
    float value = clamp(mix(0.56, 0.84, hash11(fi * 59.2)) + uValueBoost, 0.0, 1.0);
    vec3 pigment = hsv2rgb(vec3(hue, saturation, value));
    pigment = mix(pigment, vec3(0.98, 0.96, 0.93), clamp(uPastelMix, 0.0, 1.0));

    float pooling = clamp(strokeMask * 0.55 + soak * 0.5 + dryMask * 0.24, 0.0, 1.0);
    float absorb = (0.72 + 0.6 * grain + 0.18 * pulp) * uAbsorbStrength;
    vec3 dryTint = mix(pigment, paper, 0.54 + 0.16 * blotches + 0.06 * grain);
    vec3 edgeTint = mix(pigment, paper, 0.3 + 0.22 * blotches + 0.1 * grain);
    vec3 seepTint = mix(pigment, paper, 0.62 + 0.16 * grain);
    vec3 dryWash = mix(dryTint, pigment * 0.72, clamp(dryMask * 0.62 + bleed * 0.14, 0.0, 1.0));
    vec3 soakWash = mix(seepTint, pigment * 0.8, clamp(soak * 0.72 + bleed * 0.18, 0.0, 1.0));
    vec3 wash = mix(edgeTint, pigment * 0.9, pooling);
    color = mix(color, dryWash, dryMask * absorb * 0.5 * uDryMix);
    color = mix(color, soakWash, clamp(soak, 0.0, 1.0) * absorb * 0.32 * uWetMix);
    color = mix(color, wash, wetMask * absorb * 0.78 * uWetMix);
  }

  color *= 0.98 + 0.02 * vignette;
  outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
`,Sa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform float uPlasmaScale;
uniform float uWarp;
uniform int uFold;
uniform float uMorph;
uniform int uShapeCount;
uniform float uOrbit;
uniform float uFilament;
uniform float uGlow;
uniform float uColorCycle;
uniform float uSeed;

const float TAU = 6.28318530718;

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

float hash11(float value) {
  return fract(sin(value * 127.1 + uSeed * 0.000017) * 43758.5453123);
}

float hash21(vec2 point) {
  vec3 p = fract(vec3(point.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33 + fract(uSeed * 0.000001));
  return fract((p.x + p.y) * p.z);
}

float noise(vec2 point) {
  vec2 cell = floor(point);
  vec2 local = fract(point);
  local = local * local * (3.0 - 2.0 * local);
  float a = hash21(cell);
  float b = hash21(cell + vec2(1.0, 0.0));
  float c = hash21(cell + vec2(0.0, 1.0));
  float d = hash21(cell + vec2(1.0));
  return mix(mix(a, b, local.x), mix(c, d, local.x), local.y);
}

float fbm(vec2 point) {
  float value = 0.0;
  float amplitude = 0.5;
  mat2 turn = rotate2d(0.57);
  for (int octave = 0; octave < 5; octave++) {
    value += amplitude * noise(point);
    point = turn * point * 2.03 + vec2(1.7, -2.4);
    amplitude *= 0.5;
  }
  return value;
}

vec2 kaleidoscope(vec2 point, float folds) {
  float radius = length(point);
  float sector = TAU / max(1.0, floor(folds + 0.5));
  float angle = abs(mod(atan(point.y, point.x) + sector * 0.5, sector) - sector * 0.5);
  return radius * vec2(cos(angle), sin(angle));
}

vec3 plasmaPalette(float phase) {
  vec3 base = vec3(0.50, 0.48, 0.52);
  vec3 amplitude = vec3(0.50, 0.46, 0.48);
  vec3 frequency = vec3(1.0, 0.72, 0.47);
  vec3 offset = vec3(0.02, 0.24, 0.58);
  return base + amplitude * cos(TAU * (frequency * phase + offset));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;

  vec2 folded = kaleidoscope(point, float(uFold));
  vec2 noiseDrift = vec2(time * 0.08, -time * 0.055);
  vec2 warpField = vec2(
    fbm(folded * 1.35 + noiseDrift),
    fbm(folded * 1.35 + vec2(5.2, -3.7) - noiseDrift.yx)
  ) - 0.5;
  vec2 plasmaPoint = mix(point, folded, 0.28) + warpField * uWarp;

  float plasma = sin(plasmaPoint.x * uPlasmaScale + time * 1.3);
  plasma += sin(plasmaPoint.y * uPlasmaScale * 1.17 - time * 1.05);
  plasma += sin((plasmaPoint.x + plasmaPoint.y) * uPlasmaScale * 0.73 + time * 0.61);
  plasma += sin(length(plasmaPoint + warpField) * uPlasmaScale * 1.85 - time * 1.7);
  plasma *= 0.25;

  float filamentFrequency = mix(3.0, 12.0, clamp(uFilament, 0.0, 1.0));
  float filaments = pow(1.0 - abs(sin(plasma * filamentFrequency)), 5.0);
  float cloud = smoothstep(-0.7, 0.9, plasma + (fbm(plasmaPoint * 2.1 - time * 0.04) - 0.5));

  float shapeBody = 0.0;
  float shapeEdge = 0.0;
  float eyes = 0.0;
  float tendrils = 0.0;
  float shapePhase = 0.0;

  for (int index = 0; index < 8; index++) {
    if (index >= uShapeCount) {
      break;
    }

    float fi = float(index);
    float randomA = hash11(fi + 2.0);
    float randomB = hash11(fi + 19.0);
    float phase = randomA * TAU;
    float speed = 0.23 + randomB * 0.24;
    vec2 center = vec2(
      sin(time * speed + phase),
      cos(time * speed * 0.73 + phase * 1.61)
    ) * uOrbit * vec2(0.72, 0.46);

    vec2 creature = point - center;
    creature = rotate2d(-phase * 0.35 - sin(time * 0.19 + phase) * 0.8) * creature;
    creature += uMorph * 0.045 * vec2(
      sin(creature.y * 9.0 + time * 1.2 + phase),
      cos(creature.x * 8.0 - time * 0.9 + phase)
    );

    float angle = atan(creature.y, creature.x);
    float radius = length(creature);
    float lobes = 3.0 + floor(randomA * 5.0);
    float membrane = 0.13 + randomB * 0.075;
    membrane += uMorph * 0.035 * sin(angle * lobes + time * (0.8 + randomA) + phase);
    membrane += uMorph * 0.018 * sin(angle * (lobes + 3.0) - time * 1.6);
    float signedShape = radius - membrane;
    float antialias = max(fwidth(signedShape), 0.001);
    float body = 1.0 - smoothstep(-antialias, antialias, signedShape);
    float edge = exp(-max(abs(signedShape) - antialias, 0.0) * mix(70.0, 24.0, uGlow));

    vec2 eyePoint = creature;
    eyePoint.x += membrane * 0.15;
    float eyeDistance = length(eyePoint * vec2(0.8, 1.9));
    float eyeRing = exp(-abs(eyeDistance - membrane * 0.34) * 95.0) * body;
    float pupil = exp(-eyeDistance * 75.0) * body;

    float tailGate = smoothstep(0.06, membrane * 1.4, creature.x)
      * (1.0 - smoothstep(membrane * 1.4, membrane * 4.0, creature.x));
    float tailPath = abs(
      creature.y - sin(creature.x * (12.0 + randomA * 8.0) - time * 2.0 + phase)
      * (0.025 + uMorph * 0.035)
    );
    float tail = exp(-tailPath * 100.0) * tailGate;

    shapeBody = max(shapeBody, body * (0.35 + 0.65 * sin(angle * lobes + phase) * 0.5 + 0.325));
    shapeEdge += edge;
    eyes += eyeRing + pupil * 1.8;
    tendrils += tail;
    shapePhase += (edge + eyeRing) * (randomA - 0.5);
  }

  float pulse = 0.82 + 0.18 * sin(time * 3.0 + plasma * 4.0);
  vec3 background = vec3(0.004, 0.006, 0.018);
  vec3 plasmaColor = plasmaPalette(plasma * 0.26 + time * uColorCycle * 0.08);
  vec3 creatureColor = plasmaPalette(0.62 + shapePhase * 0.16 - time * uColorCycle * 0.055);
  vec3 eyeColor = plasmaPalette(0.12 - time * 0.025);

  vec3 color = background;
  color += plasmaColor * (filaments * 0.72 + cloud * 0.12);
  color += creatureColor * shapeBody * 0.22;
  color += creatureColor * shapeEdge * uGlow * 1.35 * pulse;
  color += eyeColor * eyes * uGlow * 1.8;
  color += plasmaPalette(0.88 + plasma * 0.1) * tendrils * uGlow;

  float bloom = filaments * shapeEdge + eyes * 0.45 + tendrils * 0.35;
  color += vec3(0.55, 0.72, 1.0) * bloom * uGlow * 0.45;
  color *= 1.0 - 0.28 * smoothstep(0.45, 1.45, length(point));
  color = 1.0 - exp(-color * (0.9 + uGlow * 0.5));
  color = pow(max(color, 0.0), vec3(0.82));

  outColor = vec4(color, 1.0);
}`,xa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform int uBranches;
uniform float uGrowth;
uniform float uCurl;
uniform float uPulse;
uniform float uArcDensity;
uniform float uGlow;
uniform float uHue;
uniform float uSeed;

const float TAU = 6.28318530718;

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

float hash11(float value) {
  return fract(sin(value * 127.17 + uSeed * 0.000013) * 43758.5453);
}

float hash21(vec2 point) {
  vec3 p = fract(vec3(point.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33 + fract(uSeed * 0.000001));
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
    point = rotate2d(0.68) * point * 2.04 + vec2(2.3, -1.6);
    amplitude *= 0.49;
  }
  return value;
}

vec3 palette(float phase) {
  return 0.48 + 0.52 * cos(TAU * (phase * vec3(1.0, 0.78, 0.55) + vec3(0.02, 0.28, 0.62)));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;

  vec2 smokePoint = point * 2.2;
  smokePoint += vec2(
    fbm(point * 1.4 + vec2(time * 0.08, 0.0)),
    fbm(point * 1.4 - vec2(0.0, time * 0.07))
  ) * 0.8;
  float smoke = fbm(smokePoint - time * 0.035);
  float arcField = 1.0 - abs(sin((smoke + point.x * 0.35 - point.y * 0.22) * uArcDensity * 8.0));
  arcField = pow(arcField, 7.0);

  float coral = 0.0;
  float buds = 0.0;
  float membranes = 0.0;
  float choirPhase = 0.0;
  float branchCount = float(uBranches);

  for (int colony = 0; colony < 4; colony++) {
    float fi = float(colony);
    float randomA = hash11(fi + 5.0);
    float randomB = hash11(fi + 31.0);
    float phase = randomA * TAU;
    vec2 center = vec2(
      sin(time * (0.11 + randomA * 0.08) + phase),
      cos(time * (0.09 + randomB * 0.07) + phase * 1.4)
    ) * vec2(0.64, 0.42);
    vec2 local = rotate2d(phase + time * (randomA - 0.5) * 0.16) * (point - center);
    float radius = length(local);
    float angle = atan(local.y, local.x);

    float curledAngle = angle * branchCount
      + uCurl * sin(radius * (8.0 + 5.0 * randomB) - time * 1.2 + phase)
      + sin(radius * 21.0 - time * 0.7) * 0.35;
    float branchDistance = abs(sin(curledAngle));
    float trunk = exp(-branchDistance * (19.0 - min(uGrowth, 2.0) * 3.0));
    float reach = 1.0 - smoothstep(0.08, 0.48 + uGrowth * 0.16, radius);
    float hollow = smoothstep(0.018, 0.075, radius);
    float forkPulse = 0.58 + 0.42 * sin(radius * 34.0 - time * uPulse * 3.0 + phase);
    float branch = trunk * reach * hollow * (0.48 + 0.52 * forkPulse);

    float shellRadius = 0.12 + randomB * 0.06 + sin(time * uPulse + phase) * 0.018;
    float shell = exp(-abs(radius - shellRadius) * 75.0);
    float budBand = abs(fract(radius * (4.0 + uGrowth * 2.0) - time * uPulse * 0.23 + randomA) - 0.5);
    float bud = exp(-budBand * 24.0) * pow(trunk, 2.0) * reach;

    coral += branch;
    membranes += shell;
    buds += bud;
    choirPhase += (branch + shell) * (randomA - 0.5);
  }

  float heartbeat = 0.78 + 0.22 * sin(time * uPulse * 2.0 + smoke * 5.0);
  vec3 color = vec3(0.004, 0.007, 0.015);
  vec3 smokeColor = palette(uHue + smoke * 0.24 + time * 0.018);
  vec3 coralColor = palette(uHue + 0.42 + choirPhase * 0.035 - time * 0.012);
  vec3 budColor = palette(uHue + 0.78 - smoke * 0.12);

  color += smokeColor * smoke * 0.10;
  color += smokeColor * arcField * (0.18 + uGlow * 0.24);
  color += coralColor * coral * uGlow * 0.92 * heartbeat;
  color += budColor * buds * uGlow * 1.35;
  color += mix(coralColor, vec3(0.85, 0.95, 1.0), 0.55) * membranes * uGlow;
  color += vec3(0.25, 0.55, 1.0) * coral * arcField * uGlow * 0.8;

  color *= 1.0 - smoothstep(0.55, 1.5, length(point)) * 0.45;
  color = 1.0 - exp(-color * 1.45);
  color = pow(max(color, 0.0), vec3(0.86));
  outColor = vec4(color, 1.0);
}`,wa=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform float uCellScale;
uniform float uJitter;
uniform float uFracture;
uniform float uCoreRadius;
uniform float uSpin;
uniform float uShockwave;
uniform float uGlow;
uniform float uHue;
uniform float uSeed;

const float TAU = 6.28318530718;

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

vec2 hash22(vec2 point) {
  point += fract(uSeed * 0.000001) * 19.17;
  vec3 p = fract(vec3(point.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.xx + p.yz) * p.zy);
}

void voronoi(vec2 point, float time, out float nearest, out float secondNearest, out vec2 cellId) {
  vec2 base = floor(point);
  vec2 local = fract(point);
  nearest = 10.0;
  secondNearest = 10.0;
  cellId = vec2(0.0);

  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 offset = vec2(float(x), float(y));
      vec2 id = base + offset;
      vec2 random = hash22(id);
      vec2 animated = 0.5 + uJitter * 0.44 * sin(time * (0.35 + random.x * 0.4) + TAU * random);
      vec2 delta = offset + animated - local;
      float distanceSquared = dot(delta, delta);
      if (distanceSquared < nearest) {
        secondNearest = nearest;
        nearest = distanceSquared;
        cellId = id;
      } else if (distanceSquared < secondNearest) {
        secondNearest = distanceSquared;
      }
    }
  }
}

vec3 palette(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(0.85, 1.0, 0.63) + vec3(0.08, 0.34, 0.67)));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;
  point = rotate2d(time * uSpin * 0.08) * point;

  float radius = length(point);
  float lens = 0.1 / max(0.16, radius);
  vec2 crystalPoint = point + normalize(point + vec2(0.0001)) * lens * sin(time * 0.4 + radius * 8.0);

  float nearest;
  float secondNearest;
  vec2 cellId;
  voronoi(crystalPoint * uCellScale, time, nearest, secondNearest, cellId);
  float edgeGap = sqrt(secondNearest) - sqrt(nearest);
  float fractures = exp(-edgeGap * (18.0 + uFracture * 42.0));
  float shardPulse = 0.5 + 0.5 * sin(time * 1.4 + dot(cellId, vec2(1.7, 2.3)) + sqrt(nearest) * 12.0);
  float facets = pow(max(0.0, 1.0 - sqrt(nearest)), 3.0) * (0.18 + 0.42 * shardPulse);

  float angle = atan(point.y, point.x) + time * uSpin * 0.24;
  float sides = 6.0 + floor(fract(uSeed * 0.00001) * 4.0);
  float coreShape = uCoreRadius + 0.035 * cos(angle * sides + sin(time * 0.7) * 0.7);
  float coreEdge = exp(-abs(radius - coreShape) * 95.0);
  float coreFill = 1.0 - smoothstep(coreShape * 0.25, coreShape, radius);

  float wavePhase = radius * max(uShockwave, 0.1) * 8.0 - time * 2.1;
  float shock = pow(1.0 - abs(sin(wavePhase)), 12.0);
  shock *= smoothstep(coreShape * 0.7, coreShape * 3.8, radius)
    * (1.0 - smoothstep(coreShape * 3.8, coreShape * 6.5, radius));
  shock *= 0.55 + 0.45 * cos(angle * sides * 0.5 + time);

  float flare = exp(-radius * 3.7) * (0.6 + 0.4 * sin(angle * sides - time * 1.8));
  vec3 fractureColor = palette(uHue + dot(cellId, vec2(0.037, 0.051)) + time * 0.018);
  vec3 coreColor = palette(uHue + 0.42 - time * 0.03);
  vec3 shockColor = palette(uHue + 0.78 + radius * 0.12);

  vec3 color = vec3(0.003, 0.006, 0.016);
  color += fractureColor * fractures * uGlow * (0.48 + facets);
  color += fractureColor * facets * 0.16;
  color += coreColor * coreEdge * uGlow * 1.8;
  color += mix(coreColor, vec3(0.75, 0.9, 1.0), 0.65) * coreFill * (0.25 + flare);
  color += shockColor * shock * uGlow * 0.95;
  color += vec3(0.35, 0.55, 1.0) * fractures * shock * uGlow;

  color *= 1.0 - smoothstep(0.7, 1.7, radius) * 0.42;
  color = 1.0 - exp(-color * 1.35);
  color = pow(max(color, 0.0), vec3(0.84));
  outColor = vec4(color, 1.0);
}`,Ta=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform int uPoleCount;
uniform float uFieldLines;
uniform float uViscosity;
uniform float uBlobSize;
uniform float uPoleOrbit;
uniform float uEyeStrength;
uniform float uGlow;
uniform float uHue;
uniform float uSeed;

const float TAU = 6.28318530718;

float hash11(float value) {
  return fract(sin(value * 117.13 + uSeed * 0.000019) * 43758.5453);
}

vec3 palette(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(0.67, 0.91, 1.13) + vec3(0.03, 0.26, 0.59)));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;

  vec2 field = vec2(0.0);
  float potential = 0.0;
  float fluid = 0.0;
  float eyes = 0.0;
  float poleGlow = 0.0;

  for (int index = 0; index < 7; index++) {
    if (index >= uPoleCount) {
      break;
    }
    float fi = float(index);
    float randomA = hash11(fi + 4.0);
    float randomB = hash11(fi + 29.0);
    float phase = randomA * TAU;
    float polarity = mod(fi, 2.0) < 1.0 ? 1.0 : -1.0;
    vec2 pole = vec2(
      sin(time * (0.13 + randomA * 0.12) + phase),
      cos(time * (0.11 + randomB * 0.1) + phase * 1.31)
    ) * uPoleOrbit * vec2(0.7, 0.48);
    vec2 delta = point - pole;
    float distanceSquared = dot(delta, delta) + 0.018;
    float inverseDistance = inversesqrt(distanceSquared);
    field += polarity * delta / distanceSquared;
    potential += polarity * log(distanceSquared) * 0.5;

    float blobRadius = uBlobSize * (0.11 + randomB * 0.055);
    float wobble = 1.0 + uViscosity * 0.16 * sin(atan(delta.y, delta.x) * (4.0 + floor(randomA * 5.0)) + time + phase);
    float signedBlob = length(delta) - blobRadius * wobble;
    fluid += 1.0 - smoothstep(-0.01, 0.025, signedBlob);
    poleGlow += exp(-abs(signedBlob) * 70.0);

    vec2 eyePoint = delta * vec2(0.8, 1.65);
    float eyeRadius = length(eyePoint);
    float eye = exp(-abs(eyeRadius - blobRadius * 0.34) * 105.0);
    float pupil = exp(-eyeRadius * 80.0);
    eyes += (eye + pupil * 1.6) * (1.0 - smoothstep(blobRadius, blobRadius * 1.3, length(delta)));
    fluid += inverseDistance * 0.006 * uViscosity;
  }

  float fieldAngle = atan(field.y, field.x);
  float linePhase = potential * uFieldLines * 3.2 + fieldAngle * 1.7 - time * 0.36;
  float magneticLines = pow(1.0 - abs(sin(linePhase)), 10.0);
  magneticLines *= smoothstep(0.25, 2.2, length(field));

  float ridge = pow(1.0 - abs(sin(length(field) * 0.18 - time * 0.7)), 8.0);
  ridge *= smoothstep(0.3, 5.0, length(field)) * 0.55;
  float silhouette = smoothstep(0.15, 1.15, fluid);
  float oily = 0.5 + 0.5 * sin(potential * 5.0 + time * 0.5);

  vec3 lineColor = palette(uHue + potential * 0.08 + time * 0.016);
  vec3 fluidColor = palette(uHue + 0.46 + oily * 0.18);
  vec3 eyeColor = palette(uHue + 0.82 - time * 0.025);

  vec3 color = vec3(0.003, 0.006, 0.012);
  color += lineColor * magneticLines * uGlow * 1.05;
  color += lineColor * ridge * uGlow * 0.62;
  color += fluidColor * silhouette * (0.12 + oily * 0.2);
  color += fluidColor * poleGlow * uGlow * 0.95;
  color += eyeColor * eyes * uEyeStrength * uGlow * 1.4;
  color += vec3(0.55, 0.72, 1.0) * magneticLines * poleGlow * uGlow;

  color *= 1.0 - smoothstep(0.65, 1.65, length(point)) * 0.38;
  color = 1.0 - exp(-color * 1.5);
  color = pow(max(color, 0.0), vec3(0.83));
  outColor = vec4(color, 1.0);
}`,Ca=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform int uColumns;
uniform int uGlyphComplexity;
uniform float uProcession;
uniform float uPortalBend;
uniform float uSignalNoise;
uniform float uScanRate;
uniform float uGlow;
uniform float uHue;
uniform float uSeed;

const float TAU = 6.28318530718;

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

float hash21(vec2 point) {
  point += fract(uSeed * 0.000001) * 13.71;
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

vec3 palette(float phase) {
  return 0.5 + 0.5 * cos(TAU * (phase * vec3(1.0, 0.73, 0.51) + vec3(0.0, 0.31, 0.64)));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;

  float columnCount = float(uColumns);
  vec2 gridPoint = point * columnCount;
  gridPoint.y += time * uProcession * 0.22;
  gridPoint.x += sin(gridPoint.y * 0.7 + time) * uPortalBend * 0.12;
  vec2 cellId = floor(gridPoint);
  vec2 local = fract(gridPoint) - 0.5;
  float random = hash21(cellId);
  float phase = random * TAU;

  local = rotate2d(sin(time * 0.37 + phase) * 0.65 + phase) * local;
  local += vec2(
    noise(cellId + time * 0.13),
    noise(cellId - time * 0.11)
  ) * uSignalNoise * 0.12 - uSignalNoise * 0.06;

  float radius = length(local);
  float angle = atan(local.y, local.x);
  float complexity = float(uGlyphComplexity);
  float runeRadius = 0.2 + 0.055 * sin(angle * complexity + time * (0.7 + random) + phase);
  float rune = exp(-abs(radius - runeRadius) * 85.0);
  float spokes = exp(-abs(sin(angle * complexity + phase)) * 24.0)
    * smoothstep(0.06, 0.17, radius)
    * (1.0 - smoothstep(0.17, 0.42, radius));
  float orbit = exp(-abs(radius - 0.34) * 95.0)
    * (0.4 + 0.6 * pow(1.0 - abs(sin(angle * 3.0 - time + phase)), 8.0));

  vec2 archPoint = vec2(local.x, local.y + 0.16);
  float arch = exp(-abs(length(archPoint) - 0.29) * 75.0) * smoothstep(-0.08, 0.04, local.y);
  float pillars = exp(-abs(abs(local.x) - 0.29) * 85.0)
    * smoothstep(-0.45, -0.05, local.y)
    * (1.0 - smoothstep(-0.05, 0.14, local.y));

  float scan = pow(1.0 - abs(sin((gridPoint.y + random) * TAU - time * uScanRate * 2.0)), 18.0);
  float glyph = rune + spokes + orbit + arch + pillars;
  glyph *= 0.72 + 0.28 * sin(time * 2.0 + phase + radius * 14.0);

  vec2 gridEdgeDistance = abs(fract(gridPoint) - 0.5);
  float gridEdge = exp(-min(0.5 - gridEdgeDistance.x, 0.5 - gridEdgeDistance.y) * 48.0);
  float transmission = pow(1.0 - abs(sin(
    point.x * columnCount * 1.7
      + noise(point * 4.0 + time * 0.08) * uSignalNoise * 5.0
      - time * uScanRate
  )), 12.0);

  float globalRadius = length(point);
  float portalRadius = 0.64 + uPortalBend * 0.08 * sin(atan(point.y, point.x) * 6.0 - time);
  float portal = exp(-abs(globalRadius - portalRadius) * 65.0);
  float portalSpokes = pow(1.0 - abs(sin(atan(point.y, point.x) * 12.0 + time)), 16.0)
    * smoothstep(0.24, 0.66, globalRadius)
    * (1.0 - smoothstep(0.66, 1.0, globalRadius));

  vec3 glyphColor = palette(uHue + random * 0.35 + time * 0.015);
  vec3 signalColor = palette(uHue + 0.58 - time * 0.022 + point.y * 0.08);
  vec3 portalColor = palette(uHue + 0.84 + time * 0.018);

  vec3 color = vec3(0.003, 0.005, 0.014);
  color += glyphColor * glyph * uGlow * 0.82;
  color += glyphColor * scan * rune * uGlow * 1.35;
  color += signalColor * transmission * (0.2 + gridEdge * 0.45) * uGlow;
  color += signalColor * gridEdge * 0.11;
  color += portalColor * (portal + portalSpokes) * uGlow * 0.9;
  color += vec3(0.55, 0.78, 1.0) * portal * glyph * uGlow;

  color *= 1.0 - smoothstep(0.7, 1.65, globalRadius) * 0.35;
  color = 1.0 - exp(-color * 1.45);
  color = pow(max(color, 0.0), vec3(0.84));
  outColor = vec4(color, 1.0);
}`,ka=`#version 300 es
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
`,Ra=`#version 300 es
precision highp float;
precision highp int;

out vec4 outColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uTimeScale;
uniform float uZoom;
uniform float uFilmThickness;
uniform float uDiffraction;
uniform float uFluidWarp;
uniform float uDropletScale;
uniform float uPlasmaDensity;
uniform float uDischargeSpeed;
uniform float uSpectralContrast;
uniform float uGlow;
uniform float uHueShift;
uniform float uSeed;

const float TAU = 6.28318530718;

mat2 rotate2d(float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return mat2(c, -s, s, c);
}

float hash21(vec2 point) {
  point += fract(uSeed * 0.000001) * 17.73;
  vec3 p = fract(vec3(point.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

vec2 hash22(vec2 point) {
  float value = hash21(point);
  return vec2(value, hash21(point + value + 19.19));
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
  for (int octave = 0; octave < 6; octave++) {
    value += amplitude * noise(point);
    point = rotate2d(0.58) * point * 2.03 + vec2(1.7, -2.4);
    amplitude *= 0.49;
  }
  return value;
}

float cellularEdge(vec2 point, float time, out float cellDistance) {
  vec2 base = floor(point);
  vec2 local = fract(point);
  float nearest = 10.0;
  float secondNearest = 10.0;

  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 offset = vec2(float(x), float(y));
      vec2 random = hash22(base + offset);
      vec2 center = offset + 0.5
        + 0.34 * sin(time * vec2(0.23, 0.19) + random * TAU) - local;
      float distanceSquared = dot(center, center);
      if (distanceSquared < nearest) {
        secondNearest = nearest;
        nearest = distanceSquared;
      } else if (distanceSquared < secondNearest) {
        secondNearest = distanceSquared;
      }
    }
  }

  cellDistance = sqrt(nearest);
  return sqrt(secondNearest) - sqrt(nearest);
}

vec3 thinFilm(float thickness, float contrast) {
  vec3 wavelengths = vec3(1.0, 1.29, 1.63);
  vec3 phase = TAU * (thickness * wavelengths * uDiffraction + uHueShift * vec3(1.0, 0.83, 1.17));
  vec3 reflected = 0.5 + 0.5 * cos(phase + vec3(0.0, 0.45, 0.9));
  reflected = smoothstep(vec3(0.08), vec3(0.92), reflected);
  return pow(max(reflected, 0.0), vec3(max(contrast, 0.1)));
}

void main() {
  vec2 point = (gl_FragCoord.xy * 2.0 - uResolution.xy) / uResolution.y;
  point *= uZoom;
  float time = uTime * uTimeScale;

  vec2 drift = vec2(time * 0.055, -time * 0.041);
  vec2 warpA = vec2(
    fbm(point * 1.15 + drift),
    fbm(point * 1.15 + vec2(5.4, -3.1) - drift.yx)
  ) - 0.5;
  vec2 warpB = vec2(
    fbm(point * 2.05 + warpA * 1.7 - drift * 0.6),
    fbm(point * 2.05 - warpA.yx * 1.5 + drift * 0.45 + 8.2)
  ) - 0.5;
  vec2 fluidPoint = point + (warpA * 0.75 + warpB * 0.35) * uFluidWarp;

  float cellDistance;
  float cellGap = cellularEdge(fluidPoint * uDropletScale, time, cellDistance);
  float oilBoundary = exp(-cellGap * 38.0);
  float dropletInterior = smoothstep(0.62, 0.08, cellDistance);

  float broadFilm = fbm(fluidPoint * 1.7 - drift * 0.8);
  float fineFilm = fbm(fluidPoint * 4.6 + warpB * 2.1 + drift);
  float radialFilm = sin(length(fluidPoint + warpA * 0.3) * 8.0 - time * 0.36) * 0.5 + 0.5;
  float thickness = uFilmThickness * (
    broadFilm * 2.8
      + fineFilm * 0.85
      + radialFilm * 0.4
      + cellDistance * 1.25
  );

  vec3 diffractionColor = thinFilm(thickness, uSpectralContrast);
  vec3 shiftedFilm = thinFilm(thickness + cellGap * 2.5 + 0.11, uSpectralContrast * 0.85);
  float diffractionRings = pow(
    1.0 - abs(sin((thickness + fineFilm * 0.3) * uDiffraction * TAU)),
    7.0
  );

  float gradientField = fbm(fluidPoint * 3.2 + warpA * 2.0 - time * 0.09);
  float plasmaPhase = gradientField * uPlasmaDensity * 8.0
    + broadFilm * 5.0
    + cellGap * 7.0
    - time * uDischargeSpeed;
  float plasma = pow(1.0 - abs(sin(plasmaPhase)), 12.0);
  float boundaryPlasma = oilBoundary * pow(
    1.0 - abs(sin(thickness * 4.0 - time * uDischargeSpeed * 1.3)),
    5.0
  );
  float sparks = pow(
    1.0 - abs(sin((fluidPoint.x - fluidPoint.y) * 11.0 + warpB.x * 9.0 - time * 1.7)),
    18.0
  ) * plasma;

  vec3 color = vec3(0.004, 0.006, 0.012);
  color += diffractionColor * (0.13 + dropletInterior * 0.24);
  color += shiftedFilm * oilBoundary * 0.42;
  color += diffractionColor * diffractionRings * (0.2 + uGlow * 0.18);
  color += mix(diffractionColor, vec3(0.72, 0.88, 1.0), 0.62) * plasma * uGlow * 0.92;
  color += mix(shiftedFilm, vec3(1.0), 0.7) * boundaryPlasma * uGlow * 1.25;
  color += vec3(0.72, 0.86, 1.0) * sparks * uGlow * 1.4;

  float oilySpecular = pow(max(0.0, 1.0 - length(warpB) * 1.35), 6.0);
  color += shiftedFilm * oilySpecular * dropletInterior * 0.24;
  color *= 1.0 - smoothstep(0.65, 1.7, length(point)) * 0.34;
  color = 1.0 - exp(-color * 1.42);
  color = pow(max(color, 0.0), vec3(0.84));
  outColor = vec4(color, 1.0);
}`,ye=[...$n,...jn,...Ln,{id:"neon",name:"Neon Isoclines",description:"Electric contour bands driven by seeded radial harmonics.",fragment:Yn,resolutionUniform:"uResolution",timeUniform:"uPhase",timeMode:"phase",loopDuration:8,params:[{id:"components",label:"Components",uniform:"uComponents",type:"int",value:64,min:1,max:64,step:1,key:{inc:"q",dec:"a",step:1,shiftStep:10}},{id:"isoBands",label:"Iso Bands",uniform:"uIsoBands",type:"int",value:8,min:1,max:64,step:1,key:{inc:"w",dec:"s",step:1,shiftStep:10}},{id:"lineThickness",label:"Line Thickness",uniform:"uLineThickness",type:"float",value:.25,min:.01,max:.75,step:.01,key:{inc:"e",dec:"d",step:.02,shiftStep:.05}},{id:"noiseAmount",label:"Noise Amount",uniform:"uNoiseAmount",type:"float",value:2.5,min:0,max:5,step:.05,key:{inc:"r",dec:"f",step:.1,shiftStep:.25}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"tanh-terrain",name:"Tanh Terrain Isoclines",description:"Tanh warped contours with bubbling noise and topo glow.",fragment:Kn,resolutionUniform:"uResolution",timeUniform:"uPhase",timeMode:"phase",loopDuration:8,params:[{id:"scale",label:"Scale",uniform:"uScale",type:"float",value:2.1,min:.1,max:6,step:.05,key:{inc:"1",dec:"2",step:.1,shiftStep:.5}},{id:"octaves",label:"Octaves",uniform:"uOctaves",type:"int",value:4,min:1,max:12,step:1,key:{inc:"3",dec:"4",step:1}},{id:"lacunarity",label:"Lacunarity",uniform:"uLacunarity",type:"float",value:1.4,min:1.01,max:3,step:.05,key:{inc:"5",dec:"6",step:.05,shiftStep:.15}},{id:"gain",label:"Gain",uniform:"uGain",type:"float",value:.5,min:.01,max:.99,step:.01,key:{inc:"7",dec:"8",step:.02,shiftStep:.08}},{id:"isoBands",label:"Iso Bands",uniform:"uIsoBands",type:"int",value:16,min:1,max:96,step:1,key:{inc:"q",dec:"a",step:4,shiftStep:12}},{id:"lineThickness",label:"Line Thickness",uniform:"uLineThickness",type:"float",value:.2,min:.02,max:.75,step:.01,key:{inc:"w",dec:"s",step:.02,shiftStep:.06}},{id:"bubbleAmp",label:"Bubble Amp",uniform:"uBubbleAmp",type:"float",value:.26,min:0,max:1,step:.01,key:{inc:"e",dec:"d",step:.02,shiftStep:.08}},{id:"bubbleFreq",label:"Bubble Freq",uniform:"uBubbleFreq",type:"float",value:2,min:0,max:6,step:.05,key:{inc:"r",dec:"f",step:.25,shiftStep:.75}},{id:"bubbleDetail",label:"Bubble Detail",uniform:"uBubbleDetail",type:"float",value:1.2,min:.1,max:3,step:.05,key:{inc:"t",dec:"g",step:.1,shiftStep:.3}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"tunnel",name:"Brownian Loop Tunnel",description:"Looped tunnel with Brownian noise, fog, and hue spin.",fragment:Qn,resolutionUniform:"iResolution",timeUniform:"iTime",timeMode:"looped",loopDuration:18,loopUniform:"uLoopDuration",params:[{id:"speed",label:"Speed",uniform:"uSpeed",type:"float",value:1,min:.1,max:4,step:.05,key:{inc:"1",dec:"2",step:.1,shiftStep:.5}},{id:"twist",label:"Twist",uniform:"uTwist",type:"float",value:4,min:0,max:10,step:.05,key:{inc:"3",dec:"4",step:.1,shiftStep:.5}},{id:"noiseScale",label:"Noise Scale",uniform:"uNoiseScale",type:"float",value:1.9,min:.1,max:4,step:.05,key:{inc:"5",dec:"6",step:.1,shiftStep:.5}},{id:"noiseAmp",label:"Noise Amp",uniform:"uNoiseAmp",type:"float",value:.5,min:0,max:2,step:.05,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"colorCycle",label:"Color Cycle",uniform:"uColorCycle",type:"float",value:1,min:0,max:4,step:.05,key:{inc:"q",dec:"a",step:.1,shiftStep:.5}},{id:"fogDensity",label:"Fog Density",uniform:"uFogDensity",type:"float",value:2,min:.1,max:6,step:.05,key:{inc:"w",dec:"s",step:.1,shiftStep:.5}},{id:"baseRed",label:"Base Red",uniform:"uBaseColor",type:"float",value:.2,min:0,max:1,step:.01,key:{inc:"e",dec:"d",step:.05},component:0},{id:"baseGreen",label:"Base Green",uniform:"uBaseColor",type:"float",value:.5,min:0,max:1,step:.01,key:{inc:"r",dec:"f",step:.05},component:1},{id:"baseBlue",label:"Base Blue",uniform:"uBaseColor",type:"float",value:.9,min:0,max:1,step:.01,key:{inc:"t",dec:"g",step:.05},component:2}]},{id:"prismatic-fold",name:"Prismatic Fold Raymarch",description:"Rotating folded planes with prismatic glow and controllable depth.",fragment:oa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"iterations",label:"Iterations",uniform:"uIterations",type:"int",value:8,min:1,max:24,step:1,key:{inc:"1",dec:"2",step:1,shiftStep:4}},{id:"rotateSpeed",label:"Rotate Speed",uniform:"uRotateSpeed",type:"float",value:.2,min:-1.5,max:1.5,step:.01,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"foldOffset",label:"Fold Offset",uniform:"uFoldOffset",type:"float",value:.5,min:.1,max:1,step:.01,key:{inc:"5",dec:"6",step:.02,shiftStep:.08}},{id:"stepScale",label:"Step Scale",uniform:"uStepScale",type:"float",value:5,min:1.5,max:10,step:.1,key:{inc:"7",dec:"8",step:.2,shiftStep:.6}},{id:"glow",label:"Glow",uniform:"uGlow",type:"float",value:1,min:.2,max:3,step:.05,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"cameraDistance",label:"Camera Distance",uniform:"uCameraDistance",type:"float",value:50,min:10,max:120,step:1,key:{inc:"w",dec:"s",step:1,shiftStep:5}},{id:"cameraSpin",label:"Camera Spin",uniform:"uCameraSpin",type:"float",value:1,min:-3,max:3,step:.05,key:{inc:"e",dec:"d",step:.1,shiftStep:.4}},{id:"colorMix",label:"Color Mix",uniform:"uColorMix",type:"float",value:.35,min:0,max:1,step:.01,key:{inc:"r",dec:"f",step:.02,shiftStep:.08}},{id:"alphaGain",label:"Alpha Gain",uniform:"uAlphaGain",type:"float",value:1,min:.3,max:2,step:.05,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"primRed",label:"Primary Red",uniform:"uColorPrimary",type:"float",value:.2,min:0,max:1,step:.01,key:{inc:"y",dec:"h",step:.05},component:0},{id:"primGreen",label:"Primary Green",uniform:"uColorPrimary",type:"float",value:.7,min:0,max:1,step:.01,key:{inc:"u",dec:"j",step:.05},component:1},{id:"primBlue",label:"Primary Blue",uniform:"uColorPrimary",type:"float",value:.9,min:0,max:1,step:.01,key:{inc:"i",dec:"k",step:.05},component:2},{id:"secRed",label:"Secondary Red",uniform:"uColorSecondary",type:"float",value:1,min:0,max:1,step:.01,key:{inc:"o",dec:"l",step:.05},component:0},{id:"secGreen",label:"Secondary Green",uniform:"uColorSecondary",type:"float",value:0,min:0,max:1,step:.01,key:{inc:"p",dec:";",step:.05},component:1},{id:"secBlue",label:"Secondary Blue",uniform:"uColorSecondary",type:"float",value:1,min:0,max:1,step:.01,key:{inc:"[",dec:"]",step:.05},component:2}]},{id:"koch",name:"Koch Snowflake",description:"Iterative snowflake edges with neon glow mixing.",fragment:Jn,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"iterations",label:"Iterations",uniform:"uIterations",type:"int",value:4,min:1,max:8,step:1,key:{inc:"1",dec:"2",step:1}},{id:"scale",label:"Scale",uniform:"uScale",type:"float",value:.8,min:.1,max:2,step:.05,key:{inc:"3",dec:"4",step:.1,shiftStep:.5}},{id:"rotation",label:"Rotation",uniform:"uRotation",type:"float",value:.2,min:-3,max:3,step:.05,key:{inc:"5",dec:"6",step:.1,shiftStep:.5}},{id:"glowIntensity",label:"Glow",uniform:"uGlowIntensity",type:"float",value:2,min:0,max:5,step:.05,key:{inc:"7",dec:"8",step:.1,shiftStep:.5}},{id:"primRed",label:"Primary Red",uniform:"uColorPrimary",type:"float",value:.2,min:0,max:1,step:.01,key:{inc:"q",dec:"a",step:.05},component:0},{id:"primGreen",label:"Primary Green",uniform:"uColorPrimary",type:"float",value:.6,min:0,max:1,step:.01,key:{inc:"w",dec:"s",step:.05},component:1},{id:"primBlue",label:"Primary Blue",uniform:"uColorPrimary",type:"float",value:1,min:0,max:1,step:.01,key:{inc:"e",dec:"d",step:.05},component:2},{id:"secRed",label:"Secondary Red",uniform:"uColorSecondary",type:"float",value:1,min:0,max:1,step:.01,key:{inc:"r",dec:"f",step:.05},component:0},{id:"secGreen",label:"Secondary Green",uniform:"uColorSecondary",type:"float",value:.3,min:0,max:1,step:.01,key:{inc:"t",dec:"g",step:.05},component:1},{id:"secBlue",label:"Secondary Blue",uniform:"uColorSecondary",type:"float",value:.6,min:0,max:1,step:.01,key:{inc:"y",dec:"h",step:.05},component:2}]},{id:"quasi",name:"Quasi Snowflake",description:"Quasicrystal warp with a drifting snowflake outline.",fragment:ea,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"iterations",label:"Iterations",uniform:"uIterations",type:"int",value:6,min:1,max:8,step:1,key:{inc:"1",dec:"2",step:1}},{id:"scale",label:"Scale",uniform:"uScale",type:"float",value:1.1,min:.1,max:3,step:.05,key:{inc:"3",dec:"4",step:.1,shiftStep:.5}},{id:"rotation",label:"Rotation",uniform:"uRotation",type:"float",value:0,min:-3,max:3,step:.05,key:{inc:"5",dec:"6",step:.1,shiftStep:.5}},{id:"glowIntensity",label:"Glow",uniform:"uGlowIntensity",type:"float",value:.9,min:0,max:3,step:.05,key:{inc:"7",dec:"8",step:.1,shiftStep:.5}},{id:"primRed",label:"Primary Red",uniform:"uColorPrimary",type:"float",value:.2,min:0,max:1,step:.01,key:{inc:"q",dec:"a",step:.05},component:0},{id:"primGreen",label:"Primary Green",uniform:"uColorPrimary",type:"float",value:.8,min:0,max:1,step:.01,key:{inc:"w",dec:"s",step:.05},component:1},{id:"primBlue",label:"Primary Blue",uniform:"uColorPrimary",type:"float",value:1,min:0,max:1,step:.01,key:{inc:"e",dec:"d",step:.05},component:2},{id:"secRed",label:"Secondary Red",uniform:"uColorSecondary",type:"float",value:.02,min:0,max:1,step:.01,key:{inc:"r",dec:"f",step:.02},component:0},{id:"secGreen",label:"Secondary Green",uniform:"uColorSecondary",type:"float",value:.03,min:0,max:1,step:.01,key:{inc:"t",dec:"g",step:.02},component:1},{id:"secBlue",label:"Secondary Blue",uniform:"uColorSecondary",type:"float",value:.05,min:0,max:1,step:.01,key:{inc:"y",dec:"h",step:.02},component:2}]},{id:"watercolor-drips",name:"Watercolor Drips",description:"Textured paper painted with wobbly closed-loop watercolor strokes built from vibrating harmonic curves.",fragment:ba,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:4,step:.02},{id:"loopCount",label:"Loop Count",uniform:"uLoopCount",type:"int",value:12,min:1,max:24,step:1},{id:"cycleMin",label:"Cycle Min",uniform:"uCycleMin",type:"float",value:14,min:2,max:40,step:.25},{id:"cycleMax",label:"Cycle Max",uniform:"uCycleMax",type:"float",value:26,min:4,max:60,step:.25},{id:"radiusMin",label:"Radius Min",uniform:"uRadiusMin",type:"float",value:.06,min:.01,max:.4,step:.005},{id:"radiusMax",label:"Radius Max",uniform:"uRadiusMax",type:"float",value:.18,min:.02,max:.6,step:.005},{id:"centerDrift",label:"Center Drift",uniform:"uCenterDrift",type:"float",value:.03,min:0,max:.25,step:.005},{id:"centerDriftSpeed",label:"Center Drift Speed",uniform:"uCenterDriftSpeed",type:"float",value:.4,min:0,max:4,step:.05},{id:"harmonicCount",label:"Harmonic Count",uniform:"uHarmonicCount",type:"int",value:6,min:0,max:8,step:1},{id:"wobbleAmount",label:"Wobble Amount",uniform:"uWobbleAmount",type:"float",value:.22,min:0,max:.8,step:.01},{id:"wobbleFalloff",label:"Wobble Falloff",uniform:"uWobbleFalloff",type:"float",value:1.1,min:.1,max:3,step:.05},{id:"morphSpeed",label:"Morph Speed",uniform:"uMorphSpeed",type:"float",value:.5,min:-4,max:4,step:.05},{id:"vibrationAmount",label:"Vibration Amount",uniform:"uVibrationAmount",type:"float",value:.035,min:0,max:.3,step:.005},{id:"vibrationFreq",label:"Vibration Freq",uniform:"uVibrationFreq",type:"int",value:14,min:1,max:48,step:1},{id:"vibrationSpeed",label:"Vibration Speed",uniform:"uVibrationSpeed",type:"float",value:1.6,min:-8,max:8,step:.05},{id:"strokeWidthMin",label:"Stroke Width Min",uniform:"uStrokeWidthMin",type:"float",value:.08,min:.01,max:.8,step:.01},{id:"strokeWidthMax",label:"Stroke Width Max",uniform:"uStrokeWidthMax",type:"float",value:.22,min:.02,max:1.2,step:.01},{id:"widthMod",label:"Width Modulation",uniform:"uWidthMod",type:"float",value:.4,min:0,max:1,step:.02},{id:"inkTexture",label:"Ink Texture",uniform:"uInkTexture",type:"float",value:.55,min:0,max:1,step:.02},{id:"drawSoftness",label:"Draw Softness",uniform:"uDrawSoftness",type:"float",value:.16,min:.02,max:.55,step:.01},{id:"bleedStrength",label:"Bleed Strength",uniform:"uBleedStrength",type:"float",value:1.1,min:0,max:3,step:.02},{id:"bleedSpread",label:"Bleed Spread",uniform:"uBleedSpread",type:"float",value:3.2,min:.5,max:8,step:.1},{id:"soakStrength",label:"Soak Strength",uniform:"uSoakStrength",type:"float",value:.5,min:0,max:2,step:.02},{id:"dryMix",label:"Dry Mix",uniform:"uDryMix",type:"float",value:1.1,min:0,max:3,step:.02},{id:"wetMix",label:"Wet Mix",uniform:"uWetMix",type:"float",value:1.4,min:0,max:3,step:.02},{id:"absorbStrength",label:"Absorb Strength",uniform:"uAbsorbStrength",type:"float",value:1.5,min:0,max:3,step:.02},{id:"hueShift",label:"Hue Shift",uniform:"uHueShift",type:"float",value:0,min:-1,max:1,step:.01},{id:"saturationBoost",label:"Saturation Boost",uniform:"uSaturationBoost",type:"float",value:0,min:-1,max:1,step:.01},{id:"valueBoost",label:"Value Boost",uniform:"uValueBoost",type:"float",value:0,min:-1,max:1,step:.01},{id:"pastelMix",label:"Pastel Mix",uniform:"uPastelMix",type:"float",value:.14,min:0,max:1,step:.01},{id:"paperGrainScale",label:"Paper Grain Scale",uniform:"uPaperGrainScale",type:"float",value:1,min:.05,max:4,step:.05},{id:"paperGrainAmount",label:"Paper Grain Amount",uniform:"uPaperGrainAmount",type:"float",value:.08,min:0,max:.5,step:.005},{id:"paperPulpAmount",label:"Paper Pulp Amount",uniform:"uPaperPulpAmount",type:"float",value:.05,min:0,max:.4,step:.005},{id:"paperRingDensity",label:"Paper Ring Density",uniform:"uPaperRingDensity",type:"float",value:22,min:2,max:80,step:.5},{id:"paperRingWobble",label:"Paper Ring Wobble",uniform:"uPaperRingWobble",type:"float",value:.12,min:0,max:.6,step:.01},{id:"paperRingAmount",label:"Paper Ring Amount",uniform:"uPaperRingAmount",type:"float",value:1,min:0,max:3,step:.02},{id:"paperFleckAmount",label:"Paper Fleck Amount",uniform:"uPaperFleckAmount",type:"float",value:.018,min:0,max:.25,step:.002},{id:"paperBlotchAmount",label:"Paper Blotch Amount",uniform:"uPaperBlotchAmount",type:"float",value:.06,min:0,max:.4,step:.005},{id:"vignetteStrength",label:"Vignette Strength",uniform:"uVignetteStrength",type:"float",value:.07,min:0,max:1,step:.01}]},{id:"tileable-water-plus",name:"Tileable Water Plus",description:"Tileable water ripples with tunable speed, scale, and tint.",fragment:sa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:.5,min:0,max:2,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"tileScale",label:"Tile Scale",uniform:"uTileScale",type:"float",value:1,min:.5,max:3,step:.05,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"intensity",label:"Intensity",uniform:"uIntensity",type:"float",value:1,min:.2,max:2.5,step:.05,key:{inc:"5",dec:"6",step:.05,shiftStep:.2}},{id:"contrast",label:"Contrast",uniform:"uContrast",type:"float",value:1.2,min:.3,max:2.5,step:.05,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"waveShift",label:"Wave Shift",uniform:"uWaveShift",type:"float",value:0,min:-3,max:3,step:.05,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"tintRed",label:"Tint Red",uniform:"uTint",type:"float",value:0,min:0,max:1,step:.01,key:{inc:"w",dec:"s",step:.02},component:0},{id:"tintGreen",label:"Tint Green",uniform:"uTint",type:"float",value:.35,min:0,max:1,step:.01,key:{inc:"e",dec:"d",step:.02},component:1},{id:"tintBlue",label:"Tint Blue",uniform:"uTint",type:"float",value:.5,min:0,max:1,step:.01,key:{inc:"r",dec:"f",step:.02},component:2},{id:"swirlStrength",label:"Swirl Strength",uniform:"uSwirlStrength",type:"float",value:1.2,min:-6,max:6,step:.05,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"swirlGridScale",label:"Swirl Grid Scale",uniform:"uSwirlGridScale",type:"float",value:3,min:.5,max:12,step:.1,key:{inc:"y",dec:"h",step:.1,shiftStep:.5}},{id:"swirlRadius",label:"Swirl Radius",uniform:"uSwirlRadius",type:"float",value:.55,min:.05,max:1.5,step:.01},{id:"swirlWobble",label:"Swirl Wobble",uniform:"uSwirlWobble",type:"float",value:.3,min:0,max:1.5,step:.02},{id:"swirlWobbleSpeed",label:"Swirl Wobble Speed",uniform:"uSwirlWobbleSpeed",type:"float",value:.6,min:0,max:4,step:.02},{id:"swirlSpin",label:"Swirl Spin",uniform:"uSwirlSpin",type:"float",value:.5,min:-4,max:4,step:.02},{id:"swirlDesync",label:"Swirl Desync",uniform:"uSwirlDesync",type:"float",value:1,min:0,max:3,step:.05},{id:"swirlPulse",label:"Swirl Pulse",uniform:"uSwirlPulse",type:"float",value:.35,min:0,max:1,step:.02},{id:"swirlColorTwist",label:"Swirl Color Twist",uniform:"uSwirlColorTwist",type:"float",value:.4,min:-2,max:2,step:.02},{id:"rainbowStrength",label:"Rainbow Strength",uniform:"uRainbowStrength",type:"float",value:.45,min:0,max:1,step:.02},{id:"rainbowScale",label:"Rainbow Scale",uniform:"uRainbowScale",type:"float",value:1.4,min:.1,max:6,step:.05},{id:"rainbowSpeed",label:"Rainbow Speed",uniform:"uRainbowSpeed",type:"float",value:.5,min:-4,max:4,step:.05},{id:"rainbowContrast",label:"Rainbow Contrast",uniform:"uRainbowContrast",type:"float",value:1.2,min:.1,max:4,step:.05}]},{id:"seascape",name:"Seascape Plus",description:"Raymarched ocean with tunable swell and camera drift.",fragment:ia,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:.3,min:0,max:1.5,step:.01,key:{inc:"1",dec:"2",step:.02,shiftStep:.1}},{id:"seaHeight",label:"Sea Height",uniform:"uSeaHeight",type:"float",value:.6,min:.1,max:1.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"seaChoppy",label:"Sea Choppy",uniform:"uSeaChoppy",type:"float",value:4,min:1,max:7,step:.1,key:{inc:"5",dec:"6",step:.1,shiftStep:.4}},{id:"seaFreq",label:"Sea Freq",uniform:"uSeaFreq",type:"float",value:.16,min:.05,max:.4,step:.005,key:{inc:"7",dec:"8",step:.01,shiftStep:.04}},{id:"seaSpeed",label:"Sea Speed",uniform:"uSeaSpeed",type:"float",value:.8,min:0,max:2,step:.05,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"camHeight",label:"Cam Height",uniform:"uCamHeight",type:"float",value:3.5,min:1,max:8,step:.1,key:{inc:"w",dec:"s",step:.1,shiftStep:.5}},{id:"camDistance",label:"Cam Distance",uniform:"uCamDistance",type:"float",value:5,min:1,max:10,step:.1,key:{inc:"e",dec:"d",step:.1,shiftStep:.5}},{id:"camYaw",label:"Cam Yaw",uniform:"uCamYaw",type:"float",value:0,min:-1,max:1,step:.02,key:{inc:"r",dec:"f",step:.02,shiftStep:.08}},{id:"camPitch",label:"Cam Pitch",uniform:"uCamPitch",type:"float",value:0,min:-.5,max:.5,step:.02,key:{inc:"t",dec:"g",step:.02,shiftStep:.08}},{id:"skyBoost",label:"Sky Boost",uniform:"uSkyBoost",type:"float",value:1.1,min:.6,max:1.6,step:.02,key:{inc:"y",dec:"h",step:.02,shiftStep:.08}},{id:"waterBrightness",label:"Water Bright",uniform:"uWaterBrightness",type:"float",value:.6,min:.2,max:1.2,step:.02,key:{inc:"u",dec:"j",step:.02,shiftStep:.08}},{id:"waterRed",label:"Water Red",uniform:"uWaterTint",type:"float",value:0,min:0,max:1,step:.01,key:{inc:"i",dec:"k",step:.02},component:0},{id:"waterGreen",label:"Water Green",uniform:"uWaterTint",type:"float",value:.09,min:0,max:1,step:.01,key:{inc:"o",dec:"l",step:.02},component:1},{id:"waterBlue",label:"Water Blue",uniform:"uWaterTint",type:"float",value:.18,min:0,max:1,step:.01,key:{inc:"p",dec:";",step:.02},component:2}]},{id:"acidscape",name:"Acidscape",description:"A raymarched ocean skinned with flowing oil diffraction, spectral wave crests, and racing plasma veins.",fragment:la,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:.3,min:0,max:1.5,step:.01,key:{inc:"1",dec:"2",step:.02,shiftStep:.1}},{id:"seaHeight",label:"Sea Height",uniform:"uSeaHeight",type:"float",value:.6,min:.1,max:1.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"seaChoppy",label:"Sea Choppy",uniform:"uSeaChoppy",type:"float",value:4,min:1,max:7,step:.1,key:{inc:"5",dec:"6",step:.1,shiftStep:.4}},{id:"seaFreq",label:"Sea Frequency",uniform:"uSeaFreq",type:"float",value:.16,min:.05,max:.4,step:.005,key:{inc:"7",dec:"8",step:.01,shiftStep:.04}},{id:"seaSpeed",label:"Sea Speed",uniform:"uSeaSpeed",type:"float",value:.8,min:0,max:2,step:.05,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"camHeight",label:"Camera Height",uniform:"uCamHeight",type:"float",value:3.5,min:1,max:8,step:.1,key:{inc:"w",dec:"s",step:.1,shiftStep:.5}},{id:"camDistance",label:"Camera Distance",uniform:"uCamDistance",type:"float",value:5,min:1,max:10,step:.1,key:{inc:"e",dec:"d",step:.1,shiftStep:.5}},{id:"camYaw",label:"Camera Yaw",uniform:"uCamYaw",type:"float",value:0,min:-1,max:1,step:.02,key:{inc:"r",dec:"f",step:.02,shiftStep:.08}},{id:"camPitch",label:"Camera Pitch",uniform:"uCamPitch",type:"float",value:0,min:-.5,max:.5,step:.02,key:{inc:"t",dec:"g",step:.02,shiftStep:.08}},{id:"skyBoost",label:"Sky Boost",uniform:"uSkyBoost",type:"float",value:1,min:.4,max:1.8,step:.02,key:{inc:"y",dec:"h",step:.02,shiftStep:.08}},{id:"waterBrightness",label:"Film Brightness",uniform:"uWaterBrightness",type:"float",value:.75,min:.1,max:1.8,step:.02,key:{inc:"u",dec:"j",step:.03,shiftStep:.1}},{id:"filmThickness",label:"Film Thickness",uniform:"uFilmThickness",type:"float",value:1,min:.15,max:3.5,step:.02,key:{inc:"i",dec:"k",step:.05,shiftStep:.2}},{id:"diffraction",label:"Diffraction Bands",uniform:"uDiffraction",type:"float",value:1.35,min:.2,max:5,step:.03,key:{inc:"o",dec:"l",step:.08,shiftStep:.3}},{id:"oilScale",label:"Oil Scale",uniform:"uOilScale",type:"float",value:.35,min:.05,max:1.5,step:.01,key:{inc:"p",dec:";",step:.03,shiftStep:.1}},{id:"oilWarp",label:"Oil Warp",uniform:"uOilWarp",type:"float",value:1,min:0,max:3,step:.02},{id:"plasmaDensity",label:"Plasma Density",uniform:"uPlasmaDensity",type:"float",value:1,min:.2,max:4,step:.03},{id:"dischargeSpeed",label:"Discharge Speed",uniform:"uDischargeSpeed",type:"float",value:1,min:-4,max:4,step:.03},{id:"spectralContrast",label:"Spectral Contrast",uniform:"uSpectralContrast",type:"float",value:1.1,min:.2,max:3,step:.02},{id:"plasmaGlow",label:"Plasma Glow",uniform:"uPlasmaGlow",type:"float",value:1.2,min:.2,max:3,step:.02},{id:"acidSky",label:"Acid Sky",uniform:"uAcidSky",type:"float",value:.35,min:0,max:1,step:.01},{id:"hueShift",label:"Spectral Shift",uniform:"uHueShift",type:"float",value:0,min:-1,max:1,step:.01},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"reverie-seascape",name:"Reverie Seascape",description:"Fractal Reverie's drifting color fields flow over a raymarched ocean beneath a reflected Plasma Oil Diffraction sky.",fragment:ra,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:.3,min:0,max:1.5,step:.01,key:{inc:"1",dec:"2",step:.02,shiftStep:.1}},{id:"seaHeight",label:"Sea Height",uniform:"uSeaHeight",type:"float",value:.6,min:.1,max:1.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"seaChoppy",label:"Sea Choppy",uniform:"uSeaChoppy",type:"float",value:4,min:1,max:7,step:.1,key:{inc:"5",dec:"6",step:.1,shiftStep:.4}},{id:"seaFreq",label:"Sea Frequency",uniform:"uSeaFreq",type:"float",value:.16,min:.05,max:.4,step:.005,key:{inc:"7",dec:"8",step:.01,shiftStep:.04}},{id:"seaSpeed",label:"Sea Speed",uniform:"uSeaSpeed",type:"float",value:.8,min:0,max:2,step:.05,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"camHeight",label:"Camera Height",uniform:"uCamHeight",type:"float",value:3.5,min:1,max:8,step:.1,key:{inc:"w",dec:"s",step:.1,shiftStep:.5}},{id:"camDistance",label:"Camera Travel",uniform:"uCamDistance",type:"float",value:1.2,min:0,max:10,step:.1,key:{inc:"e",dec:"d",step:.1,shiftStep:.5}},{id:"camYaw",label:"Camera Yaw",uniform:"uCamYaw",type:"float",value:0,min:-3.14,max:3.14,step:.02,key:{inc:"r",dec:"f",step:.02,shiftStep:.08}},{id:"camPitch",label:"Camera Pitch",uniform:"uCamPitch",type:"float",value:.08,min:-.5,max:.5,step:.02,key:{inc:"t",dec:"g",step:.02,shiftStep:.08}},{id:"waterScale",label:"Water Fractal Scale",uniform:"uWaterScale",type:"float",value:.16,min:.02,max:.8,step:.005,key:{inc:"y",dec:"h",step:.01,shiftStep:.05}},{id:"waterSpeed",label:"Water Reverie Speed",uniform:"uWaterSpeed",type:"float",value:.16,min:0,max:3,step:.01},{id:"fractalIters",label:"Water Fractal Iters",uniform:"uFractalIters",type:"int",value:2,min:1,max:5,step:1},{id:"foldScale",label:"Water Fold Scale",uniform:"uFoldScale",type:"float",value:1.18,min:1,max:4,step:.01},{id:"foldOffset",label:"Water Fold Offset",uniform:"uFoldOffset",type:"float",value:.42,min:0,max:3,step:.01},{id:"rotSpeed",label:"Water Warp Speed",uniform:"uRotSpeed",type:"float",value:.03,min:0,max:3,step:.01},{id:"detailLevel",label:"Water Detail",uniform:"uDetailLevel",type:"float",value:1,min:.2,max:5,step:.1},{id:"smoothBlend",label:"Water Smooth Blend",uniform:"uSmoothBlend",type:"float",value:.9,min:0,max:1,step:.01},{id:"waterBrightness",label:"Water Brightness",uniform:"uWaterBrightness",type:"float",value:1.8,min:.1,max:4,step:.05,key:{inc:"u",dec:"j",step:.05,shiftStep:.2}},{id:"saturation",label:"Water Saturation",uniform:"uSaturation",type:"float",value:2,min:0,max:3,step:.01},{id:"waterContrast",label:"Water Contrast",uniform:"uWaterContrast",type:"float",value:1.1,min:.5,max:3,step:.01},{id:"waterGlow",label:"Water Glow",uniform:"uWaterGlow",type:"float",value:4.5,min:0,max:8,step:.1},{id:"waterHue",label:"Water Hue",uniform:"uWaterHue",type:"float",value:0,min:-1,max:1,step:.01},{id:"hueSpeed",label:"Water Hue Drift",uniform:"uHueSpeed",type:"float",value:.05,min:0,max:1,step:.005},{id:"reflection",label:"Sky Reflection",uniform:"uReflection",type:"float",value:.45,min:0,max:1,step:.01},{id:"skyScale",label:"Sky Oil Scale",uniform:"uSkyScale",type:"float",value:1,min:.25,max:3,step:.02},{id:"skySpeed",label:"Sky Flow Speed",uniform:"uSkySpeed",type:"float",value:1,min:0,max:3,step:.02},{id:"skyBoost",label:"Sky Brightness",uniform:"uSkyBoost",type:"float",value:1,min:0,max:1.8,step:.02,key:{inc:"i",dec:"k",step:.05,shiftStep:.2}},{id:"filmThickness",label:"Sky Film Thickness",uniform:"uFilmThickness",type:"float",value:1,min:.15,max:3.5,step:.02},{id:"diffraction",label:"Sky Diffraction Bands",uniform:"uDiffraction",type:"float",value:1.35,min:.2,max:5,step:.03,key:{inc:"o",dec:"l",step:.08,shiftStep:.3}},{id:"fluidWarp",label:"Sky Fluid Warp",uniform:"uFluidWarp",type:"float",value:1,min:0,max:3,step:.02},{id:"dropletScale",label:"Sky Droplet Scale",uniform:"uDropletScale",type:"float",value:3.8,min:1,max:10,step:.1},{id:"plasmaDensity",label:"Sky Plasma Density",uniform:"uPlasmaDensity",type:"float",value:1,min:.2,max:4,step:.03},{id:"dischargeSpeed",label:"Sky Discharge Speed",uniform:"uDischargeSpeed",type:"float",value:1,min:-4,max:4,step:.03},{id:"spectralContrast",label:"Sky Spectral Contrast",uniform:"uSpectralContrast",type:"float",value:1.15,min:.2,max:3,step:.02},{id:"plasmaGlow",label:"Sky Plasma Glow",uniform:"uPlasmaGlow",type:"float",value:1.2,min:0,max:3,step:.02},{id:"skyHue",label:"Sky Spectral Shift",uniform:"uSkyHue",type:"float",value:0,min:-1,max:1,step:.01,key:{inc:"p",dec:";",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"sunset-plus",name:"Sunset Plus",description:"Volumetric sunset clouds with tunable turbulence and hue drift.",fragment:ua,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:2,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"turbulence",label:"Turbulence",uniform:"uTurbulence",type:"float",value:1,min:0,max:2.5,step:.05,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"cloudHeight",label:"Cloud Height",uniform:"uCloudHeight",type:"float",value:.3,min:.05,max:1,step:.01,key:{inc:"5",dec:"6",step:.02,shiftStep:.08}},{id:"stepBase",label:"Step Base",uniform:"uStepBase",type:"float",value:.005,min:.001,max:.02,step:.001,key:{inc:"7",dec:"8",step:.001,shiftStep:.004}},{id:"stepScale",label:"Step Scale",uniform:"uStepScale",type:"float",value:4,min:2,max:10,step:.2,key:{inc:"q",dec:"a",step:.2,shiftStep:.8}},{id:"hueShift",label:"Hue Shift",uniform:"uHueShift",type:"float",value:0,min:-3,max:3,step:.05,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"hueSpeed",label:"Hue Speed",uniform:"uHueSpeed",type:"float",value:.4,min:-2,max:2,step:.05,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"intensity",label:"Intensity",uniform:"uIntensity",type:"float",value:1,min:.4,max:2.5,step:.05,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}}]},{id:"sunset-orbit",name:"Sunset Orbit",description:"Volumetric sunset with horizon wrapped around an animated periodic orbit.",fragment:ca,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:2,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"turbulence",label:"Turbulence",uniform:"uTurbulence",type:"float",value:1,min:0,max:2.5,step:.05,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"cloudHeight",label:"Cloud Height",uniform:"uCloudHeight",type:"float",value:.3,min:.05,max:1,step:.01,key:{inc:"5",dec:"6",step:.02,shiftStep:.08}},{id:"stepBase",label:"Step Base",uniform:"uStepBase",type:"float",value:.005,min:.001,max:.02,step:.001,key:{inc:"7",dec:"8",step:.001,shiftStep:.004}},{id:"stepScale",label:"Step Scale",uniform:"uStepScale",type:"float",value:4,min:2,max:10,step:.2,key:{inc:"q",dec:"a",step:.2,shiftStep:.8}},{id:"hueShift",label:"Hue Shift",uniform:"uHueShift",type:"float",value:0,min:-3,max:3,step:.05,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"hueSpeed",label:"Hue Speed",uniform:"uHueSpeed",type:"float",value:.4,min:-2,max:2,step:.05,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"intensity",label:"Intensity",uniform:"uIntensity",type:"float",value:1,min:.4,max:2.5,step:.05,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"warpAmp",label:"Warp Amplitude",uniform:"uWarpAmp",type:"float",value:.4,min:0,max:2,step:.02,key:{inc:"t",dec:"g",step:.02,shiftStep:.1}},{id:"warpFreq",label:"Warp Frequency",uniform:"uWarpFreq",type:"float",value:1.5,min:.1,max:8,step:.1,key:{inc:"y",dec:"h",step:.1,shiftStep:.5}},{id:"warpSpeed",label:"Warp Speed",uniform:"uWarpSpeed",type:"float",value:.5,min:0,max:3,step:.05,key:{inc:"u",dec:"j",step:.05,shiftStep:.2}},{id:"warpHarmonics",label:"Warp Harmonics",uniform:"uWarpHarmonics",type:"float",value:3,min:1,max:5,step:1,key:{inc:"i",dec:"k",step:1}},{id:"orbitRadius",label:"Orbit Radius",uniform:"uOrbitRadius",type:"float",value:.3,min:0,max:2,step:.02,key:{inc:"o",dec:"l",step:.02,shiftStep:.1}},{id:"orbitSpeed",label:"Orbit Speed",uniform:"uOrbitSpeed",type:"float",value:.3,min:0,max:3,step:.05,key:{inc:"p",dec:";",step:.05,shiftStep:.2}},{id:"orbitEcc",label:"Orbit Eccentricity",uniform:"uOrbitEcc",type:"float",value:.6,min:0,max:2,step:.05},{id:"tiltAngle",label:"Tilt Angle",uniform:"uTiltAngle",type:"float",value:0,min:-1.57,max:1.57,step:.02},{id:"cloudDensity",label:"Cloud Density",uniform:"uCloudDensity",type:"float",value:1,min:.1,max:3,step:.05},{id:"fogFalloff",label:"Fog Falloff",uniform:"uFogFalloff",type:"float",value:.01,min:0,max:.1,step:.002},{id:"colorSep",label:"Color Separation",uniform:"uColorSep",type:"float",value:.15,min:0,max:1,step:.01}]},{id:"diff-chromatic",name:"Chromatic Flow",description:"Two-channel diffusion with hue-as-angle and drifting color pulses.",fragment:ta,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",stateful:!0,bufferSize:384,params:[{id:"selfWeight",label:"Self Weight",uniform:"uSelfWeight",type:"float",value:.6,min:0,max:2,step:.01,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"neighborWeight",label:"Neighbor Weight",uniform:"uNeighborWeight",type:"float",value:1,min:.05,max:2,step:.01,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"decay",label:"Decay",uniform:"uDecay",type:"float",value:.998,min:.9,max:.9999,step:5e-4,key:{inc:"5",dec:"6",step:.001,shiftStep:.005}},{id:"rotate",label:"Rotate",uniform:"uRotate",type:"float",value:.02,min:-.2,max:.2,step:.005,key:{inc:"7",dec:"8",step:.01,shiftStep:.03}},{id:"injectAmp",label:"Inject Amp",uniform:"uInjectAmp",type:"float",value:.35,min:0,max:2,step:.02,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"injectRadius",label:"Inject Radius",uniform:"uInjectRadius",type:"float",value:.06,min:.01,max:.25,step:.005,key:{inc:"w",dec:"s",step:.01,shiftStep:.03}},{id:"valueGain",label:"Value Gain",uniform:"uValueGain",type:"float",value:2.2,min:.2,max:6,step:.05,key:{inc:"e",dec:"d",step:.1,shiftStep:.3}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"zippy-zaps",name:"Zippy Zaps Plus",description:"Tanh-warped chromatic flow with twistable energy and glow.",fragment:fa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:.2,min:.05,max:.5,step:.005,key:{inc:"1",dec:"2",step:.01,shiftStep:.03}},{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:.1,max:3,step:.05,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"twist",label:"Twist",uniform:"uTwist",type:"float",value:1,min:.2,max:2,step:.05,key:{inc:"5",dec:"6",step:.05,shiftStep:.2}},{id:"warp",label:"Warp",uniform:"uWarp",type:"float",value:1,min:0,max:2,step:.05,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"pulse",label:"Pulse",uniform:"uPulse",type:"float",value:1,min:0,max:2.5,step:.05,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"iterLimit",label:"Iter Limit",uniform:"uIterLimit",type:"float",value:19,min:4,max:19,step:1,key:{inc:"w",dec:"s",step:1,shiftStep:3}},{id:"glow",label:"Glow",uniform:"uGlow",type:"float",value:1,min:.4,max:2,step:.05,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"colorShift",label:"Color Shift",uniform:"uColorShift",type:"float",value:0,min:0,max:6.283,step:.05,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"offsetX",label:"Offset X",uniform:"uOffsetX",type:"float",value:0,min:-.5,max:.5,step:.01,key:{inc:"t",dec:"g",step:.02,shiftStep:.08}},{id:"offsetY",label:"Offset Y",uniform:"uOffsetY",type:"float",value:0,min:-.5,max:.5,step:.01,key:{inc:"y",dec:"h",step:.02,shiftStep:.08}}]},{id:"plasma-menagerie",name:"Plasma Menagerie",description:"A charged kaleidoscope where luminous amoeba-glyphs orbit, blink, and trail electric tendrils through living plasma.",fragment:Sa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"plasmaScale",label:"Plasma Scale",uniform:"uPlasmaScale",type:"float",value:5.5,min:1,max:14,step:.1,key:{inc:"5",dec:"6",step:.2,shiftStep:.8}},{id:"warp",label:"Warp",uniform:"uWarp",type:"float",value:.85,min:0,max:2.5,step:.02,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"fold",label:"Fold Symmetry",uniform:"uFold",type:"int",value:7,min:1,max:16,step:1,key:{inc:"q",dec:"a",step:1,shiftStep:3}},{id:"morph",label:"Creature Morph",uniform:"uMorph",type:"float",value:1,min:0,max:2.5,step:.02,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"shapeCount",label:"Creature Count",uniform:"uShapeCount",type:"int",value:6,min:1,max:8,step:1,key:{inc:"e",dec:"d",step:1,shiftStep:2}},{id:"orbit",label:"Orbit Reach",uniform:"uOrbit",type:"float",value:1,min:0,max:2,step:.02,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"filament",label:"Filament Density",uniform:"uFilament",type:"float",value:.65,min:0,max:1,step:.01,key:{inc:"t",dec:"g",step:.03,shiftStep:.1}},{id:"glow",label:"Discharge Glow",uniform:"uGlow",type:"float",value:1.1,min:.2,max:2.5,step:.02,key:{inc:"y",dec:"h",step:.05,shiftStep:.2}},{id:"colorCycle",label:"Color Cycle",uniform:"uColorCycle",type:"float",value:1,min:-3,max:3,step:.02,key:{inc:"u",dec:"j",step:.05,shiftStep:.2}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"plasma-coral-choir",name:"Plasma Coral Choir",description:"Branching electric colonies grow antlers, pulse charged buds, and sing through a smoky plasma reef.",fragment:xa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.4,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"branches",label:"Branch Count",uniform:"uBranches",type:"int",value:7,min:3,max:16,step:1,key:{inc:"5",dec:"6",step:1,shiftStep:3}},{id:"growth",label:"Colony Growth",uniform:"uGrowth",type:"float",value:1,min:0,max:2.5,step:.02,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"curl",label:"Branch Curl",uniform:"uCurl",type:"float",value:1.15,min:0,max:4,step:.03,key:{inc:"q",dec:"a",step:.08,shiftStep:.3}},{id:"pulse",label:"Choir Pulse",uniform:"uPulse",type:"float",value:1,min:0,max:4,step:.03,key:{inc:"w",dec:"s",step:.08,shiftStep:.3}},{id:"arcDensity",label:"Arc Density",uniform:"uArcDensity",type:"float",value:1,min:.2,max:3,step:.02,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"glow",label:"Bioelectric Glow",uniform:"uGlow",type:"float",value:1.2,min:.2,max:3,step:.02,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"hue",label:"Reef Hue",uniform:"uHue",type:"float",value:.05,min:-1,max:1,step:.01,key:{inc:"t",dec:"g",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"plasma-crystal-reactor",name:"Plasma Crystal Reactor",description:"A polygonal reactor fractures its surroundings into restless crystal cells and ejects prismatic shock rings.",fragment:wa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"cellScale",label:"Crystal Scale",uniform:"uCellScale",type:"float",value:5,min:1.5,max:12,step:.1,key:{inc:"5",dec:"6",step:.2,shiftStep:.8}},{id:"jitter",label:"Lattice Jitter",uniform:"uJitter",type:"float",value:.75,min:0,max:1.5,step:.02,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"fracture",label:"Fracture Sharpness",uniform:"uFracture",type:"float",value:.65,min:0,max:2,step:.02,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"coreRadius",label:"Core Radius",uniform:"uCoreRadius",type:"float",value:.2,min:.05,max:.55,step:.01,key:{inc:"w",dec:"s",step:.02,shiftStep:.08}},{id:"spin",label:"Reactor Spin",uniform:"uSpin",type:"float",value:1,min:-4,max:4,step:.03,key:{inc:"e",dec:"d",step:.08,shiftStep:.3}},{id:"shockwave",label:"Shockwave Density",uniform:"uShockwave",type:"float",value:1,min:.2,max:3,step:.02,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"glow",label:"Crystal Glow",uniform:"uGlow",type:"float",value:1.15,min:.2,max:3,step:.02,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"hue",label:"Prism Hue",uniform:"uHue",type:"float",value:0,min:-1,max:1,step:.01,key:{inc:"y",dec:"h",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"plasma-ferrofluid-oracle",name:"Plasma Ferrofluid Oracle",description:"Wandering magnetic eyes pull liquid metal into impossible bodies while luminous field lines reveal their predictions.",fragment:Ta,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"poleCount",label:"Magnetic Poles",uniform:"uPoleCount",type:"int",value:5,min:2,max:7,step:1,key:{inc:"5",dec:"6",step:1,shiftStep:2}},{id:"fieldLines",label:"Field Line Density",uniform:"uFieldLines",type:"float",value:2,min:.3,max:6,step:.05,key:{inc:"7",dec:"8",step:.1,shiftStep:.4}},{id:"viscosity",label:"Fluid Viscosity",uniform:"uViscosity",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"blobSize",label:"Oracle Size",uniform:"uBlobSize",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"poleOrbit",label:"Pole Orbit",uniform:"uPoleOrbit",type:"float",value:1,min:0,max:2,step:.02,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"eyeStrength",label:"Oracle Eyes",uniform:"uEyeStrength",type:"float",value:1,min:0,max:2.5,step:.02,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"glow",label:"Magnetic Glow",uniform:"uGlow",type:"float",value:1.15,min:.2,max:3,step:.02,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"hue",label:"Oil Hue",uniform:"uHue",type:"float",value:.05,min:-1,max:1,step:.01,key:{inc:"y",dec:"h",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"plasma-signal-cathedral",name:"Plasma Signal Cathedral",description:"An endless procession of alien plasma runes transmits through bending arches and a radiant central portal.",fragment:Ca,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"columns",label:"Rune Columns",uniform:"uColumns",type:"int",value:4,min:2,max:10,step:1,key:{inc:"5",dec:"6",step:1,shiftStep:2}},{id:"glyphComplexity",label:"Glyph Complexity",uniform:"uGlyphComplexity",type:"int",value:7,min:3,max:16,step:1,key:{inc:"7",dec:"8",step:1,shiftStep:3}},{id:"procession",label:"Rune Procession",uniform:"uProcession",type:"float",value:1,min:-3,max:3,step:.03,key:{inc:"q",dec:"a",step:.08,shiftStep:.3}},{id:"portalBend",label:"Portal Bend",uniform:"uPortalBend",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"signalNoise",label:"Signal Corruption",uniform:"uSignalNoise",type:"float",value:.65,min:0,max:2,step:.02,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"scanRate",label:"Scan Rate",uniform:"uScanRate",type:"float",value:1,min:-4,max:4,step:.03,key:{inc:"r",dec:"f",step:.08,shiftStep:.3}},{id:"glow",label:"Sanctum Glow",uniform:"uGlow",type:"float",value:1.15,min:.2,max:3,step:.02,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"hue",label:"Signal Hue",uniform:"uHue",type:"float",value:0,min:-1,max:1,step:.01,key:{inc:"y",dec:"h",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"plasmic-deep-sea-medusas",name:"Plasmic Deep-Sea Medusas",description:"Abyssal medusas dart, dive, and roll through the dark, trailing plasma flames, sparks, and charged tendrils.",fragment:ka,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"medusaCount",label:"Medusa Count",uniform:"uMedusaCount",type:"int",value:6,min:1,max:8,step:1,key:{inc:"5",dec:"6",step:1,shiftStep:2}},{id:"bellRibs",label:"Bell Ribs",uniform:"uBellRibs",type:"int",value:9,min:3,max:18,step:1,key:{inc:"7",dec:"8",step:1,shiftStep:3}},{id:"tentacles",label:"Tentacles",uniform:"uTentacles",type:"int",value:7,min:3,max:10,step:1,key:{inc:"q",dec:"a",step:1,shiftStep:2}},{id:"bellSize",label:"Bell Size",uniform:"uBellSize",type:"float",value:1,min:.45,max:2,step:.02,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"pulse",label:"Breathing Pulse",uniform:"uPulse",type:"float",value:1,min:0,max:4,step:.03,key:{inc:"e",dec:"d",step:.08,shiftStep:.3}},{id:"riseSpeed",label:"Ascent Speed",uniform:"uRiseSpeed",type:"float",value:1,min:-2,max:4,step:.03,key:{inc:"r",dec:"f",step:.08,shiftStep:.3}},{id:"tentacleLength",label:"Tentacle Length",uniform:"uTentacleLength",type:"float",value:.82,min:.25,max:1.6,step:.02,key:{inc:"t",dec:"g",step:.04,shiftStep:.15}},{id:"tentacleSway",label:"Tentacle Sway",uniform:"uTentacleSway",type:"float",value:1,min:0,max:3,step:.03,key:{inc:"y",dec:"h",step:.08,shiftStep:.3}},{id:"transparency",label:"Bell Transparency",uniform:"uTransparency",type:"float",value:1,min:0,max:2.5,step:.02,key:{inc:"u",dec:"j",step:.05,shiftStep:.2}},{id:"glow",label:"Bioluminescence",uniform:"uGlow",type:"float",value:1.2,min:.2,max:3,step:.02,key:{inc:"i",dec:"k",step:.05,shiftStep:.2}},{id:"marineSnow",label:"Marine Snow",uniform:"uMarineSnow",type:"float",value:.75,min:0,max:2.5,step:.02,key:{inc:"o",dec:"l",step:.05,shiftStep:.2}},{id:"hue",label:"Abyssal Hue",uniform:"uHue",type:"float",value:0,min:-1,max:1,step:.01,key:{inc:"p",dec:";",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"plasma-oil-diffraction",name:"Plasma Oil Diffraction",description:"Charged filaments ignite along flowing oil membranes while thin-film diffraction splits every ripple into spectral bands.",fragment:Ra,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.35,max:2.5,step:.02,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"filmThickness",label:"Film Thickness",uniform:"uFilmThickness",type:"float",value:1,min:.15,max:3.5,step:.02,key:{inc:"5",dec:"6",step:.05,shiftStep:.2}},{id:"diffraction",label:"Diffraction Bands",uniform:"uDiffraction",type:"float",value:1.35,min:.2,max:5,step:.03,key:{inc:"7",dec:"8",step:.08,shiftStep:.3}},{id:"fluidWarp",label:"Fluid Warp",uniform:"uFluidWarp",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"dropletScale",label:"Droplet Scale",uniform:"uDropletScale",type:"float",value:3.8,min:1,max:10,step:.1,key:{inc:"w",dec:"s",step:.2,shiftStep:.8}},{id:"plasmaDensity",label:"Plasma Density",uniform:"uPlasmaDensity",type:"float",value:1,min:.2,max:4,step:.03,key:{inc:"e",dec:"d",step:.08,shiftStep:.3}},{id:"dischargeSpeed",label:"Discharge Speed",uniform:"uDischargeSpeed",type:"float",value:1,min:-4,max:4,step:.03,key:{inc:"r",dec:"f",step:.08,shiftStep:.3}},{id:"spectralContrast",label:"Spectral Contrast",uniform:"uSpectralContrast",type:"float",value:1.15,min:.2,max:3,step:.02,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"glow",label:"Plasma Glow",uniform:"uGlow",type:"float",value:1.2,min:.2,max:3,step:.02,key:{inc:"y",dec:"h",step:.05,shiftStep:.2}},{id:"hueShift",label:"Spectral Shift",uniform:"uHueShift",type:"float",value:0,min:-1,max:1,step:.01,key:{inc:"u",dec:"j",step:.03,shiftStep:.1}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"thunderstorm",name:"Thunderstorm",description:"Top-down storm clouds with stepped-leader lightning, return strokes, restrikes, and branching plasma channels.",fragment:ma,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.2,max:3,step:.01,key:{inc:"3",dec:"4",step:.02,shiftStep:.1}},{id:"cloudScale",label:"Cloud Scale",uniform:"uCloudScale",type:"float",value:3,min:.5,max:10,step:.1,key:{inc:"5",dec:"6",step:.2,shiftStep:1}},{id:"cloudSpeed",label:"Cloud Speed",uniform:"uCloudSpeed",type:"float",value:1,min:0,max:5,step:.05,key:{inc:"7",dec:"8",step:.1,shiftStep:.5}},{id:"cloudDensity",label:"Cloud Density",uniform:"uCloudDensity",type:"float",value:.6,min:0,max:1,step:.01,key:{inc:"q",dec:"a",step:.02,shiftStep:.1}},{id:"cloudDetail",label:"Cloud Detail",uniform:"uCloudDetail",type:"float",value:.5,min:0,max:1,step:.01,key:{inc:"w",dec:"s",step:.02,shiftStep:.1}},{id:"boltCount",label:"Bolt Count",uniform:"uBoltCount",type:"int",value:6,min:1,max:12,step:1,key:{inc:"e",dec:"d",step:1,shiftStep:2}},{id:"boltLengthMin",label:"Bolt Length Min",uniform:"uBoltLengthMin",type:"float",value:.25,min:.02,max:.4,step:.01,key:{inc:"r",dec:"f",step:.01,shiftStep:.05}},{id:"boltLengthMax",label:"Bolt Length Max",uniform:"uBoltLengthMax",type:"float",value:.7,min:.1,max:.8,step:.01,key:{inc:"t",dec:"g",step:.01,shiftStep:.05}},{id:"boltWidth",label:"Bolt Width",uniform:"uBoltWidth",type:"float",value:8e-4,min:1e-4,max:.005,step:1e-4,key:{inc:"y",dec:"h",step:2e-4,shiftStep:.001}},{id:"boltWiggle",label:"Bolt Wiggle",uniform:"uBoltWiggle",type:"float",value:.075,min:0,max:.2,step:.005,key:{inc:"u",dec:"j",step:.005,shiftStep:.02}},{id:"boltNoiseScale",label:"Bolt Noise Scale",uniform:"uBoltNoiseScale",type:"float",value:15,min:3,max:60,step:.5,key:{inc:"i",dec:"k",step:1,shiftStep:3}},{id:"boltNoiseSpeed",label:"Restrike Speed",uniform:"uBoltNoiseSpeed",type:"float",value:2,min:0,max:8,step:.05,key:{inc:"o",dec:"l",step:.1,shiftStep:.5}},{id:"boltBranching",label:"Bolt Branching",uniform:"uBoltBranching",type:"float",value:.72,min:0,max:1,step:.02,key:{inc:"p",dec:";",step:.02,shiftStep:.1}},{id:"boltIntensity",label:"Bolt Intensity",uniform:"uBoltIntensity",type:"float",value:.65,min:.05,max:1.5,step:.02},{id:"flickerSpeed",label:"Strike Rate",uniform:"uFlickerSpeed",type:"float",value:2,min:0,max:8,step:.1},{id:"cloudIllumination",label:"Cloud Illumination",uniform:"uCloudIllumination",type:"float",value:1,min:0,max:3,step:.05},{id:"noiseOctaves",label:"Noise Octaves",uniform:"uNoiseOctaves",type:"int",value:5,min:1,max:8,step:1},{id:"cloudRed",label:"Cloud Red",uniform:"uCloudColor",type:"float",value:.12,min:0,max:1,step:.01,component:0},{id:"cloudGreen",label:"Cloud Green",uniform:"uCloudColor",type:"float",value:.14,min:0,max:1,step:.01,component:1},{id:"cloudBlue",label:"Cloud Blue",uniform:"uCloudColor",type:"float",value:.16,min:0,max:1,step:.01,component:2},{id:"lightningRed",label:"Lightning Red",uniform:"uLightningColor",type:"float",value:.78,min:0,max:1,step:.01,component:0},{id:"lightningGreen",label:"Lightning Green",uniform:"uLightningColor",type:"float",value:.84,min:0,max:1,step:.01,component:1},{id:"lightningBlue",label:"Lightning Blue",uniform:"uLightningColor",type:"float",value:1,min:0,max:1,step:.01,component:2},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"mandelbulb-inside-plus",name:"Inside the Mandelbulb Plus",description:"Raymarched mandelbulb interior with tunable optics and palette glow.",fragment:pa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"power",label:"Power",uniform:"uPower",type:"float",value:8,min:2,max:12,step:.1,key:{inc:"3",dec:"4",step:.1,shiftStep:.5}},{id:"bulbSpin",label:"Bulb Spin",uniform:"uBulbSpin",type:"float",value:.2,min:0,max:1.5,step:.01,key:{inc:"5",dec:"6",step:.02,shiftStep:.1}},{id:"loops",label:"Loops",uniform:"uLoops",type:"int",value:2,min:1,max:6,step:1,key:{inc:"7",dec:"8",step:1,shiftStep:1}},{id:"rayMarches",label:"Ray Marches",uniform:"uRayMarches",type:"int",value:60,min:20,max:96,step:1,key:{inc:"q",dec:"a",step:1,shiftStep:5}},{id:"maxRayLength",label:"Max Ray Length",uniform:"uMaxRayLength",type:"float",value:20,min:5,max:40,step:.5,key:{inc:"w",dec:"s",step:.5,shiftStep:2}},{id:"tolerance",label:"Tolerance",uniform:"uTolerance",type:"float",value:1e-4,min:1e-5,max:.001,step:1e-5,key:{inc:"e",dec:"d",step:2e-5,shiftStep:1e-4}},{id:"normOffset",label:"Normal Offset",uniform:"uNormOffset",type:"float",value:.005,min:.001,max:.02,step:5e-4,key:{inc:"r",dec:"f",step:5e-4,shiftStep:.002}},{id:"bounces",label:"Bounces",uniform:"uBounces",type:"int",value:5,min:1,max:5,step:1,key:{inc:"t",dec:"g",step:1,shiftStep:1}},{id:"initStep",label:"Init Step",uniform:"uInitStep",type:"float",value:.1,min:.01,max:.3,step:.01,key:{inc:"y",dec:"h",step:.01,shiftStep:.05}},{id:"rotSpeedX",label:"Rot Speed X",uniform:"uRotSpeedX",type:"float",value:.2,min:-1,max:1,step:.01,key:{inc:"u",dec:"j",step:.02,shiftStep:.1}},{id:"rotSpeedY",label:"Rot Speed Y",uniform:"uRotSpeedY",type:"float",value:.3,min:-1,max:1,step:.01,key:{inc:"i",dec:"k",step:.02,shiftStep:.1}},{id:"camDistance",label:"Cam Distance",uniform:"uCamDistance",type:"float",value:5,min:2,max:10,step:.1,key:{inc:"o",dec:"l",step:.1,shiftStep:.5}},{id:"camHeight",label:"Cam Height",uniform:"uCamHeight",type:"float",value:2,min:.5,max:5,step:.1,key:{inc:"p",dec:";",step:.1,shiftStep:.5}},{id:"fov",label:"FOV",uniform:"uFov",type:"float",value:.523,min:.3,max:1.2,step:.01},{id:"skyBoost",label:"Sky Boost",uniform:"uSkyBoost",type:"float",value:1,min:.2,max:3,step:.05},{id:"glowBoost",label:"Glow Boost",uniform:"uGlowBoost",type:"float",value:1.2,min:0,max:4,step:.05},{id:"glowFalloff",label:"Glow Falloff",uniform:"uGlowFalloff",type:"float",value:.06,min:.01,max:.2,step:.005},{id:"diffuseBoost",label:"Diffuse Boost",uniform:"uDiffuseBoost",type:"float",value:1,min:.2,max:3,step:.05},{id:"matTransmit",label:"Mat Transmit",uniform:"uMatTransmit",type:"float",value:.8,min:0,max:1,step:.01},{id:"matReflect",label:"Mat Reflect",uniform:"uMatReflect",type:"float",value:.5,min:0,max:1,step:.01},{id:"refractIndex",label:"Refract Index",uniform:"uRefractIndex",type:"float",value:1.05,min:1,max:2,step:.01},{id:"hueShift",label:"Hue Shift",uniform:"uHueShift",type:"float",value:0,min:-1,max:1,step:.01},{id:"glowHueOffset",label:"Glow Hue Offset",uniform:"uGlowHueOffset",type:"float",value:.065,min:-.5,max:.5,step:.005},{id:"nebulaMix",label:"Nebula Mix",uniform:"uNebulaMix",type:"float",value:0,min:0,max:1,step:.01},{id:"nebulaHueShift",label:"Nebula Hue",uniform:"uNebulaHueShift",type:"float",value:.12,min:-1,max:1,step:.01},{id:"nebulaSat",label:"Nebula Sat",uniform:"uNebulaSat",type:"float",value:.9,min:0,max:1,step:.01},{id:"nebulaVal",label:"Nebula Val",uniform:"uNebulaVal",type:"float",value:1.6,min:.2,max:3,step:.02},{id:"nebulaGlowHue",label:"Nebula Glow Hue",uniform:"uNebulaGlowHue",type:"float",value:.35,min:-1,max:1,step:.01},{id:"nebulaGlowBoost",label:"Nebula Glow",uniform:"uNebulaGlowBoost",type:"float",value:1.6,min:0,max:4,step:.05},{id:"skySat",label:"Sky Saturation",uniform:"uSkySat",type:"float",value:.86,min:0,max:1,step:.01},{id:"skyVal",label:"Sky Value",uniform:"uSkyVal",type:"float",value:1,min:.2,max:2,step:.02},{id:"glowSat",label:"Glow Saturation",uniform:"uGlowSat",type:"float",value:.8,min:0,max:1,step:.01},{id:"glowVal",label:"Glow Value",uniform:"uGlowVal",type:"float",value:6,min:.5,max:8,step:.1},{id:"diffuseSat",label:"Diffuse Saturation",uniform:"uDiffuseSat",type:"float",value:.85,min:0,max:1,step:.01},{id:"diffuseVal",label:"Diffuse Value",uniform:"uDiffuseVal",type:"float",value:1,min:.2,max:2,step:.02},{id:"beerRed",label:"Beer Red",uniform:"uBeerColor",type:"float",value:.02,min:0,max:.2,step:.005,component:0},{id:"beerGreen",label:"Beer Green",uniform:"uBeerColor",type:"float",value:.08,min:0,max:.2,step:.005,component:1},{id:"beerBlue",label:"Beer Blue",uniform:"uBeerColor",type:"float",value:.12,min:0,max:.2,step:.005,component:2},{id:"lightX",label:"Light X",uniform:"uLightPos",type:"float",value:0,min:-20,max:20,step:.5,component:0},{id:"lightY",label:"Light Y",uniform:"uLightPos",type:"float",value:10,min:-5,max:25,step:.5,component:1},{id:"lightZ",label:"Light Z",uniform:"uLightPos",type:"float",value:0,min:-20,max:20,step:.5,component:2}]},{id:"auroras-plus",name:"Auroras Plus",description:"Volumetric auroras with tunable trails, palette waves, and sky glare.",fragment:da,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:1,min:0,max:3,step:.02,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"auroraSpeed",label:"Aurora Speed",uniform:"uAuroraSpeed",type:"float",value:.06,min:0,max:.2,step:.005,key:{inc:"3",dec:"4",step:.005,shiftStep:.02}},{id:"auroraScale",label:"Aurora Scale",uniform:"uAuroraScale",type:"float",value:1,min:.2,max:3,step:.05,key:{inc:"5",dec:"6",step:.05,shiftStep:.2}},{id:"auroraWarp",label:"Aurora Warp",uniform:"uAuroraWarp",type:"float",value:.35,min:0,max:1,step:.02,key:{inc:"7",dec:"8",step:.02,shiftStep:.08}},{id:"auroraSteps",label:"Aurora Steps",uniform:"uAuroraSteps",type:"int",value:50,min:8,max:64,step:1,key:{inc:"q",dec:"a",step:1,shiftStep:4}},{id:"auroraBase",label:"Aurora Base",uniform:"uAuroraBase",type:"float",value:.8,min:.2,max:1.6,step:.02,key:{inc:"w",dec:"s",step:.02,shiftStep:.08}},{id:"auroraStride",label:"Aurora Stride",uniform:"uAuroraStride",type:"float",value:.002,min:2e-4,max:.01,step:2e-4,key:{inc:"e",dec:"d",step:2e-4,shiftStep:.001}},{id:"auroraCurve",label:"Aurora Curve",uniform:"uAuroraCurve",type:"float",value:1.4,min:.8,max:2.2,step:.05,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"auroraIntensity",label:"Aurora Intensity",uniform:"uAuroraIntensity",type:"float",value:1.8,min:.2,max:4,step:.05,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"trailBlend",label:"Trail Blend",uniform:"uTrailBlend",type:"float",value:.5,min:.1,max:.9,step:.02,key:{inc:"y",dec:"h",step:.02,shiftStep:.08}},{id:"trailFalloff",label:"Trail Falloff",uniform:"uTrailFalloff",type:"float",value:.065,min:.01,max:.15,step:.005,key:{inc:"u",dec:"j",step:.005,shiftStep:.02}},{id:"trailFade",label:"Trail Fade",uniform:"uTrailFade",type:"float",value:2.5,min:.5,max:5,step:.1,key:{inc:"i",dec:"k",step:.1,shiftStep:.4}},{id:"ditherStrength",label:"Dither Strength",uniform:"uDitherStrength",type:"float",value:.006,min:0,max:.02,step:5e-4,key:{inc:"o",dec:"l",step:5e-4,shiftStep:.002}},{id:"horizonFade",label:"Horizon Fade",uniform:"uHorizonFade",type:"float",value:.01,min:.001,max:.05,step:.001,key:{inc:"p",dec:";",step:.001,shiftStep:.005}},{id:"camYaw",label:"Cam Yaw",uniform:"uCamYaw",type:"float",value:-.1,min:-1,max:1,step:.01},{id:"camPitch",label:"Cam Pitch",uniform:"uCamPitch",type:"float",value:.1,min:-1,max:1,step:.01},{id:"camWobble",label:"Cam Wobble",uniform:"uCamWobble",type:"float",value:.2,min:0,max:.6,step:.01},{id:"camDistance",label:"Cam Distance",uniform:"uCamDistance",type:"float",value:6.7,min:4,max:12,step:.1},{id:"camHeight",label:"Cam Height",uniform:"uCamHeight",type:"float",value:0,min:-1,max:2,step:.05},{id:"skyStrength",label:"Sky Strength",uniform:"uSkyStrength",type:"float",value:.63,min:.1,max:2,step:.02},{id:"starDensity",label:"Star Density",uniform:"uStarDensity",type:"float",value:5e-4,min:0,max:.005,step:1e-4},{id:"starIntensity",label:"Star Intensity",uniform:"uStarIntensity",type:"float",value:.8,min:0,max:2,step:.05},{id:"reflectionStrength",label:"Reflection Strength",uniform:"uReflectionStrength",type:"float",value:.6,min:0,max:1.5,step:.05},{id:"reflectionTint",label:"Reflection Tint",uniform:"uReflectionTint",type:"float",value:1,min:0,max:2,step:.05},{id:"reflectionFog",label:"Reflection Fog",uniform:"uReflectionFog",type:"float",value:2,min:0,max:6,step:.1},{id:"colorBand",label:"Color Band",uniform:"uColorBand",type:"float",value:.043,min:0,max:.2,step:.002},{id:"colorSpeed",label:"Color Speed",uniform:"uColorSpeed",type:"float",value:0,min:-1,max:1,step:.01},{id:"vortexStrength",label:"Vortex Strength",uniform:"uVortexStrength",type:"float",value:.8,min:-4,max:4,step:.02},{id:"vortexGridScale",label:"Vortex Grid Scale",uniform:"uVortexGridScale",type:"float",value:2.5,min:.5,max:10,step:.1},{id:"vortexRadius",label:"Vortex Radius",uniform:"uVortexRadius",type:"float",value:.45,min:.05,max:1.5,step:.01},{id:"vortexWobble",label:"Vortex Wobble",uniform:"uVortexWobble",type:"float",value:.35,min:0,max:1.5,step:.02},{id:"vortexWobbleSpeed",label:"Vortex Wobble Speed",uniform:"uVortexWobbleSpeed",type:"float",value:.5,min:0,max:4,step:.02},{id:"vortexSpin",label:"Vortex Spin",uniform:"uVortexSpin",type:"float",value:.4,min:-4,max:4,step:.02},{id:"vortexDesync",label:"Vortex Desync",uniform:"uVortexDesync",type:"float",value:1,min:0,max:3,step:.05},{id:"vortexDrift",label:"Vortex Drift",uniform:"uVortexDrift",type:"float",value:.2,min:-2,max:2,step:.02},{id:"vortexColorShift",label:"Vortex Color Shift",uniform:"uVortexColorShift",type:"float",value:.5,min:-2,max:2,step:.02},{id:"oilStrength",label:"Oil Film Strength",uniform:"uOilStrength",type:"float",value:.35,min:0,max:1,step:.02},{id:"oilScale",label:"Oil Film Scale",uniform:"uOilScale",type:"float",value:1.6,min:.1,max:8,step:.05},{id:"oilSpeed",label:"Oil Film Speed",uniform:"uOilSpeed",type:"float",value:.6,min:-4,max:4,step:.05},{id:"oilContrast",label:"Oil Film Contrast",uniform:"uOilContrast",type:"float",value:1.4,min:.1,max:4,step:.05},{id:"auroraRedA",label:"Aurora Red A",uniform:"uAuroraColorA",type:"float",value:.1,min:0,max:1,step:.01,component:0},{id:"auroraGreenA",label:"Aurora Green A",uniform:"uAuroraColorA",type:"float",value:.9,min:0,max:1,step:.01,component:1},{id:"auroraBlueA",label:"Aurora Blue A",uniform:"uAuroraColorA",type:"float",value:.6,min:0,max:1,step:.01,component:2},{id:"auroraRedB",label:"Aurora Red B",uniform:"uAuroraColorB",type:"float",value:.6,min:0,max:1,step:.01,component:0},{id:"auroraGreenB",label:"Aurora Green B",uniform:"uAuroraColorB",type:"float",value:.2,min:0,max:1,step:.01,component:1},{id:"auroraBlueB",label:"Aurora Blue B",uniform:"uAuroraColorB",type:"float",value:1,min:0,max:1,step:.01,component:2},{id:"auroraRedC",label:"Aurora Red C",uniform:"uAuroraColorC",type:"float",value:.1,min:0,max:1,step:.01,component:0},{id:"auroraGreenC",label:"Aurora Green C",uniform:"uAuroraColorC",type:"float",value:.6,min:0,max:1,step:.01,component:1},{id:"auroraBlueC",label:"Aurora Blue C",uniform:"uAuroraColorC",type:"float",value:.2,min:0,max:1,step:.01,component:2},{id:"bgRedA",label:"BG Red A",uniform:"uBgColorA",type:"float",value:.05,min:0,max:1,step:.01,component:0},{id:"bgGreenA",label:"BG Green A",uniform:"uBgColorA",type:"float",value:.1,min:0,max:1,step:.01,component:1},{id:"bgBlueA",label:"BG Blue A",uniform:"uBgColorA",type:"float",value:.2,min:0,max:1,step:.01,component:2},{id:"bgRedB",label:"BG Red B",uniform:"uBgColorB",type:"float",value:.1,min:0,max:1,step:.01,component:0},{id:"bgGreenB",label:"BG Green B",uniform:"uBgColorB",type:"float",value:.05,min:0,max:1,step:.01,component:1},{id:"bgBlueB",label:"BG Blue B",uniform:"uBgColorB",type:"float",value:.2,min:0,max:1,step:.01,component:2}]},{id:"diff-edge-flow",name:"Edge Flow Vectors",description:"Diffusive scalar field rendered as glowing edge-flow vectors.",fragment:na,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",stateful:!0,bufferSize:384,params:[{id:"selfWeight",label:"Self Weight",uniform:"uSelfWeight",type:"float",value:.6,min:0,max:2,step:.01,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"neighborWeight",label:"Neighbor Weight",uniform:"uNeighborWeight",type:"float",value:1,min:.05,max:2,step:.01,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"decay",label:"Decay",uniform:"uDecay",type:"float",value:.996,min:.9,max:.9999,step:5e-4,key:{inc:"5",dec:"6",step:.001,shiftStep:.005}},{id:"blobAmp",label:"Blob Amp",uniform:"uBlobAmp",type:"float",value:.5,min:0,max:2,step:.02,key:{inc:"7",dec:"8",step:.05,shiftStep:.2}},{id:"blobRadius",label:"Blob Radius",uniform:"uBlobRadius",type:"float",value:.07,min:.01,max:.25,step:.005,key:{inc:"q",dec:"a",step:.01,shiftStep:.03}},{id:"speed",label:"Speed",uniform:"uSpeed",type:"float",value:.8,min:0,max:3,step:.05,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"flowGain",label:"Flow Gain",uniform:"uFlowGain",type:"float",value:3,min:.2,max:8,step:.1,key:{inc:"e",dec:"d",step:.2,shiftStep:.6}},{id:"flowThreshold",label:"Flow Threshold",uniform:"uFlowThreshold",type:"float",value:.02,min:0,max:.2,step:.005,key:{inc:"r",dec:"f",step:.01,shiftStep:.03}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"diff-threshold",name:"Threshold Feedback",description:"Diffusion with nonlinear feedback for digital fungus crackle.",fragment:aa,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",stateful:!0,bufferSize:192,params:[{id:"selfWeight",label:"Self Weight",uniform:"uSelfWeight",type:"float",value:.5,min:0,max:2,step:.01,key:{inc:"1",dec:"2",step:.05,shiftStep:.2}},{id:"neighborWeight",label:"Neighbor Weight",uniform:"uNeighborWeight",type:"float",value:1,min:.05,max:2,step:.01,key:{inc:"3",dec:"4",step:.05,shiftStep:.2}},{id:"decay",label:"Decay",uniform:"uDecay",type:"float",value:.995,min:.9,max:.9999,step:5e-4,key:{inc:"5",dec:"6",step:.001,shiftStep:.005}},{id:"threshold",label:"Threshold",uniform:"uThreshold",type:"float",value:.5,min:.1,max:.9,step:.01,key:{inc:"7",dec:"8",step:.02,shiftStep:.06}},{id:"sharpness",label:"Sharpness",uniform:"uSharpness",type:"float",value:18,min:1,max:40,step:.5,key:{inc:"q",dec:"a",step:1,shiftStep:4}},{id:"noiseAmp",label:"Noise Amp",uniform:"uNoiseAmp",type:"float",value:.08,min:0,max:.5,step:.01,key:{inc:"w",dec:"s",step:.02,shiftStep:.06}},{id:"turbulence",label:"Turbulence",uniform:"uTurbulence",type:"float",value:.8,min:0,max:2,step:.05,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"injectAmp",label:"Inject Amp",uniform:"uInjectAmp",type:"float",value:.2,min:0,max:1.5,step:.02,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"injectRadius",label:"Inject Radius",uniform:"uInjectRadius",type:"float",value:.06,min:.01,max:.25,step:.005,key:{inc:"r",dec:"f",step:.01,shiftStep:.03}},{id:"speed",label:"Speed",uniform:"uSpeed",type:"float",value:.9,min:0,max:3,step:.05,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"fractal-fold",name:"Fractal Fold Raymarch",description:"Recursive box-folding fractal with prismatic lighting and IQ palette.",fragment:ha,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"iterations",label:"Iterations",uniform:"uIterations",type:"int",value:8,min:1,max:8,step:1,key:{inc:"1",dec:"2",step:1}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:1,min:.5,max:5,step:.1,key:{inc:"3",dec:"4",step:.1,shiftStep:.5}},{id:"distort",label:"Distort",uniform:"uDistort",type:"float",value:2.5,min:1.5,max:4,step:.02,key:{inc:"5",dec:"6",step:.05,shiftStep:.15}},{id:"colorShift",label:"Color Shift",uniform:"uColorShift",type:"float",value:0,min:0,max:1,step:.02,key:{inc:"q",dec:"a",step:.05,shiftStep:.15}},{id:"rotateSpeed",label:"Rotate Speed",uniform:"uRotateSpeed",type:"float",value:.1,min:-.5,max:.5,step:.01,key:{inc:"w",dec:"s",step:.02,shiftStep:.08}},{id:"maxSteps",label:"Max Steps",uniform:"uMaxSteps",type:"float",value:100,min:20,max:200,step:10,key:{inc:"e",dec:"d",step:10,shiftStep:30}}]},{id:"hadamard-disk",name:"Hadamard Disk",description:"Spinning Hadamard matrix mapped onto a disk with animated colour cycling.",fragment:va,resolutionUniform:"uResolution",timeUniform:"uPhase",timeMode:"phase",loopDuration:8,params:[{id:"order",label:"Order",uniform:"uOrder",type:"int",value:4,min:1,max:8,step:1,key:{inc:"1",dec:"2",step:1}},{id:"rotSpeed",label:"Rotation Speed",uniform:"uRotSpeed",type:"float",value:1,min:-4,max:4,step:.1,key:{inc:"q",dec:"a",step:.1,shiftStep:.5}},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:.95,min:.2,max:3,step:.05,key:{inc:"w",dec:"s",step:.05,shiftStep:.2}},{id:"radialPow",label:"Radial Power",uniform:"uRadialPow",type:"float",value:1,min:.1,max:5,step:.1,key:{inc:"e",dec:"d",step:.1,shiftStep:.5}},{id:"spiral",label:"Spiral",uniform:"uSpiral",type:"float",value:0,min:-3,max:3,step:.05,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"smooth",label:"Smooth",uniform:"uSmooth",type:"float",value:0,min:0,max:1,step:.05,key:{inc:"t",dec:"g",step:.05,shiftStep:.2}},{id:"gap",label:"Cell Gap",uniform:"uGap",type:"float",value:0,min:0,max:.5,step:.01,key:{inc:"y",dec:"h",step:.02,shiftStep:.05}},{id:"fadeStart",label:"Fade Start",uniform:"uFadeStart",type:"float",value:.9,min:.3,max:1,step:.01,key:{inc:"3",dec:"4",step:.02,shiftStep:.05}},{id:"fadeWidth",label:"Fade Width",uniform:"uFadeWidth",type:"float",value:.08,min:.01,max:.5,step:.01,key:{inc:"5",dec:"6",step:.01,shiftStep:.05}},{id:"pulse",label:"Pulse",uniform:"uPulse",type:"float",value:0,min:0,max:2,step:.05,key:{inc:"u",dec:"j",step:.05,shiftStep:.2}},{id:"glow",label:"Glow",uniform:"uGlow",type:"float",value:0,min:0,max:2,step:.05,key:{inc:"i",dec:"k",step:.05,shiftStep:.2}},{id:"bgBright",label:"Background",uniform:"uBgBright",type:"float",value:0,min:0,max:.5,step:.01},{id:"baseR",label:"Base Red",uniform:"uBaseR",type:"float",value:.75,min:0,max:1,step:.01},{id:"baseG",label:"Base Green",uniform:"uBaseG",type:"float",value:.75,min:0,max:1,step:.01},{id:"baseB",label:"Base Blue",uniform:"uBaseB",type:"float",value:.75,min:0,max:1,step:.01},{id:"ampR",label:"Amp Red",uniform:"uAmpR",type:"float",value:-.25,min:-1,max:1,step:.01},{id:"ampG",label:"Amp Green",uniform:"uAmpG",type:"float",value:.25,min:-1,max:1,step:.01},{id:"ampB",label:"Amp Blue",uniform:"uAmpB",type:"float",value:.25,min:-1,max:1,step:.01},{id:"freqR",label:"Freq Red",uniform:"uFreqR",type:"float",value:1,min:0,max:16,step:.5},{id:"freqG",label:"Freq Green",uniform:"uFreqG",type:"float",value:2,min:0,max:16,step:.5},{id:"freqB",label:"Freq Blue",uniform:"uFreqB",type:"float",value:4,min:0,max:16,step:.5},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"fractalReverie",name:"Fractal Reverie",description:"Continuous fractal color fields with smooth drifting motion and a saturated glowing backdrop.",fragment:ya,resolutionUniform:"uResolution",timeUniform:"uTime",timeMode:"seconds",params:[{id:"timeScale",label:"Time Scale",uniform:"uTimeScale",type:"float",value:.05,min:0,max:3,step:.01,key:{inc:"q",dec:"a",step:.05,shiftStep:.2}},{id:"fractalIters",label:"Fractal Iters",uniform:"uFractalIters",type:"int",value:2,min:1,max:12,step:1,key:{inc:"w",dec:"s",step:1}},{id:"foldScale",label:"Fold Scale",uniform:"uFoldScale",type:"float",value:1.18,min:1,max:4,step:.01,key:{inc:"e",dec:"d",step:.05,shiftStep:.2}},{id:"foldOffset",label:"Fold Offset",uniform:"uFoldOffset",type:"float",value:.42,min:0,max:3,step:.01,key:{inc:"r",dec:"f",step:.05,shiftStep:.2}},{id:"rotSpeed",label:"Rot Speed",uniform:"uRotSpeed",type:"float",value:.03,min:0,max:3,step:.01},{id:"detailLevel",label:"Detail Level",uniform:"uDetailLevel",type:"float",value:1,min:.2,max:5,step:.1},{id:"lightIntensity",label:"Light Intensity",uniform:"uLightIntensity",type:"float",value:1.5,min:0,max:5,step:.05,key:{inc:"u",dec:"j",step:.1,shiftStep:.5}},{id:"hueShift",label:"Hue Shift",uniform:"uHueShift",type:"float",value:0,min:0,max:1,step:.01,key:{inc:"i",dec:"k",step:.02,shiftStep:.1}},{id:"hueSpeed",label:"Hue Speed",uniform:"uHueSpeed",type:"float",value:.05,min:0,max:1,step:.005},{id:"saturation",label:"Saturation",uniform:"uSaturation",type:"float",value:2,min:0,max:3,step:.01,key:{inc:"o",dec:"l",step:.05,shiftStep:.2}},{id:"brightness",label:"Brightness",uniform:"uBrightness",type:"float",value:1.8,min:.1,max:4,step:.05},{id:"contrast",label:"Contrast",uniform:"uContrast",type:"float",value:1.1,min:.5,max:3,step:.01,key:{inc:"p",dec:";",step:.05,shiftStep:.2}},{id:"glowIntensity",label:"Glow Intensity",uniform:"uGlowIntensity",type:"float",value:4.5,min:0,max:8,step:.1,key:{inc:"[",dec:"]",step:.2,shiftStep:.5}},{id:"chromaShift",label:"Chroma Shift",uniform:"uChromaShift",type:"float",value:.5,min:0,max:20,step:.1},{id:"smoothBlend",label:"Smooth Blend",uniform:"uSmoothBlend",type:"float",value:.9,min:0,max:1,step:.01},{id:"zoom",label:"Zoom",uniform:"uZoom",type:"float",value:.68,min:.2,max:3,step:.01},{id:"camHeight",label:"Cam Height",uniform:"uCamHeight",type:"float",value:.3,min:-3,max:3,step:.05},{id:"camOrbit",label:"Cam Orbit",uniform:"uCamOrbit",type:"float",value:.018,min:0,max:1,step:.005},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]},{id:"polar-rose",name:"Polar Rose",description:"Animated polar rose curves with C1-continuous Bezier segments and chromatic glow.",fragment:ga,resolutionUniform:"uResolution",timeUniform:"uPhase",timeMode:"phase",loopDuration:8,params:[{id:"symmetry",label:"Symmetry",uniform:"uSymmetry",type:"int",value:5,min:1,max:32,step:1,key:{inc:"q",dec:"a",step:1,shiftStep:4}},{id:"subdivisions",label:"Subdivisions",uniform:"uSubdivisions",type:"int",value:64,min:16,max:1024,step:16,key:{inc:"w",dec:"s",step:16,shiftStep:64}},{id:"scale",label:"Scale",uniform:"uScale",type:"float",value:.85,min:.05,max:1,step:.01,key:{inc:"e",dec:"d",step:.02,shiftStep:.1}},{id:"sinAmp",label:"Sin Amplitude",uniform:"uSinAmp",type:"float",value:.4,min:0,max:2,step:.01,key:{inc:"r",dec:"f",step:.02,shiftStep:.1}},{id:"baseFreq",label:"Base Frequency",uniform:"uBaseFreq",type:"float",value:3,min:.5,max:12,step:.1,key:{inc:"t",dec:"g",step:.1,shiftStep:.5}},{id:"modAmp",label:"Mod Amplitude",uniform:"uModAmp",type:"float",value:1,min:0,max:4,step:.05,key:{inc:"y",dec:"h",step:.05,shiftStep:.25}},{id:"modFreq",label:"Mod Frequency",uniform:"uModFreq",type:"float",value:2,min:.5,max:8,step:.1,key:{inc:"u",dec:"j",step:.1,shiftStep:.5}},{id:"modDiv",label:"Mod Divisor",uniform:"uModDiv",type:"float",value:2,min:.5,max:8,step:.1,key:{inc:"i",dec:"k",step:.1,shiftStep:.5}},{id:"thetaScale",label:"Theta Scale",uniform:"uThetaScale",type:"float",value:1,min:.1,max:4,step:.05,key:{inc:"o",dec:"l",step:.05,shiftStep:.25}},{id:"lineWidth",label:"Line Width",uniform:"uLineWidth",type:"float",value:2,min:.5,max:8,step:.1,key:{inc:"[",dec:"]",step:.1,shiftStep:.5}},{id:"hueCycles",label:"Hue Cycles",uniform:"uHueCycles",type:"float",value:4,min:0,max:12,step:.1,key:{inc:"p",dec:";",step:.1,shiftStep:.5}},{id:"seed",label:"Seed",uniform:"uSeed",type:"seed",value:0}]}];ye.sort((e,t)=>e.name.localeCompare(t.name));var Mt=(e,t,n)=>{if(!t.has(e))throw TypeError("Cannot "+n)},r=(e,t,n)=>(Mt(e,t,"read from private field"),n?n.call(e):t.get(e)),b=(e,t,n)=>{if(t.has(e))throw TypeError("Cannot add the same private member more than once");t instanceof WeakSet?t.add(e):t.set(e,n)},G=(e,t,n,a)=>(Mt(e,t,"write to private field"),t.set(e,n),n),Aa=(e,t,n,a)=>({set _(i){G(e,t,i)},get _(){return r(e,t,a)}}),w=(e,t,n)=>(Mt(e,t,"access private method"),n),T=new Uint8Array(8),J=new DataView(T.buffer),D=e=>[(e%256+256)%256],k=e=>(J.setUint16(0,e,!1),[T[0],T[1]]),Ba=e=>(J.setInt16(0,e,!1),[T[0],T[1]]),nn=e=>(J.setUint32(0,e,!1),[T[1],T[2],T[3]]),d=e=>(J.setUint32(0,e,!1),[T[0],T[1],T[2],T[3]]),Fa=e=>(J.setInt32(0,e,!1),[T[0],T[1],T[2],T[3]]),he=e=>(J.setUint32(0,Math.floor(e/2**32),!1),J.setUint32(4,e,!1),[T[0],T[1],T[2],T[3],T[4],T[5],T[6],T[7]]),Et=e=>(J.setInt16(0,2**8*e,!1),[T[0],T[1]]),Y=e=>(J.setInt32(0,2**16*e,!1),[T[0],T[1],T[2],T[3]]),ft=e=>(J.setInt32(0,2**30*e,!1),[T[0],T[1],T[2],T[3]]),j=(e,t=!1)=>{let n=Array(e.length).fill(null).map((a,i)=>e.charCodeAt(i));return t&&n.push(0),n},Qe=e=>e&&e[e.length-1],zt=e=>{let t;for(let n of e)(!t||n.presentationTimestamp>t.presentationTimestamp)&&(t=n);return t},K=(e,t,n=!0)=>{let a=e*t;return n?Math.round(a):a},an=e=>{let t=e*(Math.PI/180),n=Math.cos(t),a=Math.sin(t);return[n,a,0,-a,n,0,0,0,1]},on=an(0),ln=e=>[Y(e[0]),Y(e[1]),ft(e[2]),Y(e[3]),Y(e[4]),ft(e[5]),Y(e[6]),Y(e[7]),ft(e[8])],ze=e=>!e||typeof e!="object"?e:Array.isArray(e)?e.map(ze):Object.fromEntries(Object.entries(e).map(([t,n])=>[t,ze(n)])),ke=e=>e>=0&&e<2**32,P=(e,t,n)=>({type:e,contents:t&&new Uint8Array(t.flat(10)),children:n}),A=(e,t,n,a,i)=>P(e,[D(t),nn(n),a??[]],i),Pa=e=>{let t=512;return e.fragmented?P("ftyp",[j("iso5"),d(t),j("iso5"),j("iso6"),j("mp41")]):P("ftyp",[j("isom"),d(t),j("isom"),e.holdsAvc?j("avc1"):[],j("mp41")])},gt=e=>({type:"mdat",largeSize:e}),Da=e=>({type:"free",size:e}),Ve=(e,t,n=!1)=>P("moov",null,[Ma(t,e),...e.map(a=>Ea(a,t)),n?co(e):null]),Ma=(e,t)=>{let n=K(Math.max(0,...t.filter(l=>l.samples.length>0).map(l=>{const s=zt(l.samples);return s.presentationTimestamp+s.duration})),xt),a=Math.max(...t.map(l=>l.id))+1,i=!ke(e)||!ke(n),o=i?he:d;return A("mvhd",+i,0,[o(e),o(e),d(xt),o(n),Y(1),Et(1),Array(10).fill(0),ln(on),Array(24).fill(0),d(a)])},Ea=(e,t)=>P("trak",null,[za(e,t),Ga(e,t)]),za=(e,t)=>{let n=zt(e.samples),a=K(n?n.presentationTimestamp+n.duration:0,xt),i=!ke(t)||!ke(a),o=i?he:d,l;return e.info.type==="video"?l=typeof e.info.rotation=="number"?an(e.info.rotation):e.info.rotation:l=on,A("tkhd",+i,3,[o(t),o(t),d(e.id),d(0),o(a),Array(8).fill(0),k(0),k(0),Et(e.info.type==="audio"?1:0),k(0),ln(l),Y(e.info.type==="video"?e.info.width:0),Y(e.info.type==="video"?e.info.height:0)])},Ga=(e,t)=>P("mdia",null,[Ia(e,t),Ua(e.info.type==="video"?"vide":"soun"),Wa(e)]),Ia=(e,t)=>{let n=zt(e.samples),a=K(n?n.presentationTimestamp+n.duration:0,e.timescale),i=!ke(t)||!ke(a),o=i?he:d;return A("mdhd",+i,0,[o(t),o(t),d(e.timescale),o(a),k(21956),k(0)])},Ua=e=>A("hdlr",0,0,[j("mhlr"),j(e),d(0),d(0),d(0),j("mp4-muxer-hdlr",!0)]),Wa=e=>P("minf",null,[e.info.type==="video"?Na():Ha(),Oa(),qa(e)]),Na=()=>A("vmhd",0,1,[k(0),k(0),k(0),k(0)]),Ha=()=>A("smhd",0,0,[k(0),k(0)]),Oa=()=>P("dinf",null,[_a()]),_a=()=>A("dref",0,0,[d(1)],[La()]),La=()=>A("url ",0,1),qa=e=>{const t=e.compositionTimeOffsetTable.length>1||e.compositionTimeOffsetTable.some(n=>n.sampleCompositionTimeOffset!==0);return P("stbl",null,[Va(e),oo(e),io(e),lo(e),ro(e),so(e),t?uo(e):null])},Va=e=>A("stsd",0,0,[d(1)],[e.info.type==="video"?ja(xo[e.info.codec],e):to(To[e.info.codec],e)]),ja=(e,t)=>P(e,[Array(6).fill(0),k(1),k(0),k(0),Array(12).fill(0),k(t.info.width),k(t.info.height),d(4718592),d(4718592),d(0),k(1),Array(32).fill(0),k(24),Ba(65535)],[wo[t.info.codec](t),t.info.decoderConfig.colorSpace?Ya(t):null]),Xa={bt709:1,bt470bg:5,smpte170m:6},Za={bt709:1,smpte170m:6,"iec61966-2-1":13},$a={rgb:0,bt709:1,bt470bg:5,smpte170m:6},Ya=e=>P("colr",[j("nclx"),k(Xa[e.info.decoderConfig.colorSpace.primaries]),k(Za[e.info.decoderConfig.colorSpace.transfer]),k($a[e.info.decoderConfig.colorSpace.matrix]),D((e.info.decoderConfig.colorSpace.fullRange?1:0)<<7)]),Ka=e=>e.info.decoderConfig&&P("avcC",[...new Uint8Array(e.info.decoderConfig.description)]),Qa=e=>e.info.decoderConfig&&P("hvcC",[...new Uint8Array(e.info.decoderConfig.description)]),Ja=e=>{if(!e.info.decoderConfig)return null;let t=e.info.decoderConfig;if(!t.colorSpace)throw new Error("'colorSpace' is required in the decoder config for VP9.");let n=t.codec.split("."),a=Number(n[1]),i=Number(n[2]),s=(Number(n[3])<<4)+(0<<1)+Number(t.colorSpace.fullRange);return A("vpcC",1,0,[D(a),D(i),D(s),D(2),D(2),D(2),k(0)])},eo=()=>{let n=(1<<7)+1;return P("av1C",[n,0,0,0])},to=(e,t)=>P(e,[Array(6).fill(0),k(1),k(0),k(0),d(0),k(t.info.numberOfChannels),k(16),k(0),k(0),Y(t.info.sampleRate)],[Co[t.info.codec](t)]),no=e=>{let t=new Uint8Array(e.info.decoderConfig.description);return A("esds",0,0,[d(58753152),D(32+t.byteLength),k(1),D(0),d(75530368),D(18+t.byteLength),D(64),D(21),nn(0),d(130071),d(130071),d(92307584),D(t.byteLength),...t,d(109084800),D(1),D(2)])},ao=e=>{var i;let t=3840,n=0;const a=(i=e.info.decoderConfig)==null?void 0:i.description;if(a){if(a.byteLength<18)throw new TypeError("Invalid decoder description provided for Opus; must be at least 18 bytes long.");const o=ArrayBuffer.isView(a)?new DataView(a.buffer,a.byteOffset,a.byteLength):new DataView(a);t=o.getUint16(10,!0),n=o.getInt16(14,!0)}return P("dOps",[D(0),D(e.info.numberOfChannels),k(t),d(e.info.sampleRate),Et(n),D(0)])},oo=e=>A("stts",0,0,[d(e.timeToSampleTable.length),e.timeToSampleTable.map(t=>[d(t.sampleCount),d(t.sampleDelta)])]),io=e=>{if(e.samples.every(n=>n.type==="key"))return null;let t=[...e.samples.entries()].filter(([,n])=>n.type==="key");return A("stss",0,0,[d(t.length),t.map(([n])=>d(n+1))])},lo=e=>A("stsc",0,0,[d(e.compactlyCodedChunkTable.length),e.compactlyCodedChunkTable.map(t=>[d(t.firstChunk),d(t.samplesPerChunk),d(1)])]),ro=e=>A("stsz",0,0,[d(0),d(e.samples.length),e.samples.map(t=>d(t.size))]),so=e=>e.finalizedChunks.length>0&&Qe(e.finalizedChunks).offset>=2**32?A("co64",0,0,[d(e.finalizedChunks.length),e.finalizedChunks.map(t=>he(t.offset))]):A("stco",0,0,[d(e.finalizedChunks.length),e.finalizedChunks.map(t=>d(t.offset))]),uo=e=>A("ctts",0,0,[d(e.compositionTimeOffsetTable.length),e.compositionTimeOffsetTable.map(t=>[d(t.sampleCount),d(t.sampleCompositionTimeOffset)])]),co=e=>P("mvex",null,e.map(fo)),fo=e=>A("trex",0,0,[d(e.id),d(1),d(0),d(0),d(0)]),Kt=(e,t)=>P("moof",null,[mo(e),...t.map(po)]),mo=e=>A("mfhd",0,0,[d(e)]),rn=e=>{let t=0,n=0,a=0,i=0,o=e.type==="delta";return n|=+o,o?t|=1:t|=2,t<<24|n<<16|a<<8|i},po=e=>P("traf",null,[ho(e),vo(e),yo(e)]),ho=e=>{let t=0;t|=8,t|=16,t|=32,t|=131072;let n=e.currentChunk.samples[1]??e.currentChunk.samples[0],a={duration:n.timescaleUnitsToNextSample,size:n.size,flags:rn(n)};return A("tfhd",0,t,[d(e.id),d(a.duration),d(a.size),d(a.flags)])},vo=e=>A("tfdt",1,0,[he(K(e.currentChunk.startTimestamp,e.timescale))]),yo=e=>{let t=e.currentChunk.samples.map(R=>R.timescaleUnitsToNextSample),n=e.currentChunk.samples.map(R=>R.size),a=e.currentChunk.samples.map(rn),i=e.currentChunk.samples.map(R=>K(R.presentationTimestamp-R.decodeTimestamp,e.timescale)),o=new Set(t),l=new Set(n),s=new Set(a),c=new Set(i),m=s.size===2&&a[0]!==a[1],f=o.size>1,p=l.size>1,v=!m&&s.size>1,S=c.size>1||[...c].some(R=>R!==0),x=0;return x|=1,x|=4*+m,x|=256*+f,x|=512*+p,x|=1024*+v,x|=2048*+S,A("trun",1,x,[d(e.currentChunk.samples.length),d(e.currentChunk.offset-e.currentChunk.moofOffset||0),m?d(a[0]):[],e.currentChunk.samples.map((R,F)=>[f?d(t[F]):[],p?d(n[F]):[],v?d(a[F]):[],S?Fa(i[F]):[]])])},go=e=>P("mfra",null,[...e.map(bo),So()]),bo=(e,t)=>A("tfra",1,0,[d(e.id),d(63),d(e.finalizedChunks.length),e.finalizedChunks.map(a=>[he(K(a.startTimestamp,e.timescale)),he(a.moofOffset),d(t+1),d(1),d(1)])]),So=()=>A("mfro",0,0,[d(0)]),xo={avc:"avc1",hevc:"hvc1",vp9:"vp09",av1:"av01"},wo={avc:Ka,hevc:Qa,vp9:Ja,av1:eo},To={aac:"mp4a",opus:"Opus"},Co={aac:no,opus:ao},lt=class{},ko=class extends lt{constructor(){super(...arguments),this.buffer=null}},Gt=class extends lt{constructor(e){if(super(),this.options=e,typeof e!="object")throw new TypeError("StreamTarget requires an options object to be passed to its constructor.");if(e.onData){if(typeof e.onData!="function")throw new TypeError("options.onData, when provided, must be a function.");if(e.onData.length<2)throw new TypeError("options.onData, when provided, must be a function that takes in at least two arguments (data and position). Ignoring the position argument, which specifies the byte offset at which the data is to be written, can lead to broken outputs.")}if(e.chunked!==void 0&&typeof e.chunked!="boolean")throw new TypeError("options.chunked, when provided, must be a boolean.");if(e.chunkSize!==void 0&&(!Number.isInteger(e.chunkSize)||e.chunkSize<1024))throw new TypeError("options.chunkSize, when provided, must be an integer and not smaller than 1024.")}},Ro=class extends lt{constructor(e,t){if(super(),this.stream=e,this.options=t,!(e instanceof FileSystemWritableFileStream))throw new TypeError("FileSystemWritableFileStreamTarget requires a FileSystemWritableFileStream instance.");if(t!==void 0&&typeof t!="object")throw new TypeError("FileSystemWritableFileStreamTarget's options, when provided, must be an object.");if(t&&t.chunkSize!==void 0&&(!Number.isInteger(t.chunkSize)||t.chunkSize<=0))throw new TypeError("options.chunkSize, when provided, must be a positive integer")}},se,xe,sn=class{constructor(){this.pos=0,b(this,se,new Uint8Array(8)),b(this,xe,new DataView(r(this,se).buffer)),this.offsets=new WeakMap}seek(e){this.pos=e}writeU32(e){r(this,xe).setUint32(0,e,!1),this.write(r(this,se).subarray(0,4))}writeU64(e){r(this,xe).setUint32(0,Math.floor(e/2**32),!1),r(this,xe).setUint32(4,e,!1),this.write(r(this,se).subarray(0,8))}writeAscii(e){for(let t=0;t<e.length;t++)r(this,xe).setUint8(t%8,e.charCodeAt(t)),t%8===7&&this.write(r(this,se));e.length%8!==0&&this.write(r(this,se).subarray(0,e.length%8))}writeBox(e){if(this.offsets.set(e,this.pos),e.contents&&!e.children)this.writeBoxHeader(e,e.size??e.contents.byteLength+8),this.write(e.contents);else{let t=this.pos;if(this.writeBoxHeader(e,0),e.contents&&this.write(e.contents),e.children)for(let i of e.children)i&&this.writeBox(i);let n=this.pos,a=e.size??n-t;this.seek(t),this.writeBoxHeader(e,a),this.seek(n)}}writeBoxHeader(e,t){this.writeU32(e.largeSize?1:t),this.writeAscii(e.type),e.largeSize&&this.writeU64(t)}measureBoxHeader(e){return 8+(e.largeSize?8:0)}patchBox(e){let t=this.pos;this.seek(this.offsets.get(e)),this.writeBox(e),this.seek(t)}measureBox(e){if(e.contents&&!e.children)return this.measureBoxHeader(e)+e.contents.byteLength;{let t=this.measureBoxHeader(e);if(e.contents&&(t+=e.contents.byteLength),e.children)for(let n of e.children)n&&(t+=this.measureBox(n));return t}}};se=new WeakMap;xe=new WeakMap;var je,pe,Ne,De,Xe,bt,Ao=class extends sn{constructor(e){super(),b(this,Xe),b(this,je,void 0),b(this,pe,new ArrayBuffer(2**16)),b(this,Ne,new Uint8Array(r(this,pe))),b(this,De,0),G(this,je,e)}write(e){w(this,Xe,bt).call(this,this.pos+e.byteLength),r(this,Ne).set(e,this.pos),this.pos+=e.byteLength,G(this,De,Math.max(r(this,De),this.pos))}finalize(){w(this,Xe,bt).call(this,this.pos),r(this,je).buffer=r(this,pe).slice(0,Math.max(r(this,De),this.pos))}};je=new WeakMap;pe=new WeakMap;Ne=new WeakMap;De=new WeakMap;Xe=new WeakSet;bt=function(e){let t=r(this,pe).byteLength;for(;t<e;)t*=2;if(t===r(this,pe).byteLength)return;let n=new ArrayBuffer(t),a=new Uint8Array(n);a.set(r(this,Ne),0),G(this,pe,n),G(this,Ne,a)};var Bo=2**24,Fo=2,Ge,ue,Me,ae,L,Je,St,It,un,Ut,cn,Ie,et,Wt=class extends sn{constructor(e){var t,n;super(),b(this,Je),b(this,It),b(this,Ut),b(this,Ie),b(this,Ge,void 0),b(this,ue,[]),b(this,Me,void 0),b(this,ae,void 0),b(this,L,[]),G(this,Ge,e),G(this,Me,((t=e.options)==null?void 0:t.chunked)??!1),G(this,ae,((n=e.options)==null?void 0:n.chunkSize)??Bo)}write(e){r(this,ue).push({data:e.slice(),start:this.pos}),this.pos+=e.byteLength}flush(){var n,a;if(r(this,ue).length===0)return;let e=[],t=[...r(this,ue)].sort((i,o)=>i.start-o.start);e.push({start:t[0].start,size:t[0].data.byteLength});for(let i=1;i<t.length;i++){let o=e[e.length-1],l=t[i];l.start<=o.start+o.size?o.size=Math.max(o.size,l.start+l.data.byteLength-o.start):e.push({start:l.start,size:l.data.byteLength})}for(let i of e){i.data=new Uint8Array(i.size);for(let o of r(this,ue))i.start<=o.start&&o.start<i.start+i.size&&i.data.set(o.data,o.start-i.start);r(this,Me)?(w(this,Je,St).call(this,i.data,i.start),w(this,Ie,et).call(this)):(a=(n=r(this,Ge).options).onData)==null||a.call(n,i.data,i.start)}r(this,ue).length=0}finalize(){r(this,Me)&&w(this,Ie,et).call(this,!0)}};Ge=new WeakMap;ue=new WeakMap;Me=new WeakMap;ae=new WeakMap;L=new WeakMap;Je=new WeakSet;St=function(e,t){let n=r(this,L).findIndex(s=>s.start<=t&&t<s.start+r(this,ae));n===-1&&(n=w(this,Ut,cn).call(this,t));let a=r(this,L)[n],i=t-a.start,o=e.subarray(0,Math.min(r(this,ae)-i,e.byteLength));a.data.set(o,i);let l={start:i,end:i+o.byteLength};if(w(this,It,un).call(this,a,l),a.written[0].start===0&&a.written[0].end===r(this,ae)&&(a.shouldFlush=!0),r(this,L).length>Fo){for(let s=0;s<r(this,L).length-1;s++)r(this,L)[s].shouldFlush=!0;w(this,Ie,et).call(this)}o.byteLength<e.byteLength&&w(this,Je,St).call(this,e.subarray(o.byteLength),t+o.byteLength)};It=new WeakSet;un=function(e,t){let n=0,a=e.written.length-1,i=-1;for(;n<=a;){let o=Math.floor(n+(a-n+1)/2);e.written[o].start<=t.start?(n=o+1,i=o):a=o-1}for(e.written.splice(i+1,0,t),(i===-1||e.written[i].end<t.start)&&i++;i<e.written.length-1&&e.written[i].end>=e.written[i+1].start;)e.written[i].end=Math.max(e.written[i].end,e.written[i+1].end),e.written.splice(i+1,1)};Ut=new WeakSet;cn=function(e){let n={start:Math.floor(e/r(this,ae))*r(this,ae),data:new Uint8Array(r(this,ae)),written:[],shouldFlush:!1};return r(this,L).push(n),r(this,L).sort((a,i)=>a.start-i.start),r(this,L).indexOf(n)};Ie=new WeakSet;et=function(e=!1){var t,n;for(let a=0;a<r(this,L).length;a++){let i=r(this,L)[a];if(!(!i.shouldFlush&&!e)){for(let o of i.written)(n=(t=r(this,Ge).options).onData)==null||n.call(t,i.data.subarray(o.start,o.end),i.start+o.start);r(this,L).splice(a--,1)}}};var Po=class extends Wt{constructor(e){var t;super(new Gt({onData:(n,a)=>e.stream.write({type:"write",data:n,position:a}),chunked:!0,chunkSize:(t=e.options)==null?void 0:t.chunkSize}))}},xt=1e3,Do=["avc","hevc","vp9","av1"],Mo=["aac","opus"],Eo=2082844800,zo=["strict","offset","cross-track-offset"],h,y,tt,_,U,E,we,Ce,Nt,ce,fe,Ue,wt,fn,Tt,mn,Ht,pn,Ct,dn,Ot,hn,Ze,kt,$,ne,_t,vn,We,nt,at,Lt,Re,He,$e,Rt,Go=class{constructor(e){if(b(this,wt),b(this,Tt),b(this,Ht),b(this,Ct),b(this,Ot),b(this,Ze),b(this,$),b(this,_t),b(this,We),b(this,at),b(this,Re),b(this,$e),b(this,h,void 0),b(this,y,void 0),b(this,tt,void 0),b(this,_,void 0),b(this,U,null),b(this,E,null),b(this,we,Math.floor(Date.now()/1e3)+Eo),b(this,Ce,[]),b(this,Nt,1),b(this,ce,[]),b(this,fe,[]),b(this,Ue,!1),w(this,wt,fn).call(this,e),e.video=ze(e.video),e.audio=ze(e.audio),e.fastStart=ze(e.fastStart),this.target=e.target,G(this,h,{firstTimestampBehavior:"strict",...e}),e.target instanceof ko)G(this,y,new Ao(e.target));else if(e.target instanceof Gt)G(this,y,new Wt(e.target));else if(e.target instanceof Ro)G(this,y,new Po(e.target));else throw new Error(`Invalid target: ${e.target}`);w(this,Ct,dn).call(this),w(this,Tt,mn).call(this)}addVideoChunk(e,t,n,a){if(!(e instanceof EncodedVideoChunk))throw new TypeError("addVideoChunk's first argument (sample) must be of type EncodedVideoChunk.");if(t&&typeof t!="object")throw new TypeError("addVideoChunk's second argument (meta), when provided, must be an object.");if(n!==void 0&&(!Number.isFinite(n)||n<0))throw new TypeError("addVideoChunk's third argument (timestamp), when provided, must be a non-negative real number.");if(a!==void 0&&!Number.isFinite(a))throw new TypeError("addVideoChunk's fourth argument (compositionTimeOffset), when provided, must be a real number.");let i=new Uint8Array(e.byteLength);e.copyTo(i),this.addVideoChunkRaw(i,e.type,n??e.timestamp,e.duration,t,a)}addVideoChunkRaw(e,t,n,a,i,o){if(!(e instanceof Uint8Array))throw new TypeError("addVideoChunkRaw's first argument (data) must be an instance of Uint8Array.");if(t!=="key"&&t!=="delta")throw new TypeError("addVideoChunkRaw's second argument (type) must be either 'key' or 'delta'.");if(!Number.isFinite(n)||n<0)throw new TypeError("addVideoChunkRaw's third argument (timestamp) must be a non-negative real number.");if(!Number.isFinite(a)||a<0)throw new TypeError("addVideoChunkRaw's fourth argument (duration) must be a non-negative real number.");if(i&&typeof i!="object")throw new TypeError("addVideoChunkRaw's fifth argument (meta), when provided, must be an object.");if(o!==void 0&&!Number.isFinite(o))throw new TypeError("addVideoChunkRaw's sixth argument (compositionTimeOffset), when provided, must be a real number.");if(w(this,$e,Rt).call(this),!r(this,h).video)throw new Error("No video track declared.");if(typeof r(this,h).fastStart=="object"&&r(this,U).samples.length===r(this,h).fastStart.expectedVideoChunks)throw new Error(`Cannot add more video chunks than specified in 'fastStart' (${r(this,h).fastStart.expectedVideoChunks}).`);let l=w(this,Ze,kt).call(this,r(this,U),e,t,n,a,i,o);if(r(this,h).fastStart==="fragmented"&&r(this,E)){for(;r(this,fe).length>0&&r(this,fe)[0].decodeTimestamp<=l.decodeTimestamp;){let s=r(this,fe).shift();w(this,$,ne).call(this,r(this,E),s)}l.decodeTimestamp<=r(this,E).lastDecodeTimestamp?w(this,$,ne).call(this,r(this,U),l):r(this,ce).push(l)}else w(this,$,ne).call(this,r(this,U),l)}addAudioChunk(e,t,n){if(!(e instanceof EncodedAudioChunk))throw new TypeError("addAudioChunk's first argument (sample) must be of type EncodedAudioChunk.");if(t&&typeof t!="object")throw new TypeError("addAudioChunk's second argument (meta), when provided, must be an object.");if(n!==void 0&&(!Number.isFinite(n)||n<0))throw new TypeError("addAudioChunk's third argument (timestamp), when provided, must be a non-negative real number.");let a=new Uint8Array(e.byteLength);e.copyTo(a),this.addAudioChunkRaw(a,e.type,n??e.timestamp,e.duration,t)}addAudioChunkRaw(e,t,n,a,i){if(!(e instanceof Uint8Array))throw new TypeError("addAudioChunkRaw's first argument (data) must be an instance of Uint8Array.");if(t!=="key"&&t!=="delta")throw new TypeError("addAudioChunkRaw's second argument (type) must be either 'key' or 'delta'.");if(!Number.isFinite(n)||n<0)throw new TypeError("addAudioChunkRaw's third argument (timestamp) must be a non-negative real number.");if(!Number.isFinite(a)||a<0)throw new TypeError("addAudioChunkRaw's fourth argument (duration) must be a non-negative real number.");if(i&&typeof i!="object")throw new TypeError("addAudioChunkRaw's fifth argument (meta), when provided, must be an object.");if(w(this,$e,Rt).call(this),!r(this,h).audio)throw new Error("No audio track declared.");if(typeof r(this,h).fastStart=="object"&&r(this,E).samples.length===r(this,h).fastStart.expectedAudioChunks)throw new Error(`Cannot add more audio chunks than specified in 'fastStart' (${r(this,h).fastStart.expectedAudioChunks}).`);let o=w(this,Ze,kt).call(this,r(this,E),e,t,n,a,i);if(r(this,h).fastStart==="fragmented"&&r(this,U)){for(;r(this,ce).length>0&&r(this,ce)[0].decodeTimestamp<=o.decodeTimestamp;){let l=r(this,ce).shift();w(this,$,ne).call(this,r(this,U),l)}o.decodeTimestamp<=r(this,U).lastDecodeTimestamp?w(this,$,ne).call(this,r(this,E),o):r(this,fe).push(o)}else w(this,$,ne).call(this,r(this,E),o)}finalize(){if(r(this,Ue))throw new Error("Cannot finalize a muxer more than once.");if(r(this,h).fastStart==="fragmented"){for(let t of r(this,ce))w(this,$,ne).call(this,r(this,U),t);for(let t of r(this,fe))w(this,$,ne).call(this,r(this,E),t);w(this,at,Lt).call(this,!1)}else r(this,U)&&w(this,We,nt).call(this,r(this,U)),r(this,E)&&w(this,We,nt).call(this,r(this,E));let e=[r(this,U),r(this,E)].filter(Boolean);if(r(this,h).fastStart==="in-memory"){let t;for(let a=0;a<2;a++){let i=Ve(e,r(this,we)),o=r(this,y).measureBox(i);t=r(this,y).measureBox(r(this,_));let l=r(this,y).pos+o+t;for(let s of r(this,Ce)){s.offset=l;for(let{data:c}of s.samples)l+=c.byteLength,t+=c.byteLength}if(l<2**32)break;t>=2**32&&(r(this,_).largeSize=!0)}let n=Ve(e,r(this,we));r(this,y).writeBox(n),r(this,_).size=t,r(this,y).writeBox(r(this,_));for(let a of r(this,Ce))for(let i of a.samples)r(this,y).write(i.data),i.data=null}else if(r(this,h).fastStart==="fragmented"){let t=r(this,y).pos,n=go(e);r(this,y).writeBox(n);let a=r(this,y).pos-t;r(this,y).seek(r(this,y).pos-4),r(this,y).writeU32(a)}else{let t=r(this,y).offsets.get(r(this,_)),n=r(this,y).pos-t;r(this,_).size=n,r(this,_).largeSize=n>=2**32,r(this,y).patchBox(r(this,_));let a=Ve(e,r(this,we));if(typeof r(this,h).fastStart=="object"){r(this,y).seek(r(this,tt)),r(this,y).writeBox(a);let i=t-r(this,y).pos;r(this,y).writeBox(Da(i))}else r(this,y).writeBox(a)}w(this,Re,He).call(this),r(this,y).finalize(),G(this,Ue,!0)}};h=new WeakMap;y=new WeakMap;tt=new WeakMap;_=new WeakMap;U=new WeakMap;E=new WeakMap;we=new WeakMap;Ce=new WeakMap;Nt=new WeakMap;ce=new WeakMap;fe=new WeakMap;Ue=new WeakMap;wt=new WeakSet;fn=function(e){if(typeof e!="object")throw new TypeError("The muxer requires an options object to be passed to its constructor.");if(!(e.target instanceof lt))throw new TypeError("The target must be provided and an instance of Target.");if(e.video){if(!Do.includes(e.video.codec))throw new TypeError(`Unsupported video codec: ${e.video.codec}`);if(!Number.isInteger(e.video.width)||e.video.width<=0)throw new TypeError(`Invalid video width: ${e.video.width}. Must be a positive integer.`);if(!Number.isInteger(e.video.height)||e.video.height<=0)throw new TypeError(`Invalid video height: ${e.video.height}. Must be a positive integer.`);const t=e.video.rotation;if(typeof t=="number"&&![0,90,180,270].includes(t))throw new TypeError(`Invalid video rotation: ${t}. Has to be 0, 90, 180 or 270.`);if(Array.isArray(t)&&(t.length!==9||t.some(n=>typeof n!="number")))throw new TypeError(`Invalid video transformation matrix: ${t.join()}`);if(e.video.frameRate!==void 0&&(!Number.isInteger(e.video.frameRate)||e.video.frameRate<=0))throw new TypeError(`Invalid video frame rate: ${e.video.frameRate}. Must be a positive integer.`)}if(e.audio){if(!Mo.includes(e.audio.codec))throw new TypeError(`Unsupported audio codec: ${e.audio.codec}`);if(!Number.isInteger(e.audio.numberOfChannels)||e.audio.numberOfChannels<=0)throw new TypeError(`Invalid number of audio channels: ${e.audio.numberOfChannels}. Must be a positive integer.`);if(!Number.isInteger(e.audio.sampleRate)||e.audio.sampleRate<=0)throw new TypeError(`Invalid audio sample rate: ${e.audio.sampleRate}. Must be a positive integer.`)}if(e.firstTimestampBehavior&&!zo.includes(e.firstTimestampBehavior))throw new TypeError(`Invalid first timestamp behavior: ${e.firstTimestampBehavior}`);if(typeof e.fastStart=="object"){if(e.video){if(e.fastStart.expectedVideoChunks===void 0)throw new TypeError("'fastStart' is an object but is missing property 'expectedVideoChunks'.");if(!Number.isInteger(e.fastStart.expectedVideoChunks)||e.fastStart.expectedVideoChunks<0)throw new TypeError("'expectedVideoChunks' must be a non-negative integer.")}if(e.audio){if(e.fastStart.expectedAudioChunks===void 0)throw new TypeError("'fastStart' is an object but is missing property 'expectedAudioChunks'.");if(!Number.isInteger(e.fastStart.expectedAudioChunks)||e.fastStart.expectedAudioChunks<0)throw new TypeError("'expectedAudioChunks' must be a non-negative integer.")}}else if(![!1,"in-memory","fragmented"].includes(e.fastStart))throw new TypeError("'fastStart' option must be false, 'in-memory', 'fragmented' or an object.");if(e.minFragmentDuration!==void 0&&(!Number.isFinite(e.minFragmentDuration)||e.minFragmentDuration<0))throw new TypeError("'minFragmentDuration' must be a non-negative number.")};Tt=new WeakSet;mn=function(){var e;if(r(this,y).writeBox(Pa({holdsAvc:((e=r(this,h).video)==null?void 0:e.codec)==="avc",fragmented:r(this,h).fastStart==="fragmented"})),G(this,tt,r(this,y).pos),r(this,h).fastStart==="in-memory")G(this,_,gt(!1));else if(r(this,h).fastStart!=="fragmented"){if(typeof r(this,h).fastStart=="object"){let t=w(this,Ht,pn).call(this);r(this,y).seek(r(this,y).pos+t)}G(this,_,gt(!0)),r(this,y).writeBox(r(this,_))}w(this,Re,He).call(this)};Ht=new WeakSet;pn=function(){if(typeof r(this,h).fastStart!="object")return;let e=0,t=[r(this,h).fastStart.expectedVideoChunks,r(this,h).fastStart.expectedAudioChunks];for(let n of t)n&&(e+=8*Math.ceil(2/3*n),e+=4*n,e+=12*Math.ceil(2/3*n),e+=4*n,e+=8*n);return e+=4096,e};Ct=new WeakSet;dn=function(){if(r(this,h).video&&G(this,U,{id:1,info:{type:"video",codec:r(this,h).video.codec,width:r(this,h).video.width,height:r(this,h).video.height,rotation:r(this,h).video.rotation??0,decoderConfig:null},timescale:r(this,h).video.frameRate??57600,samples:[],finalizedChunks:[],currentChunk:null,firstDecodeTimestamp:void 0,lastDecodeTimestamp:-1,timeToSampleTable:[],compositionTimeOffsetTable:[],lastTimescaleUnits:null,lastSample:null,compactlyCodedChunkTable:[]}),r(this,h).audio&&(G(this,E,{id:r(this,h).video?2:1,info:{type:"audio",codec:r(this,h).audio.codec,numberOfChannels:r(this,h).audio.numberOfChannels,sampleRate:r(this,h).audio.sampleRate,decoderConfig:null},timescale:r(this,h).audio.sampleRate,samples:[],finalizedChunks:[],currentChunk:null,firstDecodeTimestamp:void 0,lastDecodeTimestamp:-1,timeToSampleTable:[],compositionTimeOffsetTable:[],lastTimescaleUnits:null,lastSample:null,compactlyCodedChunkTable:[]}),r(this,h).audio.codec==="aac")){let e=w(this,Ot,hn).call(this,2,r(this,h).audio.sampleRate,r(this,h).audio.numberOfChannels);r(this,E).info.decoderConfig={codec:r(this,h).audio.codec,description:e,numberOfChannels:r(this,h).audio.numberOfChannels,sampleRate:r(this,h).audio.sampleRate}}};Ot=new WeakSet;hn=function(e,t,n){let i=[96e3,88200,64e3,48e3,44100,32e3,24e3,22050,16e3,12e3,11025,8e3,7350].indexOf(t),o=n,l="";l+=e.toString(2).padStart(5,"0"),l+=i.toString(2).padStart(4,"0"),i===15&&(l+=t.toString(2).padStart(24,"0")),l+=o.toString(2).padStart(4,"0");let s=Math.ceil(l.length/8)*8;l=l.padEnd(s,"0");let c=new Uint8Array(l.length/8);for(let m=0;m<l.length;m+=8)c[m/8]=parseInt(l.slice(m,m+8),2);return c};Ze=new WeakSet;kt=function(e,t,n,a,i,o,l){let s=a/1e6,c=(a-(l??0))/1e6,m=i/1e6,f=w(this,_t,vn).call(this,s,c,e);return s=f.presentationTimestamp,c=f.decodeTimestamp,o!=null&&o.decoderConfig&&(e.info.decoderConfig===null?e.info.decoderConfig=o.decoderConfig:Object.assign(e.info.decoderConfig,o.decoderConfig)),{presentationTimestamp:s,decodeTimestamp:c,duration:m,data:t,size:t.byteLength,type:n,timescaleUnitsToNextSample:K(m,e.timescale)}};$=new WeakSet;ne=function(e,t){r(this,h).fastStart!=="fragmented"&&e.samples.push(t);const n=K(t.presentationTimestamp-t.decodeTimestamp,e.timescale);if(e.lastTimescaleUnits!==null){let i=K(t.decodeTimestamp,e.timescale,!1),o=Math.round(i-e.lastTimescaleUnits);if(e.lastTimescaleUnits+=o,e.lastSample.timescaleUnitsToNextSample=o,r(this,h).fastStart!=="fragmented"){let l=Qe(e.timeToSampleTable);l.sampleCount===1?(l.sampleDelta=o,l.sampleCount++):l.sampleDelta===o?l.sampleCount++:(l.sampleCount--,e.timeToSampleTable.push({sampleCount:2,sampleDelta:o}));const s=Qe(e.compositionTimeOffsetTable);s.sampleCompositionTimeOffset===n?s.sampleCount++:e.compositionTimeOffsetTable.push({sampleCount:1,sampleCompositionTimeOffset:n})}}else e.lastTimescaleUnits=0,r(this,h).fastStart!=="fragmented"&&(e.timeToSampleTable.push({sampleCount:1,sampleDelta:K(t.duration,e.timescale)}),e.compositionTimeOffsetTable.push({sampleCount:1,sampleCompositionTimeOffset:n}));e.lastSample=t;let a=!1;if(!e.currentChunk)a=!0;else{let i=t.presentationTimestamp-e.currentChunk.startTimestamp;if(r(this,h).fastStart==="fragmented"){let o=r(this,U)??r(this,E);const l=r(this,h).minFragmentDuration??1;e===o&&t.type==="key"&&i>=l&&(a=!0,w(this,at,Lt).call(this))}else a=i>=.5}a&&(e.currentChunk&&w(this,We,nt).call(this,e),e.currentChunk={startTimestamp:t.presentationTimestamp,samples:[]}),e.currentChunk.samples.push(t)};_t=new WeakSet;vn=function(e,t,n){var l,s;const a=r(this,h).firstTimestampBehavior==="strict",i=n.lastDecodeTimestamp===-1;if(a&&i&&t!==0)throw new Error(`The first chunk for your media track must have a timestamp of 0 (received DTS=${t}).Non-zero first timestamps are often caused by directly piping frames or audio data from a MediaStreamTrack into the encoder. Their timestamps are typically relative to the age of thedocument, which is probably what you want.

If you want to offset all timestamps of a track such that the first one is zero, set firstTimestampBehavior: 'offset' in the options.
`);if(r(this,h).firstTimestampBehavior==="offset"||r(this,h).firstTimestampBehavior==="cross-track-offset"){n.firstDecodeTimestamp===void 0&&(n.firstDecodeTimestamp=t);let c;r(this,h).firstTimestampBehavior==="offset"?c=n.firstDecodeTimestamp:c=Math.min(((l=r(this,U))==null?void 0:l.firstDecodeTimestamp)??1/0,((s=r(this,E))==null?void 0:s.firstDecodeTimestamp)??1/0),t-=c,e-=c}if(t<n.lastDecodeTimestamp)throw new Error(`Timestamps must be monotonically increasing (DTS went from ${n.lastDecodeTimestamp*1e6} to ${t*1e6}).`);return n.lastDecodeTimestamp=t,{presentationTimestamp:e,decodeTimestamp:t}};We=new WeakSet;nt=function(e){if(r(this,h).fastStart==="fragmented")throw new Error("Can't finalize individual chunks if 'fastStart' is set to 'fragmented'.");if(e.currentChunk){if(e.finalizedChunks.push(e.currentChunk),r(this,Ce).push(e.currentChunk),(e.compactlyCodedChunkTable.length===0||Qe(e.compactlyCodedChunkTable).samplesPerChunk!==e.currentChunk.samples.length)&&e.compactlyCodedChunkTable.push({firstChunk:e.finalizedChunks.length,samplesPerChunk:e.currentChunk.samples.length}),r(this,h).fastStart==="in-memory"){e.currentChunk.offset=0;return}e.currentChunk.offset=r(this,y).pos;for(let t of e.currentChunk.samples)r(this,y).write(t.data),t.data=null;w(this,Re,He).call(this)}};at=new WeakSet;Lt=function(e=!0){if(r(this,h).fastStart!=="fragmented")throw new Error("Can't finalize a fragment unless 'fastStart' is set to 'fragmented'.");let t=[r(this,U),r(this,E)].filter(s=>s&&s.currentChunk);if(t.length===0)return;let n=Aa(this,Nt)._++;if(n===1){let s=Ve(t,r(this,we),!0);r(this,y).writeBox(s)}let a=r(this,y).pos,i=Kt(n,t);r(this,y).writeBox(i);{let s=gt(!1),c=0;for(let f of t)for(let p of f.currentChunk.samples)c+=p.size;let m=r(this,y).measureBox(s)+c;m>=2**32&&(s.largeSize=!0,m=r(this,y).measureBox(s)+c),s.size=m,r(this,y).writeBox(s)}for(let s of t){s.currentChunk.offset=r(this,y).pos,s.currentChunk.moofOffset=a;for(let c of s.currentChunk.samples)r(this,y).write(c.data),c.data=null}let o=r(this,y).pos;r(this,y).seek(r(this,y).offsets.get(i));let l=Kt(n,t);r(this,y).writeBox(l),r(this,y).seek(o);for(let s of t)s.finalizedChunks.push(s.currentChunk),r(this,Ce).push(s.currentChunk),s.currentChunk=null;e&&w(this,Re,He).call(this)};Re=new WeakSet;He=function(){r(this,y)instanceof Wt&&r(this,y).flush()};$e=new WeakSet;Rt=function(){if(r(this,Ue))throw new Error("Cannot add new video or audio chunks after the file has been finalized.")};function Io(e,t){const n=e.find(a=>a.id===t);if(!n)throw new Error(`Unknown scene: ${t}. Use list_scenes to find scene IDs.`);return n}function Uo(e,t){for(const[n,a]of Object.entries(t)){const i=e.params.find(s=>s.id===n);if(!i)throw new Error(`Unknown parameter ${n} for ${e.id}.`);if(!Number.isFinite(a))throw new Error(`${n} must be a finite number.`);if(i.type!=="float"&&!Number.isInteger(a))throw new Error(`${n} must be an integer.`);const o=i.min??(i.type==="seed"?0:-1/0),l=i.max??(i.type==="seed"?999999:1/0);if(a<o||a>l)throw new Error(`${n} must be between ${o} and ${l}.`)}}function Wo(e){const{duration:t,fps:n,width:a,height:i}=e;if(!Number.isFinite(t)||t<1||t>3600)throw new Error("Duration must be between 1 and 3600 seconds.");if(![30,60].includes(n))throw new Error("FPS must be 30 or 60.");if(!Number.isInteger(a)||!Number.isInteger(i)||a<16||i<16||a>3840||i>2160||a%2||i%2)throw new Error("Video dimensions must be even integers from 16×16 through 3840×2160.")}async function No(e){const{canvas:t,render:n,sink:a,signal:i,progress:o,duration:l,fps:s,width:c,height:m}=e;let f,p,v=Promise.resolve(),S,x=!1;const R=()=>{x=!0};t.addEventListener("webglcontextlost",R);const F=()=>{if(i==null||i.throwIfAborted(),x)throw new Error("WebGL context was lost during export.");if(S)throw S};try{if(Wo(e),typeof VideoEncoder>"u"||typeof VideoFrame>"u")throw new Error("Video export requires WebCodecs in a supported Chrome or Edge browser.");const V={codec:c*m*s>1920*1080*30?"avc1.640034":"avc1.640028",width:c,height:m,bitrate:16e6,framerate:s};if(!(await VideoEncoder.isConfigSupported(V)).supported)throw new Error("H.264 encoding is unavailable at this resolution and frame rate.");const g=e.audio,M=g?Math.min(2,g.numberOfChannels):0,W=g?{codec:"mp4a.40.2",sampleRate:g.sampleRate,numberOfChannels:M,bitrate:192e3}:void 0;if(W&&(typeof AudioEncoder>"u"||typeof AudioData>"u"||!(await AudioEncoder.isConfigSupported(W)).supported))throw new Error("AAC soundtrack encoding is unavailable. Use a supported Chrome or Edge browser, or uncheck Include soundtrack in video.");F();const be=new Gt({chunked:!0,chunkSize:1024*1024,onData(B,oe){const te=B.slice();v=v.then(async()=>{F(),await a.write(te,oe)}).catch(re=>{S??(S=re)})}}),Be=new Go({target:be,video:{codec:"avc",width:c,height:m,frameRate:s},fastStart:!1,audio:g?{codec:"aac",sampleRate:g.sampleRate,numberOfChannels:M}:void 0,firstTimestampBehavior:"offset"});f=new VideoEncoder({output:(B,oe)=>{try{Be.addVideoChunk(B,oe)}catch(te){S??(S=te)}},error:B=>{S??(S=B)}}),f.configure(V),W&&(p=new AudioEncoder({output(B,oe){try{Be.addAudioChunk(B,oe)}catch(te){S??(S=te)}},error(B){S??(S=B)}}),p.configure(W));let ee=0;const Fe=g?Math.round(l*g.sampleRate):0,O=Math.ceil(l*s);for(let B=0;B<O;B++){F(),n(B/s,c,m);const oe=new VideoFrame(t,{timestamp:Math.round(B*1e6/s),duration:Math.round((B+1)*1e6/s)-Math.round(B*1e6/s)});try{f.encode(oe,{keyFrame:B%(s*2)===0})}finally{oe.close()}if(g&&p){const te=Math.min(Fe,Math.ceil((B+1)/s*g.sampleRate));for(;ee<te;){for(;p.encodeQueueSize>=8;)await new Promise(Se=>setTimeout(Se,0)),F();const re=Math.min(1024,Fe-ee),Xt=new Float32Array(re*M);for(let Se=0;Se<M;Se++){const ct=g.getChannelData(Se);for(let Oe=0;Oe<re;Oe++){const $t=ee+Oe;Xt[Se*re+Oe]=e.loopAudio?ct[$t%ct.length]:ct[$t]??0}}const Zt=new AudioData({format:"f32-planar",sampleRate:g.sampleRate,numberOfFrames:re,numberOfChannels:M,timestamp:Math.round(ee*1e6/g.sampleRate),data:Xt});try{p.encode(Zt)}finally{Zt.close()}ee+=re}}(f.encodeQueueSize>=8||B%s===s-1)&&await f.flush(),await v,F(),o==null||o(B+1,O),await new Promise(te=>setTimeout(te,0))}await f.flush(),await(p==null?void 0:p.flush()),F(),Be.finalize(),await v,F(),await a.close()}catch(q){throw S??(S=q),await v,await a.abort().catch(()=>{}),q}finally{f&&f.state!=="closed"&&f.close(),p&&p.state!=="closed"&&p.close(),t.removeEventListener("webglcontextlost",R)}}function Ho(e){var s;const t=new URLSearchParams(location.hash.slice(1)).get("mcp");if(!t||location.hostname!=="127.0.0.1")return;const n=document.createElement("div");n.className="panel-section small",n.textContent="MCP: connecting…",(s=document.querySelector(".panel"))==null||s.prepend(n);let a=!1,i,o;const l=()=>{const c=new AbortController,m=new URL("/control",location.href);m.protocol="ws:",m.searchParams.set("token",t),i=new WebSocket(m);const f=v=>{i.readyState===WebSocket.OPEN&&i.send(JSON.stringify(v))},p={signal:c.signal,progress:(v,S,x)=>f({event:"progress",jobId:v,completed:S,total:x}),sink:v=>({async write(S,x){const R=await fetch(`/exports/${encodeURIComponent(v)}?offset=${x}`,{method:"PUT",headers:{Authorization:`Bearer ${t}`,"Content-Type":"application/octet-stream"},body:S.slice().buffer,signal:c.signal});if(!R.ok)throw new Error(`Video upload failed: ${await R.text()}`)},close:async()=>{},abort:async()=>{}})};i.addEventListener("open",()=>{n.textContent="MCP: connected"}),i.addEventListener("message",async v=>{let S;try{S=JSON.parse(String(v.data))}catch{return}if(!(typeof S.id!="string"||typeof S.command!="string"))try{f({id:S.id,result:await e(S,p)})}catch(x){f({id:S.id,error:x instanceof Error?x.message:String(x)})}}),i.addEventListener("close",v=>{c.abort(new Error("MCP browser connection closed.")),n.textContent=v.code===1008?"MCP: another tab is already connected":"MCP: disconnected",!a&&v.code!==1008&&(o=window.setTimeout(l,2e3))}),i.addEventListener("error",()=>{n.textContent="MCP: connection unavailable"})};l(),window.addEventListener("pagehide",()=>{a=!0,clearTimeout(o),i.close()},{once:!0})}const yn=document.querySelector("#app");if(!yn)throw new Error("Missing #app root element");yn.innerHTML=`
  <div class="app-shell">
    <div class="layout">
      <aside class="panel">
        <div class="panel-section">
          <div class="section-title">Scenes</div>
          <select class="scene-select" id="scene-list"></select>
        </div>
        <div class="panel-section">
          <div class="section-title">Controls</div>
          <div class="panel-actions" id="panel-actions"></div>
          <div class="control-list" id="control-list"></div>
        </div>
        <div class="panel-section">
          <div class="section-title">Record</div>
          <div class="rec-row">
            <button class="ghost small" id="rec-btn">Record</button>
            <span class="rec-badge hidden" id="rec-badge"></span>
          </div>
        </div>
        <div class="panel-section">
          <div class="section-title">Export video</div>
          <div class="offline-controls">
            <div class="offline-row">
              <label>Duration</label>
              <input type="number" id="offline-duration" value="10" min="1" max="3600" step="1" />
              <span class="offline-unit">sec</span>
            </div>
            <div class="offline-row">
              <label>FPS</label>
              <select id="offline-fps">
                <option value="30">30</option>
                <option value="60" selected>60</option>
              </select>
            </div>
            <div class="offline-row">
              <label>Resolution</label>
              <select id="offline-res">
                <option value="1280x720">720p</option>
                <option value="1920x1080" selected>1080p</option>
                <option value="2560x1440">1440p</option>
                <option value="3840x2160">4K</option>
              </select>
            </div>
            <button class="ghost small" id="offline-btn">Export MP4</button>
            <div class="offline-progress hidden" id="offline-progress">
              <div class="offline-progress-bar" id="offline-bar"></div>
            </div>
            <div class="offline-status hidden" id="offline-status"></div>
          </div>
        </div>
        <div class="panel-section small">
          <div class="section-title">Keys</div>
          <div class="key-help" id="key-help"></div>
        </div>
      </aside>
      <main class="stage">
        <canvas id="gl-canvas"></canvas>
        <button class="sidebar-toggle" data-action="toggle-sidebar"></button>
        <div class="hud">
          <div class="hud-title" id="hud-title"></div>
          <div class="hud-desc" id="hud-desc"></div>
        </div>
      </main>
    </div>
  </div>
`;const I=document.querySelector("#gl-canvas"),Te=document.querySelector("#scene-list"),At=document.querySelector("#control-list"),Ye=document.querySelector("#panel-actions"),Ee=document.querySelector("#key-help"),ot=document.querySelector("#hud-title"),gn=document.querySelector("#hud-desc"),rt=document.querySelector("[data-action='toggle-sidebar']"),qt=document.querySelector(".stage");if(!I||!Te||!At||!Ye||!Ee||!ot||!gn||!rt||!qt)throw new Error("Missing required UI elements");const u=I.getContext("webgl2",{antialias:!0});if(!u)throw qt.innerHTML=`
    <div class="fallback">
      <h2>WebGL2 unavailable</h2>
      <p>Your browser or GPU does not expose WebGL2. Try a different browser.</p>
    </div>
  `,new Error("WebGL2 unavailable");const Oo=u.getExtension("EXT_color_buffer_float"),st=!!Oo;u.disable(u.DEPTH_TEST);u.disable(u.BLEND);const Bt=Un(u),z=new En,ie=new Nn(u,Bt),de=Hn(z,ie,()=>{ie.reset(),le(H.id),ut=performance.now()}),bn=new Map,Sn={},ve={},xn={},Ft=new Map;for(const e of ye){const t=ht(u,yt,e.fragment),n=new Set;n.add(e.resolutionUniform),n.add(e.timeUniform),e.loopUniform&&n.add(e.loopUniform),e.stateful&&(n.add(e.passUniform??"uPass"),n.add(e.stateUniform??"uState"),n.add(e.gridUniform??"uGridSize"));for(const l of e.params)n.add(l.uniform);const a=vt(u,t,Array.from(n));bn.set(e.id,{program:t,uniforms:a});const i={},o={};for(const l of e.params)i[l.id]=l,o[l.id]=l.type==="seed"?Math.floor(Math.random()*1e6):l.value;Sn[e.id]=i,ve[e.id]={...o},xn[e.id]={...o}}let H=ye[0],Pt={},ut=performance.now(),it=0,mt=null,pt=null,me=null,_e=[],wn=0,Ke=null,ge=!1;function _o(){const e=["video/webm;codecs=vp9","video/webm;codecs=vp8","video/webm","video/mp4"];for(const t of e)if(MediaRecorder.isTypeSupported(t))return t;return""}function Lo(e){return e.startsWith("video/mp4")?"mp4":"webm"}function qo(e){const t=Math.floor(e/1e3),n=String(Math.floor(t/60)).padStart(2,"0"),a=String(t%60).padStart(2,"0");return`${n}:${a}`}function Vo(){const e=document.getElementById("rec-badge");!e||!ge||(e.textContent=`⏺ ${qo(performance.now()-wn)}`)}async function jo(){var n;if(de.loading){alert("Wait for soundtrack analysis to finish.");return}if(de.includeAudio&&z.buffer&&z.player.paused)try{await z.play()}catch(a){alert(`Cannot play soundtrack: ${a instanceof Error?a.message:a}`);return}const e=_o();if(!e){alert("Recording is not supported in this browser.");return}const t=I.captureStream(60);if(de.includeAudio&&z.buffer)for(const a of((n=z.stream)==null?void 0:n.getAudioTracks())??[])t.addTrack(a.clone());_e=[],me=new MediaRecorder(t,{mimeType:e,videoBitsPerSecond:16e6}),me.ondataavailable=a=>{a.data.size>0&&_e.push(a.data)},me.onstop=()=>{const a=Lo(e),i=new Blob(_e,{type:e}),o=URL.createObjectURL(i),l=document.createElement("a");l.href=o,l.download=`${H.id}-${Date.now()}.${a}`,l.click(),URL.revokeObjectURL(o),_e=[],t.getTracks().forEach(s=>s.stop())},me.start(500),ge=!0,wn=performance.now(),Tn(),Ke=window.setInterval(Vo,250)}function Xo(){me&&me.state!=="inactive"&&me.stop(),ge=!1,Ke!==null&&(clearInterval(Ke),Ke=null),Tn()}function Zo(){ge?Xo():jo()}function Tn(){const e=document.getElementById("rec-btn"),t=document.getElementById("rec-badge");!e||!t||(ge?(e.textContent="Stop",e.classList.add("recording"),t.classList.remove("hidden")):(e.textContent="Record",e.classList.remove("recording"),t.classList.add("hidden"),t.textContent=""))}let Q=!1;function Dt(e){rt.classList.toggle("hidden",e)}function $o(){Dt(!1),pt!==null&&window.clearTimeout(pt),pt=window.setTimeout(()=>{Dt(!0)},2500)}function Cn(){const e=document.body.classList.contains("sidebar-collapsed");rt.textContent=e?">>":"<<"}function Yo(){var e;(e=ot.parentElement)==null||e.classList.remove("hidden"),mt!==null&&window.clearTimeout(mt),mt=window.setTimeout(()=>{var t;(t=ot.parentElement)==null||t.classList.add("hidden")},1e4)}function Qt(e){const t=u.createTexture();if(!t)throw new Error("Failed to create state texture");return u.bindTexture(u.TEXTURE_2D,t),u.texParameteri(u.TEXTURE_2D,u.TEXTURE_MIN_FILTER,u.NEAREST),u.texParameteri(u.TEXTURE_2D,u.TEXTURE_MAG_FILTER,u.NEAREST),u.texParameteri(u.TEXTURE_2D,u.TEXTURE_WRAP_S,u.REPEAT),u.texParameteri(u.TEXTURE_2D,u.TEXTURE_WRAP_T,u.REPEAT),u.texImage2D(u.TEXTURE_2D,0,u.RGBA16F,e,e,0,u.RGBA,u.HALF_FLOAT,null),u.bindTexture(u.TEXTURE_2D,null),t}function Ko(e){const t=Qt(e),n=Qt(e),a=u.createFramebuffer(),i=u.createFramebuffer();if(!a||!i)throw new Error("Failed to create framebuffer");return u.bindFramebuffer(u.FRAMEBUFFER,a),u.framebufferTexture2D(u.FRAMEBUFFER,u.COLOR_ATTACHMENT0,u.TEXTURE_2D,t,0),u.bindFramebuffer(u.FRAMEBUFFER,i),u.framebufferTexture2D(u.FRAMEBUFFER,u.COLOR_ATTACHMENT0,u.TEXTURE_2D,n,0),u.bindFramebuffer(u.FRAMEBUFFER,null),{size:e,textures:[t,n],fbos:[a,i],index:0,needsInit:!0}}function kn(e){if(!e.stateful)return null;let t=Ft.get(e.id);const n=e.bufferSize??192;return(!t||t.size!==n)&&(t=Ko(n),Ft.set(e.id,t)),t}function le(e){const t=Ft.get(e);t&&(t.needsInit=!0,t.lastTime=void 0)}function Qo(e,t){let n=t;return e.min!==void 0&&(n=Math.max(e.min,n)),e.max!==void 0&&(n=Math.min(e.max,n)),e.type==="int"&&(n=Math.round(n)),n}function Rn(e,t){if(e.type==="int")return String(Math.round(t));const n=e.step??.01,a=n<1?Math.min(4,Math.max(2,Math.ceil(-Math.log10(n)))):0;return t.toFixed(a)}function Jo(e){return e.length===1?e.toLowerCase():e}function ei(e){return e instanceof HTMLInputElement||e instanceof HTMLTextAreaElement||e instanceof HTMLSelectElement}function Ae(e,t,n,a=!0){const i=Sn[e][t];if(!i)return;const o=Qo(i,n);if(ve[e][t]=o,e===H.id&&a){const l=Pt[t];l!=null&&l.range&&(l.range.value=String(o)),l!=null&&l.number&&(l.number.value=Rn(i,o))}}function An(e){var t;for(const n of((t=ye.find(a=>a.id===e))==null?void 0:t.params)??[])n.type==="seed"&&Ae(e,n.id,Math.floor(Math.random()*1e6));le(e)}function Bn(e){const t=xn[e];for(const[n,a]of Object.entries(t))Ae(e,n,a,!0);le(e)}function ti(){Te.innerHTML="";for(const e of ye){const t=document.createElement("option");t.value=e.id,t.textContent=e.name,Te.appendChild(t)}Te.addEventListener("change",()=>{Vt(Te.value)})}function ni(e){Ye.innerHTML="";const t=document.createElement("button");if(t.className="ghost small",t.textContent="Reset",t.addEventListener("click",()=>Bn(e.id)),Ye.appendChild(t),e.params.some(a=>a.type==="seed")){const a=document.createElement("button");a.className="ghost small",a.textContent="Reseed",a.addEventListener("click",()=>An(e.id)),Ye.appendChild(a)}}function ai(e){At.innerHTML="",Pt={};for(const t of e.params){if(t.type==="seed")continue;const n=document.createElement("div");n.className="control";const a=document.createElement("div");a.className="control-header";const i=document.createElement("label");if(i.textContent=t.label,a.appendChild(i),t.key){const c=document.createElement("span");c.className="key-cap",c.textContent=`${t.key.inc.toUpperCase()}/${t.key.dec.toUpperCase()}`,a.appendChild(c)}const o=document.createElement("div");o.className="control-inputs";const l=document.createElement("input");l.type="range",l.min=String(t.min??0),l.max=String(t.max??1),l.step=String(t.step??(t.type==="int"?1:.01)),l.value=String(ve[e.id][t.id]),l.addEventListener("input",c=>{const m=Number(c.target.value);Number.isNaN(m)||Ae(e.id,t.id,m)});const s=document.createElement("input");s.type="number",s.min=l.min,s.max=l.max,s.step=l.step,s.value=Rn(t,ve[e.id][t.id]),s.addEventListener("input",c=>{const m=Number(c.target.value);Number.isNaN(m)||Ae(e.id,t.id,m)}),o.appendChild(l),o.appendChild(s),n.appendChild(a),n.appendChild(o),At.appendChild(n),Pt[t.id]={range:l,number:s}}}function oi(e){Ee.innerHTML="";for(const t of e.params){if(!t.key||t.type==="seed")continue;const n=document.createElement("div");n.className="key-row",n.textContent=`${t.key.inc.toUpperCase()}/${t.key.dec.toUpperCase()}  ${t.label}`,Ee.appendChild(n)}Ee.childElementCount||(Ee.textContent="No mapped keys for this scene.")}function Vt(e){const t=ye.find(n=>n.id===e);t&&(H=t,ie.reset(),t.stateful&&(kn(t),le(t.id)),ot.textContent=t.name,gn.textContent=t.description,Yo(),ni(t),ai(t),oi(t),Te.value=t.id)}function ii(e){if(Q||ei(e.target))return;const t=Jo(e.key),n=H.params;for(const a of n){if(!a.key||a.type==="seed")continue;const i=t===a.key.inc,o=t===a.key.dec;if(!i&&!o)continue;const l=e.shiftKey&&a.key.shiftStep?a.key.shiftStep:a.key.step,c=ve[H.id][a.id]+l*(i?1:-1);Ae(H.id,a.id,c),e.preventDefault();break}}function Le(e,t,n,a,i){const o=ve[e.id],l=t.uniforms,s=l[e.resolutionUniform];s&&u.uniform2f(s,a,i);const c=l[e.timeUniform];if(c)if(e.timeMode==="phase"){const f=e.loopDuration??8,p=n%f/f;u.uniform1f(c,p)}else if(e.timeMode==="looped"){const f=e.loopDuration??8,p=n%f;if(u.uniform1f(c,p),e.loopUniform){const v=l[e.loopUniform];v&&u.uniform1f(v,f)}}else u.uniform1f(c,n);const m={};for(const f of e.params){const p=l[f.uniform],v=o[f.id];if(f.component!==void 0){const S=m[f.uniform]??[0,0,0];S[f.component]=v,m[f.uniform]=S;continue}p&&(f.type==="int"?u.uniform1i(p,Math.round(v)):u.uniform1f(p,v))}for(const[f,p]of Object.entries(m)){const v=l[f];v&&u.uniform3f(v,p[0],p[1],p[2])}}function dt(e,t,n,a){const i=t.uniforms[e.passUniform??"uPass"];i&&u.uniform1i(i,a);const o=t.uniforms[e.gridUniform??"uGridSize"];o&&u.uniform2f(o,n.size,n.size);const l=t.uniforms[e.stateUniform??"uState"];l&&u.uniform1i(l,0)}function li(e,t,n,a,i){u.bindFramebuffer(u.FRAMEBUFFER,i);const o=bn.get(e.id);if(o){if(e.stateful){if(!st)return;const l=kn(e);if(!l)return;const s=()=>l.textures[l.index],c=()=>l.fbos[(l.index+1)%2];u.useProgram(o.program),u.bindVertexArray(Bt),l.needsInit&&(u.bindFramebuffer(u.FRAMEBUFFER,c()),u.viewport(0,0,l.size,l.size),u.activeTexture(u.TEXTURE0),u.bindTexture(u.TEXTURE_2D,s()),Le(e,o,t,n,a),dt(e,o,l,2),u.drawArrays(u.TRIANGLES,0,3),l.index=(l.index+1)%2,l.needsInit=!1),l.lastTime!==t&&(u.bindFramebuffer(u.FRAMEBUFFER,c()),u.viewport(0,0,l.size,l.size),u.activeTexture(u.TEXTURE0),u.bindTexture(u.TEXTURE_2D,s()),Le(e,o,t,n,a),dt(e,o,l,0),u.drawArrays(u.TRIANGLES,0,3),l.index=(l.index+1)%2,l.lastTime=t),u.bindFramebuffer(u.FRAMEBUFFER,i),u.viewport(0,0,n,a),u.clearColor(0,0,0,1),u.clear(u.COLOR_BUFFER_BIT),u.activeTexture(u.TEXTURE0),u.bindTexture(u.TEXTURE_2D,s()),Le(e,o,t,n,a),dt(e,o,l,1),u.drawArrays(u.TRIANGLES,0,3);return}u.viewport(0,0,n,a),u.clearColor(0,0,0,1),u.clear(u.COLOR_BUFFER_BIT),u.useProgram(o.program),u.bindVertexArray(Bt),Le(e,o,t,n,a),u.drawArrays(u.TRIANGLES,0,3)}}let Jt=0;function Fn(e,t,n,a){!Q&&z.buffer&&t<Jt&&(le(e.id),ie.reset()),Q||(Jt=t);const i=ie.begin(n,a);li(e,t,n,a,i),i&&ie.finish(t,z.sample(t),z.history,!!z.buffer)}function jt(e){if(Q)return;const t=z.buffer?z.player.currentTime:(e-ut)/1e3;de.update();const{width:n,height:a}=In(I);Fn(H,t,n,a),it=requestAnimationFrame(jt)}async function Pn(e,t,n,a){if(Q||ge||de.loading)throw await t.abort(),new Error(de.loading?"Wait for soundtrack analysis to finish.":"Stop the current recording or export before exporting video.");if(u.isContextLost())throw await t.abort(),new Error("WebGL context is lost. Reload the browser tab.");const i=H;if(i.stateful&&!st)throw await t.abort(),new Error("This scene requires floating-point WebGL render targets.");const o=!!z.buffer&&!z.player.paused;z.player.pause(),ie.reset(),Q=!0,cancelAnimationFrame(it);const l=document.querySelector(".panel");l.inert=!0;const s={width:I.width,height:I.height,styleW:I.style.width,styleH:I.style.height},c=document.getElementById("offline-progress"),m=document.getElementById("offline-bar"),f=document.getElementById("offline-status");c==null||c.classList.remove("hidden"),f==null||f.classList.remove("hidden");try{I.width=e.width,I.height=e.height,I.style.width=e.width+"px",I.style.height=e.height+"px",le(i.id),await No({...e,canvas:I,sink:t,signal:n,audio:de.includeAudio?z.buffer:void 0,loopAudio:z.player.loop,render(p,v,S){Fn(i,p,v,S),u.finish()},progress(p,v){m&&(m.style.width=p/v*100+"%"),f&&(f.textContent="Rendering frame "+p+"/"+v),(p%e.fps===0||p===v)&&(a==null||a(p,v))}}),f&&(f.textContent="Video saved.")}catch(p){throw f&&(f.textContent=n!=null&&n.aborted?"Export cancelled.":"Export failed: "+(p instanceof Error?p.message:String(p))),p}finally{I.width=s.width,I.height=s.height,I.style.width=s.styleW,I.style.height=s.styleH,le(i.id),l.inert=!1,Q=!1,ut=performance.now(),ie.reset(),o&&await z.play().catch(console.error),it=requestAnimationFrame(jt)}}async function ri(e,t,n,a,i){let o;try{o=await window.showSaveFilePicker({suggestedName:e.id+"-"+a+"x"+i+"-"+n+"fps-"+t+"s.mp4",types:[{description:"MP4 Video",accept:{"video/mp4":[".mp4"]}}]})}catch(l){l instanceof DOMException&&l.name==="AbortError"||alert(l instanceof Error?l.message:String(l));return}try{const l=await o.createWritable();await Pn({duration:t,fps:n,width:a,height:i},{write:(s,c)=>l.write({type:"write",position:c,data:s.slice().buffer}),close:()=>l.close(),abort:()=>l.abort()})}catch(l){console.error("Video export failed:",l)}}function qe(){return{sceneId:H.id,name:H.name,values:{...ve[H.id]},recording:ge,exporting:Q,capabilities:{floatTargets:st,webCodecs:typeof VideoEncoder<"u",contextLost:u.isContextLost()}}}let Pe;Ho(async({command:e,args:t},n)=>{if(e==="get_state")return qe();if(e==="cancel_export")return Pe&&Pe.jobId===t.jobId&&Pe.controller.abort(new Error("Export cancelled.")),qe();if(Q)throw new Error("Wait for the video export to finish or cancel it before editing the scene.");if(u.isContextLost())throw new Error("WebGL context is lost. Reload the browser tab.");if(e==="export_video"){const i=String(t.jobId),o=new AbortController,l=()=>o.abort(new Error("MCP disconnected during export."));n.signal.addEventListener("abort",l,{once:!0}),n.signal.aborted&&l(),Pe={jobId:i,controller:o};try{return await Pn({duration:Number(t.duration),fps:Number(t.fps),width:Number(t.width),height:Number(t.height)},n.sink(i),o.signal,(s,c)=>n.progress(i,s,c)),qe()}finally{n.signal.removeEventListener("abort",l),Pe=void 0}}const a=Io(ye,String(t.sceneId));if(e==="select_scene"){if(a.stateful&&!st)throw new Error("This scene requires floating-point WebGL render targets.");Vt(a.id)}else{if(a.id!==H.id)throw new Error("The active scene changed. Read get_state before editing it.");if(e==="set_parameters"){const i=t.values;Uo(a,i);for(const[o,l]of Object.entries(i))Ae(a.id,o,l);a.params.some(o=>o.type==="seed"&&Object.prototype.hasOwnProperty.call(i,o.id))&&le(a.id)}else if(e==="reset_scene")Bn(a.id);else if(e==="reseed_scene")An(a.id);else throw new Error("Unknown browser command: "+e)}return qe()});rt.addEventListener("click",()=>{document.body.classList.toggle("sidebar-collapsed"),Cn()});qt.addEventListener("mousemove",()=>{$o()});document.addEventListener("keydown",ii);document.addEventListener("visibilitychange",()=>{document.hidden||(ut=performance.now())});var en;(en=document.getElementById("rec-btn"))==null||en.addEventListener("click",Zo);var tn;(tn=document.getElementById("offline-btn"))==null||tn.addEventListener("click",()=>{if(Q)return;const e=document.getElementById("offline-duration"),t=document.getElementById("offline-fps"),n=document.getElementById("offline-res"),a=Math.max(1,Math.min(3600,Number((e==null?void 0:e.value)??10))),i=Number((t==null?void 0:t.value)??60),[o,l]=((n==null?void 0:n.value)??"1920x1080").split("x").map(Number);ri(H,a,i,o,l)});ti();Vt(H.id);Cn();Dt(!0);it=requestAnimationFrame(jt);
