// worldwalk in a headset.
//
// On a screen you drag and the picture turns. In a headset the picture is
// fixed to the room and you turn: every degree your head turns is a degree
// along the travel line, so the seam to the next stop stays put in the room
// and you walk your gaze through it. Nothing is ever rotated for you, which
// keeps it comfortable; the thumbstick snap-turns for people who are seated.
//
// The panorama is the same shader as on screen, compiled with XR defined: it
// takes each pixel's direction from the eye's own view and projection, and
// measures headings from where the head faces (uHeadYaw), so everything the
// shader does relative to the view centre still holds.

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { fetchProfile } from 'three/examples/jsm/libs/motion-controllers.module.js';

const DEG = Math.PI / 180;
const TAU = 2 * Math.PI;
const SNAP = 30 * DEG; // one flick of the thumbstick
const JUMP = 45 * DEG; // a bigger change in one frame is a recentre or lost tracking, not a turn
// The depth comes from one camera, so the further an eye gets from where it
// stood, the more it sees of what was never photographed. The head may lean
// this far from the panorama's centre, in metres (?lean= in centimetres), with
// a soft edge; stereo comes on top, from each eye's own place.
const LEAN = leanParam(5);
const DRIFT = 3; // seconds the centre takes to come back under a head that stays put
const LEAVE_HOLD = 0.5; // seconds B or Y is held to leave VR
const LEAVE_HINT = 'Hold B or Y to leave VR';
const HINT_FOR = 10; // seconds the hint shows after coming in
const SETTLE = 0.35; // seconds the screen's view takes to catch up with the head
const SCREEN_FOV = 62 * DEG; // the screen's view, top to bottom...
const SCREEN_ACROSS = 100 * DEG; // ...and at most this across, so a wide window is not stretched at its sides
const SCREEN_LINES = 1080; // at most, so it costs little next to the headset's own frames
const SCREEN_TILT = 0.5; // the screen's view tilts this much as far up and down as the head, so the HUD stays in it
const wrap = (a) => ((((a + Math.PI) % TAU) + TAU) % TAU) - Math.PI;

function leanParam(centimetres) {
  const value = new URLSearchParams(location.search).get('lean');
  const asked = value === null || value === '' ? NaN : Number(value);
  return (Number.isFinite(asked) ? Math.max(0, asked) : centimetres) / 100;
}

export function initXr({ renderer, material, geometry, button, onSelect }) {
  renderer.xr.enabled = true;
  // Only the head's orientation matters, so the simplest space will do.
  renderer.xr.setReferenceSpaceType('local');

  const panoMaterial = new THREE.ShaderMaterial({
    uniforms: material.uniforms, // shared, so one set of values drives both
    vertexShader: material.vertexShader,
    fragmentShader: material.fragmentShader,
    defines: { XR: '' },
    depthTest: false,
    depthWrite: false,
  });
  const scene = new THREE.Scene();
  const pano = new THREE.Mesh(geometry, panoMaterial);
  pano.frustumCulled = false;
  pano.renderOrder = -1; // it fills the view without depth, so it goes first and the rest on top
  scene.add(pano);
  scene.add(...createControllers(renderer));
  // Replaced by the headset's own eyes while presenting; used as a stand-in
  // head by preview() otherwise.
  const camera = new THREE.PerspectiveCamera(70, 1, 0.05, 100);
  const hud = createHud();
  scene.add(hud.mesh);

  let lastYaw = null;
  let previewing = false;
  // The panoramas were taken from where your head was when you came in;
  // with depth, leaning away from there moves you through the street.
  // anchor is that place; it drifts after the head, so wherever you settle
  // becomes the centre and only the head's movements from there show depth.
  let centred = false;
  const anchor = new THREE.Vector3();
  let inSession = 0; // seconds since coming in
  let leaveHeld = 0; // seconds B or Y has been held
  const stickHeld = new WeakMap();
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const position = new THREE.Vector3();
  const offset = new THREE.Vector3();

  // While you are in the headset the page shows a steadier view of where you
  // look, to watch or record: level (no roll), easing after the head over
  // SETTLE seconds, with a screen's field of view. It is the same scene from a
  // camera at the head, so depth, the HUD and the controllers are all there.
  const screenView = new THREE.PerspectiveCamera(SCREEN_FOV / DEG, 16 / 9, 0.05, 100);
  const level = new THREE.Quaternion();
  const levelEuler = new THREE.Euler();
  let screenViewSet = false;

  // Heading of the head, to the right of the space's forward, ignoring pitch and roll.
  function headOf(q, at) {
    euler.setFromQuaternion(q, 'YXZ');
    return { yaw: -euler.y, position: at };
  }

  function head(frame) {
    if (!renderer.xr.isPresenting) return previewing ? headOf(camera.quaternion, camera.position) : null;
    const pose = frame?.getViewerPose(renderer.xr.getReferenceSpace());
    if (!pose) return null;
    const { orientation: o, position: p } = pose.transform;
    return headOf(quaternion.set(o.x, o.y, o.z, o.w), position.set(p.x, p.y, p.z));
  }

  // Eases the screen's view after the head (whose pose head() just read).
  function follow(dt) {
    levelEuler.setFromQuaternion(quaternion, 'YXZ');
    levelEuler.x *= SCREEN_TILT;
    levelEuler.z = 0;
    level.setFromEuler(levelEuler);
    if (!screenViewSet) {
      screenView.position.copy(position);
      screenView.quaternion.copy(level);
      screenViewSet = true;
      return;
    }
    const k = 1 - Math.exp(-dt / SETTLE);
    screenView.position.lerp(position, k);
    screenView.quaternion.slerp(level, k);
  }

  // B or Y, held: the second face button of an xr-standard controller.
  function leaving(session) {
    for (const source of session?.inputSources ?? []) {
      const buttons = source.gamepad?.mapping === 'xr-standard' ? source.gamepad.buttons : null;
      if (buttons?.[5]?.pressed) return true;
    }
    return false;
  }

  function snapTurns(session) {
    let turned = 0;
    for (const source of session?.inputSources ?? []) {
      const axes = source.gamepad?.axes;
      if (!axes) continue;
      const x = axes.length >= 4 ? axes[2] : (axes[0] ?? 0); // xr-standard: thumbstick, else touchpad
      const held = stickHeld.get(source);
      if (!held && Math.abs(x) > 0.7) {
        turned += Math.sign(x) * SNAP;
        stickHeld.set(source, true);
      } else if (held && Math.abs(x) < 0.3) {
        stickHeld.set(source, false);
      }
    }
    return turned;
  }

  // ---- entering and leaving ------------------------------------------------

  const label = () => (button.textContent = renderer.xr.isPresenting ? 'Exit VR' : 'Enter VR');
  label();
  // Shown everywhere so it can be found, but greyed out, with the reason on
  // hover, until the browser says it can show VR; a headset that connects
  // while the page is open brings it on.
  const available = (supported) => {
    button.setAttribute('aria-disabled', String(!supported));
    button.title = supported ? '' : 'Needs a VR headset';
  };
  const check = () => navigator.xr?.isSessionSupported('immersive-vr').then(available).catch(() => {});
  available(false);
  check();
  navigator.xr?.addEventListener?.('devicechange', check);
  button.addEventListener('click', async () => {
    if (button.getAttribute('aria-disabled') === 'true') return;
    const current = renderer.xr.getSession();
    if (current) return void current.end();
    try {
      // three.js draws through a projection layer whenever the browser has
      // layers, and that needs the feature asked for, as its VRButton does.
      const session = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['layers'] });
      // ?xrscale=0.8 draws the headset's frames at 80% of the size it asks
      // for: headroom when the GPU cannot keep up (a heavy shader, a recording).
      renderer.xr.setFramebufferScaleFactor(Number(new URLSearchParams(location.search).get('xrscale')) || 1);
      await renderer.xr.setSession(withoutUngrantedLayers(session));
    } catch (error) {
      console.error('Could not enter VR', error);
    }
  });
  renderer.xr.addEventListener('sessionstart', () => {
    lastYaw = null;
    centred = false;
    inSession = 0;
    leaveHeld = 0;
    hud.reset();
    label();
    screenViewSet = false;
    document.body.classList.add('in-vr');
    // The trigger switches depth off and on, to show what it adds.
    if (onSelect) renderer.xr.getSession().addEventListener('select', onSelect);
    // Recentring moves the room under you: the panoramas move with it.
    renderer.xr.getReferenceSpace()?.addEventListener?.('reset', () => (centred = false));
  });
  renderer.xr.addEventListener('sessionend', () => {
    lastYaw = null;
    label();
    document.body.classList.remove('in-vr');
  });
  // The page's controls are hidden while presenting; Escape on the computer ends it.
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && renderer.xr.isPresenting) renderer.xr.getSession().end();
  });

  return {
    scene,
    camera,
    // True while the headset (or the preview stand-in) is the view.
    get active() {
      return renderer.xr.isPresenting || previewing;
    },
    // Once a frame, before drawing: how far the view turned to the right since
    // the last frame, in radians, by head and by thumbstick.
    update(frame, dt) {
      const now = head(frame);
      if (!now) return 0;
      let turned = 0;
      if (lastYaw !== null) {
        const d = wrap(now.yaw - lastYaw);
        if (Math.abs(d) < JUMP) turned += d;
      }
      lastYaw = now.yaw;
      if (!centred) {
        anchor.copy(now.position);
        centred = true;
      }
      if (renderer.xr.isPresenting) anchor.lerp(now.position, 1 - Math.exp(-dt / DRIFT));
      // The head is drawn at most LEAN from the centre, easing into it, so
      // leaning further takes the street with you. The eyes keep their places
      // either side of the head, and so their depth.
      offset.subVectors(now.position, anchor);
      const away = offset.length();
      const drawn = LEAN > 0 ? LEAN * Math.tanh(away / LEAN) : 0;
      material.uniforms.uCentre.value.copy(now.position).addScaledVector(offset, away > 1e-6 ? -drawn / away : 0);
      if (renderer.xr.isPresenting) {
        const session = renderer.xr.getSession();
        turned += snapTurns(session);
        inSession += dt;
        leaveHeld = leaving(session) ? leaveHeld + dt : 0;
        if (leaveHeld > LEAVE_HOLD) {
          leaveHeld = -Infinity; // once
          session.end();
        }
      }
      material.uniforms.uHeadYaw.value = now.yaw;
      hud.follow(now, dt);
      if (renderer.xr.isPresenting) follow(dt);
      return turned;
    },
    // Once a frame after the headset's own drawing: the view on the page.
    // Every frame, so a recording of it at 60 fps is smooth; at 1080 lines it
    // is a tenth of what the headset's two eyes cost.
    spectate() {
      if (!renderer.xr.isPresenting || !screenViewSet) return;
      const canvas = renderer.domElement;
      const scale = Math.min(window.devicePixelRatio || 1, SCREEN_LINES / Math.max(1, canvas.clientHeight));
      const width = Math.max(1, Math.round(canvas.clientWidth * scale));
      const height = Math.max(1, Math.round(canvas.clientHeight * scale));
      // three.js sized the canvas to the headset's frames and will not resize
      // it while presenting; it ignores the canvas until the session ends,
      // when it puts the size back.
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      screenView.aspect = width / height;
      screenView.fov = Math.min(SCREEN_FOV, 2 * Math.atan(Math.tan(SCREEN_ACROSS / 2) / screenView.aspect)) / DEG;
      screenView.updateProjectionMatrix();
      screenView.updateMatrixWorld();
      const target = renderer.getRenderTarget();
      renderer.xr.enabled = false; // draw with this camera, to the page
      renderer.setRenderTarget(null);
      renderer.setViewport(0, 0, width, height);
      renderer.render(scene, screenView);
      renderer.xr.enabled = true;
      renderer.setRenderTarget(target);
    },
    // The headset's lines of text, or null; for its first seconds the
    // headset also says how to leave.
    show(lines) {
      const hint = renderer.xr.isPresenting && inSession < HINT_FOR ? LEAVE_HINT : '';
      hud.show(lines || hint ? { kicker: '', place: '', next: '', ...lines, hint } : null);
    },
    // A development aid for working without a headset: draw the headset's
    // path on the screen, with the stand-in head looking yaw degrees to the
    // right and pitch degrees up, and standing at [x, y, z] metres from where
    // the panoramas were taken. preview(null) goes back to the normal view.
    preview(yaw, pitch = 0, fov = 70, aspect = 1, at = [0, 0, 0]) {
      previewing = yaw !== null && yaw !== undefined;
      if (!previewing) return void (lastYaw = null);
      anchor.set(0, 0, 0);
      centred = true;
      camera.position.set(...at);
      camera.rotation.set(pitch * DEG, -yaw * DEG, 0, 'YXZ');
      camera.fov = fov;
      camera.aspect = aspect;
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
    },
  };
}

// ---- heads-up text -----------------------------------------------------------

// The place and the way on, written low in front of you. It stays where it is
// while you look around and only drifts after you once you have turned well
// away, so it never swims with your head. No card behind it: a shadow keeps
// it readable over any sky, as on the screen.
const DISTANCE = 1.6; // metres
const DROP = 22 * DEG; // below the horizon
const SLACK = 28 * DEG; // how far you can turn before it follows

// three.js (r169) takes the projection-layer path whenever the session has
// renderState.layers, without checking that 'layers' was granted. Chrome on
// Windows has the property but did not grant the feature, and through
// SteamVR the layer never reaches the headset: not one frame, so the headset
// reports the page as not responding. Unless layers were granted, hide them
// so three.js draws into a plain XRWebGLLayer, which every browser shows.
function withoutUngrantedLayers(session) {
  if (session.renderState.layers === undefined || session.enabledFeatures?.includes('layers')) return session;
  const renderState = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(session), 'renderState')?.get;
  if (!renderState) return session;
  Object.defineProperty(session, 'renderState', {
    get: () => new Proxy(renderState.call(session), { get: (state, key) => (key === 'layers' ? undefined : Reflect.get(state, key, state)) }),
  });
  return session;
}

// The controllers, so you can see your hands in the street: the model the
// WebXR input profiles have for what the browser says the controller is (a
// generic one if none), and a short pointer that fades out. They are the only
// lit things here, so the lights are theirs.
const PROFILES = 'https://cdn.jsdelivr.net/npm/@webxr-input-profiles/assets@1.0/dist/profiles';

function createControllers(renderer) {
  const loader = new GLTFLoader();
  const assets = new Map(); // model URL -> its loading glTF
  const sky = new THREE.HemisphereLight(0xffffff, 0x445566, 3);
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(0.5, 1, 0.3);
  const ray = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -0.6)]);
  ray.setAttribute('color', new THREE.Float32BufferAttribute([1, 1, 1, 0.5, 1, 1, 1, 0], 4));
  const rayMaterial = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false });
  const objects = [sky, sun];
  for (let i = 0; i < 2; i++) {
    const grip = renderer.xr.getControllerGrip(i);
    grip.add(controllerModel(grip));
    const pointer = renderer.xr.getController(i);
    pointer.add(new THREE.Line(ray, rayMaterial));
    objects.push(grip, pointer);
  }
  return objects;

  // A browser may report a controller once, drop it and report it again as
  // something else (Chrome through SteamVR does), and the models load at
  // their own pace. Only the latest connection's model is shown: three.js's
  // XRControllerModelFactory kept both and drew two controllers in one hand.
  function controllerModel(grip) {
    const holder = new THREE.Group();
    let latest = 0;
    grip.addEventListener('connected', async ({ data: source }) => {
      const mine = ++latest;
      holder.clear();
      if (!source.gripSpace) return; // a tracked hand has no controller to show
      try {
        const { assetPath } = await fetchProfile(source, PROFILES, 'generic-trigger');
        if (!assets.has(assetPath)) assets.set(assetPath, loader.loadAsync(assetPath));
        const asset = await assets.get(assetPath);
        if (mine === latest) holder.add(asset.scene.clone());
      } catch (error) {
        console.warn('No model for this controller', error);
      }
    });
    grip.addEventListener('disconnected', () => {
      latest++;
      holder.clear();
    });
    return holder;
  }
}

function createHud() {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 384;
  const context = canvas.getContext('2d');
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1.0, 0.375),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthTest: false, depthWrite: false })
  );
  mesh.renderOrder = 1;
  mesh.frustumCulled = false;
  mesh.visible = false;

  let shown = '';
  let lines = null;
  let heading = null;
  let following = false;

  function draw() {
    const { kicker, place, next, hint } = lines;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.textAlign = 'center';
    context.textBaseline = 'alphabetic';
    context.shadowColor = 'rgba(0, 0, 0, 0.75)';
    context.shadowBlur = 16;
    const text = (string, font, colour, y) => {
      context.font = font;
      context.fillStyle = colour;
      // Twice, so the shadow is dark enough over bright skies.
      context.fillText(string, canvas.width / 2, y);
      context.fillText(string, canvas.width / 2, y);
    };
    if (kicker) text(kicker, '500 40px "Barlow Condensed", "Arial Narrow", sans-serif', 'oklch(0.84 0.14 88)', 66);
    if (place) text(place.toUpperCase(), '600 112px "Barlow Condensed", "Arial Narrow", sans-serif', 'oklch(0.97 0 0)', 176);
    if (next) text(next, '500 44px Barlow, system-ui, sans-serif', 'oklch(0.97 0 0 / 0.86)', 258);
    if (hint) text(hint, '500 34px Barlow, system-ui, sans-serif', 'oklch(0.97 0 0 / 0.7)', 336);
    texture.needsUpdate = true;
  }

  // Draw again once the web fonts have arrived.
  document.fonts?.ready.then(() => lines && draw());

  return {
    mesh,
    reset() {
      heading = null;
      following = false;
    },
    show(next) {
      const key = next ? `${next.kicker}|${next.place}|${next.next}|${next.hint}` : '';
      if (key === shown) return;
      shown = key;
      lines = next;
      mesh.visible = Boolean(next);
      if (next) draw();
    },
    follow(head, dt) {
      if (heading === null) heading = head.yaw;
      const off = wrap(head.yaw - heading);
      if (Math.abs(off) > SLACK) following = true;
      if (following) {
        heading += off * Math.min(1, dt * 3);
        if (Math.abs(off) < 2 * DEG) following = false;
      }
      const flat = Math.cos(DROP) * DISTANCE;
      const at = head.position;
      mesh.position.set(at.x + Math.sin(heading) * flat, at.y - Math.sin(DROP) * DISTANCE, at.z - Math.cos(heading) * flat);
      mesh.lookAt(at);
    },
  };
}
