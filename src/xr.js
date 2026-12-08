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

const DEG = Math.PI / 180;
const TAU = 2 * Math.PI;
const SNAP = 30 * DEG; // one flick of the thumbstick
const JUMP = 45 * DEG; // a bigger change in one frame is a recentre or lost tracking, not a turn
const REACH = 0.5; // metres you can lean away before the street comes with you
const wrap = (a) => ((((a + Math.PI) % TAU) + TAU) % TAU) - Math.PI;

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
  scene.add(pano);
  // Replaced by the headset's own eyes while presenting; used as a stand-in
  // head by preview() otherwise.
  const camera = new THREE.PerspectiveCamera(70, 1, 0.05, 100);
  const hud = createHud();
  scene.add(hud.mesh);

  let lastYaw = null;
  let previewing = false;
  // The panoramas were taken from where your head was when you came in;
  // with depth, leaning away from there moves you through the street.
  let centred = false;
  const stickHeld = new WeakMap();
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const position = new THREE.Vector3();
  const offset = new THREE.Vector3();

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
  button.hidden = true;
  navigator.xr
    ?.isSessionSupported('immersive-vr')
    .then((supported) => (button.hidden = !supported))
    .catch(() => {});
  button.addEventListener('click', async () => {
    const current = renderer.xr.getSession();
    if (current) return void current.end();
    try {
      // three.js draws through a projection layer whenever the browser has
      // layers, and that needs the feature asked for, as its VRButton does.
      const session = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['layers'] });
      await renderer.xr.setSession(session);
    } catch (error) {
      console.error('Could not enter VR', error);
    }
  });
  renderer.xr.addEventListener('sessionstart', () => {
    lastYaw = null;
    centred = false;
    hud.reset();
    label();
    // The trigger switches depth off and on, to show what it adds.
    if (onSelect) renderer.xr.getSession().addEventListener('select', onSelect);
    // Recentring moves the room under you: the panoramas move with it.
    renderer.xr.getReferenceSpace()?.addEventListener?.('reset', () => (centred = false));
  });
  renderer.xr.addEventListener('sessionend', () => {
    lastYaw = null;
    label();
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
      const centre = material.uniforms.uCentre.value;
      if (!centred) {
        centre.copy(now.position);
        centred = true;
      }
      // Beyond REACH the centre is dragged along behind the head, so the
      // street comes with you; both eyes keep their own places, and so depth.
      const away = offset.subVectors(now.position, centre).length();
      if (away > REACH) centre.addScaledVector(offset, 1 - REACH / away);
      if (renderer.xr.isPresenting) turned += snapTurns(renderer.xr.getSession());
      material.uniforms.uHeadYaw.value = now.yaw;
      hud.follow(now, dt);
      return turned;
    },
    show: (lines) => hud.show(lines),
    // A development aid for working without a headset: draw the headset's
    // path on the screen, with the stand-in head looking yaw degrees to the
    // right and pitch degrees up, and standing at [x, y, z] metres from where
    // the panoramas were taken. preview(null) goes back to the normal view.
    preview(yaw, pitch = 0, fov = 70, aspect = 1, at = [0, 0, 0]) {
      previewing = yaw !== null && yaw !== undefined;
      if (!previewing) return void (lastYaw = null);
      material.uniforms.uCentre.value.set(0, 0, 0);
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

function createHud() {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 320;
  const context = canvas.getContext('2d');
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1.0, 0.3125),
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
    const { kicker, place, next } = lines;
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
    text(kicker, '500 40px "Barlow Condensed", "Arial Narrow", sans-serif', 'oklch(0.84 0.14 88)', 66);
    text(place.toUpperCase(), '600 112px "Barlow Condensed", "Arial Narrow", sans-serif', 'oklch(0.97 0 0)', 176);
    if (next) text(next, '500 44px Barlow, system-ui, sans-serif', 'oklch(0.97 0 0 / 0.86)', 258);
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
      const key = next ? `${next.kicker}|${next.place}|${next.next}` : '';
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
