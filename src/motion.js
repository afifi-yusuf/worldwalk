// Steering by moving the phone: hold it up like a window and turn around.
//
// The phone reports which way it is held (deviceorientation). From that comes
// the direction its back camera would look: how far that direction has turned
// since the last frame moves the travel line, and its height sets the pitch.
// Only changes of heading are used, so it does not matter which way the phone
// calls north, and dragging still works on top.
//
// It is on by default on phones, with a button to switch it off. iPhones only
// hand out orientation after asking, and only from a tap, so there it starts
// at the first tap on the page.

import * as THREE from 'three';

const DEG = Math.PI / 180;
const STORED = 'worldwalk.motion';
const SMOOTHING = 20; // per second; higher follows the phone more tightly
const BACK = new THREE.Quaternion(-Math.SQRT1_2, 0, 0, Math.SQRT1_2); // look out of the back of the phone, not its top edge
const Z = new THREE.Vector3(0, 0, 1);

// button: the toggle. onEnable: called when steering starts.
// Returns { active, pitch, update(dt) }.
export function initMotion({ button, onEnable }) {
  const forced = new URLSearchParams(location.search).has('motion'); // to try it on a desktop with emulated sensors
  const supported = 'DeviceOrientationEvent' in window && window.isSecureContext && (forced || window.matchMedia('(pointer: coarse)').matches);
  const motion = { active: false, pitch: 0, update: () => 0 };
  if (!supported) return motion;

  const target = new THREE.Quaternion();
  const current = new THREE.Quaternion();
  const screenTurn = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const dir = new THREE.Vector3();
  let heard = false; // an orientation has arrived
  let anchored = false; // lastYaw is valid
  let lastYaw = 0;
  let timer = 0;

  function onOrientation(e) {
    if (e.alpha === null || e.beta === null || e.gamma === null) return;
    const screenAngle = (screen.orientation?.angle ?? window.orientation ?? 0) * DEG;
    euler.set(e.beta * DEG, e.alpha * DEG, -e.gamma * DEG, 'YXZ');
    target.setFromEuler(euler).multiply(BACK).multiply(screenTurn.setFromAxisAngle(Z, -screenAngle));
    if (!heard) current.copy(target);
    heard = true;
  }

  function show(label) {
    button.textContent = label ?? 'Motion';
    button.setAttribute('aria-pressed', String(motion.active));
  }

  function disable(label) {
    window.removeEventListener('deviceorientation', onOrientation);
    clearTimeout(timer);
    motion.active = false;
    show(label);
  }

  // quiet: started without being asked, so a phone with nothing to report
  // just carries on as before instead of saying so.
  async function enable(quiet = false) {
    try {
      // iOS asks the person; everywhere else there is nothing to ask.
      if (typeof DeviceOrientationEvent.requestPermission === 'function' && (await DeviceOrientationEvent.requestPermission()) !== 'granted') {
        return disable('Motion blocked'), false;
      }
    } catch {
      return disable(quiet ? undefined : 'Motion blocked'), false; // iOS, when not called from a tap
    }
    heard = anchored = false;
    window.addEventListener('deviceorientation', onOrientation);
    motion.active = true;
    show();
    onEnable?.();
    // A laptop with a touch screen has the event but nothing to report.
    timer = setTimeout(() => !heard && disable(quiet ? undefined : 'No motion sensor'), 2500);
    return true;
  }

  // How far the phone has turned to the right since the last call, in radians.
  motion.update = (dt) => {
    if (!motion.active || !heard) return 0;
    current.slerp(target, 1 - Math.exp(-dt * SMOOTHING));
    dir.set(0, 0, -1).applyQuaternion(current);
    motion.pitch = Math.asin(THREE.MathUtils.clamp(dir.y, -1, 1));
    // Pointing nearly straight up or down, the heading swings wildly: hold it.
    if (Math.hypot(dir.x, dir.z) < 0.25) return (anchored = false), 0;
    const yaw = Math.atan2(dir.x, -dir.z);
    const turned = anchored ? Math.atan2(Math.sin(yaw - lastYaw), Math.cos(yaw - lastYaw)) : 0;
    lastYaw = yaw;
    anchored = true;
    return turned;
  };

  button.hidden = false;
  show();
  button.addEventListener('click', () => {
    const want = !motion.active;
    if (want) enable();
    else disable();
    localStorage.setItem(STORED, want ? '1' : '0');
  });
  // On unless it was switched off here before. Where the browser will only
  // start it from a tap (iOS), it begins with the first one: choosing a city, say.
  if (localStorage.getItem(STORED) !== '0') {
    enable(true).then((started) => {
      if (started) return;
      const start = (e) => {
        document.removeEventListener('click', start, true);
        if (!motion.active && !button.contains(e.target)) enable(true);
      };
      document.addEventListener('click', start, true);
    });
  }
  return motion;
}
