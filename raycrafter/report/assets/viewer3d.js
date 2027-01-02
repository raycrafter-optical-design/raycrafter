// The 3D view of the RayCrafter HTML report (see raycrafter/report/viewer_3d.py). It draws the
// scene embedded in the page, in the format described in raycrafter/core/scene.py, with
// three.js. It looks and fits like the app's 3D view (raycrafter/gui/view_3d.py).
import * as THREE from 'three';
import { OrbitControls } from 'three-orbit-controls';

const FIELD_OF_VIEW_DEG = 30;   // horizontal
const FIT_MARGIN = 1.08;        // room left round the scene when a view is chosen
const MAX_ELEVATION_DEG = 89.9; // straight down would leave "which way is up?" undecided

// Where the user left the camera, kept for this tab, so that reloading the page (as the live
// report does after each change) does not move it.
const CAMERA_KEY = 'raycrafter-camera:' + location.pathname;

const box = document.getElementById('viewer3d');
const message = document.getElementById('viewer3d-message');
const data = globalThis.raycrafterScene;  // unpacked by viewer3d_boot.js

// The axis runs across the screen: the bench's (x, y, z) are drawn at (z, x, y), z being up.
function toView(flat) {
  const points = new Float32Array(flat.length);
  for (let i = 0; i < flat.length; i += 3) {
    points.set([flat[i + 2], flat[i], flat[i + 1]], i);
  }
  return points;
}

function geometryOf(flat) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(toView(flat), 3));
  return geometry;
}

// One object of the scene: its translucent meshes, which ignore depth so that glass never hides
// what is behind it, and its solid polylines.
function drawingsOf(item) {
  const drawings = [];
  const surface = new THREE.MeshBasicMaterial({
    color: item.colour, opacity: item.opacity, transparent: true, side: THREE.DoubleSide,
    depthTest: false, depthWrite: false,
  });
  for (const mesh of item.meshes) {
    const geometry = geometryOf(mesh.vertices);
    geometry.setIndex(mesh.faces);
    drawings.push(new THREE.Mesh(geometry, surface));
  }
  const stroke = new THREE.LineBasicMaterial({ color: item.colour });
  for (const line of item.lines) {
    drawings.push(new THREE.Line(geometryOf(line), stroke));
  }
  return drawings;
}

function show() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setClearColor('#fbf4e4');  // palette.PAPER, as the figures'
  box.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const bench = new THREE.Group();  // everything drawn: turned as one when the bench lies down
  scene.add(bench);
  const parts = [];  // each scene object with the drawings made of it
  for (const item of data.objects) {
    const drawings = drawingsOf(item);
    bench.add(...drawings);
    parts.push({ item, drawings });
  }
  const bounds = new THREE.Box3();
  const centre = new THREE.Vector3();
  const size = new THREE.Vector3();

  // A design folded upwards is laid on its side in the 3D view, a quarter turn about the optical
  // axis, so that its length runs across the page (core/scene_camera.py, to_view); the named
  // views show it upright.
  let lying = false;
  function layDown(lies) {
    lying = lies;
    bench.rotation.x = lies ? -Math.PI / 2 : 0;
    bench.updateMatrixWorld(true);
    bounds.setFromObject(bench);
    bounds.getCenter(centre);
    bounds.getSize(size);
  }
  layDown(data.opening_view_lies);

  const camera = new THREE.PerspectiveCamera();
  camera.up.set(0, 0, 1);
  camera.near = size.length() / 1000;
  camera.far = size.length() * 100;
  const controls = new OrbitControls(camera, renderer.domElement);
  const render = () => renderer.render(scene, camera);
  controls.addEventListener('change', render);

  // The standard view last chosen, or null once the user has moved the camera by hand.
  let chosenView = '3D';
  controls.addEventListener('start', () => { chosenView = null; });

  // A section cut: everything beyond the slider's position across the bench (its x) is clipped.
  // Of a bench lying down that is the vertical, cut from the top, where the camera looks from.
  const cut = document.getElementById('section-cut');
  const plane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
  function applyCut() {
    if (!cut) return;
    const share = Number(cut.value) / 100;
    renderer.clippingPlanes = share >= 1 ? [] : [plane];
    const axis = lying ? 'z' : 'y';
    plane.normal.set(0, lying ? 0 : -1, lying ? -1 : 0);
    plane.constant = bounds.min[axis] + share * (bounds.max[axis] - bounds.min[axis]);
    render();
  }

  // Look from one of the standard views, as far away as it takes to see the whole bounding box.
  function setView(name) {
    chosenView = name;
    layDown(name === '3D' && data.opening_view_lies);
    applyCut();
    const [azimuth, elevation] = data.views[name].map(THREE.MathUtils.degToRad);
    const limit = THREE.MathUtils.degToRad(MAX_ELEVATION_DEG);
    const height = Math.min(elevation, limit);
    const toCamera = new THREE.Vector3(Math.cos(height) * Math.cos(azimuth),
      Math.cos(height) * Math.sin(azimuth), Math.sin(height));
    const right = new THREE.Vector3(-Math.sin(azimuth), Math.cos(azimuth), 0);
    const up = new THREE.Vector3().crossVectors(toCamera, right);
    const tanHalfWidth = Math.tan(THREE.MathUtils.degToRad(FIELD_OF_VIEW_DEG) / 2);
    const tanHalfHeight = tanHalfWidth / camera.aspect;
    let distance = 0;
    for (let corner = 0; corner < 8; corner++) {
      const offset = new THREE.Vector3((corner & 1 ? 0.5 : -0.5) * size.x,
        (corner & 2 ? 0.5 : -0.5) * size.y, (corner & 4 ? 0.5 : -0.5) * size.z);
      distance = Math.max(distance, offset.dot(toCamera) + Math.max(
        Math.abs(offset.dot(right)) / tanHalfWidth, Math.abs(offset.dot(up)) / tanHalfHeight));
    }
    camera.position.copy(centre).addScaledVector(toCamera, FIT_MARGIN * distance);
    controls.target.copy(centre);
    controls.update();
    render();
  }

  function resize() {
    const width = box.clientWidth, height = box.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height;
    // three.js takes the vertical angle; the horizontal one is what stays fixed here.
    const tanHalfWidth = Math.tan(THREE.MathUtils.degToRad(FIELD_OF_VIEW_DEG) / 2);
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(tanHalfWidth / camera.aspect));
    camera.updateProjectionMatrix();
    render();
  }

  function saveCamera() {
    sessionStorage.setItem(CAMERA_KEY, JSON.stringify({
      view: chosenView, position: camera.position.toArray(), target: controls.target.toArray(),
      lying,
    }));
  }

  // A standard view is fitted afresh, as the design may have changed; a camera moved by hand
  // is put back exactly.
  function restoreCamera() {
    const saved = JSON.parse(sessionStorage.getItem(CAMERA_KEY));
    if (!saved || saved.view) {
      setView(saved ? saved.view : '3D');
      return;
    }
    chosenView = null;
    layDown(Boolean(saved.lying));
    applyCut();
    camera.position.fromArray(saved.position);
    controls.target.fromArray(saved.target);
    controls.update();
    render();
  }

  // What is shown: the layers (kinds of object) and, for rays, the fields chosen in the row of
  // fields at the top of the page (report.js sets raycrafterHiddenFields and tells us).
  const hiddenKinds = new Set();
  function applyVisibility() {
    const hiddenFields = globalThis.raycrafterHiddenFields || new Set();
    for (const { item, drawings } of parts) {
      const field = /^Field (\d+)$/.exec(item.name);
      const hidden = hiddenKinds.has(item.kind) || (item.kind === 'rays' && field && hiddenFields.has(Number(field[1])));
      for (const drawing of drawings) drawing.visible = !hidden;
    }
    render();
  }
  document.querySelectorAll('.layer').forEach(button => {
    button.addEventListener('click', () => {
      const on = button.getAttribute('aria-pressed') !== 'true';
      button.setAttribute('aria-pressed', String(on));
      for (const kind of button.dataset.layer.split(' ')) {
        if (on) hiddenKinds.delete(kind); else hiddenKinds.add(kind);
      }
      applyVisibility();
    });
  });
  window.addEventListener('raycrafter:fields', applyVisibility);

  if (cut) cut.addEventListener('input', applyCut);

  const snapshot = document.getElementById('snapshot');
  if (snapshot) snapshot.addEventListener('click', () => {
    render();
    const link = document.createElement('a');
    link.download = 'raycrafter-3d.png';
    link.href = renderer.domElement.toDataURL('image/png');
    link.click();
  });

  resize();
  restoreCamera();
  applyVisibility();
  window.addEventListener('pagehide', saveCamera);
  new ResizeObserver(resize).observe(box);
  document.querySelectorAll('[data-view]').forEach(button => {
    button.addEventListener('click', () => setView(button.dataset.view));
  });
  message.hidden = true;
}

try {
  show();
} catch (error) {
  message.textContent = 'The 3D view needs a browser with WebGL, which is not available here.';
}
