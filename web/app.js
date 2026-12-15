// RavenScope 3D viewer. Receives frames from the server over a WebSocket and draws
// the room, sensor nodes, radio links, the 3D motion image and tracked bodies.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- renderer
const host = $('scene');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
host.appendChild(renderer.domElement);

const labels = new CSS2DRenderer();
labels.setSize(innerWidth, innerHeight);
Object.assign(labels.domElement.style, { position: 'absolute', top: '0', left: '0', pointerEvents: 'none' });
host.appendChild(labels.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x06080c);
scene.fog = new THREE.Fog(0x06080c, 12, 26);

const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 100);
camera.position.set(5.5, 5.2, 6.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0.8, 0);
controls.maxPolarAngle = Math.PI * 0.49;
controls.autoRotateSpeed = 0.6;

scene.add(new THREE.AmbientLight(0x8899bb, 0.6));
const sun = new THREE.DirectionalLight(0xffffff, 0.8);
sun.position.set(3, 8, 4);
scene.add(sun);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  labels.setSize(innerWidth, innerHeight);
});

// ------------------------------------------------------------------- state
let room = null;            // config from server
let roomGroup = null;       // everything that depends on the room layout
let linkLines = null;
let voxelMesh = null;
let voxelCenters = null;    // Float32Array of three.js positions
const tracks = new Map();   // id -> { group, target, label, trail, trailPts, seen }
const ghosts = new Map();   // simulated ground truth
const motionHistory = [];

// Server coordinates are metres with z up and the origin at a floor corner.
// three.js uses y up; centre the room on the origin.
function toThree(x, y, z) {
  return new THREE.Vector3(x - room.size[0] / 2, z, y - room.size[1] / 2);
}

function label(text, cls) {
  const el = document.createElement('div');
  el.className = `label ${cls}`;
  el.textContent = text;
  return new CSS2DObject(el);
}

// --------------------------------------------------------------- the room
function buildRoom(cfg) {
  if (roomGroup) {
    roomGroup.traverse((o) => { if (o.isCSS2DObject) o.element.remove(); });
    scene.remove(roomGroup);
  }
  for (const t of tracks.values()) removeTrack(t);
  tracks.clear();
  for (const g of ghosts.values()) removeTrack(g);
  ghosts.clear();

  room = cfg;
  roomGroup = new THREE.Group();
  scene.add(roomGroup);
  const [sx, sy, sz] = room.size;

  // floor
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(sx, sy),
    new THREE.MeshStandardMaterial({ color: 0x0b1118, roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2;
  roomGroup.add(floor);
  const grid = new THREE.GridHelper(Math.max(sx, sy), Math.round(Math.max(sx, sy) * 2), 0x1d3346, 0x122230);
  grid.scale.set(sx / Math.max(sx, sy), 1, sy / Math.max(sx, sy));
  grid.position.y = 0.002;
  roomGroup.add(grid);

  // walls as faint edges
  const box = new THREE.BoxGeometry(sx, sz, sy);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box),
    new THREE.LineBasicMaterial({ color: 0x2b4a66, transparent: true, opacity: 0.55 }));
  edges.position.y = sz / 2;
  roomGroup.add(edges);

  // sensor nodes
  const nodeGeo = new THREE.BoxGeometry(0.12, 0.12, 0.12);
  for (const n of room.nodes) {
    const m = new THREE.Mesh(nodeGeo, new THREE.MeshStandardMaterial({
      color: 0x39d0ff, emissive: 0x1890c0, emissiveIntensity: 1.2 }));
    m.position.copy(toThree(...n.pos));
    const l = label(n.id, 'node');
    l.position.set(0, 0.18, 0);
    m.add(l);
    // drop line to the floor so height is readable
    const drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints(
      [new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, -n.pos[2], 0)]),
      new THREE.LineDashedMaterial({ color: 0x39d0ff, dashSize: 0.06, gapSize: 0.06, transparent: true, opacity: 0.35 }));
    drop.computeLineDistances();
    m.add(drop);
    roomGroup.add(m);
  }

  // radio links: one segment per node pair, colour driven by motion score
  const pos = [];
  for (const [i, j] of room.links) {
    pos.push(...toThree(...room.nodes[i].pos).toArray(), ...toThree(...room.nodes[j].pos).toArray());
  }
  const lg = new THREE.BufferGeometry();
  lg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  lg.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(pos.length), 3));
  linkLines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }));
  roomGroup.add(linkLines);

  // voxel motion image: instanced cubes, only the active ones are drawn
  const [nx, ny, nz] = room.grid.dims;
  const vs = room.grid.voxel_size;
  voxelCenters = new Float32Array(nx * ny * nz * 3);
  let k = 0;
  for (let ix = 0; ix < nx; ix++) for (let iy = 0; iy < ny; iy++) for (let iz = 0; iz < nz; iz++) {
    const p = toThree((ix + 0.5) * vs, (iy + 0.5) * vs, (iz + 0.5) * vs);
    voxelCenters.set([p.x, p.y, p.z], k * 3);
    k++;
  }
  voxelMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(vs * 0.9, vs * 0.9, vs * 0.9),
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.2, blending: THREE.AdditiveBlending, depthWrite: false }),
    nx * ny * nz);
  voxelMesh.count = 0;
  voxelMesh.frustumCulled = false;
  roomGroup.add(voxelMesh);

  controls.target.set(0, Math.min(sz / 2, 1.0), 0);
  buildLinkList();
}

function buildLinkList() {
  const el = $('links');
  el.innerHTML = '';
  room.links.forEach(([i, j], k) => {
    const name = document.createElement('span');
    name.className = 'name';
    name.id = `ln-${k}`;
    name.textContent = `${room.nodes[i].id}–${room.nodes[j].id}`;
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.innerHTML = `<div id="lb-${k}"></div>`;
    el.append(name, bar);
  });
}

// ------------------------------------------------------------ colour maps
const cold = new THREE.Color(0x1a2f4a);
const hot = new THREE.Color(0x39d0ff);
const white = new THREE.Color(0xffffff);
function heat(v, out) {  // v in 0..1
  if (v < 0.6) return out.copy(cold).lerp(hot, v / 0.6);
  return out.copy(hot).lerp(white, (v - 0.6) / 0.4);
}

// ----------------------------------------------------------------- bodies
const bodyMat = new THREE.MeshStandardMaterial({
  color: 0x2fe39a, emissive: 0x1fbf7a, emissiveIntensity: 1.4, transparent: true, opacity: 0.55, depthWrite: false });
const ghostMat = new THREE.MeshBasicMaterial({ color: 0xb8c2cc, wireframe: true, transparent: true, opacity: 0.25 });

function makeBody(isGhost) {
  const group = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 1, 6, 16), isGhost ? ghostMat : bodyMat.clone());
  group.add(body);
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.36, 48),
    new THREE.MeshBasicMaterial({ color: isGhost ? 0x8a949e : 0x2fe39a, transparent: true, opacity: 0.6, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.01;
  group.add(ring);
  const l = label('', isGhost ? 'truth' : 'track');
  group.add(l);
  let glow = null;
  if (!isGhost) {
    glow = new THREE.PointLight(0x2fe39a, 1.2, 2.5);
    group.add(glow);
  }
  roomGroup.add(group);
  return { group, body, ring, label: l, glow, target: new THREE.Vector3(), height: 1.7, targetHeight: 1.7 };
}

function setHeight(b, h) {
  b.body.scale.y = h / 1.4;  // capsule is 1.4 m tall at scale 1
  b.body.position.y = h / 2;
  b.label.position.set(0, h + 0.2, 0);
  if (b.glow) b.glow.position.y = h * 0.6;
}

function removeTrack(t) {
  t.label.element.remove();
  t.group.parent?.remove(t.group);
  if (t.trail) t.trail.parent?.remove(t.trail);
}

const TRAIL = 80;  // points kept in each walking trail

function updateTracks(list) {
  const seen = new Set();
  for (const tr of list) {
    seen.add(tr.id);
    let t = tracks.get(tr.id);
    if (!t) {
      t = makeBody(false);
      t.group.position.copy(toThree(tr.x, tr.y, 0));
      t.trailPts = [];
      const tg = new THREE.BufferGeometry();
      tg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
      tg.setDrawRange(0, 0);
      t.trail = new THREE.Line(tg,
        new THREE.LineBasicMaterial({ color: 0x2fe39a, transparent: true, opacity: 0.35 }));
      roomGroup.add(t.trail);
      tracks.set(tr.id, t);
    }
    t.target.copy(toThree(tr.x, tr.y, 0));
    // the image's height estimate is coarse; use it only to pick standing vs sitting size
    t.targetHeight = THREE.MathUtils.clamp(tr.z * 1.75, 1.15, 1.8);
    t.still = tr.still;
    const state = tr.still ? 'still' : 'moving';
    t.label.element.textContent = `#${tr.id} · ${state}${tr.breath_bpm ? ` · ${tr.breath_bpm} br/min` : ''}`;
    if (!tr.still) {
      t.trailPts.push(t.target.clone().setY(0.02));
      if (t.trailPts.length > TRAIL) t.trailPts.shift();
      const attr = t.trail.geometry.getAttribute('position');
      t.trailPts.forEach((p, i) => attr.setXYZ(i, p.x, p.y, p.z));
      attr.needsUpdate = true;
      t.trail.geometry.setDrawRange(0, t.trailPts.length);
      t.trail.geometry.computeBoundingSphere();
    }
  }
  for (const [id, t] of tracks) if (!seen.has(id)) { removeTrack(t); tracks.delete(id); }
}

function updateGhosts(list) {
  const show = $('show-truth').checked;
  const seen = new Set();
  for (const p of list || []) {
    seen.add(p.id);
    let g = ghosts.get(p.id);
    if (!g) {
      g = makeBody(true);
      g.group.position.copy(toThree(p.x, p.y, 0));
      ghosts.set(p.id, g);
    }
    g.target.copy(toThree(p.x, p.y, 0));
    g.targetHeight = p.posture === 'sit' ? 1.2 : 1.75;
    g.label.element.textContent = `true pos · ${p.posture}${p.moving ? ' · walking' : ''}`;
    g.group.visible = show;
  }
  for (const [id, g] of ghosts) if (!seen.has(id)) { removeTrack(g); ghosts.delete(id); }
}

// ----------------------------------------------------------------- frames
const VOXEL_MIN = 0.55;  // only draw the core of the motion image
const tmpColor = new THREE.Color();
const tmpMat = new THREE.Matrix4();

function applyFrame(f) {
  if (!room) return;

  // links
  const col = linkLines.geometry.getAttribute('color');
  f.links.forEach((s, k) => {
    const v = Math.min(s / 12, 1);
    heat(v, tmpColor);
    if (!f.link_live[k]) tmpColor.setRGB(0.25, 0.08, 0.08);
    const dim = 0.25 + 0.75 * v;
    col.setXYZ(2 * k, tmpColor.r * dim, tmpColor.g * dim, tmpColor.b * dim);
    col.setXYZ(2 * k + 1, tmpColor.r * dim, tmpColor.g * dim, tmpColor.b * dim);
    $(`lb-${k}`).style.width = `${Math.min(100, (s / 12) * 100)}%`;
    $(`ln-${k}`).classList.toggle('dead', !f.link_live[k]);
  });
  col.needsUpdate = true;
  linkLines.visible = $('show-links').checked;

  // voxels
  let n = 0;
  if ($('show-voxels').checked) {
    const scale = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const pos = new THREE.Vector3();
    for (let i = 0; i < f.voxels.length; i++) {
      const v = f.voxels[i] / 255;
      if (v < VOXEL_MIN) continue;
      const s = 0.25 + 0.6 * v;
      pos.fromArray(voxelCenters, i * 3);
      scale.set(s, s, s);
      tmpMat.compose(pos, q, scale);
      voxelMesh.setMatrixAt(n, tmpMat);
      voxelMesh.setColorAt(n, heat((v - VOXEL_MIN) / (1 - VOXEL_MIN), tmpColor));
      n++;
    }
  }
  voxelMesh.count = n;
  voxelMesh.instanceMatrix.needsUpdate = true;
  if (voxelMesh.instanceColor) voxelMesh.instanceColor.needsUpdate = true;

  updateTracks(f.tracks);
  updateGhosts(f.truth);

  // panels
  $('presence').textContent = f.status !== 'running' ? '—' : f.presence ? 'PRESENT' : 'EMPTY';
  $('presence').classList.toggle('on', f.status === 'running' && f.presence);
  $('persons').textContent = f.persons;
  $('persons-dots').innerHTML = '<i></i>'.repeat(Math.min(f.persons, 6));
  $('motion').textContent = `${Math.round(f.motion * 100)}%`;
  motionHistory.push(f.motion);
  if (motionHistory.length > 240) motionHistory.shift();
  drawSpark();

  if (f.breathing) {
    $('breath').textContent = f.breathing.bpm.toFixed(1);
    $('breath-unit').textContent = 'breaths/min';
    $('breath-conf').style.width = `${Math.round(f.breathing.confidence * 100)}%`;
    const [i, j] = room.links[f.breathing.link];
    $('breath-note').textContent = `Seen on link ${room.nodes[i].id}–${room.nodes[j].id}, confidence ${Math.round(f.breathing.confidence * 100)}%`;
  } else {
    $('breath').textContent = '—';
    $('breath-unit').textContent = '';
    $('breath-conf').style.width = '0';
    $('breath-note').textContent = 'Needs someone to stay still for ~30 s near a link.';
  }

  $('status').textContent = f.status;
  $('pps').textContent = f.pps;
  $('uptime').textContent = `${Math.floor(f.t)} s`;
  $('calib').classList.toggle('hidden', f.status !== 'calibrating');
  $('calib-bar').style.width = `${Math.round(f.calibration * 100)}%`;
}

function drawSpark() {
  const c = $('spark');
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(120,170,220,0.15)';
  ctx.beginPath(); ctx.moveTo(0, h - 0.5); ctx.lineTo(w, h - 0.5); ctx.stroke();
  if (motionHistory.length < 2) return;
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, 'rgba(57,208,255,0.45)');
  grad.addColorStop(1, 'rgba(57,208,255,0)');
  ctx.beginPath();
  motionHistory.forEach((v, i) => {
    const x = (i / 239) * w, y = h - 2 - v * (h - 4);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.strokeStyle = '#39d0ff';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.lineTo(((motionHistory.length - 1) / 239) * w, h);
  ctx.lineTo(0, h);
  ctx.fillStyle = grad;
  ctx.fill();
}

// ------------------------------------------------------------- data source
// Two engines deliver the same messages: the Python server over a WebSocket
// (local use, and the only way to use real sensors), or Python running inside
// this page (the static GitHub Pages demo, where no server exists).
function handleMessage(msg) {
  if (msg.type === 'config') {
    const sim = msg.mode === 'sim';
    $('banner').classList.toggle('hidden', !sim);
    $('truth-toggle').classList.toggle('hidden', !sim);
    const mode = $('mode');
    mode.classList.remove('hidden');
    mode.textContent = sim ? 'simulated' : 'live sensors';
    mode.className = `pill ${sim ? 'sim' : 'live'}`;
    buildRoom(msg.room);
  } else if (msg.type === 'frame') {
    applyFrame(msg);
  }
}

let retry = 500;
function connect() {
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  const conn = $('conn');
  ws.onopen = () => { conn.textContent = 'connected'; conn.className = 'pill ok'; retry = 500; };
  ws.onmessage = (ev) => handleMessage(JSON.parse(ev.data));
  ws.onclose = () => {
    conn.textContent = 'reconnecting…';
    conn.className = 'pill bad';
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 8000);
  };
}

async function hasServer() {
  try {
    const r = await fetch('api/ping', { cache: 'no-store' });
    return r.ok && (await r.json()).ravenscope === true;
  } catch {
    return false;
  }
}

function showLoading(text, progress) {
  $('loading').classList.toggle('hidden', text === null);
  if (text === null) return;
  $('loading-text').textContent = text;
  $('loading-bar').style.width = `${Math.round(progress * 100)}%`;
}

async function start() {
  const forced = new URLSearchParams(location.search).get('engine');
  const staticHost = location.hostname.endsWith('.github.io');  // never has a server
  if (forced !== 'browser' && (forced === 'server' || (!staticHost && await hasServer()))) {
    connect();
    return;
  }
  const conn = $('conn');
  conn.textContent = 'in-browser';
  conn.className = 'pill ok';
  try {
    const { startBrowserEngine } = await import('./engine.js');
    await startBrowserEngine(handleMessage, showLoading);
  } catch (err) {
    console.error(err);
    conn.textContent = 'failed';
    conn.className = 'pill bad';
    showLoading(`Could not start the in-browser demo: ${err.message}`, 0);
    $('loading').classList.add('error');
  }
}
start();

$('auto-rotate').addEventListener('change', (e) => { controls.autoRotate = e.target.checked; });
$('show-truth').addEventListener('change', (e) => { for (const g of ghosts.values()) g.group.visible = e.target.checked; });

// -------------------------------------------------------------- animation
const timer = new THREE.Timer();
function animate(now) {
  timer.update(now);
  const dt = Math.min(timer.getDelta(), 0.1);
  const k = 1 - Math.exp(-dt * 6);  // frame-rate independent smoothing
  const pulse = 0.5 + 0.5 * Math.sin(timer.getElapsed() * 3);
  for (const t of [...tracks.values(), ...ghosts.values()]) {
    t.group.position.lerp(t.target, k);
    t.height += (t.targetHeight - t.height) * k;
    setHeight(t, t.height);
  }
  for (const t of tracks.values()) {
    t.body.material.opacity = t.still ? 0.3 + 0.1 * pulse : 0.55;
    t.ring.scale.setScalar(t.still ? 1 : 1 + 0.25 * pulse);
  }
  controls.update();
  renderer.render(scene, camera);
  labels.render(scene, camera);
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
