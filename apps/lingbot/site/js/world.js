// Steering map: the start image lifted into 3D by its depth estimate, plus the camera LingBot is told
// to follow. Pose updates mirror apps/lingbot/conditioning.py KeyboardCamera: every action is applied
// once per latent frame, four latent frames per chunk; moves are 0.08 units, turns 3 degrees.
// (LiveCamera normalizes translations, so the model's distance scale is its own; this map is a guide.)
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const STEP = 0.08;
const TURN = THREE.MathUtils.degToRad(3);
const LATENTS_PER_CHUNK = 4;
const NEAR = 1.0; // depth of the brightest (nearest) pixel, in map units
const FAR = 28.0; // depth of the darkest pixel
const H_FOV = THREE.MathUtils.degToRad(68);
const ASPECT = 832 / 464;
const GRID_X = 192;

const MOVES = {
  forward: [0, 0, -1], backward: [0, 0, 1], left: [-1, 0, 0], right: [1, 0, 0],
};
const TURNS = { yaw_left: 1, yaw_right: -1 };

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`could not load ${url}`));
    image.src = url;
  });
}

/** Grid mesh from an inverse-depth image; triangles across depth edges and sky are dropped. */
function reliefGeometry(depthImage) {
  const canvas = document.createElement("canvas");
  canvas.width = depthImage.naturalWidth;
  canvas.height = depthImage.naturalHeight;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(depthImage, 0, 0);
  const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const gx = GRID_X;
  const gy = Math.round((GRID_X * height) / width);
  const tanX = Math.tan(H_FOV / 2);
  const tanY = tanX / ASPECT;
  const positions = new Float32Array(gx * gy * 3);
  const uvs = new Float32Array(gx * gy * 2);
  const depth = new Float32Array(gx * gy);
  const disparity = new Float32Array(gx * gy);
  for (let j = 0; j < gy; j++) {
    for (let i = 0; i < gx; i++) {
      const u = i / (gx - 1);
      const v = j / (gy - 1);
      const px = Math.min(width - 1, Math.round(u * (width - 1)));
      const py = Math.min(height - 1, Math.round(v * (height - 1)));
      const d = data[(py * width + px) * 4] / 255;
      const z = 1 / (d * (1 / NEAR - 1 / FAR) + 1 / FAR);
      const k = j * gx + i;
      positions.set([(u - 0.5) * 2 * tanX * z, -(v - 0.5) * 2 * tanY * z, -z], k * 3);
      uvs.set([u, 1 - v], k * 2);
      depth[k] = z;
      disparity[k] = d;
    }
  }
  const index = [];
  const keep = (...ks) => {
    let lo = Infinity, hi = 0;
    for (const k of ks) {
      if (disparity[k] < 0.015) return false; // sky / infinity
      lo = Math.min(lo, depth[k]);
      hi = Math.max(hi, depth[k]);
    }
    return hi / lo < 1.25; // a big jump is an occlusion edge, not a surface
  };
  for (let j = 0; j < gy - 1; j++) {
    for (let i = 0; i < gx - 1; i++) {
      const a = j * gx + i, b = a + 1, c = a + gx, d = c + 1;
      if (keep(a, c, b)) index.push(a, c, b);
      if (keep(b, c, d)) index.push(b, c, d);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(index);
  return geometry;
}

export class SteeringMap {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x07090b);
    this.scene.fog = new THREE.Fog(0x07090b, 18, 40);

    // the explorer: the camera the model is asked to follow
    this.explorer = new THREE.Group();
    this.scene.add(this.explorer);
    this.frustumCamera = new THREE.PerspectiveCamera(THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(H_FOV / 2) / ASPECT)), ASPECT, 0.05, 0.7);
    this.explorer.add(this.frustumCamera);
    this.frustum = new THREE.CameraHelper(this.frustumCamera);
    this.frustum.setColors(new THREE.Color(0x7cf0c5), new THREE.Color(0x7cf0c5), new THREE.Color(0xffb86b), new THREE.Color(0x7cf0c5), new THREE.Color(0x7cf0c5));
    this.scene.add(this.frustum);
    const marker = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color: 0x7cf0c5 }));
    this.explorer.add(marker);

    this.trailPoints = [];
    this.trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffb86b, transparent: true, opacity: 0.85 }));
    this.scene.add(this.trail);

    // views: a chase camera you can orbit, or the explorer's own eye
    this.chase = new THREE.PerspectiveCamera(55, 4 / 3, 0.02, 200);
    this.eye = new THREE.PerspectiveCamera(this.frustumCamera.fov, ASPECT, 0.02, 200);
    this.controls = new OrbitControls(this.chase, canvas);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 0.4;
    this.controls.maxDistance = 14;
    this.view = "chase";

    this.pose = { x: 0, z: 0, yaw: 0 };
    this.segments = []; // queued animations: {from, to, start, duration}
    this.mesh = null;
    this.resize = this.resize.bind(this);
    new ResizeObserver(this.resize).observe(canvas.parentElement);
    this.resize();
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  async load({ image, depth }) {
    const [colour, relief] = await Promise.all([loadImage(image), loadImage(depth)]);
    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
      this.mesh.material.map.dispose();
      this.mesh.material.dispose();
    }
    const texture = new THREE.Texture(colour);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    texture.needsUpdate = true;
    this.mesh = new THREE.Mesh(reliefGeometry(relief), new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide }));
    this.scene.add(this.mesh);
    this.reset();
  }

  reset() {
    this.pose = { x: 0, z: 0, yaw: 0 };
    this.segments = [];
    this.trailPoints = [new THREE.Vector3(0, -0.02, 0)];
    this.applyPose(this.pose);
    this.updateTrail();
    this.chase.position.set(0.55, 0.55, 1.35);
    this.controls.target.set(0, -0.15, -1.6);
    this.controls.update();
  }

  setView(view) {
    this.view = view;
    this.controls.enabled = view === "chase";
  }

  /** Queue one chunk's camera motion, spread over ``duration`` ms (the chunk's playback). */
  play(action, duration) {
    const last = this.segments.length ? this.segments[this.segments.length - 1].to : this.pose;
    const to = { ...last };
    for (let i = 0; i < LATENTS_PER_CHUNK; i++) {
      if (TURNS[action]) to.yaw += TURNS[action] * TURN;
      else if (MOVES[action]) {
        const [mx, , mz] = MOVES[action];
        // local -> world for a camera yawed by `yaw` around +y (three.js: forward is -z)
        to.x += STEP * (mx * Math.cos(to.yaw) + mz * Math.sin(to.yaw));
        to.z += STEP * (-mx * Math.sin(to.yaw) + mz * Math.cos(to.yaw));
      }
    }
    const start = this.segments.length ? this.segments[this.segments.length - 1].start + this.segments[this.segments.length - 1].duration : performance.now();
    this.segments.push({ from: { ...last }, to, start: Math.max(start, performance.now()), duration });
  }

  applyPose(pose) {
    this.explorer.position.set(pose.x, 0, pose.z);
    this.explorer.rotation.set(0, pose.yaw, 0);
    this.explorer.updateMatrixWorld(true);
    this.frustum.update();
    this.eye.position.copy(this.explorer.position);
    this.eye.quaternion.copy(this.explorer.quaternion);
  }

  updateTrail() {
    this.trail.geometry.dispose();
    this.trail.geometry = new THREE.BufferGeometry().setFromPoints(this.trailPoints);
  }

  loop(now) {
    requestAnimationFrame(this.loop);
    const before = this.explorer.position.clone();
    while (this.segments.length) {
      const seg = this.segments[0];
      const t = Math.min(1, Math.max(0, (now - seg.start) / seg.duration));
      const pose = {
        x: THREE.MathUtils.lerp(seg.from.x, seg.to.x, t),
        z: THREE.MathUtils.lerp(seg.from.z, seg.to.z, t),
        yaw: THREE.MathUtils.lerp(seg.from.yaw, seg.to.yaw, t),
      };
      this.pose = pose;
      this.applyPose(pose);
      if (t < 1) break;
      this.segments.shift();
      const point = new THREE.Vector3(seg.to.x, -0.02, seg.to.z);
      if (point.distanceTo(this.trailPoints[this.trailPoints.length - 1]) > 1e-4) {
        this.trailPoints.push(point);
        if (this.trailPoints.length > 4000) this.trailPoints.shift();
        this.updateTrail();
      }
    }
    // the chase camera follows the explorer without fighting the visitor's orbit
    const moved = this.explorer.position.clone().sub(before);
    this.chase.position.add(moved);
    this.controls.target.add(moved);
    this.controls.update();
    this.frustum.visible = this.view === "chase";
    this.renderer.render(this.scene, this.view === "eye" ? this.eye : this.chase);
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    for (const camera of [this.chase, this.eye]) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
  }
}
