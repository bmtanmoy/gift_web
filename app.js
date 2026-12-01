import { FaceLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm';

const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const canvas = document.getElementById('portraitCanvas');
const ctx = canvas.getContext('2d');
const img = document.getElementById('sourceImage');
const statusText = document.getElementById('statusText');
const modeBtn = document.getElementById('modeBtn');
const scatterBtn = document.getElementById('scatterBtn');
const photoInput = document.getElementById('photoInput');

const GAP = 4;
const EYE_GAP = 2;
const MAX_WIDTH = 600;

const EYES = [
  {
    contour: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    center: 468,
    ring: [469, 470, 471, 472]
  },
  {
    contour: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    center: 473,
    ring: [474, 475, 476, 477]
  }
];

const mouse = { x: 0, y: 0, active: false, radius: 70 };

let particles = [];
let eyes = [];
let faces = [];
let mode = 'dots';
let landmarkerPromise = null;

function getLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = FilesetResolver.forVisionTasks(WASM_URL).then((fileset) =>
      FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL },
        runningMode: 'IMAGE',
        numFaces: 6
      })
    );
  }
  return landmarkerPromise;
}

async function detectFaces() {
  try {
    const landmarker = await getLandmarker();
    const result = landmarker.detect(img);
    faces = result.faceLandmarks || [];
  } catch (error) {
    console.warn('Face detection failed:', error);
    faces = [];
  }
}

function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function makeParticle(x, y, r, g, b, size) {
  return {
    x: Math.random() * canvas.width,
    y: Math.random() * canvas.height,
    tx: x,
    ty: y,
    bx: x,
    by: y,
    vx: 0,
    vy: 0,
    size,
    color: `rgb(${r},${g},${b})`,
    light: (r + g + b) / 765,
    isEye: false,
    hidden: false,
    eye: null
  };
}

function buildEyes(data, width, height) {
  const fillList = [];
  const staticList = [];
  const irisList = [];
  eyes = [];

  faces.forEach((face) => {
    EYES.forEach((def) => {
      const poly = def.contour.map((i) => ({ x: face[i].x * width, y: face[i].y * height }));
      const c = face[def.center];
      const cx = c.x * width;
      const cy = c.y * height;
      const radius =
        def.ring.reduce((sum, i) => sum + Math.hypot(face[i].x * width - cx, face[i].y * height - cy), 0) /
        def.ring.length;
      if (radius < 1.5) return;

      const eye = { cx, cy, radius, poly, ox: 0, oy: 0, irisParticles: [] };
      const minX = Math.floor(Math.min(...poly.map((p) => p.x)));
      const maxX = Math.ceil(Math.max(...poly.map((p) => p.x)));
      const minY = Math.floor(Math.min(...poly.map((p) => p.y)));
      const maxY = Math.ceil(Math.max(...poly.map((p) => p.y)));

      const cells = [];
      for (let y = minY; y <= maxY; y += EYE_GAP) {
        for (let x = minX; x <= maxX; x += EYE_GAP) {
          if (!pointInPolygon(x, y, poly)) continue;
          const i = (Math.min(height - 1, y) * width + Math.min(width - 1, x)) * 4;
          const isIris = Math.hypot(x - cx, y - cy) <= radius * 1.05;
          cells.push({ x, y, r: data[i], g: data[i + 1], b: data[i + 2], isIris });
        }
      }

      const whites = cells
        .filter((cell) => !cell.isIris)
        .sort((a, b) => b.r + b.g + b.b - (a.r + a.g + a.b));
      const top = whites.slice(0, Math.max(1, Math.floor(whites.length * 0.3)));
      const sclera = top.length
        ? {
            r: Math.round(top.reduce((s, c2) => s + c2.r, 0) / top.length),
            g: Math.round(top.reduce((s, c2) => s + c2.g, 0) / top.length),
            b: Math.round(top.reduce((s, c2) => s + c2.b, 0) / top.length)
          }
        : { r: 230, g: 225, b: 220 };

      cells.forEach((cell) => {
        const p = makeParticle(cell.x, cell.y, cell.r, cell.g, cell.b, EYE_GAP);
        p.isEye = true;
        if (cell.isIris) {
          p.eye = eye;
          eye.irisParticles.push(p);
          irisList.push(p);
          const filler = makeParticle(cell.x, cell.y, sclera.r, sclera.g, sclera.b, EYE_GAP);
          filler.isEye = true;
          fillList.push(filler);
        } else {
          staticList.push(p);
        }
      });

      eyes.push(eye);
    });
  });

  return { fillList, staticList, irisList };
}

function insideAnyEye(x, y) {
  return eyes.some((eye) => pointInPolygon(x, y, eye.poly));
}

function buildParticles() {
  const width = Math.max(200, Math.min(canvas.parentElement.clientWidth - 32, MAX_WIDTH));
  const height = Math.round(width * (img.naturalHeight / img.naturalWidth));
  canvas.width = width;
  canvas.height = height;

  const off = document.createElement('canvas');
  off.width = width;
  off.height = height;
  const offCtx = off.getContext('2d', { willReadFrequently: true });
  offCtx.drawImage(img, 0, 0, width, height);
  const data = offCtx.getImageData(0, 0, width, height).data;

  const { fillList, staticList, irisList } = buildEyes(data, width, height);

  const main = [];
  for (let y = 0; y < height; y += GAP) {
    for (let x = 0; x < width; x += GAP) {
      const i = (y * width + x) * 4;
      if (data[i + 3] < 128) continue;
      if (insideAnyEye(x + GAP / 2, y + GAP / 2)) continue;
      main.push(makeParticle(x, y, data[i], data[i + 1], data[i + 2], GAP - 1));
    }
  }

  particles = [...main, ...fillList, ...staticList, ...irisList];
}

function scatter() {
  particles.forEach((p) => {
    p.vx = (Math.random() - 0.5) * 40;
    p.vy = (Math.random() - 0.5) * 40;
  });
}

function updateEyes() {
  eyes.forEach((eye) => {
    let targetX = 0;
    let targetY = 0;

    if (mouse.active) {
      const dx = mouse.x - eye.cx;
      const dy = mouse.y - eye.cy;
      const dist = Math.hypot(dx, dy) || 1;
      const strength = Math.min(dist / 150, 1);
      targetX = (dx / dist) * strength * eye.radius * 0.8;
      targetY = (dy / dist) * strength * eye.radius * 0.35;
    }

    eye.ox += (targetX - eye.ox) * 0.15;
    eye.oy += (targetY - eye.oy) * 0.15;

    eye.irisParticles.forEach((p) => {
      p.tx = p.bx + eye.ox;
      p.ty = p.by + eye.oy;
      p.hidden = !pointInPolygon(p.tx, p.ty, eye.poly);
    });
  });
}

function animate() {
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  updateEyes();

  for (const p of particles) {
    if (!p.isEye && mouse.active) {
      const dx = mouse.x - p.x;
      const dy = mouse.y - p.y;
      const dist = Math.hypot(dx, dy);
      if (dist < mouse.radius && dist > 0) {
        const force = (mouse.radius - dist) / mouse.radius;
        p.vx -= (dx / dist) * force * 6;
        p.vy -= (dy / dist) * force * 6;
      }
    }

    p.vx += (p.tx - p.x) * 0.06;
    p.vy += (p.ty - p.y) * 0.06;
    p.vx *= 0.85;
    p.vy *= 0.85;
    p.x += p.vx;
    p.y += p.vy;

    if (p.hidden) continue;

    ctx.fillStyle = p.color;
    if (mode === 'dots' || p.isEye) {
      ctx.fillRect(p.x, p.y, p.size, p.size);
    } else {
      ctx.fillRect(p.x, p.y, GAP, 1 + p.light * 1.5);
    }
  }

  requestAnimationFrame(animate);
}

function setMouse(e) {
  const rect = canvas.getBoundingClientRect();
  mouse.x = (e.clientX - rect.left) * (canvas.width / rect.width);
  mouse.y = (e.clientY - rect.top) * (canvas.height / rect.height);
  mouse.active = true;
}

async function loadPhoto() {
  statusText.textContent = 'Loading eye tracking...';
  await detectFaces();
  buildParticles();
  statusText.textContent = faces.length
    ? `${faces.length} face detected - move your cursor`
    : 'No face found - particle effect only';
}

window.addEventListener('pointermove', setMouse);
document.addEventListener('mouseleave', () => {
  mouse.active = false;
});
canvas.addEventListener('pointerdown', (e) => {
  setMouse(e);
  scatter();
});

modeBtn.addEventListener('click', () => {
  mode = mode === 'dots' ? 'lines' : 'dots';
  modeBtn.textContent = `Mode: ${mode === 'dots' ? 'Dots' : 'Scanlines'}`;
});

scatterBtn.addEventListener('click', scatter);

photoInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) img.src = URL.createObjectURL(file);
});

let resizeTimer;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(buildParticles, 250);
});

img.addEventListener('load', loadPhoto);
if (img.complete && img.naturalWidth) loadPhoto();

animate();