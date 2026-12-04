"use strict";
// ------------------------------------------------------------------------------------------------
// state
// ------------------------------------------------------------------------------------------------
const S = {
  camImg: null, mapImg: null,           // {w,h}
  pairs: [],                            // [{cam:[x,y]|null, map:[x,y]|null}]
  calib: null,                          // server payload (H_i2m, M2I, camera, fov_poly, summary, ...)
  dets: [], sel: null,
  landmarks: [],                        // [{name, type:'point'|'line', pts:[[x,y],...]}]
  tool: "pan",
  scalePts: [], measurePts: [], heightPts: [], heightRes: null, linePts: [], camPos: null,
  probe: null,                          // {src:'cam'|'map', p:[x,y]}
  boxDraft: null,
  kpAvailable: false,
  video: null, frame: 0, vres: null, frameMap: null, playing: false, selTrack: null, job: false,
};
const TRACK_COLS = ["#ff9d3c", "#3cc8ff", "#ff5fd2", "#9bff3c", "#ffd23c", "#b48cff", "#3cffb4", "#ff6b6b"];
const trackCol = (id) => TRACK_COLS[(id - 1) % TRACK_COLS.length];
const $ = (id) => document.getElementById(id);
const BONES = [[0, 2], [1, 2], [2, 3], [3, 4], [3, 5], [5, 6], [6, 7], [3, 8], [8, 9], [9, 10],
  [4, 11], [11, 12], [12, 13], [4, 14], [14, 15], [15, 16]];
const PAWS = new Set([7, 10, 13, 16]);

// ------------------------------------------------------------------------------------------------
// small utils
// ------------------------------------------------------------------------------------------------
function fmtLen(m) {
  if (m == null || !isFinite(m)) return "–";
  const a = Math.abs(m);
  if (a < 1) return (m * 100).toFixed(1) + " cm";
  if (a < 10) return m.toFixed(2) + " m";
  if (a < 1000) return m.toFixed(1) + " m";
  return (m / 1000).toFixed(2) + " km";
}
function compass(d) {
  const n = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  return n[Math.round(((d % 360) + 360) % 360 / 22.5) % 16];
}
const fmtDeg = (d) => (d == null || !isFinite(d)) ? "–" : `${Math.round(d)}° ${compass(d)}`;
function applyH(H, p) {
  const x = H[0][0] * p[0] + H[0][1] * p[1] + H[0][2];
  const y = H[1][0] * p[0] + H[1][1] * p[1] + H[1][2];
  const w = H[2][0] * p[0] + H[2][1] * p[1] + H[2][2];
  return [x / w, y / w, w];
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const mpp = () => parseFloat($("mpp").value) || (S.calib ? S.calib.m_per_px : 0);
// compass bearing of a map-pixel vector (north = up)
const bearingPx = (a, b) => ((Math.atan2(b[0] - a[0], -(b[1] - a[1])) * 180 / Math.PI) + 360) % 360;
function niceStep(x) {
  const m = Math.pow(10, Math.floor(Math.log10(x)));
  return [1, 2, 5, 10].map((k) => k * m).reduce((a, b) => Math.abs(b - x) < Math.abs(a - x) ? b : a);
}
function segDist(p, a, b) {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (vx * vx + vy * vy || 1)));
  return { d: dist(p, [a[0] + t * vx, a[1] + t * vy]), q: [a[0] + t * vx, a[1] + t * vy] };
}
function raySeg(p, dir, a, b) {   // distance along ray p+t*dir to segment ab (t>=0), or null
  const ex = b[0] - a[0], ey = b[1] - a[1];
  const den = dir[0] * ey - dir[1] * ex;
  if (Math.abs(den) < 1e-12) return null;
  const t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / den;
  const u = ((a[0] - p[0]) * dir[1] - (a[1] - p[1]) * dir[0]) / den;
  return (t >= 0 && u >= 0 && u <= 1) ? t : null;
}

let toastT = null;
function toast(msg, info = false) {
  const t = $("toast");
  t.textContent = msg; t.className = info ? "info" : "";
  clearTimeout(toastT); toastT = setTimeout(() => t.className = "hidden", info ? 3000 : 6000);
}
function busy(on, msg) { $("busy").classList.toggle("hidden", !on); if (msg) $("busyMsg").textContent = msg; }
async function api(url, body, isForm = false) {
  const opt = body === undefined ? {} : { method: "POST", body: isForm ? body : JSON.stringify(body),
    headers: isForm ? {} : { "Content-Type": "application/json" } };
  const r = await fetch(url, opt);
  let d;
  try { d = await r.json(); } catch { throw new Error(`server error ${r.status}`); }
  if (!r.ok || d.error) throw new Error(d.error || `server error ${r.status}`);
  return d;
}

// ------------------------------------------------------------------------------------------------
// zoomable canvas view
// ------------------------------------------------------------------------------------------------
class View {
  constructor(canvas, kind) {
    this.c = canvas; this.ctx = canvas.getContext("2d"); this.kind = kind;
    this.img = null; this.w = 0; this.h = 0; this.s = 1; this.ox = 0; this.oy = 0;
    this.drag = null;
    canvas.addEventListener("wheel", (e) => this.onWheel(e), { passive: false });
    canvas.addEventListener("mousedown", (e) => this.onDown(e));
    window.addEventListener("mousemove", (e) => this.onMove(e));
    window.addEventListener("mouseup", (e) => this.onUp(e));
    canvas.addEventListener("dblclick", (e) => { e.preventDefault(); onDblClick(this, e); });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("mouseleave", () => { if (S.probe && S.probe.src === kind) { S.probe = null; redraw(); } });
  }
  setImage(url, w, h, keepView = false) {
    return new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => { this.img = im; this.w = w; this.h = h; if (keepView) redraw(); else this.fit(); res(); };
      im.onerror = () => rej(new Error("image failed to load"));
      im.src = url.includes("?") ? url : url + "?t=" + Date.now();
    });
  }
  fit() {
    const r = this.c.getBoundingClientRect();
    if (!this.w) return;
    this.s = Math.min(r.width / this.w, r.height / this.h) * 0.98;
    this.ox = (r.width - this.w * this.s) / 2; this.oy = (r.height - this.h * this.s) / 2;
    redraw();
  }
  toImg(e) { const r = this.c.getBoundingClientRect(); return [(e.clientX - r.left - this.ox) / this.s, (e.clientY - r.top - this.oy) / this.s]; }
  scr(p) { return [p[0] * this.s + this.ox, p[1] * this.s + this.oy]; }
  inside(p) { return p[0] >= 0 && p[1] >= 0 && p[0] < this.w && p[1] < this.h; }
  onWheel(e) {
    if (!this.img) return;
    e.preventDefault();
    const r = this.c.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const f = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    this.ox = mx - (mx - this.ox) * f; this.oy = my - (my - this.oy) * f; this.s *= f;
    redraw();
  }
  onDown(e) {
    if (!this.img) return;
    const p = this.toImg(e);
    const start = { x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy, p, moved: false, button: e.button };
    if (e.button === 2 || e.button === 1) { this.drag = { ...start, type: "pan" }; return; }
    if (S.tool === "pan") {
      const hit = hitPair(this, p);
      this.drag = hit ? { ...start, type: "point", hit } : { ...start, type: "pan" };
    } else if (S.tool === "box" && this.kind === "cam") {
      this.drag = { ...start, type: "box" }; S.boxDraft = [p, p];
    } else {
      this.drag = { ...start, type: "click" };
    }
  }
  onMove(e) {
    if (this.img && e.target === this.c) {
      S.probe = { src: this.kind, p: this.toImg(e) };
      updateStatus();
      if (!this.drag) redraw();
    }
    const d = this.drag;
    if (!d) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) d.moved = true;
    if (d.type === "pan") { this.ox = d.ox + e.clientX - d.x; this.oy = d.oy + e.clientY - d.y; }
    else if (d.type === "point") { S.pairs[d.hit.i][d.hit.key] = this.toImg(e); renderPairs(); }
    else if (d.type === "box") { S.boxDraft = [d.p, this.toImg(e)]; }
    redraw();
  }
  onUp(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    if (d.type === "point" && d.moved) { autoFit(); return; }
    if (d.type === "box") {
      const [a, b] = S.boxDraft; S.boxDraft = null;
      if (Math.abs(a[0] - b[0]) > 5 && Math.abs(a[1] - b[1]) > 5)
        manualBox([Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])]);
      redraw(); return;
    }
    if (d.type === "click" && !d.moved) onClick(this, d.p);
  }
  draw(overlay) {
    const dpr = window.devicePixelRatio || 1, r = this.c.getBoundingClientRect();
    if (this.c.width !== Math.round(r.width * dpr) || this.c.height !== Math.round(r.height * dpr)) {
      this.c.width = Math.round(r.width * dpr); this.c.height = Math.round(r.height * dpr);
    }
    const g = this.ctx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, r.width, r.height);
    if (!this.img) return;
    g.imageSmoothingEnabled = this.s < 2;
    g.drawImage(this.img, this.ox, this.oy, this.w * this.s, this.h * this.s);
    overlay(g, this);
  }
}
const vCam = new View($("cvCam"), "cam");
const vMap = new View($("cvMap"), "map");
window.addEventListener("resize", () => { vCam.fit(); vMap.fit(); });

function hitPair(view, p) {
  const key = view.kind === "cam" ? "cam" : "map";
  for (let i = S.pairs.length - 1; i >= 0; i--) {
    const q = S.pairs[i][key];
    if (q && dist(view.scr(q), view.scr(p)) < 9) return { i, key };
  }
  return null;
}

// ------------------------------------------------------------------------------------------------
// projections (client side, from the calibration)
// ------------------------------------------------------------------------------------------------
function camToMap(p) {
  if (!S.calib) return null;
  const H = S.calib.H_i2m;
  // valid only below the horizon: same side of the horizon line as the image bottom-centre
  const l = H[2], ref = [S.camImg.w / 2, S.camImg.h];
  const sp = l[0] * p[0] + l[1] * p[1] + l[2], sr = l[0] * ref[0] + l[1] * ref[1] + l[2];
  if (sp * sr <= 0) return null;
  const q = applyH(H, p);
  return [q[0], q[1]];
}
function mapToCam(p) {
  if (!S.calib) return null;
  const q = applyH(S.calib.M2I, p);
  if (S.calib.has_pose && q[2] <= 0) return null;       // behind the camera
  return [q[0], q[1]];
}
function horizonLine() {    // image line where the ground plane meets the sky: l . [x,y,1] = 0
  if (!S.calib || !S.calib.has_pose) return null;
  return S.calib.H_i2m[2];
}

// ------------------------------------------------------------------------------------------------
// drawing
// ------------------------------------------------------------------------------------------------
function label(g, text, x, y, col = "#fff", bg = "rgba(0,0,0,.72)") {
  g.font = "12px system-ui, sans-serif";
  const w = g.measureText(text).width;
  g.fillStyle = bg; g.fillRect(x, y - 13, w + 8, 17);
  g.fillStyle = col; g.fillText(text, x + 4, y);
}
function dot(g, p, r, col, stroke = "#000") {
  g.beginPath(); g.arc(p[0], p[1], r, 0, 2 * Math.PI); g.fillStyle = col; g.fill();
  g.lineWidth = 1.5; g.strokeStyle = stroke; g.stroke();
}
function line(g, a, b, col, w = 2, dash = null) {
  g.beginPath(); g.setLineDash(dash || []); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
  g.strokeStyle = col; g.lineWidth = w; g.stroke(); g.setLineDash([]);
}
function arrow(g, a, b, col, w = 3) {
  line(g, a, b, col, w);
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]), L = 10;
  g.beginPath(); g.moveTo(b[0], b[1]);
  g.lineTo(b[0] - L * Math.cos(ang - 0.45), b[1] - L * Math.sin(ang - 0.45));
  g.lineTo(b[0] - L * Math.cos(ang + 0.45), b[1] - L * Math.sin(ang + 0.45));
  g.closePath(); g.fillStyle = col; g.fill();
}
function cross(g, p, col) {
  line(g, [p[0] - 12, p[1]], [p[0] + 12, p[1]], col, 1.5); line(g, [p[0], p[1] - 12], [p[0], p[1] + 12], col, 1.5);
  g.beginPath(); g.arc(p[0], p[1], 6, 0, 2 * Math.PI); g.strokeStyle = col; g.lineWidth = 1.5; g.stroke();
}
const detColor = (d) => (S.sel === d.id ? "#ffe14d" : (d.track_id ? trackCol(d.track_id) : "#ff9d3c"));
const detName = (d) => (d.track_id ? `T${d.track_id}` : `#${d.id}`);

function drawCam(g, v) {
  // horizon
  const l = horizonLine();
  if (l && Math.abs(l[0]) < Math.abs(l[1])) {
    const y0 = -(l[2]) / l[1], y1 = -(l[0] * v.w + l[2]) / l[1];
    if (Math.max(y0, y1) > 0 && Math.min(y0, y1) < v.h) {
      line(g, v.scr([0, y0]), v.scr([v.w, y1]), "rgba(79,179,255,.6)", 1, [6, 6]);
      label(g, "horizon (from calibration)", v.scr([0, y0])[0] + 4, v.scr([0, y0])[1] - 4, "#9cd3ff");
    }
  }
  // detections
  for (const d of S.dets) {
    const col = detColor(d);
    const a = v.scr([d.bbox[0], d.bbox[1]]), b = v.scr([d.bbox[2], d.bbox[3]]);
    g.strokeStyle = col; g.lineWidth = S.sel === d.id ? 3 : 2; g.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
    if (d.keypoints) {
      const k = d.keypoints.xy, s = d.keypoints.score;
      for (const [i, j] of BONES) if (s[i] >= 0.3 && s[j] >= 0.3) line(g, v.scr(k[i]), v.scr(k[j]), "rgba(80,200,255,.9)", 2);
      k.forEach((p, i) => { if (s[i] >= 0.3 && !PAWS.has(i)) dot(g, v.scr(p), 3, "#fff"); });
    }
    if (d.paws_img) {
      [...d.paws_img.front, ...d.paws_img.hind].forEach((p) => dot(g, v.scr(p), 5, "#ffe600"));
      if (d.paws_img.front.length && d.paws_img.hind.length) {
        const avg = (L) => [L.reduce((s, p) => s + p[0], 0) / L.length, L.reduce((s, p) => s + p[1], 0) / L.length];
        const hm = avg(d.paws_img.hind), fm = avg(d.paws_img.front);
        arrow(g, v.scr(hm), v.scr([fm[0] + 0.6 * (fm[0] - hm[0]), fm[1] + 0.6 * (fm[1] - hm[1])]), "#ffe600", 3);
      }
    } else {
      dot(g, v.scr([(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3]]), 5, "#ff3b3b");
    }
    label(g, `${detName(d)} ${d.cls}  ${fmtLen(d.distance_m)}${d.occluded ? "  (feet hidden)" : ""}`, a[0], a[1] - 4, col);
  }
  if (S.boxDraft) {
    const [p, q] = S.boxDraft.map((x) => v.scr(x));
    g.setLineDash([5, 4]); g.strokeStyle = "#ff9d3c"; g.lineWidth = 2;
    g.strokeRect(p[0], p[1], q[0] - p[0], q[1] - p[1]); g.setLineDash([]);
  }
  // landmark pairs
  S.pairs.forEach((pr, i) => {
    if (!pr.cam) return;
    const p = v.scr(pr.cam), done = !!pr.map;
    dot(g, p, 6, done ? "#22d3ee" : "#ff4fd8"); label(g, `${i + 1}`, p[0] + 7, p[1] - 6, done ? "#22d3ee" : "#ff4fd8");
    if (done && S.calib) {      // where the map point lands in the camera -> visual fit error
      const q = mapToCam(pr.map);
      if (q) { line(g, p, v.scr(q), "#ff4fd8", 1); dot(g, v.scr(q), 2.5, "#ff4fd8", "#ff4fd8"); }
    }
  });
  // map landmarks projected into the camera
  for (const lm of S.landmarks) {
    const pts = lm.pts.map(mapToCam);
    if (lm.type === "point" && pts[0] && v.inside(pts[0])) {
      const p = v.scr(pts[0]); g.save(); g.translate(p[0], p[1]); g.rotate(Math.PI / 4);
      g.fillStyle = "#7CFC00"; g.fillRect(-5, -5, 10, 10); g.restore(); label(g, lm.name, p[0] + 8, p[1] + 4, "#7CFC00");
    } else if (lm.type === "line") {
      for (let i = 0; i + 1 < pts.length; i++) if (pts[i] && pts[i + 1]) line(g, v.scr(pts[i]), v.scr(pts[i + 1]), "rgba(124,252,0,.8)", 2, [8, 5]);
    }
  }
  // height tool
  S.heightPts.forEach((p) => dot(g, v.scr(p), 4, "#ff4fd8"));
  if (S.heightPts.length === 2) {
    line(g, v.scr(S.heightPts[0]), v.scr(S.heightPts[1]), "#ff4fd8", 2);
    if (S.heightRes) label(g, `h ${fmtLen(S.heightRes.height_m)} @ ${fmtLen(S.heightRes.distance_m)}`, v.scr(S.heightPts[1])[0] + 8, v.scr(S.heightPts[1])[1], "#ff4fd8");
  }
  // probe from the map
  if (S.probe && S.probe.src === "map") {
    const q = mapToCam(S.probe.p);
    if (q && v.inside(q)) cross(g, v.scr(q), "#ff4fd8");
  }
}

function drawMap(g, v) {
  const s = mpp(), c = S.calib;
  if (c && c.has_pose && c.camera) {
    if (c.fov_poly) {
      g.beginPath(); c.fov_poly.forEach((p, i) => { const q = v.scr(p); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); });
      g.closePath(); g.fillStyle = "rgba(79,179,255,.16)"; g.fill(); g.strokeStyle = "rgba(79,179,255,.8)"; g.lineWidth = 1.5; g.stroke();
    }
    const cp = v.scr(c.camera.map_px);
    const reach = Math.hypot(v.w, v.h) * s, step = niceStep(reach / 5);
    for (let r = step; r <= reach; r += step) {
      g.beginPath(); g.arc(cp[0], cp[1], r / s * v.s, 0, 2 * Math.PI); g.strokeStyle = "rgba(255,255,255,.35)"; g.lineWidth = 1; g.stroke();
      label(g, fmtLen(r), cp[0] + r / s * v.s * 0.707, cp[1] - r / s * v.s * 0.707, "#ddd");
    }
    dot(g, cp, 7, "#1f8bff", "#fff"); label(g, `camera ${fmtLen(c.camera.height_m)} up`, cp[0] + 10, cp[1] + 16, "#9cd3ff");
  }
  if (S.camPos) { const p = v.scr(S.camPos); dot(g, p, 6, "#1f8bff", "#fff"); label(g, "camera (pose mode)", p[0] + 8, p[1] - 6, "#9cd3ff"); }
  // landmarks
  for (const lm of S.landmarks) {
    if (lm.type === "point") {
      const p = v.scr(lm.pts[0]); g.save(); g.translate(p[0], p[1]); g.rotate(Math.PI / 4);
      g.fillStyle = "#7CFC00"; g.fillRect(-5, -5, 10, 10); g.strokeStyle = "#000"; g.strokeRect(-5, -5, 10, 10); g.restore();
      label(g, lm.name, p[0] + 8, p[1] + 4, "#7CFC00");
    } else {
      for (let i = 0; i + 1 < lm.pts.length; i++) line(g, v.scr(lm.pts[i]), v.scr(lm.pts[i + 1]), "#7CFC00", 3);
      label(g, lm.name, v.scr(lm.pts[0])[0] + 6, v.scr(lm.pts[0])[1] - 6, "#7CFC00");
    }
  }
  S.linePts.forEach((p, i) => { dot(g, v.scr(p), 4, "#7CFC00"); if (i) line(g, v.scr(S.linePts[i - 1]), v.scr(p), "#7CFC00", 2, [5, 4]); });
  // video tracks: full paths, motion arrow at the end
  if (S.vres) {
    for (const tr of S.vres.tracks) {
      if (tr.points.length < 2) continue;
      const col = trackCol(tr.track_id), sel = S.selTrack === tr.track_id;
      g.beginPath();
      tr.points.forEach((q, i) => { const p = v.scr([q[1], q[2]]); i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); });
      g.globalAlpha = S.selTrack && !sel ? 0.4 : 1;
      g.lineJoin = "round"; g.strokeStyle = "rgba(0,0,0,.85)"; g.lineWidth = sel ? 8 : 6; g.stroke();   // casing
      g.strokeStyle = col; g.lineWidth = sel ? 4.5 : 3; g.stroke(); g.globalAlpha = 1;
      const st = v.scr([tr.points[0][1], tr.points[0][2]]);
      g.beginPath(); g.arc(st[0], st[1], 4, 0, 2 * Math.PI); g.fillStyle = col; g.fill();
      if (tr.heading_deg != null) {
        const e = tr.points[tr.points.length - 1], p = v.scr([e[1], e[2]]), a = tr.heading_deg * Math.PI / 180;
        arrow(g, p, [p[0] + 30 * Math.sin(a), p[1] - 30 * Math.cos(a)], col, sel ? 4 : 3);
      }
    }
  }
  // detections
  for (const d of S.dets) {
    const col = detColor(d), p = v.scr(d.map_px);
    if (c && c.camera) line(g, v.scr(c.camera.map_px), p, col, 1, [4, 4]);
    if (s && d.width_m) { g.beginPath(); g.arc(p[0], p[1], Math.max(4, d.width_m / 2 / s * v.s), 0, 2 * Math.PI); g.strokeStyle = col; g.lineWidth = 2; g.stroke(); }
    dot(g, p, 5, "#ff3b3b");
    if (d.facing_deg != null) {
      const a = d.facing_deg * Math.PI / 180;
      arrow(g, p, [p[0] + 42 * Math.sin(a), p[1] - 42 * Math.cos(a)], "#ffe600", 3);
    }
    label(g, `${detName(d)} ${d.cls}${d.speed_mps ? " " + d.speed_mps.toFixed(1) + " m/s" : ""}`, p[0] + 10, p[1] - 10, col);
    if (S.sel === d.id) {
      for (const r of landmarkRelations(d)) {
        line(g, p, v.scr(r.q), "rgba(124,252,0,.9)", 1.5, [3, 4]);
        const m = v.scr(r.q);                 // label at the landmark end, away from the animal's own label
        label(g, `${fmtLen(r.d)} to ${r.name}`, m[0] + 6, m[1] + 16, "#7CFC00");
      }
    }
  }
  // calibration pairs
  S.pairs.forEach((pr, i) => {
    if (!pr.map) return;
    const p = v.scr(pr.map), done = !!pr.cam;
    dot(g, p, 6, done ? "#22d3ee" : "#ff4fd8"); label(g, `${i + 1}`, p[0] + 7, p[1] - 6, done ? "#22d3ee" : "#ff4fd8");
    if (done && S.calib) {
      const q = camToMap(pr.cam);
      if (q) { line(g, p, v.scr(q), "#ff4fd8", 1); dot(g, v.scr(q), 2.5, "#ff4fd8", "#ff4fd8"); }
    }
  });
  // scale line / measure
  const twoPt = (pts, col, txt) => {
    pts.forEach((p) => dot(g, v.scr(p), 4, col));
    if (pts.length === 2) { line(g, v.scr(pts[0]), v.scr(pts[1]), col, 2); const m = v.scr(pts[1]); if (txt) label(g, txt, m[0] + 8, m[1], col); }
  };
  twoPt(S.scalePts, "#ffd23f", null);
  if (S.measurePts.length === 2 && s) twoPt(S.measurePts, "#ff4fd8", `${fmtLen(dist(S.measurePts[0], S.measurePts[1]) * s)}`);
  else twoPt(S.measurePts, "#ff4fd8", null);
  // probe from the camera
  if (S.probe && S.probe.src === "cam") {
    const q = camToMap(S.probe.p);
    if (q) cross(g, v.scr(q), "#ff4fd8");
  }
}
let rafPending = false;
function redraw() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => { rafPending = false; vCam.draw(drawCam); vMap.draw(drawMap); });
}

// ------------------------------------------------------------------------------------------------
// interaction
// ------------------------------------------------------------------------------------------------
function setTool(t) {
  S.tool = t;
  document.querySelectorAll(".tool").forEach((b) => b.classList.toggle("active", b.dataset.tool === t));
  if (t !== "lmline") S.linePts = [];
  const hints = {
    pan: "Pan: drag to move, wheel to zoom, drag a numbered point to adjust it.",
    pair: "Landmark pair: click a GROUND point in the camera, then the same point on the map (either order).",
    scale: "Scale line: click both ends of something of known length on the MAP.",
    box: "Draw box: drag a rectangle around an animal in the CAMERA image.",
    lmpoint: "Map point: click on the MAP and give it a name (e.g. boulder, waterhole, feeder).",
    lmline: "Map line: click points along a road / fence / shoreline on the MAP, double-click to finish.",
    measure: "Measure: click two points on the MAP.",
    height: "Height: click the FOOT (ground contact) then the TOP of a vertical object in the CAMERA image.",
    campos: "Camera position: click where the camera stands on the MAP (pose mode).",
  };
  $("status").textContent = hints[t] || "";
  redraw();
}
document.querySelectorAll(".tool").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));

function onClick(view, p) {
  if (!view.inside(p)) return;
  const k = view.kind;
  switch (S.tool) {
    case "pair": {
      const key = k === "cam" ? "cam" : "map", other = k === "cam" ? "map" : "cam";
      const last = S.pairs[S.pairs.length - 1];
      if (last && !last[key] && last[other]) last[key] = p;          // completes the pending pair
      else if (last && last[key] && !last[other]) last[key] = p;     // re-click before completing
      else S.pairs.push({ [key]: p, [other]: null });
      renderPairs(); redraw();
      const lp = S.pairs[S.pairs.length - 1];
      if (lp.cam && lp.map) autoFit();
      else $("status").textContent = `pair ${S.pairs.length}: now click the same point in the ${lp.cam ? "MAP" : "CAMERA"}`;
      break;
    }
    case "scale":
      if (k !== "map") return toast("Scale line goes on the map", true);
      S.scalePts = S.scalePts.length >= 2 ? [p] : [...S.scalePts, p];
      redraw();
      if (S.scalePts.length === 2) {
        setTimeout(() => {
          const L = parseFloat(prompt("Real length of this line in metres?", "10"));
          if (L > 0) {
            const px = dist(S.scalePts[0], S.scalePts[1]);
            $("mpp").value = (L / px).toPrecision(5);
            toast(`map scale set: ${(L / px).toPrecision(4)} m/px`, true);
            autoFit();
          }
        }, 30);
      }
      break;
    case "lmpoint": {
      if (k !== "map") return toast("Map points go on the map", true);
      const name = prompt("Name of this landmark?", `landmark ${S.landmarks.length + 1}`);
      if (name) { S.landmarks.push({ name, type: "point", pts: [p] }); renderLandmarks(); renderDets(); renderTracks(); redraw(); }
      break;
    }
    case "lmline":
      if (k !== "map") return toast("Map lines go on the map", true);
      S.linePts.push(p); redraw();
      break;
    case "measure":
      if (k !== "map") return toast("Measure on the map (use Height in the camera)", true);
      S.measurePts = S.measurePts.length >= 2 ? [p] : [...S.measurePts, p];
      if (S.measurePts.length === 2) {
        const m = dist(S.measurePts[0], S.measurePts[1]) * mpp();
        $("status").textContent = `distance ${fmtLen(m)}, bearing ${fmtDeg(bearingPx(S.measurePts[0], S.measurePts[1]))}`;
      }
      redraw();
      break;
    case "height":
      if (k !== "cam") return toast("Height works in the camera image", true);
      S.heightPts = S.heightPts.length >= 2 ? [p] : [...S.heightPts, p];
      S.heightRes = null;
      if (S.heightPts.length === 2) {
        api("/api/height", { foot: S.heightPts[0], top: S.heightPts[1] })
          .then((r) => { S.heightRes = r; $("status").textContent = `height ${fmtLen(r.height_m)}, ${fmtLen(r.distance_m)} from the camera`; redraw(); })
          .catch((e) => toast(e.message));
      }
      redraw();
      break;
    case "campos":
      if (k !== "map") return toast("Click the camera position on the map", true);
      S.camPos = p; $("pPos").textContent = `camera position: (${p[0].toFixed(0)}, ${p[1].toFixed(0)}) map px`; redraw();
      break;
  }
}
function onDblClick(view, e) {
  if (S.tool === "lmline" && view.kind === "map") {
    const pts = S.linePts.slice();
    // the double-click also fired two single clicks: drop the duplicate last point
    while (pts.length >= 2 && dist(pts[pts.length - 1], pts[pts.length - 2]) < 3 / view.s) pts.pop();
    if (pts.length >= 2) {
      const name = prompt("Name of this line (e.g. road, fence, shore)?", "road");
      if (name) S.landmarks.push({ name, type: "line", pts });
    } else toast("A line needs at least 2 points", true);
    S.linePts = []; renderLandmarks(); renderDets(); renderTracks(); redraw();
    return;
  }
  view.fit();
}
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "Escape") { S.linePts = []; S.scalePts = []; S.measurePts = []; S.heightPts = []; S.boxDraft = null; redraw(); }
  if (e.key === "Enter" && S.tool === "lmline") onDblClick(vMap, null);
  if ((e.key === "z" && (e.ctrlKey || e.metaKey)) && S.pairs.length) { S.pairs.pop(); renderPairs(); autoFit(); }
  if (S.video && e.target.tagName !== "SELECT") {
    const st = S.vres ? S.vres.stride : 1;
    if (e.key === "ArrowRight") { e.preventDefault(); stopPlay(); setFrame(S.frame + st); }
    if (e.key === "ArrowLeft") { e.preventDefault(); stopPlay(); setFrame(S.frame - st); }
    if (e.key === " ") { e.preventDefault(); togglePlay(); }
  }
});

function updateStatus() {
  const pr = S.probe;
  if (!pr) return;
  const s = mpp(), c = S.calib;
  let txt = `${pr.src} (${pr.p[0].toFixed(0)}, ${pr.p[1].toFixed(0)})`;
  let mp = pr.src === "map" ? pr.p : camToMap(pr.p);
  if (pr.src === "cam") txt += mp ? ` → map (${mp[0].toFixed(0)}, ${mp[1].toFixed(0)})` : (c ? " → above the horizon" : "");
  if (mp && c && c.camera && s) {
    txt += ` | ${fmtLen(dist(mp, c.camera.map_px) * s)} from camera, bearing ${fmtDeg(bearingPx(c.camera.map_px, mp))}`;
  }
  if (pr.src === "map" && c) txt += mapToCam(pr.p) ? "" : " | behind the camera";
  $("status").textContent = txt;
}

// ------------------------------------------------------------------------------------------------
// calibration
// ------------------------------------------------------------------------------------------------
function renderPairs() {
  const el = $("pairList");
  const err = S.calib && S.calib.fit_err_m ? S.calib.fit_err_m : null, loo = S.calib && S.calib.loo_err_m;
  let k = 0;
  el.innerHTML = S.pairs.length ? "" : '<span class="muted">No landmark pairs yet – use the 📍 Landmark pair tool.</span>';
  S.pairs.forEach((p, i) => {
    const f = (q) => q ? `(${q[0].toFixed(0)},${q[1].toFixed(0)})` : "…";
    let e = "";
    if (p.cam && p.map && err && k < err.length) {
      const scale = Math.sqrt(S.calib.landmark_area_m2 || 1);
      const cls = err[k] < 0.02 * scale ? "err-ok" : err[k] < 0.05 * scale ? "err-mid" : "err-bad";
      e = ` <span class="${cls}">fit ${fmtLen(err[k])}${loo && loo.length ? ` · held-out ${fmtLen(loo[k])}` : ""}</span>`;
      k++;
    }
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `<span>${i + 1}. cam ${f(p.cam)} ↔ map ${f(p.map)}${e}</span>`;
    const x = document.createElement("button"); x.className = "x"; x.textContent = "✕"; x.title = "delete";
    x.onclick = () => { S.pairs.splice(i, 1); renderPairs(); autoFit(); };
    div.appendChild(x); el.appendChild(div);
  });
}
function completePairs() { return S.pairs.filter((p) => p.cam && p.map); }
let fitTimer = null;
function autoFit() {
  clearTimeout(fitTimer);
  const need = $("hfov").value ? 3 : 4;
  if (completePairs().length >= need && mpp() > 0) fitTimer = setTimeout(() => fit(true), 150);
  else {
    renderPairs(); redraw();
    const n = completePairs().length;
    if (!mpp()) $("calibOut").innerHTML = '<div class="warn">Set the map scale (m/px or 📏 Scale line).</div>';
    else if (n < need) $("calibOut").innerHTML = `<div class="muted">${n}/${need} landmark pairs.</div>`;
  }
}
async function fit(quiet = false) {
  try {
    const r = await api("/api/calibrate", { pairs: completePairs(), m_per_px: mpp(), hfov: $("hfov").value || null });
    setCalib(r.calib);
  } catch (e) {
    if (quiet) $("calibOut").innerHTML = `<div class="warn">${e.message}</div>`;
    else toast(e.message);
  }
}
async function applyPose() {
  if (!S.camPos) return toast("Use the 📷 Camera position tool to click the camera on the map first");
  if (!(mpp() > 0)) return toast("Set the map scale first");
  try {
    const r = await api("/api/calibrate", { mode: "pose", m_per_px: mpp(), hfov: $("pFov").value,
      pose: { map_px: S.camPos, height: $("pH").value, heading: $("pHd").value, tilt: $("pTl").value } });
    setCalib(r.calib);
  } catch (e) { toast(e.message); }
}
function setCalib(c) {
  S.calib = c;
  // frames are resized to the calibration's pixel size on the server: draw/click in that space too
  if (c && S.camImg && (c.img_w !== S.camImg.w || c.img_h !== S.camImg.h)) {
    S.camImg = { w: c.img_w, h: c.img_h }; vCam.w = c.img_w; vCam.h = c.img_h; vCam.fit();
  }
  if (c && !$("mpp").value) $("mpp").value = +c.m_per_px.toPrecision(5);
  if (S.dets.length || S.vres) {
    S.dets = []; S.sel = null; S.vres = null; S.frameMap = null; S.selTrack = null; renderDets(); renderTracks();
    $("status").textContent = "Calibration changed: run detection / video processing again.";
  }
  renderCalib(); renderPairs(); redraw();
}
function renderCalib() {
  const c = S.calib, el = $("calibOut");
  if (!c) { el.innerHTML = ""; return; }
  let h = "";
  if (c.has_pose) {
    const sm = c.summary;
    h += `<div class="kv">
      <span>camera height</span><span>${fmtLen(sm.camera_height_m)}</span>
      <span>looking</span><span>${fmtDeg(sm.camera_heading_deg)}, tilted ${sm.camera_tilt_deg.toFixed(1)}° down</span>
      <span>field of view</span><span>${sm.hfov_deg.toFixed(0)}° <span class="muted">(${c.focal_source})</span></span>
      <span>on the map at</span><span>(${sm.camera_map_px[0].toFixed(0)}, ${sm.camera_map_px[1].toFixed(0)}) px</span>`;
    if (c.loo_median_m != null) h += `<span>expected accuracy</span><span>≈ ${fmtLen(c.loo_median_m)} near the landmarks <span class="muted">(held-out)</span></span>`;
    h += "</div>";
  }
  for (const w of c.warnings || []) h += `<div class="warn">⚠ ${w}</div>`;
  if (c.has_pose && !(c.warnings || []).length) h += '<div class="good">✓ Camera pose looks plausible. Check it matches where the camera really is.</div>';
  el.innerHTML = h;
}

// ------------------------------------------------------------------------------------------------
// detections & landmark relations
// ------------------------------------------------------------------------------------------------
function landmarkRelations(d) {
  const s = mpp(), out = [];
  for (const lm of S.landmarks) {
    if (lm.type === "point") out.push({ name: lm.name, d: dist(d.map_px, lm.pts[0]) * s, q: lm.pts[0], lm });
    else {
      let best = null;
      for (let i = 0; i + 1 < lm.pts.length; i++) { const r = segDist(d.map_px, lm.pts[i], lm.pts[i + 1]); if (!best || r.d < best.d) best = r; }
      out.push({ name: lm.name, d: best.d * s, q: best.q, lm });
    }
  }
  return out;
}
function headedFor(d) { return headedForDir(d.map_px, d.facing_deg); }
function headedForDir(p0, deg) {
  if (deg == null) return null;
  const d = { map_px: p0, facing_deg: deg };
  const s = mpp(), a = d.facing_deg * Math.PI / 180, dir = [Math.sin(a), -Math.cos(a)];
  let best = null;
  for (const lm of S.landmarks) {
    if (lm.type === "line") {
      for (let i = 0; i + 1 < lm.pts.length; i++) {
        const t = raySeg(d.map_px, dir, lm.pts[i], lm.pts[i + 1]);
        if (t != null && (!best || t * s < best.d)) best = { name: lm.name, d: t * s, txt: `reaches it in ${fmtLen(t * s)}` };
      }
    } else {
      const b = bearingPx(d.map_px, lm.pts[0]), off = Math.abs(((b - d.facing_deg + 540) % 360) - 180);
      const dd = dist(d.map_px, lm.pts[0]) * s;
      if (off <= 30 && (!best || dd < best.d)) best = { name: lm.name, d: dd, txt: `${fmtLen(dd)} away, ${Math.round(off)}° off` };
    }
  }
  return best;
}
function segCross(a, b, c, d) {   // do segments ab and cd intersect?
  const o = (p, q, r) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
  return o(a, b, c) !== o(a, b, d) && o(c, d, a) !== o(c, d, b);
}
function trackCrossings(tr) {
  const out = [];
  for (const lm of S.landmarks) {
    if (lm.type !== "line") continue;
    let hit = null;
    for (let i = 0; i + 1 < tr.points.length && !hit; i++) {
      const a = [tr.points[i][1], tr.points[i][2]], b = [tr.points[i + 1][1], tr.points[i + 1][2]];
      for (let j = 0; j + 1 < lm.pts.length; j++) if (segCross(a, b, lm.pts[j], lm.pts[j + 1])) { hit = tr.points[i + 1][0]; break; }
    }
    if (hit != null) out.push({ name: lm.name, t: hit });
  }
  return out;
}
function renderTracks() {
  const tbl = $("trackTable"), tb = tbl.querySelector("tbody");
  tbl.classList.toggle("hidden", !S.vres);
  if (!S.vres) return;
  tb.innerHTML = "";
  if (!S.vres.tracks.length) { tb.innerHTML = '<tr><td colspan="11" class="muted">No tracks – nothing detected in the processed frames.</td></tr>'; return; }
  for (const tr of S.vres.tracks) {
    const end = tr.points[tr.points.length - 1], endPx = [end[1], end[2]];
    const hf = tr.moving ? headedForDir(endPx, tr.heading_deg) : null;
    const rel = landmarkRelations({ map_px: endPx }).sort((a, b) => a.d - b.d)[0];
    const cr = trackCrossings(tr);
    const col = trackCol(tr.track_id);
    const cells = [
      `<b style="color:${col}">T${tr.track_id}</b>`, tr.cls,
      `${tr.t0.toFixed(1)}–${tr.t1.toFixed(1)} s <span class="muted">(${tr.n} fr)</span>`,
      tr.speed_mps != null ? `${tr.speed_mps.toFixed(2)} m/s` : "–",
      tr.moving ? `→ ${fmtDeg(tr.heading_deg)}` : '<span class="muted">standing</span>',
      fmtDeg(tr.facing_deg), `${fmtLen(tr.net_m)} <span class="muted">net · ${fmtLen(tr.path_m)} walked</span>`, fmtLen(tr.min_dist_m),
      hf ? `→ <b>${hf.name}</b> (${hf.txt}${hf.d && tr.speed_mps ? `, ~${Math.round(hf.d / tr.speed_mps)} s` : ""})`
        : (tr.moving && S.landmarks.length ? '<span class="muted">none of the landmarks</span>' : "–"),
      cr.length ? cr.map((c) => `${c.name} @ ${c.t.toFixed(1)} s`).join(", ") : "–",
      rel ? `${rel.name} ${fmtLen(rel.d)}` : '<span class="muted">add map landmarks</span>',
    ];
    const row = document.createElement("tr");
    if (S.selTrack === tr.track_id) row.className = "sel";
    row.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
    row.onclick = () => {
      S.selTrack = S.selTrack === tr.track_id ? null : tr.track_id;
      renderTracks(); if (S.selTrack) setFrame(tr.first_frame); else redraw();
    };
    tb.appendChild(row);
  }
}
function speciesCell(d) {
  // CLIP second opinion on the detector's label (species_check.py)
  const sc = d.species_check;
  if (!sc) return d.cls;
  if (sc.status === "corrected")
    return `<span class="err-mid" title="detector said ${sc.detector}; CLIP ${sc.clip} ${sc.p.toFixed(2)}">${d.cls} ✎</span>`;
  if (sc.status === "uncertain")
    return `<span class="err-bad" title="CLIP is not sure: ${sc.clip ?? "?"} ${sc.p.toFixed(2)} – check the species">${d.cls} ?</span>`;
  return `<span title="CLIP: ${sc.clip} ${sc.p.toFixed(2)} (${sc.status})">${d.cls}</span>`;
}
function renderDets() {
  const tb = document.querySelector("#detTable tbody");
  tb.innerHTML = "";
  if (!S.dets.length) { tb.innerHTML = '<tr><td colspan="13" class="muted">No animals yet – run detection or draw a box.</td></tr>'; return; }
  for (const d of S.dets) {
    const tr = document.createElement("tr");
    if (S.sel === d.id) tr.className = "sel";
    const rel = landmarkRelations(d).sort((a, b) => a.d - b.d)[0];
    const hf = headedFor(d);
    const cells = [
      d.id, speciesCell(d), d.conf != null ? d.conf.toFixed(2) : "–", fmtLen(d.distance_m), fmtDeg(d.bearing_from_camera_deg),
      fmtLen(d.height_m), fmtLen(d.width_m),
      d.facing_deg != null ? fmtDeg(d.facing_deg) : '<span class="muted">needs keypoints</span>',
      d.track_id ? `<b style="color:${trackCol(d.track_id)}">T${d.track_id}</b>` + (d.speed_mps != null ? ` ${d.speed_mps.toFixed(2)} m/s → ${fmtDeg(d.heading_deg)}` : "") : "–",
      hf ? `→ <b>${hf.name}</b> (${hf.txt})` : (d.facing_deg != null && S.landmarks.length ? '<span class="muted">none of the landmarks</span>' : "–"),
      rel ? `${rel.name} ${fmtLen(rel.d)}` : '<span class="muted">add map landmarks</span>',
      (d.foot_source === "keypoints" ? "paws" : "box") + (d.foot_visible === false ? " ⚠ cut off" : d.occluded ? " ⚠ hidden" : ""),
    ];
    tr.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
    if (d.foot_visible === false) tr.title = "foot outside the frame: position unreliable";
    else if (d.occluded) tr.title = "feet hidden behind a nearer animal: position unreliable";
    const td = document.createElement("td"), x = document.createElement("button");
    x.className = "x ghost"; x.textContent = "✕"; x.onclick = (e) => { e.stopPropagation(); S.dets = S.dets.filter((q) => q !== d); renderDets(); redraw(); };
    td.appendChild(x); tr.appendChild(td);
    tr.onclick = () => { S.sel = S.sel === d.id ? null : d.id; renderDets(); redraw(); };
    tb.appendChild(tr);
  }
}
function detRequest() {
  const mode = $("detMode").value, txt = $("detText").value;
  return { mode: mode === "world" ? "world" : "coco", classes: mode === "coco_custom" ? txt : "", prompts: mode === "world" ? txt : "",
    conf: parseFloat($("conf").value), keypoints: $("useKp").checked, species_check: $("useSpecies").checked,
    frame: S.video ? S.frame : null };
}
async function detect() {
  if (!S.calib) return toast("Calibrate first (or load an example / calib.json)");
  busy(true, "detecting animals… (first run loads the models)");
  try {
    const r = await api("/api/detect", detRequest());
    S.dets = r.detections; S.sel = S.dets.length ? S.dets[0].id : null;
    renderDets(); redraw();
    toast(S.dets.length ? `${S.dets.length} animal(s) found` : "nothing found – lower the confidence, change the classes/prompts, or draw a box", true);
  } catch (e) { toast(e.message); } finally { busy(false); }
}
async function manualBox(b) {
  if (!S.calib) return toast("Calibrate first");
  busy(true, "measuring…");
  try {
    const r = await api("/api/detect", { ...detRequest(), boxes: [b] });
    const nid = S.dets.reduce((m, d) => Math.max(m, d.id), 0) + 1;
    r.detections.forEach((d, i) => { d.id = nid + i; S.dets.push(d); S.sel = d.id; });
    renderDets(); redraw();
  } catch (e) { toast(e.message); } finally { busy(false); }
}
function downloadDets() {
  const out = S.dets.map((d) => ({ ...d, headed_for: headedFor(d), landmarks: landmarkRelations(d).map((r) => ({ name: r.name, distance_m: r.d })) }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ detections: out, landmarks: S.landmarks, m_per_px: mpp() }, null, 1)], { type: "application/json" }));
  a.download = "detections.json"; a.click();
}

function renderLandmarks() {
  const el = $("lmList");
  el.innerHTML = S.landmarks.length ? "" : '<span class="muted">No landmarks yet.</span>';
  S.landmarks.forEach((lm, i) => {
    const div = document.createElement("div"); div.className = "item";
    div.innerHTML = `<span>${lm.type === "point" ? "◆" : "〰"} ${lm.name.replace(/</g, "&lt;")}</span>`;
    const x = document.createElement("button"); x.className = "x"; x.textContent = "✕";
    x.onclick = () => { S.landmarks.splice(i, 1); renderLandmarks(); renderDets(); renderTracks(); redraw(); };
    div.appendChild(x); el.appendChild(div);
  });
}

// ------------------------------------------------------------------------------------------------
// loading
// ------------------------------------------------------------------------------------------------
async function showImages(r) {
  const jobs = [];
  if (r.camera) {
    stopPlay(); S.vres = null; S.frameMap = null; S.selTrack = null; renderTracks();
    S.video = r.video || null; S.frame = 0;
    $("videoSec").classList.toggle("hidden", !S.video);
    if (S.video) {
      $("vidSlider").max = S.video.n - 1; $("vidSlider").value = 0;
      $("vidInfo").textContent = `${S.video.w}×${S.video.h}, ${S.video.n} frames, ${S.video.fps.toFixed(1)} fps, ${S.video.duration.toFixed(1)} s`;
      $("vidStride").value = Math.max(1, Math.round(S.video.n / 400));
      $("vidFrom").value = ""; $("vidTo").value = ""; $("dlAnnot").classList.add("hidden"); updateVidPos();
    }
    S.camImg = r.camera; jobs.push(vCam.setImage("/img/camera", r.camera.w, r.camera.h));
  }
  if (r.map) { S.mapImg = r.map; jobs.push(vMap.setImage("/img/map", r.map.w, r.map.h)); }
  await Promise.all(jobs);
}
function resetWork() {
  stopPlay(); S.vres = null; S.frameMap = null; S.selTrack = null;
  S.pairs = []; S.calib = null; S.dets = []; S.sel = null; S.landmarks = []; S.scalePts = []; S.measurePts = [];
  S.heightPts = []; S.linePts = []; S.camPos = null; $("calibOut").innerHTML = "";
}
async function loadExample() {
  const name = $("exampleSel").value;
  if (!name) return toast("Pick an example first", true);
  busy(true, "loading example…");
  try {
    const r = await api("/api/example", { name });
    resetWork();
    $("mpp").value = r.m_per_px ? +r.m_per_px.toPrecision(5) : ""; $("hfov").value = r.hfov || "";
    S.pairs = (r.pairs || []).map((p) => ({ cam: p.cam, map: p.map }));
    S.landmarks = (r.landmarks || []).map((l) => ({ name: l.name, type: l.type || "point", pts: l.pts }));
    if (r.detector) {
      $("detMode").value = r.detector.mode === "world" ? "world" : (r.detector.classes ? "coco_custom" : "coco");
      $("detText").value = r.detector.prompts || r.detector.classes || "";
      if (r.detector.conf) { $("conf").value = r.detector.conf; $("confVal").textContent = r.detector.conf; }
      onDetMode();
    }
    await showImages(r);
    if (r.calib) setCalib(r.calib);
    else if (S.pairs.length) await fit();
    renderPairs(); renderLandmarks(); renderDets();
    toast(r.calib ? "Example loaded with its saved calibration – press Detect" : "Example loaded – the landmark pairs are pre-filled", true);
  } catch (e) { toast(e.message); } finally { busy(false); }
}
async function upload() {
  const fd = new FormData();
  for (const [id, role] of [["fCamera", "camera"], ["fMap", "map"], ["fCalib", "calib"]])
    if ($(id).files[0]) fd.append(role, $(id).files[0]);
  if (![...fd.keys()].length) return toast("Choose at least one file", true);
  busy(true, "uploading…");
  try {
    const r = await api("/api/upload", fd, true);
    if (r.camera || r.map) resetWork();
    await showImages(r);
    if (r.pairs) S.pairs = r.pairs.map((p) => ({ cam: p.cam, map: p.map }));
    if (r.m_per_px) $("mpp").value = +r.m_per_px.toPrecision(5);
    if (r.calib) setCalib(r.calib);
    renderPairs(); renderLandmarks(); renderDets();
    toast("Uploaded", true);
  } catch (e) { toast(e.message); } finally { busy(false); }
}
function onDetMode() {
  const m = $("detMode").value;
  $("detText").classList.toggle("hidden", m === "coco");
  $("detText").placeholder = m === "world" ? "prompts, e.g. moose deer wild boar" : "COCO classes, e.g. cow horse elephant";
}

// ------------------------------------------------------------------------------------------------
// video
// ------------------------------------------------------------------------------------------------
function updateVidPos() {
  if (!S.video) return;
  const t = S.frame / S.video.fps;
  let extra = "";
  if (S.frameMap) extra = S.frameMap.has(S.frame) ? " · processed" : " · not processed";
  $("vidPos").textContent = `frame ${S.frame} / ${S.video.n - 1} · ${t.toFixed(2)} s${extra}`;
}
function framesDets(i) {      // detections of the processed frame shown at video frame i
  if (!S.vres) return null;
  const st = S.vres.stride;
  for (let k = i; k > i - st && k >= 0; k--) if (S.frameMap.has(k)) return S.frameMap.get(k);
  return [];
}
let frameReq = 0;
async function setFrame(i, quiet = false) {
  if (!S.video) return;
  i = Math.max(0, Math.min(S.video.n - 1, Math.round(i)));
  S.frame = i; $("vidSlider").value = i; updateVidPos();
  const my = ++frameReq;
  try {
    await vCam.setImage(`/video/frame/${i}?v=${S.video.id}`, S.camImg.w, S.camImg.h, true);
  } catch (e) { if (!quiet) toast(e.message); return; }
  if (my !== frameReq) return;
  const fd = framesDets(i);
  if (fd) { S.dets = fd.map((d) => ({ ...d })); if (S.sel && !S.dets.some((d) => d.id === S.sel)) S.sel = null; renderDets(); }
  redraw();
}
function stopPlay() { S.playing = false; $("vidPlay").textContent = "▶ Play"; }
async function togglePlay() {
  if (!S.video) return;
  if (S.playing) return stopPlay();
  S.playing = true; $("vidPlay").textContent = "⏸ Pause";
  const step = S.vres ? S.vres.stride : 1, dt = 1000 * step / S.video.fps;
  if (S.frame + step > S.video.n - 1) await setFrame(0, true);
  while (S.playing) {
    const t0 = performance.now(), nxt = S.frame + step;
    if (nxt > S.video.n - 1) break;
    await setFrame(nxt, true);
    await new Promise((r) => setTimeout(r, Math.max(0, dt - (performance.now() - t0))));
  }
  stopPlay();
}
let pollT = null;
async function processVideo() {
  if (!S.video) return;
  if (!S.calib) return toast("Calibrate first (or load an example / calib.json)");
  const fps = S.video.fps, from = $("vidFrom").value, to = $("vidTo").value;
  const body = { ...detRequest(), frame: null, stride: parseInt($("vidStride").value) || 1,
    start: from !== "" ? Math.round(parseFloat(from) * fps) : 0, end: to !== "" ? Math.round(parseFloat(to) * fps) : null,
    render: $("vidRender").checked };
  try { await api("/api/video/process", body); } catch (e) { return toast(e.message); }
  stopPlay();
  S.job = true; $("vidProcess").disabled = true; $("vidCancel").classList.remove("hidden"); $("vidProg").classList.remove("hidden");
  $("dlAnnot").classList.add("hidden"); $("vidBar").style.width = "0";
  const t0 = performance.now();
  const poll = async () => {
    let st;
    try { st = await api("/api/video/status"); } catch (e) { toast(e.message); return finish(); }
    $("vidBar").style.width = `${Math.round(100 * st.progress)}%`;
    const el = (performance.now() - t0) / 1000, eta = st.progress > 0.02 ? el / st.progress - el : null;
    $("vidProgTxt").textContent = `${Math.round(100 * st.progress)} % · ${st.processed} frames analysed` + (eta != null ? ` · ~${Math.round(eta)} s left` : "");
    if (st.status === "running") { pollT = setTimeout(poll, 800); return; }
    if (st.status === "error") { toast("video processing failed: " + st.error); return finish(); }
    const full = await api("/api/video/status?full=1");
    S.vres = full.result;
    S.frameMap = new Map(S.vres.frames.map((f) => [f.i, f.dets]));
    $("dlAnnot").classList.toggle("hidden", !full.has_video);
    renderTracks();
    const first = S.vres.frames.find((f) => f.dets.length);
    await setFrame(first ? first.i : S.frame);
    toast(`${st.status === "cancelled" ? "Cancelled – partial result: " : ""}${S.vres.tracks.length} track(s) in ${S.vres.frames.length} analysed frames`, true);
    finish();
  };
  const finish = () => { S.job = false; $("vidProcess").disabled = false; $("vidCancel").classList.add("hidden"); };
  poll();
}
function downloadTracks() {
  if (!S.vres) return toast("Process the video first", true);
  const tracks = S.vres.tracks.map((tr) => {
    const e = tr.points[tr.points.length - 1];
    return { ...tr, headed_for: tr.moving ? headedForDir([e[1], e[2]], tr.heading_deg) : null, crossed: trackCrossings(tr),
      points_note: "[t_s, map_x_px, map_y_px]" };
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ tracks, landmarks: S.landmarks, m_per_px: mpp(), fps: S.vres.fps,
    stride: S.vres.stride, frames: S.vres.frames }, null, 1)], { type: "application/json" }));
  a.download = "tracks.json"; a.click();
}

// ------------------------------------------------------------------------------------------------
// wiring
// ------------------------------------------------------------------------------------------------
$("helpBtn").onclick = () => $("help").classList.toggle("hidden");
$("loadExample").onclick = loadExample;
$("uploadBtn").onclick = upload;
$("fitBtn").onclick = () => fit(false);
$("clearPairs").onclick = () => { if (confirm("Delete all landmark pairs?")) { S.pairs = []; renderPairs(); redraw(); } };
$("poseBtn").onclick = applyPose;
$("detectBtn").onclick = detect;
$("dlDets").onclick = downloadDets;
$("detMode").onchange = onDetMode;
$("conf").oninput = () => { $("confVal").textContent = $("conf").value; };
$("mpp").onchange = autoFit;
$("hfov").onchange = autoFit;
$("vidSlider").oninput = () => { stopPlay(); setFrame(parseInt($("vidSlider").value), true); };
$("vidPrev").onclick = () => { stopPlay(); setFrame(S.frame - (S.vres ? S.vres.stride : 1)); };
$("vidNext").onclick = () => { stopPlay(); setFrame(S.frame + (S.vres ? S.vres.stride : 1)); };
$("vidPlay").onclick = togglePlay;
$("vidProcess").onclick = processVideo;
$("vidCancel").onclick = () => api("/api/video/cancel", {}).catch((e) => toast(e.message));
$("dlTracks").onclick = downloadTracks;
$("dlCalib").onclick = (e) => { if (!S.calib) { e.preventDefault(); toast("Not calibrated yet", true); } };

(async function init() {
  try {
    const r = await api("/api/info");
    for (const [k, v] of Object.entries(r.examples)) {
      if (!v.available) continue;
      const o = document.createElement("option"); o.value = k; o.textContent = v.title; $("exampleSel").appendChild(o);
    }
    S.kpAvailable = r.keypoints;
    $("useKp").disabled = !r.keypoints; $("useKp").checked = r.keypoints;
    $("kpNote").textContent = r.keypoints ? "" : "(weights missing – see keypoints.py)";
    $("useSpecies").disabled = !r.species_check; $("useSpecies").checked = r.species_check;
    $("speciesNote").textContent = r.species_check ? "" : "(CLIP weights missing – see species_check.py)";
  } catch (e) { toast("cannot reach the server: " + e.message); }
  renderPairs(); renderLandmarks(); renderDets(); onDetMode(); setTool("pan");
  $("status").textContent = "Load an example or upload a camera frame + map to start.";
})();
