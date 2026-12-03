#!/usr/bin/env python3
"""
Servidor HTTP ligero de streaming MJPEG + controles de calibración para RGB MAPIR.
Usa únicamente la librería estándar de Python (`http.server`) y OpenCV (`cv2.imencode`).
"""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2


_HTML_PAGE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RGB MAPIR - Calibración Web</title>
<style>
  body { font-family: system-ui, sans-serif; background: #14161a; color: #eaeef2; margin: 0; padding: 14px; }
  .wrap { max-width: 780px; margin: 0 auto; }
  h2 { margin: 0 0 8px 0; font-size: 1.15rem; }
  .badge { padding: 8px 12px; border-radius: 6px; font-weight: 600; margin-bottom: 10px; background: #22262e; }
  .ok { background: #174a28; color: #9cf2b4; }
  .warn { background: #4a3512; color: #ffd67a; }
  .wait { background: #1d3557; color: #a8dadc; }
  .saved { background: #1b5e20; color: #fff; padding: 6px 10px; border-radius: 5px; margin-bottom: 10px; display: none; }
  img { width: 100%; max-width: 720px; border-radius: 6px; border: 1px solid #30363d; background: #000; display: block; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 12px; }
  .card { background: #1d2026; padding: 10px; border-radius: 6px; border: 1px solid #2b303a; }
  label { display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 4px; }
  input[type=range] { width: 100%; }
  .btns { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  button { padding: 10px 14px; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 0.92rem; }
  .b-save { background: #2563eb; color: #fff; }
  .b-start { background: #16a34a; color: #fff; }
  .b-recal { background: #d97706; color: #fff; }
  .b-load { background: #7c3aed; color: #fff; }
  .b-down { background: #0f766e; color: #fff; }
  .tabs { display: flex; gap: 6px; margin-bottom: 12px; border-bottom: 1px solid #2b303a; padding-bottom: 8px; flex-wrap: wrap; }
  .tab-btn { background: #1d2026; color: #9ca3af; padding: 8px 14px; border-radius: 6px; border: 1px solid #2b303a; cursor: pointer; font-weight: 600; font-size: 0.9rem; }
  .tab-btn.active { background: #2563eb; color: #fff; border-color: #2563eb; }
  .tab-btn.ready { border-color: #16a34a; color: #9cf2b4; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .lidar-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  #lidar_canvas { width: 100%; max-width: 560px; aspect-ratio: 1 / 1; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.82rem; color: #cbd5e1; margin-top: 8px; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  pre#reporte_texto { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 12px; overflow-x: auto; font-size: 0.88rem; line-height: 1.4; color: #e2e8f0; white-space: pre-wrap; }
  #mapa_svg_wrap { background: #f8fafc; border: 1px solid #30363d; border-radius: 6px; padding: 8px; margin-top: 10px; overflow-x: auto; }
  #mapa_svg_wrap svg { width: 100%; height: auto; display: block; }
</style>
</head>
<body>
<div class="wrap">
  <h2>Robot Desmalezador — Panel Web</h2>
  <div class="tabs">
    <button id="tbtn_mapir" class="tab-btn active" onclick="cambiarTab('mapir')">1. MAPIR en Vivo</button>
    <button id="tbtn_lidar" class="tab-btn" onclick="cambiarTab('lidar')">2. LiDAR / Troncos</button>
    <button id="tbtn_reporte" class="tab-btn" onclick="cambiarTab('reporte')">3. Reporte y Mapa</button>
  </div>

  <div id="tab_mapir" class="tab-pane active">
    <div id="estado" class="badge wait">Conectando...</div>
    <div id="aviso" class="saved">Parámetros guardados en JSON</div>
    <img id="mapir_stream" src="/stream" alt="Stream RGB MAPIR">
    <div class="btns">
      <button class="b-save" onclick="accion('guardar')">Guardar parámetros</button>
      <button class="b-start" onclick="accion('iniciar')">Guardar e Iniciar Avance</button>
      <button class="b-recal" onclick="accion('recalibrar')">Re-calibrar Panel QR</button>
      <button class="b-load" onclick="document.getElementById('file_json').click()">Cargar JSON</button>
      <button class="b-down" onclick="window.location.href='/download_json'">Descargar JSON</button>
      <input id="file_json" type="file" accept=".json,application/json" style="display:none">
    </div>
    <div class="grid">
      <div class="card"><label>Umbral Verde <span id="v_umbral_verde">22</span></label>
        <input id="umbral_verde" type="range" min="1" max="150" value="22"></div>
      <div class="card"><label>Factor Panel % <span id="v_factor_luz_pct">25</span></label>
        <input id="factor_luz_pct" type="range" min="5" max="100" value="25"></div>
      <div class="card"><label>ROI Ancho (cm) <span id="v_roi_ancho_cm">18</span></label>
        <input id="roi_ancho_cm" type="range" min="5" max="45" value="18"></div>
      <div class="card"><label>ROI Alto (cm) <span id="v_roi_alto_cm">16</span></label>
        <input id="roi_alto_cm" type="range" min="5" max="45" value="16"></div>
      <div class="card"><label>Min Maleza (mm) <span id="v_min_maleza_mm">30</span></label>
        <input id="min_maleza_mm" type="range" min="10" max="100" value="30"></div>
      <div class="card"><label>Área Mín (px) <span id="v_area_min_px">250</span></label>
        <input id="area_min_px" type="range" min="50" max="4000" step="10" value="250"></div>
    </div>
  </div>

  <div id="tab_lidar" class="tab-pane">
    <div class="lidar-bar">
      <div id="lidar_info" class="badge wait" style="margin:0;">Esperando datos de /scan...</div>
      <label style="margin:0;gap:6px;align-items:center;">Rango:
        <select id="lidar_rango" style="background:#1d2026;color:#eaeef2;border:1px solid #30363d;padding:4px 8px;border-radius:4px;">
          <option value="2.5">2.5 m</option>
          <option value="4.0" selected>4.0 m</option>
          <option value="6.0">6.0 m</option>
        </select>
      </label>
    </div>
    <canvas id="lidar_canvas" width="560" height="560"></canvas>
    <div class="legend">
      <span><span class="dot" style="background:#00d9ff;"></span>Árbol próximo (lookahead)</span>
      <span><span class="dot" style="background:#facc15;"></span>Línea guía</span>
      <span><span class="dot" style="background:#fb923c;"></span>Lateral verificando</span>
      <span><span class="dot" style="background:#22c55e;"></span>Lateral confirmado</span>
    </div>

    <!-- [EXPERIMENTAL] PID de rumbo -->
    <div class="grid">
      <div class="card"><label>Distancia cruda (m) <span id="pid_v_dist">—</span></label></div>
      <div class="card"><label>Rumbo enviado (°) <span id="pid_v_enviado">—</span></label></div>
      <div class="card"><label>P (°) <span id="pid_v_p">—</span></label></div>
      <div class="card"><label>I (°) <span id="pid_v_i">—</span></label></div>
      <div class="card"><label>D (°) <span id="pid_v_d">—</span></label></div>
    </div>
    <div class="grid">
      <div class="card"><label>kp <span id="v_pid_kp">—</span></label>
        <input id="pid_kp" type="range" min="0" max="100" step="0.5" value="30"></div>
      <div class="card"><label>ki <span id="v_pid_ki">—</span></label>
        <input id="pid_ki" type="range" min="0" max="30" step="0.1" value="5"></div>
      <div class="card"><label>kd <span id="v_pid_kd">—</span></label>
        <input id="pid_kd" type="range" min="0" max="50" step="0.1" value="5"></div>
      <div class="card"><label>lookahead (m) <span id="v_pid_lookahead">—</span></label>
        <input id="pid_lookahead" type="range" min="1.5" max="4.0" step="0.1" value="3.0"></div>
    </div>
    <div class="btns">
      <button class="b-recal" id="pid_reset">Restaurar kp/ki/kd/lookahead iniciales</button>
    </div>
  </div>

  <div id="tab_reporte" class="tab-pane">
    <div class="lidar-bar">
      <span id="reporte_badge" class="badge wait" style="margin:0;">Esperando término de la rutina...</span>
      <button class="b-save" onclick="cargarMapaSvg()">Refrescar mapa</button>
    </div>
    <pre id="reporte_texto">La rutina aún está en curso. El reporte aparecerá aquí al finalizar.</pre>
    <div id="mapa_svg_wrap"><em>Aún no hay mapa generado (mapa_arboles.svg).</em></div>
  </div>
</div>
<script>
const campos = ["umbral_verde","factor_luz_pct","roi_ancho_cm","roi_alto_cm","min_maleza_mm","area_min_px"];
let timerEnvio = null;
let editando = false;

function enviarParams() {
  const payload = {};
  campos.forEach(c => payload[c] = Number(document.getElementById(c).value));
  fetch("/params", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)}).catch(()=>{});
}

campos.forEach(c => {
  const el = document.getElementById(c);
  el.addEventListener("pointerdown", () => { editando = true; });
  el.addEventListener("pointerup", () => { editando = false; });
  el.addEventListener("input", () => {
    document.getElementById("v_" + c).textContent = el.value;
    clearTimeout(timerEnvio);
    timerEnvio = setTimeout(enviarParams, 80);
  });
});

function accion(nombre) {
  fetch("/action", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({action:nombre})}).catch(()=>{});
}

let avisoLocalHasta = 0;
document.getElementById("file_json").addEventListener("change", async (ev) => {
  const input = ev.target;
  const file = input.files && input.files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new Error("El archivo no contiene un objeto JSON válido");
    }
    data._archivo = file.name;
    const resp = await fetch("/params", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data),
    });
    if (!resp.ok) throw new Error("Error HTTP " + resp.status);
    if (typeof aplicarPidDesdeJson === "function") aplicarPidDesdeJson(data);
    const av = document.getElementById("aviso");
    av.textContent = "Parámetros cargados: " + file.name;
    av.style.display = "block";
    avisoLocalHasta = Date.now() + 2500;
    await refrescarEstado();
  } catch (err) {
    alert("No se pudo cargar el JSON: " + err.message);
  } finally {
    input.value = "";
  }
});

let tabActual = "mapir";
let reporteCargado = false;
let lidarOcupado = false;
let statusOcupado = false;

function cambiarTab(nombre) {
  tabActual = nombre;
  ["mapir","lidar","reporte"].forEach(t => {
    document.getElementById("tab_" + t).classList.toggle("active", t === nombre);
    document.getElementById("tbtn_" + t).classList.toggle("active", t === nombre);
  });
  const img = document.getElementById("mapir_stream");
  if (nombre === "mapir") {
    img.src = "/stream?t=" + Date.now();
  } else {
    img.src = "data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=";
  }
  if (nombre === "lidar") {
    refrescarLidar();
  } else if (nombre === "reporte") {
    cargarMapaSvg();
  }
}

async function cargarMapaSvg() {
  try {
    const r = await fetch("/mapa.svg?t=" + Date.now());
    if (!r.ok) return;
    const svgText = await r.text();
    if (svgText.includes("<svg")) {
      document.getElementById("mapa_svg_wrap").innerHTML = svgText;
    }
  } catch (e) {}
}

function dibujarLidar(data) {
  const canvas = document.getElementById("lidar_canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;
  const rangoM = Number(document.getElementById("lidar_rango").value) || 4.0;
  const esc = (Math.min(W, H) * 0.46) / rangoM;
  const toCanvas = (lx, ly) => [cx + ly * esc, cy + lx * esc];

  ctx.fillStyle = "#0d1117";
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let r = 0.5; r <= rangoM + 0.01; r += 0.5) {
    ctx.beginPath();
    ctx.arc(cx, cy, r * esc, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(0, cy); ctx.lineTo(W, cy);
  ctx.moveTo(cx, 0); ctx.lineTo(cx, H);
  ctx.stroke();

  // Robot en el centro mirando hacia arriba
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath();
  ctx.moveTo(cx, cy - 10);
  ctx.lineTo(cx - 7, cy + 7);
  ctx.lineTo(cx + 7, cy + 7);
  ctx.closePath();
  ctx.fill();

  const markers = data.markers || [];
  let resumen = `Marcadores: ${markers.length}`;
  if (data.dist_lateral !== null && data.dist_lateral !== undefined) {
    resumen += ` | Dist. lateral guía: ${Number(data.dist_lateral).toFixed(2)} m`;
  }
  for (const m of markers) {
    const rgba = `rgba(${Math.round(m.r*255)},${Math.round(m.g*255)},${Math.round(m.b*255)},${Math.max(0.25, m.a)})`;
    if (m.type === 4 && m.points && m.points.length >= 2) {
      ctx.strokeStyle = rgba;
      ctx.lineWidth = 2;
      ctx.beginPath();
      m.points.forEach((p, idx) => {
        const [x, y] = toCanvas(p[0], p[1]);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    } else if (m.type === 3) {
      const [x, y] = toCanvas(m.x, m.y);
      const rad = Math.max(6, (m.sx * 0.5) * esc);
      ctx.fillStyle = rgba;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (m.type === 9 && m.text) {
      const [x, y] = toCanvas(m.x, m.y);
      ctx.fillStyle = rgba;
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText(m.text, x + 8, y - 8);
    }
  }
  const info = document.getElementById("lidar_info");
  info.className = markers.length > 0 ? "badge ok" : "badge warn";
  info.textContent = resumen;
}

async function refrescarLidar() {
  if (tabActual !== "lidar" || lidarOcupado) return;
  lidarOcupado = true;
  try {
    const r = await fetch("/lidar");
    if (!r.ok) return;
    const datosLidar = await r.json();
    dibujarLidar(datosLidar);
    if (typeof actualizarPidLidar === "function") {
      try { actualizarPidLidar(datosLidar); } catch (e) {}
    }
  } catch (e) {} finally {
    lidarOcupado = false;
  }
}
setInterval(refrescarLidar, 180);

async function refrescarEstado() {
  if (statusOcupado) return;
  statusOcupado = true;
  try {
    const r = await fetch("/status");
    const d = await r.json();
    const est = document.getElementById("estado");
    if (!d.calibracion_habilitada) {
      est.className = "badge wait";
      est.textContent = "PASO 1: CALIBRANDO BOMBA (espere a que termine)...";
    } else if (!d.calibrado) {
      est.className = "badge warn";
      est.textContent = "ESPERANDO PANEL QR MAPIR (o presione Guardar)";
    } else {
      est.className = d.maleza ? "badge ok" : "badge warn";
      est.textContent = `MALEZA: ${d.maleza ? "SI" : "NO"} | Área: ${Math.round(d.area_px)} px (${d.porcentaje.toFixed(1)}%) | WB R:${d.gain_r.toFixed(2)} B:${d.gain_b.toFixed(2)}`;
    }
    const av = document.getElementById("aviso");
    if (d.aviso_guardado) {
      av.textContent = "Parámetros guardados en JSON";
      av.style.display = "block";
    } else if (Date.now() < avisoLocalHasta) {
      av.style.display = "block";
    } else {
      av.style.display = "none";
    }
    if (d.reporte_final && !reporteCargado) {
      reporteCargado = true;
      document.getElementById("reporte_texto").textContent = d.reporte_final.trim();
      const rb = document.getElementById("reporte_badge");
      rb.className = "badge ok";
      rb.textContent = "Rutina finalizada";
      const btn = document.getElementById("tbtn_reporte");
      btn.classList.add("ready");
      btn.textContent = "3. Reporte y Mapa ●";
      cargarMapaSvg();
    }
    if (!editando) {
      campos.forEach(c => {
        const el = document.getElementById(c);
        if (document.activeElement !== el && d[c] !== undefined) {
          el.value = d[c];
          document.getElementById("v_" + c).textContent = d[c];
        }
      });
    }
  } catch (e) {} finally {
    statusOcupado = false;
  }
}
setInterval(refrescarEstado, 400);
refrescarEstado();
</script>
<script>
// ===== [EXPERIMENTAL] PID de rumbo en la pestaña LiDAR =====
// Bloque separado: si falla, no afecta al resto de la página.
const PID_GAN = ["kp", "ki", "kd", "lookahead"];
let pidEditando = false;
let pidUltimoCambio = 0;
let pidGanInicial = null;
let pidLookaheadInicial = null;
let pidTimer = null;
let pidPendiente = {};

function pidNum(v, dec) {
  return (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(dec);
}

function pidPonerSlider(k, v) {
  const num = Number(v);
  if (v === null || v === undefined || !isFinite(num)) return;
  const el = document.getElementById("pid_" + k);
  if (el.max !== "" && num > Number(el.max)) {
    el.max = String(Math.ceil(num));
  }
  el.value = num;
  document.getElementById("v_pid_" + k).textContent = num.toFixed(2);
}

function aplicarPidDesdeJson(data) {
  if (!data || typeof data !== "object") return;
  const aliases = {
    kp: ["kp", "kp_rumbo"],
    ki: ["ki", "ki_rumbo"],
    kd: ["kd", "kd_rumbo"],
    lookahead: ["lookahead", "lookahead_max"],
  };
  let aplicado = false;
  for (const [canon, keys] of Object.entries(aliases)) {
    for (const k of keys) {
      if (data[k] !== undefined && data[k] !== null && isFinite(Number(data[k]))) {
        pidPonerSlider(canon, Number(data[k]));
        aplicado = true;
        break;
      }
    }
  }
  if (aplicado) pidUltimoCambio = Date.now();
}

function actualizarPidLidar(d) {
  document.getElementById("pid_v_dist").textContent = pidNum(d.dist_lateral, 3);
  const lh = (d.lookahead !== null && d.lookahead !== undefined && isFinite(d.lookahead))
    ? d.lookahead
    : (d.pid_guardado ? d.pid_guardado.lookahead : null);
  if (lh !== null && lh !== undefined && isFinite(lh)) {
    if (pidLookaheadInicial === null) pidLookaheadInicial = Number(lh);
    if (!pidEditando && Date.now() - pidUltimoCambio > 1500) {
      pidPonerSlider("lookahead", lh);
    }
  }
  const p = d.pid;
  if (p) {
    document.getElementById("pid_v_p").textContent = pidNum(p.p, 2);
    document.getElementById("pid_v_i").textContent = pidNum(p.i, 2);
    document.getElementById("pid_v_d").textContent = pidNum(p.d, 2);
    document.getElementById("pid_v_enviado").textContent = pidNum(p.enviado, 2);
    if (p.gan_inicial) pidGanInicial = p.gan_inicial;
  }
  const gan = (p && p.gan) ? p.gan : d.pid_guardado;
  if (gan && !pidEditando && Date.now() - pidUltimoCambio > 1500) {
    ["kp", "ki", "kd"].forEach(k => { if (gan[k] !== undefined) pidPonerSlider(k, gan[k]); });
  }
}

function pidEnviar(payload) {
  pidUltimoCambio = Date.now();
  fetch("/pid_gains", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)}).catch(() => {});
}

PID_GAN.forEach(k => {
  const el = document.getElementById("pid_" + k);
  el.addEventListener("pointerdown", () => { pidEditando = true; });
  el.addEventListener("pointerup", () => { pidEditando = false; });
  el.addEventListener("input", () => {
    const val = Number(el.value);
    document.getElementById("v_pid_" + k).textContent = val.toFixed(2);
    pidPendiente[k] = val;
    clearTimeout(pidTimer);
    pidTimer = setTimeout(() => {
      const payload = pidPendiente;
      pidPendiente = {};
      if (Object.keys(payload).length > 0) pidEnviar(payload);
    }, 120);
  });
});

document.getElementById("pid_reset").addEventListener("click", () => {
  pidPendiente = {};
  clearTimeout(pidTimer);
  pidEnviar({reset: true});
  if (pidGanInicial) ["kp", "ki", "kd"].forEach(k => { if (pidGanInicial[k] !== undefined) pidPonerSlider(k, pidGanInicial[k]); });
  if (pidLookaheadInicial !== null) pidPonerSlider("lookahead", pidLookaheadInicial);
});
</script>
</body>
</html>
"""


def _obtener_ip_local() -> str:
    for destino in ("192.168.1.1", "8.8.8.8"):
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.2)
            sock.connect((destino, 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        except OSError:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    return "IP_DE_LA_RPI"


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebGuiMapirServer:
    """Servidor HTTP MJPEG + API JSON para calibrar la cámara MAPIR desde un navegador."""

    def __init__(
        self,
        port: int,
        get_status_cb,
        update_params_cb,
        action_cb,
        get_lidar_cb=None,
        get_svg_cb=None,
        get_json_cb=None,
        jpeg_quality: int = 70,
        set_pid_cb=None,
    ):
        self.port = int(port)
        self._get_status_cb = get_status_cb
        self._update_params_cb = update_params_cb
        self._action_cb = action_cb
        self._get_lidar_cb = get_lidar_cb
        self._get_svg_cb = get_svg_cb
        self._get_json_cb = get_json_cb
        self._set_pid_cb = set_pid_cb  # [EXPERIMENTAL] ajuste kp/ki/kd
        self.jpeg_quality = max(20, min(95, int(jpeg_quality)))

        self._cond = threading.Condition()
        self._ultimo_jpeg = None
        self._frame_seq = 0
        self._clientes_stream = 0
        self._detenido = False

        self._server = None
        self._hilo = None

    def _crear_handler(self):
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _enviar_json(self, code: int, payload: dict):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/?"):
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/status":
                    self._enviar_json(200, parent._get_status_cb())
                elif self.path == "/lidar":
                    datos = parent._get_lidar_cb() if parent._get_lidar_cb else {"markers": [], "dist_lateral": None}
                    self._enviar_json(200, datos)
                elif self.path.startswith("/download_json"):
                    json_bytes = parent._get_json_cb() if parent._get_json_cb else b"{}"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="parametros_rgb_mapir.json"')
                    self.send_header("Content-Length", str(len(json_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(json_bytes)
                elif self.path.startswith("/mapa.svg"):
                    svg_bytes = parent._get_svg_cb() if parent._get_svg_cb else None
                    if svg_bytes is None:
                        self.send_error(404)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                    self.send_header("Content-Length", str(len(svg_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(svg_bytes)
                elif self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.end_headers()

                    with parent._cond:
                        parent._clientes_stream += 1
                    last_seq = -1
                    try:
                        while not parent._detenido:
                            with parent._cond:
                                parent._cond.wait_for(
                                    lambda: parent._detenido or (parent._frame_seq != last_seq and parent._ultimo_jpeg is not None),
                                    timeout=1.0,
                                )
                                if parent._detenido:
                                    break
                                if parent._frame_seq == last_seq or parent._ultimo_jpeg is None:
                                    continue
                                jpg = parent._ultimo_jpeg
                                last_seq = parent._frame_seq

                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpg + b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with parent._cond:
                            parent._clientes_stream = max(0, parent._clientes_stream - 1)
                else:
                    self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._enviar_json(400, {"ok": False, "error": "JSON invalido"})
                    return

                if self.path == "/params":
                    parent._update_params_cb(data if isinstance(data, dict) else {})
                    self._enviar_json(200, {"ok": True})
                elif self.path == "/action":
                    act = str(data.get("action", "")) if isinstance(data, dict) else ""
                    parent._action_cb(act)
                    self._enviar_json(200, {"ok": True})
                elif self.path == "/pid_gains":
                    # [EXPERIMENTAL] {"kp":..,"ki":..,"kd":..} o {"reset": true}
                    if parent._set_pid_cb is not None:
                        parent._set_pid_cb(data if isinstance(data, dict) else {})
                    self._enviar_json(200, {"ok": parent._set_pid_cb is not None})
                else:
                    self.send_error(404)

        return _Handler

    def iniciar(self) -> str:
        self._server = _ReusableThreadingHTTPServer(("0.0.0.0", self.port), self._crear_handler())
        self._hilo = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._hilo.start()
        return f"http://{_obtener_ip_local()}:{self.port}"

    def actualizar_frame(self, bgr_image):
        if self._detenido or self._clientes_stream <= 0 or bgr_image is None:
            return
        ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        jpg = buf.tobytes()
        with self._cond:
            self._ultimo_jpeg = jpg
            self._frame_seq += 1
            self._cond.notify_all()

    def cerrar(self):
        with self._cond:
            self._detenido = True
            self._cond.notify_all()
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
            try:
                self._server.server_close()
            except Exception:
                pass
            self._server = None
