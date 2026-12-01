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
</style>
</head>
<body>
<div class="wrap">
  <h2>MAPIR Survey 2 RGB — Vista en Vivo</h2>
  <div id="estado" class="badge wait">Conectando...</div>
  <div id="aviso" class="saved">Parámetros guardados en JSON</div>
  <img src="/stream" alt="Stream RGB MAPIR">
  <div class="btns">
    <button class="b-save" onclick="accion('guardar')">Guardar parámetros</button>
    <button class="b-start" onclick="accion('iniciar')">Guardar e Iniciar Avance</button>
    <button class="b-recal" onclick="accion('recalibrar')">Re-calibrar Panel QR</button>
    <button class="b-load" onclick="document.getElementById('file_json').click()">Cargar JSON</button>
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

async function refrescarEstado() {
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
    if (!editando) {
      campos.forEach(c => {
        const el = document.getElementById(c);
        if (document.activeElement !== el && d[c] !== undefined) {
          el.value = d[c];
          document.getElementById("v_" + c).textContent = d[c];
        }
      });
    }
  } catch (e) {}
}
setInterval(refrescarEstado, 600);
refrescarEstado();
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

    def __init__(self, port: int, get_status_cb, update_params_cb, action_cb, jpeg_quality: int = 70):
        self.port = int(port)
        self._get_status_cb = get_status_cb
        self._update_params_cb = update_params_cb
        self._action_cb = action_cb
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
                elif self.path == "/stream":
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
