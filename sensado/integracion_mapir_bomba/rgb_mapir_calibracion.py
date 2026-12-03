#!/usr/bin/env python3
"""
Nodo de calibración con Panel QR MAPIR y detección directa de maleza verde
para la cámara MAPIR Survey 2 Visible RGB (`rgb_mapir_calibracion`).

Características de sincronización con la bomba (`bomba_funcional`):
- Si `esperar_habilitacion_rutina=True` (cuando `usar_bomba=True` en la rutina completa),
  permanece en silencio (sin abrir ventana GUI ni imprimir logs de calibración ni procesar frames)
  mientras la bomba extiende el brazo, ceba 5 s y retrae el brazo.
- Recién cuando `bomba_rutina_navegacion` confirma que el brazo ya está retraído (código 3 de STM32)
  y publica `/mapir/habilitar_calibracion = True`, este nodo abre la GUI y comienza la calibración
  con el panel QR MAPIR.
- Si se ejecuta de forma independiente (`ros2 run sensado rgb_mapir_calibracion`),
  `esperar_habilitacion_rutina` es `False` por defecto, por lo que abre la GUI inmediatamente.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import MarkerArray
from cv_bridge import CvBridge
import cv2
import numpy as np

from sensado.integracion_mapir_bomba.web_gui_mapir import WebGuiMapirServer

def _resolver_carpeta_parametros_mapir(ruta_modulo: str = None) -> str:
    ruta_actual = os.path.dirname(os.path.realpath(ruta_modulo or __file__))
    for marcador in (f"{os.sep}build{os.sep}", f"{os.sep}install{os.sep}"):
        if marcador in ruta_actual:
            ws_root = ruta_actual.split(marcador, 1)[0]
            for rel in (
                os.path.join('sensado', 'integracion_mapir_bomba'),
                os.path.join('src', 'sensado', 'sensado', 'integracion_mapir_bomba'),
            ):
                cand = os.path.join(ws_root, rel)
                if os.path.isdir(cand):
                    return os.path.join(cand, 'parametros_mapir')
    return os.path.join(ruta_actual, 'parametros_mapir')


RGB_CALIB_FILE_PATH = os.path.join(
    _resolver_carpeta_parametros_mapir(), 'parametros_rgb_mapir.json'
)


def detectar_panel_mapir_rgb(bgr: np.ndarray, vista_gui: np.ndarray = None):
    """
    Detecta el panel de calibración MAPIR mediante su código QR y mide los 3 parches
    de reflectancia (`87%R`, `51%R`, `23%R`) en color BGR y en intensidad gris.
    """
    alto, ancho = bgr.shape[:2]
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.QRCodeDetector()

    ok, pts = detector.detect(gris)
    if (not ok or pts is None) and max(alto, ancho) >= 900:
        gris_small = cv2.resize(gris, (0, 0), fx=0.5, fy=0.5)
        ok_s, pts_s = detector.detect(gris_small)
        if ok_s and pts_s is not None:
            ok = True
            pts = pts_s * 2.0

    if not ok or pts is None or len(pts) == 0:
        return False, None

    quad = pts[0].astype(np.float32)
    if quad.shape != (4, 2):
        return False, None

    p0, p1, p2, p3 = quad[0], quad[1], quad[2], quad[3]
    u = p1 - p0  # Vector superior del QR (izquierda -> derecha)
    v = p3 - p0  # Vector lateral del QR (arriba -> abajo)
    ancho_qr = float(np.linalg.norm(u))
    alto_qr = float(np.linalg.norm(v))

    if ancho_qr < 25.0 or alto_qr < 25.0:
        return False, None

    if vista_gui is not None:
        pts_int = quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vista_gui, [pts_int], True, (255, 220, 0), 2)

    radio_parche = max(6, int(round(0.055 * min(ancho_qr, alto_qr))))
    definicion_parches = [
        ('87%R', 0.14, (0, 255, 255)),
        ('51%R', 0.50, (0, 255, 0)),
        ('23%R', 0.86, (255, 180, 0)),
    ]

    medidas_gris = {}
    medidas_bgr = {}
    for etiqueta, alpha, color in definicion_parches:
        centro = p0 + alpha * u - 0.22 * v
        cx = int(round(float(centro[0])))
        cy = int(round(float(centro[1])))

        x_a = max(0, cx - radio_parche)
        x_b = min(ancho, cx + radio_parche)
        y_a = max(0, cy - radio_parche)
        y_b = min(alto, cy + radio_parche)

        if (x_b - x_a) < 6 or (y_b - y_a) < 6:
            return False, None

        recorte_gris = gris[y_a:y_b, x_a:x_b]
        recorte_bgr = bgr[y_a:y_b, x_a:x_b]
        val_med = float(np.median(recorte_gris))
        b_med = float(np.median(recorte_bgr[:, :, 0]))
        g_med = float(np.median(recorte_bgr[:, :, 1]))
        r_med = float(np.median(recorte_bgr[:, :, 2]))

        medidas_gris[etiqueta] = val_med
        medidas_bgr[etiqueta] = (b_med, g_med, r_med)

        if vista_gui is not None:
            cv2.rectangle(vista_gui, (x_a, y_a), (x_b, y_b), color, 2)
            cv2.putText(
                vista_gui,
                f"{etiqueta}:{val_med:.0f}",
                (max(5, x_a - 10), max(20, y_a - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
            )

    i87 = medidas_gris['87%R']
    i51 = medidas_gris['51%R']
    i23 = medidas_gris['23%R']
    b51, g51, r51 = medidas_bgr['51%R']

    orden_valido = (i87 > (i51 + 5.0)) and (i51 > (i23 + 5.0)) and ((i87 - i23) >= 18.0)
    return orden_valido, {
        'i23': i23,
        'i51': i51,
        'i87': i87,
        'b51': b51,
        'g51': g51,
        'r51': r51,
    }


class RgbMapirCalibracion(Node):
    def __init__(self):
        super().__init__('rgb_mapir_calibracion')

        # ---------------------------------------------------------------------
        # Parámetros simples (misma filosofía directa que procesamiento_nir.py)
        # ---------------------------------------------------------------------
        # Si la rutina completa está corriendo con bomba, aunque el launch antiguo no haya pasado
        # esperar_habilitacion_rutina:=true, por defecto iniciamos esperando la señal de la rutina
        # (/mapir/habilitar_calibracion) si usar_bomba está activo.
        self.declare_parameter('requiere_calibracion_panel', True)
        self.declare_parameter('esperar_habilitacion_rutina', True)
        self.declare_parameter('umbral_verde', 22)           # Único umbral directo de verdor (2*G - R - B)
        self.declare_parameter('factor_luz_pct', 25)         # % del contraste del panel (I_87 - I_23)
        self.declare_parameter('frames_panel_requeridos', 6)

        # Región de Interés (ROI) física centrada
        self.declare_parameter('roi_ancho_cm', 18.0)
        self.declare_parameter('roi_alto_cm', 16.0)
        self.declare_parameter('roi_offset', 0.30)

        # Tamaño mínimo y área mínima de maleza
        self.declare_parameter('min_ancho_cm', 3.0)
        self.declare_parameter('min_alto_cm', 3.0)
        self.declare_parameter('px_por_cm', 16.0)
        self.declare_parameter('area_min_px', 250)
        self.declare_parameter('area_max_ratio', 0.85)
        self.declare_parameter('kernel_morfologico', 5)

        # Confirmación temporal
        self.declare_parameter('ventana_frames', 8)
        self.declare_parameter('frames_confirmacion', 5)

        # Visualización GUI ('web' = streaming MJPEG en navegador, 'opencv' = ventana X11)
        self.declare_parameter('gui', True)
        self.declare_parameter('modo_gui', 'web')
        self.declare_parameter('web_port', 8080)
        self.declare_parameter('log_calibracion', True)

        # Lectura de parámetros
        self.requiere_calibracion_panel = bool(self.get_parameter('requiere_calibracion_panel').value)
        self.esperar_habilitacion_rutina = bool(self.get_parameter('esperar_habilitacion_rutina').value)
        self.umbral_verde = int(self.get_parameter('umbral_verde').value)
        self.factor_luz_pct = int(self.get_parameter('factor_luz_pct').value)
        self.frames_panel_requeridos = max(2, int(self.get_parameter('frames_panel_requeridos').value))

        self.roi_ancho_cm = float(self.get_parameter('roi_ancho_cm').value)
        self.roi_alto_cm = float(self.get_parameter('roi_alto_cm').value)
        self.roi_offset = float(self.get_parameter('roi_offset').value)
        self.min_ancho_cm = float(self.get_parameter('min_ancho_cm').value)
        self.min_alto_cm = float(self.get_parameter('min_alto_cm').value)
        self.px_por_cm = max(1.0, float(self.get_parameter('px_por_cm').value))
        self.area_min_px = int(self.get_parameter('area_min_px').value)
        self.area_max_ratio = float(self.get_parameter('area_max_ratio').value)

        k_size = max(3, int(self.get_parameter('kernel_morfologico').value))
        if k_size % 2 == 0:
            k_size += 1
        self.kernel = np.ones((k_size, k_size), np.uint8)

        self.ventana_frames = max(1, int(self.get_parameter('ventana_frames').value))
        self.frames_confirmacion = max(
            1, min(self.ventana_frames, int(self.get_parameter('frames_confirmacion').value))
        )

        tiene_display = bool(os.environ.get('DISPLAY'))
        solicita_ventana = bool(self.get_parameter('gui').value)
        modo_gui = str(self.get_parameter('modo_gui').value).strip().lower()
        self.web_port = int(self.get_parameter('web_port').value)

        self.mostrar_ventana = False
        self.usar_web_gui = False
        self.web_server = None
        if solicita_ventana and modo_gui not in ('ninguno', 'none', 'off', 'false'):
            if modo_gui == 'web':
                self.usar_web_gui = True
            else:
                self.mostrar_ventana = tiene_display
                if not tiene_display:
                    self.get_logger().warn(
                        "Se solicitó gui=True (modo_gui=opencv) pero no hay DISPLAY activo en la sesión SSH.\n"
                        "  -> Para ver la ventana GUI desde tu PC, entra por SSH con: ssh -YC usuario@ip_rpi"
                    )

        self.log_calibracion = bool(self.get_parameter('log_calibracion').value)
        self.trackbars_creados = False
        self.nombre_win = "Deteccion RGB MAPIR (Panel QR + Umbral Verde Directo)"
        self._lock_web = threading.Lock()
        self._acciones_web = deque()
        self._ultimo_maleza = False
        self._ultimo_porcentaje = 0.0
        self._ultimo_area_px = 0.0
        self._ultimos_markers = []
        self._ultima_dist_lateral = None
        self._reporte_final = ""

        # Estado de calibración:
        # Si esperar_habilitacion_rutina=True, NO se habilita ni abre la GUI hasta que la rutina
        # termine toda la calibración de la bomba (extender -> 5s -> retraer) y envíe True.
        self.calibrado = not self.requiere_calibracion_panel
        self.calibracion_habilitada = not self.esperar_habilitacion_rutina
        self.gain_b = 1.0
        self.gain_r = 1.0
        self.ultimo_i23 = 0.0
        self.ultimo_i51 = 0.0
        self.ultimo_i87 = 0.0
        self.muestras_panel = []
        self.aviso_guardado_hasta = 0.0
        self._pid_ultimo = None
        self._pid_ts = 0.0
        self._pid_ganancias_pendientes = None
        self._lookahead_actual = None
        self._pid_guardado = {}

        # Cargar automáticamente los últimos parámetros guardados en JSON si existen
        self._cargar_calibracion_json(silencioso=self.esperar_habilitacion_rutina)

        self.historial_deteccion = deque(maxlen=self.ventana_frames)

        # Suscriptores y publicadores
        qos_imagen = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.sub = self.create_subscription(Image, '/image_raw', self.image_callback, qos_imagen)
        self.sub_hab_cal = self.create_subscription(
            Bool, '/mapir/habilitar_calibracion', self._habilitar_cal_callback, 10
        )
        self.pub_confirmado = self.create_publisher(Bool, '/rutina/maleza_detectada', 10)
        self.pub_cobertura = self.create_publisher(Float32, '/mapir/porcentaje_maleza', 10)
        self.pub_calibrado = self.create_publisher(Bool, '/mapir/calibrado', 10)
        self.pub_iniciar = self.create_publisher(Bool, '/rutina/iniciar_avance', 10)
        self.pub_lock_exp = self.create_publisher(Bool, '/mapir/bloquear_exposicion', 10)
        self.pub_debug_img = self.create_publisher(Image, '/mapir/debug_image', 1)
        self.bridge = CvBridge()

        self.create_timer(0.20, self._publicar_estado_calibracion)

        if self.usar_web_gui:
            self.sub_markers = self.create_subscription(
                MarkerArray, '/tree_markers', self._markers_callback, qos_imagen
            )
            self.sub_dist_lat = self.create_subscription(
                Float32, '/lidar/distancia_tronco_lateral', self._dist_lateral_callback, 10
            )
            self.sub_reporte = self.create_subscription(
                String, '/rutina/reporte_final', self._reporte_final_callback, 10
            )
            # [EXPERIMENTAL] Valores del PID de rumbo (último dato) y ajuste kp/ki/kd desde la web
            self.sub_lookahead = self.create_subscription(
                Float32, '/lidar/lookahead_actual', self._lookahead_actual_callback, 10
            )
            self.sub_pid_debug = self.create_subscription(
                String, '/navegacion/pid_debug', self._pid_debug_callback, 10
            )
            self.pub_pid_ganancias = self.create_publisher(String, '/navegacion/pid_ganancias', 10)
            self.create_timer(0.10, self._publicar_pid_ganancias_pendientes)
            self.web_server = WebGuiMapirServer(
                port=self.web_port,
                get_status_cb=self._obtener_estado_web,
                update_params_cb=self._actualizar_params_web,
                action_cb=self._encolar_accion_web,
                get_lidar_cb=self._obtener_lidar_web,
                get_svg_cb=self._obtener_mapa_svg_web,
                get_json_cb=self._obtener_json_parametros_web,
                set_pid_cb=self._recibir_pid_ganancias_web,
            )
            url_web = self.web_server.iniciar()
            self.get_logger().info(f"[RGB MAPIR Web GUI] Streaming MJPEG activo en {url_web}")

        if not self.esperar_habilitacion_rutina:
            modo_str = (
                f"WEB ({self.web_port})" if self.usar_web_gui
                else ("OPENCV" if self.mostrar_ventana else "DESACTIVADA")
            )
            self.get_logger().info(
                f"rgb_mapir_calibracion iniciado | "
                f"Calibración con panel QR: {'ACTIVA (esperando panel)' if not self.calibrado else 'OMITIDA'} | "
                f"Umbral Verde: {self.umbral_verde} | ROI: {self.roi_ancho_cm:.0f}x{self.roi_alto_cm:.0f}cm | "
                f"BBox mín: {self.min_ancho_cm:.1f}x{self.min_alto_cm:.1f}cm | Área mín: {self.area_min_px}px | "
                f"GUI: {modo_str}"
            )

    def _habilitar_cal_callback(self, msg: Bool):
        """
        Recibe la orden de `bomba_rutina_navegacion` indicando que la bomba ya terminó
        toda su calibración (brazo extendido -> bomba 5s -> brazo retraído código 3)
        y recién ahora debe iniciarse la calibración de la cámara RGB MAPIR.
        """
        nuevo = bool(msg.data)
        if nuevo and not self.calibracion_habilitada:
            self.muestras_panel.clear()
            self.calibracion_habilitada = True
            self.get_logger().info(
                f"\n============================================================\n"
                f" [CALIBRACIÓN RGB MAPIR INICIADA]\n"
                f"   Parámetros cargados de: {RGB_CALIB_FILE_PATH}\n"
                f"   Umbral Verde actual   : {self.umbral_verde} (Factor Panel: {self.factor_luz_pct}%)\n"
                f"   ROI                   : {self.roi_ancho_cm:.1f} x {self.roi_alto_cm:.1f} cm\n"
                f"   Min Ancho/Alto        : {self.min_ancho_cm:.1f} x {self.min_alto_cm:.1f} cm\n"
                f"   Área Mínima           : {self.area_min_px} px\n"
                f"   -> Apunte el panel QR a la cámara o presione Enter en la GUI.\n"
                f"============================================================"
            )
        elif not nuevo:
            self.calibracion_habilitada = False

    def _publicar_estado_calibracion(self):
        msg = Bool()
        msg.data = bool(self.calibrado and self.calibracion_habilitada)
        self.pub_calibrado.publish(msg)

    def _cargar_calibracion_json(self, silencioso: bool = False):
        """Carga automáticamente al iniciar los últimos parámetros guardados en RGB_CALIB_FILE_PATH."""
        if not os.path.isfile(RGB_CALIB_FILE_PATH):
            return
        try:
            with open(RGB_CALIB_FILE_PATH, 'r', encoding='utf-8') as f:
                datos = json.load(f)

            if 'umbral_verde' in datos:
                self.umbral_verde = int(np.clip(int(datos['umbral_verde']), 1, 200))
            if 'factor_luz_pct' in datos:
                self.factor_luz_pct = int(np.clip(int(datos['factor_luz_pct']), 5, 100))
            if 'roi_ancho_cm' in datos:
                self.roi_ancho_cm = float(max(5.0, float(datos['roi_ancho_cm'])))
            if 'roi_alto_cm' in datos:
                self.roi_alto_cm = float(max(5.0, float(datos['roi_alto_cm'])))
            if 'min_ancho_cm' in datos:
                self.min_ancho_cm = float(max(0.5, float(datos['min_ancho_cm'])))
            if 'min_alto_cm' in datos:
                self.min_alto_cm = float(max(0.5, float(datos['min_alto_cm'])))
            if 'area_min_px' in datos:
                self.area_min_px = int(max(50, int(datos['area_min_px'])))
            if 'gain_b' in datos:
                self.gain_b = float(np.clip(float(datos['gain_b']), 0.4, 2.5))
            if 'gain_r' in datos:
                self.gain_r = float(np.clip(float(datos['gain_r']), 0.4, 2.5))
            if 'i23' in datos:
                self.ultimo_i23 = float(datos['i23'])
            if 'i51' in datos:
                self.ultimo_i51 = float(datos['i51'])
            if 'i87' in datos:
                self.ultimo_i87 = float(datos['i87'])
            pid_extra = self._extraer_pid_ganancias(datos)
            if pid_extra:
                self._pid_guardado.update(pid_extra)

            if not silencioso:
                self.get_logger().info(
                    f"\n============================================================\n"
                    f" [PARÁMETROS RGB MAPIR CARGADOS DESDE JSON]\n"
                    f"   Archivo       : {RGB_CALIB_FILE_PATH}\n"
                    f"   Umbral Verde  : {self.umbral_verde} (Factor Panel: {self.factor_luz_pct}%)\n"
                    f"   Balance Blanco: gain_R={self.gain_r:.2f}, gain_B={self.gain_b:.2f}\n"
                    f"   ROI           : {self.roi_ancho_cm:.1f} x {self.roi_alto_cm:.1f} cm\n"
                    f"   Min Ancho/Alto: {self.min_ancho_cm:.1f} x {self.min_alto_cm:.1f} cm\n"
                    f"   Área Mínima   : {self.area_min_px} px\n"
                    f"============================================================"
                )
        except Exception as e:
            self.get_logger().warn(f"No se pudo cargar {RGB_CALIB_FILE_PATH}: {e}")

    def _construir_dict_parametros(self) -> dict:
        with self._lock_web:
            datos = {
                'umbral_verde': int(self.umbral_verde),
                'factor_luz_pct': int(self.factor_luz_pct),
                'roi_ancho_cm': round(float(self.roi_ancho_cm), 2),
                'roi_alto_cm': round(float(self.roi_alto_cm), 2),
                'min_ancho_cm': round(float(self.min_ancho_cm), 2),
                'min_alto_cm': round(float(self.min_alto_cm), 2),
                'area_min_px': int(self.area_min_px),
                'gain_b': round(float(self.gain_b), 3),
                'gain_r': round(float(self.gain_r), 3),
                'i23': round(self.ultimo_i23, 1),
                'i51': round(self.ultimo_i51, 1),
                'i87': round(self.ultimo_i87, 1),
            }
            gan = (self._pid_ultimo or {}).get('gan') if isinstance(self._pid_ultimo, dict) else None
            for k in ('kp', 'ki', 'kd'):
                val = gan.get(k) if isinstance(gan, dict) and k in gan else self._pid_guardado.get(k)
                if val is not None:
                    datos[k] = round(float(val), 2)
            lh = self._lookahead_actual if self._lookahead_actual is not None else self._pid_guardado.get('lookahead')
            if lh is not None:
                datos['lookahead'] = round(float(lh), 2)
        return datos

    def _guardar_calibracion_json(self):
        try:
            os.makedirs(os.path.dirname(RGB_CALIB_FILE_PATH), exist_ok=True)
            datos = self._construir_dict_parametros()
            with open(RGB_CALIB_FILE_PATH, 'w', encoding='utf-8') as f:
                json.dump(datos, f, indent=2)
            self.aviso_guardado_hasta = time.time() + 2.5
            pid_str = ""
            if any(k in datos for k in ('kp', 'ki', 'kd', 'lookahead')):
                pid_str = (
                    f"\n   Trayectoria    : kp={datos.get('kp', '-')} | ki={datos.get('ki', '-')} | "
                    f"kd={datos.get('kd', '-')} | lookahead={datos.get('lookahead', '-')} m"
                )
            self.get_logger().info(
                f"\n============================================================\n"
                f" [PARÁMETROS RGB MAPIR GUARDADOS EN JSON]\n"
                f"   Archivo       : {RGB_CALIB_FILE_PATH}\n"
                f"   Umbral Verde  : {self.umbral_verde} (Factor Panel: {self.factor_luz_pct}%)\n"
                f"   Balance Blanco: gain_R={self.gain_r:.2f}, gain_B={self.gain_b:.2f}\n"
                f"   ROI           : {self.roi_ancho_cm:.1f} x {self.roi_alto_cm:.1f} cm\n"
                f"   Min Ancho/Alto: {self.min_ancho_cm:.1f} x {self.min_alto_cm:.1f} cm\n"
                f"   Área Mínima   : {self.area_min_px} px{pid_str}\n"
                f"============================================================"
            )
        except Exception as e:
            self.get_logger().error(f"Error guardando parámetros en {RGB_CALIB_FILE_PATH}: {e}")

    def _inicializar_trackbars(self):
        if self.trackbars_creados:
            return
        cv2.namedWindow(self.nombre_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.nombre_win, 360, 260)

        cv2.createTrackbar("Umbral Verde", self.nombre_win, self.umbral_verde, 150, lambda _x: None)
        cv2.createTrackbar("Factor Panel %", self.nombre_win, self.factor_luz_pct, 100, lambda _x: None)
        cv2.createTrackbar("ROI Ancho cm", self.nombre_win, int(round(self.roi_ancho_cm)), 45, lambda _x: None)
        cv2.createTrackbar("ROI Alto cm", self.nombre_win, int(round(self.roi_alto_cm)), 45, lambda _x: None)
        cv2.createTrackbar(
            "Min Maleza mm", self.nombre_win, int(round(self.min_ancho_cm * 10.0)), 100, lambda _x: None
        )
        cv2.createTrackbar("Area Min px", self.nombre_win, self.area_min_px, 4000, lambda _x: None)
        self.trackbars_creados = True

    def _aplicar_calibracion_panel_rgb(self, med: dict, origen: str):
        self.ultimo_i23 = med['i23']
        self.ultimo_i51 = med['i51']
        self.ultimo_i87 = med['i87']

        b51 = max(5.0, float(med['b51']))
        g51 = max(5.0, float(med['g51']))
        r51 = max(5.0, float(med['r51']))

        self.gain_b = float(np.clip(g51 / b51, 0.5, 2.2))
        self.gain_r = float(np.clip(g51 / r51, 0.5, 2.2))

        rango_luz = max(20.0, self.ultimo_i87 - self.ultimo_i23)
        factor = float(self.factor_luz_pct) / 100.0
        self.umbral_verde = int(round(np.clip(rango_luz * factor, 10.0, 120.0)))
        self.calibrado = True

        if self.mostrar_ventana and self.trackbars_creados:
            cv2.setTrackbarPos("Umbral Verde", self.nombre_win, self.umbral_verde)

        msg_lock = Bool()
        msg_lock.data = True
        self.pub_lock_exp.publish(msg_lock)

        self._publicar_estado_calibracion()
        self._guardar_calibracion_json()

        self.get_logger().info(
            f"\n============================================================\n"
            f" [CALIBRACIÓN RGB MAPIR COMPLETADA - {origen}]\n"
            f"   Parches Panel (23%/51%/87%) : {self.ultimo_i23:.0f} / {self.ultimo_i51:.0f} / {self.ultimo_i87:.0f}\n"
            f"   RGB en parche gris 51%R     : R={r51:.0f}, G={g51:.0f}, B={b51:.0f}\n"
            f"   -> Balance de blancos fijado: gain_R={self.gain_r:.2f}, gain_B={self.gain_b:.2f}\n"
            f"   -> Umbral Verde fijado en   : {self.umbral_verde} (Factor {self.factor_luz_pct}%)\n"
            f"============================================================"
        )

    def _calcular_indice_verde(self, bgr_roi: np.ndarray) -> np.ndarray:
        b = bgr_roi[:, :, 0].astype(np.float32) * self.gain_b
        g = bgr_roi[:, :, 1].astype(np.float32)
        r = bgr_roi[:, :, 2].astype(np.float32) * self.gain_r

        exg = (2.0 * g) - r - b
        return np.clip(exg, 0, 255).astype(np.uint8)

    def _markers_callback(self, msg: MarkerArray):
        with self._lock_web:
            self._ultimos_markers = list(msg.markers)

    def _dist_lateral_callback(self, msg: Float32):
        with self._lock_web:
            self._ultima_dist_lateral = float(msg.data)

    def _lookahead_actual_callback(self, msg: Float32):
        with self._lock_web:
            self._lookahead_actual = float(msg.data)

    def _reporte_final_callback(self, msg: String):
        with self._lock_web:
            self._reporte_final = str(msg.data)
        self._obtener_mapa_svg_web()

    def _obtener_lidar_web(self) -> dict:
        with self._lock_web:
            markers = list(self._ultimos_markers)
            dist_lat = self._ultima_dist_lateral

        markers_json = []
        for m in markers:
            if m.action == 3:  # DELETEALL
                continue
            item = {
                'ns': str(m.ns),
                'id': int(m.id),
                'type': int(m.type),
                'x': round(float(m.pose.position.x), 3),
                'y': round(float(m.pose.position.y), 3),
                'sx': round(float(m.scale.x), 3),
                'sy': round(float(m.scale.y), 3),
                'r': round(float(m.color.r), 2),
                'g': round(float(m.color.g), 2),
                'b': round(float(m.color.b), 2),
                'a': round(float(m.color.a), 2),
                'text': str(m.text),
                'points': [[round(float(p.x), 3), round(float(p.y), 3)] for p in m.points],
            }
            markers_json.append(item)

        # [EXPERIMENTAL] NaN (sin tronco guía) no es JSON válido para el navegador -> null
        if dist_lat is not None and not np.isfinite(dist_lat):
            dist_lat = None

        with self._lock_web:
            pid = self._pid_ultimo
            pid_edad = (time.time() - self._pid_ts) if self._pid_ts > 0 else None
            lookahead = self._lookahead_actual
            pid_guardado = dict(self._pid_guardado)

        return {
            'markers': markers_json,
            'dist_lateral': dist_lat,
            'pid': pid,
            'pid_edad_s': pid_edad,
            'lookahead': lookahead,
            'pid_guardado': pid_guardado,
        }

    def _pid_debug_callback(self, msg: String):
        """[EXPERIMENTAL] Guarda el último dato del PID de rumbo publicado por la rutina."""
        try:
            datos = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(datos, dict):
            return
        resumen = {k: datos.get(k) for k in ('p', 'i', 'd', 'enviado', 'estado', 'gan', 'gan_inicial')}
        with self._lock_web:
            self._pid_ultimo = resumen
            self._pid_ts = time.time()

    @staticmethod
    def _extraer_pid_ganancias(data: dict) -> dict:
        """Extrae kp, ki, kd y lookahead aceptando alias (_rumbo / _max)."""
        if not isinstance(data, dict):
            return {}
        aliases = (
            ('kp', ('kp', 'kp_rumbo')),
            ('ki', ('ki', 'ki_rumbo')),
            ('kd', ('kd', 'kd_rumbo')),
            ('lookahead', ('lookahead', 'lookahead_max')),
        )
        limpio = {}
        for canon, keys in aliases:
            for k in keys:
                if k in data and data[k] is not None:
                    try:
                        val = float(data[k])
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(val):
                        limpio[canon] = val
                    break
        return limpio

    def _recibir_pid_ganancias_web(self, data: dict):
        """[EXPERIMENTAL] Guarda las ganancias pedidas desde la web (las publica el timer del nodo)."""
        if not isinstance(data, dict):
            return
        if data.get('reset'):
            with self._lock_web:
                self._pid_guardado.clear()
                self._pid_ganancias_pendientes = {'reset': True}
            return

        limpio = self._extraer_pid_ganancias(data)
        if limpio:
            with self._lock_web:
                self._pid_guardado.update(limpio)
                if isinstance(self._pid_ultimo, dict) and isinstance(self._pid_ultimo.get('gan'), dict):
                    for k in ('kp', 'ki', 'kd'):
                        if k in limpio:
                            self._pid_ultimo['gan'][k] = limpio[k]
                if isinstance(self._pid_ganancias_pendientes, dict) and not self._pid_ganancias_pendientes.get('reset'):
                    self._pid_ganancias_pendientes.update(limpio)
                else:
                    self._pid_ganancias_pendientes = limpio

    def _publicar_pid_ganancias_pendientes(self):
        with self._lock_web:
            pendientes = self._pid_ganancias_pendientes
            self._pid_ganancias_pendientes = None
        if pendientes:
            msg = String()
            msg.data = json.dumps(pendientes)
            self.pub_pid_ganancias.publish(msg)

    def _obtener_json_parametros_web(self) -> bytes:
        return json.dumps(self._construir_dict_parametros(), indent=2).encode('utf-8')

    def _obtener_mapa_svg_web(self):
        dir_abs = os.path.dirname(os.path.abspath(__file__))
        dir_real = os.path.dirname(os.path.realpath(__file__))
        candidatos = [
            os.path.abspath(os.path.join(dir_real, '..', 'mapeo')),
            os.path.abspath(os.path.join(dir_abs, '..', 'mapeo')),
            os.path.expanduser('~/sensado/mapeo'),
        ]
        xmls = []
        svgs = []
        ruta_vis = None
        for d in candidatos:
            if ruta_vis is None:
                pvis = os.path.join(d, 'visualizar_mapa.py')
                if os.path.isfile(pvis):
                    ruta_vis = os.path.realpath(pvis)
            pxml = os.path.join(d, 'mapa_arboles.xml')
            psvg = os.path.join(d, 'mapa_arboles.svg')
            if os.path.isfile(pxml):
                xmls.append((os.path.getmtime(pxml), d, pxml, psvg))
            if os.path.isfile(psvg):
                svgs.append((os.path.getmtime(psvg), psvg))

        if xmls and ruta_vis is not None:
            xmls.sort(reverse=True)
            mtime_xml, dir_xml, ruta_xml, _ = xmls[0]
            dir_vis = os.path.dirname(ruta_vis)
            xml_vis = os.path.join(dir_vis, 'mapa_arboles.xml')
            svg_vis = os.path.join(dir_vis, 'mapa_arboles.svg')

            if os.path.realpath(dir_xml) != os.path.realpath(dir_vis):
                try:
                    shutil.copy2(ruta_xml, xml_vis)
                    comp_src = os.path.join(dir_xml, 'mapa_complementario.json')
                    if os.path.isfile(comp_src):
                        shutil.copy2(comp_src, os.path.join(dir_vis, 'mapa_complementario.json'))
                except OSError:
                    pass

            if (not os.path.isfile(svg_vis)) or (os.path.getmtime(svg_vis) < mtime_xml):
                try:
                    subprocess.run([sys.executable, ruta_vis], cwd=dir_vis, timeout=5, check=False)
                except Exception:
                    pass

            if os.path.isfile(svg_vis):
                try:
                    with open(svg_vis, 'rb') as f:
                        return f.read()
                except OSError:
                    pass

        if svgs:
            svgs.sort(reverse=True)
            try:
                with open(svgs[0][1], 'rb') as f:
                    return f.read()
            except OSError:
                pass
        return None

    def _obtener_estado_web(self) -> dict:
        with self._lock_web:
            return {
                'calibracion_habilitada': bool(self.calibracion_habilitada),
                'calibrado': bool(self.calibrado),
                'maleza': bool(self._ultimo_maleza),
                'porcentaje': float(self._ultimo_porcentaje),
                'area_px': float(self._ultimo_area_px),
                'gain_r': float(self.gain_r),
                'gain_b': float(self.gain_b),
                'aviso_guardado': bool(time.time() < self.aviso_guardado_hasta),
                'umbral_verde': int(self.umbral_verde),
                'factor_luz_pct': int(self.factor_luz_pct),
                'roi_ancho_cm': int(round(self.roi_ancho_cm)),
                'roi_alto_cm': int(round(self.roi_alto_cm)),
                'min_maleza_mm': int(round(self.min_ancho_cm * 10.0)),
                'area_min_px': int(self.area_min_px),
                'reporte_final': self._reporte_final,
            }

    def _actualizar_params_web(self, data: dict):
        with self._lock_web:
            if 'umbral_verde' in data:
                self.umbral_verde = max(1, min(200, int(round(float(data['umbral_verde'])))))
            if 'factor_luz_pct' in data:
                self.factor_luz_pct = max(5, min(100, int(round(float(data['factor_luz_pct'])))))
            if 'roi_ancho_cm' in data:
                self.roi_ancho_cm = float(np.clip(float(data['roi_ancho_cm']), 5.0, 45.0))
            if 'roi_alto_cm' in data:
                self.roi_alto_cm = float(np.clip(float(data['roi_alto_cm']), 5.0, 45.0))
            if 'min_maleza_mm' in data:
                mm = max(10.0, min(100.0, float(data['min_maleza_mm'])))
                self.min_ancho_cm = mm / 10.0
                self.min_alto_cm = mm / 10.0
            else:
                if 'min_ancho_cm' in data:
                    self.min_ancho_cm = float(np.clip(float(data['min_ancho_cm']), 0.5, 10.0))
                if 'min_alto_cm' in data:
                    self.min_alto_cm = float(np.clip(float(data['min_alto_cm']), 0.5, 10.0))
            if 'area_min_px' in data:
                self.area_min_px = max(50, min(4000, int(round(float(data['area_min_px'])))))
            if 'gain_b' in data:
                self.gain_b = float(np.clip(float(data['gain_b']), 0.4, 2.5))
            if 'gain_r' in data:
                self.gain_r = float(np.clip(float(data['gain_r']), 0.4, 2.5))
            if 'i23' in data:
                self.ultimo_i23 = float(data['i23'])
            if 'i51' in data:
                self.ultimo_i51 = float(data['i51'])
            if 'i87' in data:
                self.ultimo_i87 = float(data['i87'])

        if any(k in data for k in ('kp', 'ki', 'kd', 'lookahead', 'kp_rumbo', 'ki_rumbo', 'kd_rumbo', 'lookahead_max')):
            self._recibir_pid_ganancias_web(data)

        archivo = data.get('_archivo')
        if archivo:
            self._encolar_accion_web('confirmar_json')
            with self._lock_web:
                pid_cfg = dict(self._pid_guardado)
            pid_info = ""
            if pid_cfg:
                pid_info = (
                    f", PID=(kp={pid_cfg.get('kp', '-')}, ki={pid_cfg.get('ki', '-')}, "
                    f"kd={pid_cfg.get('kd', '-')}, lookahead={pid_cfg.get('lookahead', '-')})"
                )
            self.get_logger().info(
                f"[RGB MAPIR Web GUI] Parámetros cargados desde '{archivo}' (Calibración QR omitida -> listo para iniciar): "
                f"Umbral={self.umbral_verde}, WB(R={self.gain_r:.2f},B={self.gain_b:.2f}), "
                f"ROI={self.roi_ancho_cm:.1f}x{self.roi_alto_cm:.1f}cm, AreaMin={self.area_min_px}px{pid_info}"
            )

    def _encolar_accion_web(self, accion: str):
        with self._lock_web:
            self._acciones_web.append(str(accion))

    def _procesar_acciones_web(self):
        acciones = []
        with self._lock_web:
            while self._acciones_web:
                acciones.append(self._acciones_web.popleft())

        for act in acciones:
            if act == 'confirmar_json':
                self.calibrado = True
                msg_lock = Bool()
                msg_lock.data = True
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                continue
            if not self.calibracion_habilitada:
                continue
            if act in ('guardar', 'iniciar'):
                self.calibrado = True
                msg_lock = Bool()
                msg_lock.data = True
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                self._guardar_calibracion_json()
                if act == 'iniciar':
                    msg_ini = Bool()
                    msg_ini.data = True
                    self.pub_iniciar.publish(msg_ini)
            elif act == 'recalibrar':
                self.calibrado = False
                self.muestras_panel.clear()
                msg_lock = Bool()
                msg_lock.data = False
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                self.get_logger().info(
                    "[CALIBRACIÓN RGB MAPIR] Re-calibración activada. Apunte el panel QR MAPIR a la cámara..."
                )

    def image_callback(self, msg: Image):
        self._procesar_acciones_web()
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Error convirtiendo imagen RGB MAPIR: {e}")
            return

        alto, ancho = cv_image.shape[:2]
        if alto == 0 or ancho == 0:
            return

        if self.mostrar_ventana:
            self._inicializar_trackbars()
            self.umbral_verde = max(1, cv2.getTrackbarPos("Umbral Verde", self.nombre_win))
            self.factor_luz_pct = max(5, cv2.getTrackbarPos("Factor Panel %", self.nombre_win))
            self.roi_ancho_cm = float(max(5, cv2.getTrackbarPos("ROI Ancho cm", self.nombre_win)))
            self.roi_alto_cm = float(max(5, cv2.getTrackbarPos("ROI Alto cm", self.nombre_win)))
            min_mm_gui = max(10, cv2.getTrackbarPos("Min Maleza mm", self.nombre_win))
            self.min_ancho_cm = float(min_mm_gui) / 10.0
            self.min_alto_cm = float(min_mm_gui) / 10.0
            self.area_min_px = max(50, cv2.getTrackbarPos("Area Min px", self.nombre_win))

        vista_debug = cv_image.copy()
        banner_h = max(26, min(64, int(round(alto * 0.13))))
        escala_txt = max(0.34, min(0.70, float(ancho) / 1100.0))
        escala_sub = max(0.28, min(0.50, float(ancho) / 1450.0))
        grosor_txt = 2 if ancho >= 800 else 1
        y_l1 = max(11, int(round(banner_h * 0.46)))
        y_l2 = max(y_l1 + 10, int(round(banner_h * 0.86)))

        # =====================================================================
        # ETAPA 1: Calibración con el Panel de Reflectancia QR MAPIR
        # (Solo procesa el panel cuando la bomba ya terminó su calibración)
        # =====================================================================
        if not self.calibrado:
            if self.calibracion_habilitada:
                ok_qr, med_qr = detectar_panel_mapir_rgb(cv_image, vista_gui=vista_debug)
                if ok_qr and med_qr is not None:
                    self.muestras_panel.append(med_qr)
                    n_ok = len(self.muestras_panel)
                    cv2.putText(
                        vista_debug,
                        f"PANEL QR ({n_ok}/{self.frames_panel_requeridos}) | "
                        f"23%={med_qr['i23']:.0f} 51%={med_qr['i51']:.0f} 87%={med_qr['i87']:.0f}",
                        (10, banner_h + 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        escala_txt,
                        (0, 255, 0),
                        grosor_txt,
                    )

                    if n_ok >= self.frames_panel_requeridos:
                        med_prom = {
                            k: float(np.median([m[k] for m in self.muestras_panel]))
                            for k in ('i23', 'i51', 'i87', 'b51', 'g51', 'r51')
                        }
                        self._aplicar_calibracion_panel_rgb(
                            med_prom, origen="Panel QR MAPIR Automático"
                        )

            cv2.rectangle(vista_debug, (0, 0), (ancho, banner_h), (20, 20, 20), -1)
            estado_txt = (
                "APUNTAR PANEL QR MAPIR"
                if self.calibracion_habilitada
                else "PASO 1: CALIBRANDO BOMBA..."
            )
            cv2.putText(
                vista_debug,
                estado_txt,
                (10, y_l1),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_txt,
                (0, 215, 255),
                grosor_txt,
            )
            cv2.putText(
                vista_debug,
                "Panel QR o Enter/Guardar",
                (10, y_l2),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_sub,
                (255, 255, 255),
                1,
            )

        # =====================================================================
        # ETAPA 2: Lógica directa de `procesamiento_nir.py` sobre el Índice Verde
        # =====================================================================
        escala_res = float(ancho) / 1280.0
        px_por_cm_efectivo = self.px_por_cm * escala_res
        area_min_efectiva = max(15.0, float(self.area_min_px) * (escala_res ** 2))
        min_px_ruido = max(4, int(round(8.0 * escala_res)))

        roi_w_px = min(ancho, int(round(self.roi_ancho_cm * px_por_cm_efectivo)))
        roi_h_px = min(alto, int(round(self.roi_alto_cm * px_por_cm_efectivo)))
        cx = ancho // 2
        cy = int(round(alto * (0.5 + self.roi_offset)))
        x1 = max(0, cx - roi_w_px // 2)
        x2 = min(ancho, x1 + roi_w_px)
        y1 = max(0, min(alto - roi_h_px, cy - roi_h_px // 2))
        y2 = min(alto, y1 + roi_h_px)

        bgr_roi = cv_image[y1:y2, x1:x2]
        roi_area = float((x2 - x1) * (y2 - y1))

        verde_roi = self._calcular_indice_verde(bgr_roi)
        _, mascara_brillante = cv2.threshold(verde_roi, self.umbral_verde, 255, cv2.THRESH_BINARY)

        mascara_limpia = cv2.morphologyEx(mascara_brillante, cv2.MORPH_OPEN, self.kernel)
        mascara_limpia = cv2.morphologyEx(mascara_limpia, cv2.MORPH_CLOSE, self.kernel)

        contornos, _ = cv2.findContours(mascara_limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_ancho_px = int(round(self.min_ancho_cm * px_por_cm_efectivo))
        min_alto_px = int(round(self.min_alto_cm * px_por_cm_efectivo))
        area_max_permitida = roi_area * self.area_max_ratio

        area_maleza_total = 0.0
        num_manchas_validas = 0

        cv2.rectangle(vista_debug, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(
            vista_debug,
            f"ROI {self.roi_ancho_cm:.0f}x{self.roi_alto_cm:.0f}cm",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 0),
            2,
        )

        for contorno in contornos:
            area = cv2.contourArea(contorno)
            bx, by, bw, bh = cv2.boundingRect(contorno)
            if bw < min_px_ruido or bh < min_px_ruido:
                continue

            ancho_cm = bw / px_por_cm_efectivo
            alto_cm = bh / px_por_cm_efectivo
            gx, gy = x1 + bx, y1 + by

            cumple_bbox_minimo = (bw >= min_ancho_px) and (bh >= min_alto_px)
            cumple_area = area_min_efectiva < area < area_max_permitida

            if cumple_bbox_minimo and cumple_area:
                area_maleza_total += area
                num_manchas_validas += 1

                cv2.rectangle(vista_debug, (gx, gy), (gx + bw, gy + bh), (0, 255, 0), 3)
                cv2.putText(
                    vista_debug,
                    f"MALEZA {ancho_cm:.1f}x{alto_cm:.1f}cm",
                    (gx, max(20, gy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

        maleza_frame_actual = (num_manchas_validas > 0) and self.calibrado
        self.historial_deteccion.append(maleza_frame_actual)

        votos_positivos = sum(1 for v in self.historial_deteccion if v)
        maleza_confirmada = self.calibrado and (votos_positivos >= self.frames_confirmacion)
        porcentaje_maleza = (area_maleza_total / roi_area) * 100.0 if roi_area > 0 else 0.0

        msg_bool = Bool()
        msg_bool.data = bool(maleza_confirmada)
        self.pub_confirmado.publish(msg_bool)

        msg_pct = Float32()
        msg_pct.data = float(porcentaje_maleza)
        self.pub_cobertura.publish(msg_pct)

        mediana_roi = float(np.median(verde_roi)) if verde_roi.size > 0 else 0.0
        p95_roi = float(np.percentile(verde_roi, 95)) if verde_roi.size > 0 else 0.0

        if self.calibrado:
            cv2.rectangle(vista_debug, (0, 0), (ancho, banner_h), (20, 20, 20), -1)
            color_estado = (0, 255, 0) if maleza_confirmada else (0, 165, 255)
            texto_estado = (
                f"MALEZA: {'SI' if maleza_confirmada else 'NO'} "
                f"({votos_positivos}/{self.ventana_frames} | {int(area_maleza_total)}px)"
            )
            texto_cal = (
                f"Umbral:{self.umbral_verde} WB({self.gain_r:.2f},{self.gain_b:.2f}) "
                f"Med:{mediana_roi:.0f} P95:{p95_roi:.0f}"
            )
            cv2.putText(vista_debug, texto_estado, (10, y_l1), cv2.FONT_HERSHEY_SIMPLEX, escala_txt, color_estado, grosor_txt)
            cv2.putText(vista_debug, texto_cal, (10, y_l2), cv2.FONT_HERSHEY_SIMPLEX, escala_sub, (255, 255, 255), 1)

            if self.log_calibracion:
                self.get_logger().info(
                    f"[RGB MAPIR] UmbralVerde:{self.umbral_verde} | ROI Verde Med:{mediana_roi:.0f} P95:{p95_roi:.0f} | "
                    f"Área:{area_maleza_total:.0f}px ({porcentaje_maleza:.1f}%) | "
                    f"Votos:{votos_positivos}/{len(self.historial_deteccion)} -> "
                    f"MALEZA: {'SI' if maleza_confirmada else 'NO'}",
                    throttle_duration_sec=1.5,
                )

        if time.time() < self.aviso_guardado_hasta:
            aviso_h = max(20, int(round(alto * 0.10)))
            cv2.rectangle(vista_debug, (8, alto - aviso_h - 4), (ancho - 8, alto - 4), (0, 140, 0), -1)
            cv2.putText(
                vista_debug,
                "PARAMETROS GUARDADOS",
                (14, alto - max(8, aviso_h // 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_sub,
                (255, 255, 255),
                1,
            )

        self._ultimo_maleza = bool(maleza_confirmada)
        self._ultimo_porcentaje = float(porcentaje_maleza)
        self._ultimo_area_px = float(area_maleza_total)

        if self.pub_debug_img.get_subscription_count() > 0:
            msg_dbg = self.bridge.cv2_to_imgmsg(vista_debug, encoding='bgr8')
            msg_dbg.header = msg.header
            self.pub_debug_img.publish(msg_dbg)

        if self.usar_web_gui and self.web_server is not None:
            self.web_server.actualizar_frame(vista_debug)

        if self.mostrar_ventana:
            vista_gui = cv2.resize(vista_debug, (320, 180), interpolation=cv2.INTER_LINEAR)
            cv2.imshow(self.nombre_win, vista_gui)
            key = cv2.waitKey(1) & 0xFF
            if key in (10, 13, 141, 32, ord('s'), ord('S'), ord('g'), ord('G')) and self.calibracion_habilitada:
                ya_estaba_calibrado = self.calibrado
                self.calibrado = True
                msg_lock = Bool()
                msg_lock.data = True
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                self._guardar_calibracion_json()

                if key in (10, 13, 141) and ya_estaba_calibrado:
                    msg_ini = Bool()
                    msg_ini.data = True
                    self.pub_iniciar.publish(msg_ini)
            elif key in (ord('r'), ord('R')) and self.calibracion_habilitada:
                self.calibrado = False
                self.muestras_panel.clear()
                msg_lock = Bool()
                msg_lock.data = False
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                self.get_logger().info(
                    "[CALIBRACIÓN RGB MAPIR] Re-calibración activada. Apunte el panel QR MAPIR a la cámara..."
                )


    def cerrar(self):
        if self.web_server is not None:
            self.web_server.cerrar()
            self.web_server = None


def main(args=None):
    rclpy.init(args=args)
    nodo = RgbMapirCalibracion()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.cerrar()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        nodo.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
