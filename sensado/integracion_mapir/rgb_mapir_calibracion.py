#!/usr/bin/env python3
"""
Nodo de calibración con Panel QR MAPIR y detección directa de maleza verde
para la cámara MAPIR Survey 2 Visible RGB (`rgb_mapir_calibracion`).

Filosofía de diseño (igual de directa y simple que `procesamiento_nir.py`):
1. Calibración de iluminación y balance de blancos con el Panel QR MAPIR (`87%R`, `51%R`, `23%R`):
   - Como los 3 parches del panel MAPIR son grises neutros (reflectancia uniforme en R, G y B),
     al detectar el código QR mide la mediana `(B, G, R)` de los parches neutros.
   - Calcula las ganancias de balance de blancos:
       `gain_B = G_panel / B_panel`  y  `gain_R = G_panel / R_panel`
     eliminando cualquier dominante de color de la luz ambiente (sol amarillento, sombra azulada
     o tubos fluorescentes) para que el suelo/gris tenga siempre `R == G == B` (`verde_neto = 0`).
   - Además, mide la luminosidad del panel (`I_51`) para escalar proporcionalmente el umbral de
     verdor (`umbral_verde`) según la intensidad de luz del lugar y bloquea la auto-exposición.
2. Detección directa de un solo paso estilo `procesamiento_nir.py`:
   - En `procesamiento_nir.py` se umbralizaba un único canal: `gris >= umbral`.
   - Aquí se calcula la imagen de verdor neto (en 0..255):
       `indice_verde = clip(2*G - R - B, 0, 255)`
     (en suelo, piedras, troncos o reflejos blancos del sol `R ≈ G ≈ B`, por lo que `indice_verde ≈ 0`;
     en una planta verde `G > R` y `G > B`, por lo que `indice_verde` es alto).
   - Se aplica un único `cv2.threshold(indice_verde, umbral_verde, 255, cv2.THRESH_BINARY)`,
     seguido de `MORPH_OPEN` + `MORPH_CLOSE` (kernel 5x5) y validación de contornos en la ROI.
"""

import json
import os
import time
from collections import deque
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32
from cv_bridge import CvBridge
import cv2
import numpy as np

RGB_CALIB_FILE_PATH = os.path.expanduser("~/Capstone/ros2_ws/src/sensado/parametros_rgb_mapir.json")


def detectar_panel_mapir_rgb(bgr: np.ndarray, vista_gui: np.ndarray = None):
    """
    Detecta el panel de calibración MAPIR mediante su código QR y mide los 3 parches
    de reflectancia (`87%R`, `51%R`, `23%R`) en color BGR y en intensidad gris.

    Como los parches del panel son grises neutros, el parche central (`51%R`) entrega:
    1. El balance de blancos exacto de la iluminación actual (`b51`, `g51`, `r51`).
    2. Las intensidades de referencia (`i23`, `i51`, `i87`) para escalar el umbral con la luz.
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

    if ancho_qr < 40.0 or alto_qr < 40.0:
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
        # Parámetros simples (misma estructura que procesamiento_nir / mapir_calibrador)
        # ---------------------------------------------------------------------
        self.declare_parameter('requiere_calibracion_panel', True)
        self.declare_parameter('esperar_habilitacion_rutina', False)
        self.declare_parameter('umbral_verde', 22)           # Único umbral directo de verdor (2*G - R - B)
        self.declare_parameter('factor_luz_pct', 25)         # % del contraste del panel (I_51 - I_23) o luz
        self.declare_parameter('frames_panel_requeridos', 6)

        # Región de Interés (ROI) física centrada
        self.declare_parameter('roi_ancho_cm', 18.0)
        self.declare_parameter('roi_alto_cm', 10.0)

        # Tamaño mínimo y área mínima de maleza (igual a procesamiento_nir)
        self.declare_parameter('min_ancho_cm', 3.0)
        self.declare_parameter('min_alto_cm', 3.0)
        self.declare_parameter('px_por_cm', 16.0)
        self.declare_parameter('area_min_px', 250)
        self.declare_parameter('area_max_ratio', 0.85)
        self.declare_parameter('kernel_morfologico', 5)

        # Confirmación temporal
        self.declare_parameter('ventana_frames', 5)
        self.declare_parameter('frames_confirmacion', 3)

        # Visualización GUI
        self.declare_parameter('gui', True)
        self.declare_parameter('log_calibracion', True)

        # Lectura de parámetros
        self.requiere_calibracion_panel = bool(self.get_parameter('requiere_calibracion_panel').value)
        self.esperar_habilitacion_rutina = bool(self.get_parameter('esperar_habilitacion_rutina').value)
        self.umbral_verde = int(self.get_parameter('umbral_verde').value)
        self.factor_luz_pct = int(self.get_parameter('factor_luz_pct').value)
        self.frames_panel_requeridos = max(2, int(self.get_parameter('frames_panel_requeridos').value))

        self.roi_ancho_cm = float(self.get_parameter('roi_ancho_cm').value)
        self.roi_alto_cm = float(self.get_parameter('roi_alto_cm').value)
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
        self.mostrar_ventana = solicita_ventana and tiene_display
        if solicita_ventana and not tiene_display:
            self.get_logger().warn(
                "Se solicitó gui=True pero no hay DISPLAY activo en la sesión SSH.\n"
                "  -> Para ver la ventana GUI desde tu PC, entra por SSH con: ssh -Y usuario@ip_rpi"
            )

        self.log_calibracion = bool(self.get_parameter('log_calibracion').value)
        self.trackbars_creados = False
        self.nombre_win = "Deteccion RGB MAPIR (Panel QR + Umbral Verde Directo)"
        self.nombre_win_mask = "Mascara Maleza"

        # Estado de calibración con el panel de reflectancia MAPIR:
        # Ganancias de balance de blancos calibradas con el parche gris neutro 51%R del panel
        self.calibrado = not self.requiere_calibracion_panel
        self.calibracion_habilitada = not self.esperar_habilitacion_rutina
        self.gain_b = 1.0
        self.gain_r = 1.0
        self.ultimo_i23 = 0.0
        self.ultimo_i51 = 0.0
        self.ultimo_i87 = 0.0
        self.muestras_panel = []
        self.aviso_guardado_hasta = 0.0

        # Cargar automáticamente los últimos parámetros guardados en JSON si existen
        self._cargar_calibracion_json()

        self.historial_deteccion = deque(maxlen=self.ventana_frames)

        # Suscriptores y publicadores (compatibles con la rutina de navegación)
        self.sub = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.sub_hab_cal = self.create_subscription(
            Bool, '/mapir/habilitar_calibracion', self._habilitar_cal_callback, 10
        )
        self.pub_confirmado = self.create_publisher(Bool, '/rutina/maleza_detectada', 10)
        self.pub_cobertura = self.create_publisher(Float32, '/mapir/porcentaje_maleza', 10)
        self.pub_calibrado = self.create_publisher(Bool, '/mapir/calibrado', 10)
        self.pub_iniciar = self.create_publisher(Bool, '/rutina/iniciar_avance', 10)
        self.pub_lock_exp = self.create_publisher(Bool, '/mapir/bloquear_exposicion', 10)
        self.pub_debug_img = self.create_publisher(Image, '/mapir/debug_image', 5)
        self.bridge = CvBridge()

        self.create_timer(0.20, self._publicar_estado_calibracion)

        self.get_logger().info(
            f"rgb_mapir_calibracion iniciado | "
            f"Calibración con panel QR: {'ACTIVA (esperando panel)' if not self.calibrado else 'OMITIDA'} | "
            f"Umbral Verde: {self.umbral_verde} | ROI: {self.roi_ancho_cm:.0f}x{self.roi_alto_cm:.0f}cm | "
            f"BBox mín: {self.min_ancho_cm:.1f}x{self.min_alto_cm:.1f}cm | Área mín: {self.area_min_px}px | "
            f"GUI: {'ABIERTA' if self.mostrar_ventana else 'SIN DISPLAY'}"
        )

    def _habilitar_cal_callback(self, msg: Bool):
        nuevo = bool(msg.data)
        if nuevo and not self.calibracion_habilitada:
            self.muestras_panel.clear()
        self.calibracion_habilitada = nuevo

    def _publicar_estado_calibracion(self):
        msg = Bool()
        msg.data = bool(self.calibrado)
        self.pub_calibrado.publish(msg)

    def _cargar_calibracion_json(self):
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

    def _guardar_calibracion_json(self):
        try:
            os.makedirs(os.path.dirname(RGB_CALIB_FILE_PATH), exist_ok=True)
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
            with open(RGB_CALIB_FILE_PATH, 'w', encoding='utf-8') as f:
                json.dump(datos, f, indent=2)
            self.aviso_guardado_hasta = time.time() + 2.5
            self.get_logger().info(
                f"\n============================================================\n"
                f" [PARÁMETROS RGB MAPIR GUARDADOS EN JSON]\n"
                f"   Archivo       : {RGB_CALIB_FILE_PATH}\n"
                f"   Umbral Verde  : {self.umbral_verde} (Factor Panel: {self.factor_luz_pct}%)\n"
                f"   Balance Blanco: gain_R={self.gain_r:.2f}, gain_B={self.gain_b:.2f}\n"
                f"   ROI           : {self.roi_ancho_cm:.1f} x {self.roi_alto_cm:.1f} cm\n"
                f"   Min Ancho/Alto: {self.min_ancho_cm:.1f} x {self.min_alto_cm:.1f} cm\n"
                f"   Área Mínima   : {self.area_min_px} px\n"
                f"============================================================"
            )
        except Exception as e:
            self.get_logger().error(f"Error guardando parámetros en {RGB_CALIB_FILE_PATH}: {e}")

    def _inicializar_trackbars(self):
        """
        Crea las ventanas GUI y las barras deslizantes simples (mismos controles que en NIR:
        1 solo umbral + Factor Panel + ROI + Min Maleza mm + Area Min px).
        """
        if self.trackbars_creados:
            return
        cv2.namedWindow(self.nombre_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.nombre_win, 1024, 620)
        cv2.namedWindow(self.nombre_win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.nombre_win_mask, 480, 480)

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
        """
        Usa los parches grises del panel QR MAPIR (`23%R`, `51%R`, `87%R`) para:
        1. Neutralizar la dominante de color de la luz (sol/sombra/artificial) igualando R y B a G
           sobre el parche gris central `51%R` (para que todo objeto gris o reflejo solar dé verdor 0).
        2. Ajustar `umbral_verde` proporcionalmente al contraste de luz medido en el panel.
        """
        self.ultimo_i23 = med['i23']
        self.ultimo_i51 = med['i51']
        self.ultimo_i87 = med['i87']

        b51 = max(5.0, float(med['b51']))
        g51 = max(5.0, float(med['g51']))
        r51 = max(5.0, float(med['r51']))

        self.gain_b = float(np.clip(g51 / b51, 0.5, 2.2))
        self.gain_r = float(np.clip(g51 / r51, 0.5, 2.2))

        # Escalar el umbral de verdor según la iluminación real medida entre los parches del panel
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
        """
        Convierte la imagen BGR de la ROI en una única imagen de intensidad de verdor (0..255),
        aplicando el balance de blancos calibrado con el panel QR:
            `indice_verde = clip(2*G - R_bal - B_bal, 0, 255)`
        Esto permite usar exactamente la misma umbralización simple de 1 canal que `procesamiento_nir.py`.
        """
        b = bgr_roi[:, :, 0].astype(np.float32) * self.gain_b
        g = bgr_roi[:, :, 1].astype(np.float32)
        r = bgr_roi[:, :, 2].astype(np.float32) * self.gain_r

        exg = (2.0 * g) - r - b
        return np.clip(exg, 0, 255).astype(np.uint8)

    def image_callback(self, msg: Image):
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

        # =====================================================================
        # ETAPA 1: Calibración inicial con el Panel de Reflectancia QR MAPIR
        # =====================================================================
        if not self.calibrado:
            if self.calibracion_habilitada:
                ok_qr, med_qr = detectar_panel_mapir_rgb(cv_image, vista_gui=vista_debug)
                if ok_qr and med_qr is not None:
                    self.muestras_panel.append(med_qr)
                    n_ok = len(self.muestras_panel)
                    cv2.putText(
                        vista_debug,
                        f"PANEL QR DETECTADO ({n_ok}/{self.frames_panel_requeridos}) | "
                        f"23%R={med_qr['i23']:.0f}  51%R={med_qr['i51']:.0f}  87%R={med_qr['i87']:.0f}",
                        (15, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.70,
                        (0, 255, 0),
                        2,
                    )

                    if n_ok >= self.frames_panel_requeridos:
                        med_prom = {
                            k: float(np.median([m[k] for m in self.muestras_panel]))
                            for k in ('i23', 'i51', 'i87', 'b51', 'g51', 'r51')
                        }
                        self._aplicar_calibracion_panel_rgb(
                            med_prom, origen="Panel QR MAPIR Automático"
                        )

            cv2.rectangle(vista_debug, (0, 0), (ancho, 72), (20, 20, 20), -1)
            estado_txt = (
                "ESPERANDO CALIBRACION - APUNTAR PANEL QR MAPIR"
                if self.calibracion_habilitada
                else "PASO 1: CALIBRANDO BOMBA (ESPERE PARA APUNTAR PANEL MAPIR)..."
            )
            cv2.putText(
                vista_debug,
                estado_txt,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 215, 255),
                2,
            )
            cv2.putText(
                vista_debug,
                "Apunte el panel QR a la camara o presione Enter/Espacio para usar el Umbral Verde actual",
                (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
            )

        # =====================================================================
        # ETAPA 2: Lógica directa de `procesamiento_nir.py` sobre el Índice Verde
        # =====================================================================
        px_por_cm_efectivo = self.px_por_cm * (float(ancho) / 1280.0)

        roi_w_px = min(ancho, int(round(self.roi_ancho_cm * px_por_cm_efectivo)))
        roi_h_px = min(alto, int(round(self.roi_alto_cm * px_por_cm_efectivo)))
        cx = ancho // 2
        cy = alto // 2
        x1 = max(0, cx - roi_w_px // 2)
        x2 = min(ancho, x1 + roi_w_px)
        y1 = max(0, cy - roi_h_px // 2)
        y2 = min(alto, y1 + roi_h_px)

        bgr_roi = cv_image[y1:y2, x1:x2]
        roi_area = float((x2 - x1) * (y2 - y1))

        # 1. Convertir BGR de la ROI a 1 solo canal de verdor (0..255)
        verde_roi = self._calcular_indice_verde(bgr_roi)

        # 2. Umbralización directa idéntica a procesamiento_nir.py:
        #    Todo píxel con verdor >= self.umbral_verde se vuelve blanco (maleza), el resto negro.
        _, mascara_brillante = cv2.threshold(verde_roi, self.umbral_verde, 255, cv2.THRESH_BINARY)

        # 3. Limpieza morfológica idéntica a procesamiento_nir.py (MORPH_OPEN + MORPH_CLOSE 5x5)
        mascara_limpia = cv2.morphologyEx(mascara_brillante, cv2.MORPH_OPEN, self.kernel)
        mascara_limpia = cv2.morphologyEx(mascara_limpia, cv2.MORPH_CLOSE, self.kernel)

        # 4. Búsqueda y filtrado de contornos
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
            if bw < 8 or bh < 8:
                continue

            ancho_cm = bw / px_por_cm_efectivo
            alto_cm = bh / px_por_cm_efectivo
            gx, gy = x1 + bx, y1 + by

            cumple_bbox_minimo = (bw >= min_ancho_px) and (bh >= min_alto_px)
            cumple_area = self.area_min_px < area < area_max_permitida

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
            elif area >= 80:
                cv2.rectangle(vista_debug, (gx, gy), (gx + bw, gy + bh), (0, 140, 255), 1)
                cv2.putText(
                    vista_debug,
                    f"<{self.min_ancho_cm:.1f}cm ({ancho_cm:.1f}x{alto_cm:.1f}cm)",
                    (gx, max(20, gy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 140, 255),
                    1,
                )

        maleza_frame_actual = (num_manchas_validas > 0) and self.calibrado
        self.historial_deteccion.append(maleza_frame_actual)

        votos_positivos = sum(1 for v in self.historial_deteccion if v)
        maleza_confirmada = self.calibrado and (votos_positivos >= self.frames_confirmacion)
        porcentaje_maleza = (area_maleza_total / roi_area) * 100.0 if roi_area > 0 else 0.0

        # Publicar tópicos ROS 2
        msg_bool = Bool()
        msg_bool.data = bool(maleza_confirmada)
        self.pub_confirmado.publish(msg_bool)

        msg_pct = Float32()
        msg_pct.data = float(porcentaje_maleza)
        self.pub_cobertura.publish(msg_pct)

        mediana_roi = float(np.median(verde_roi)) if verde_roi.size > 0 else 0.0
        p95_roi = float(np.percentile(verde_roi, 95)) if verde_roi.size > 0 else 0.0

        if self.calibrado:
            cv2.rectangle(vista_debug, (0, 0), (ancho, 72), (20, 20, 20), -1)
            color_estado = (0, 255, 0) if maleza_confirmada else (0, 165, 255)
            texto_estado = (
                f"MALEZA: {'SI' if maleza_confirmada else 'NO'} "
                f"(votos {votos_positivos}/{self.ventana_frames} | area={int(area_maleza_total)}px)"
            )
            info_wb = f"WB(R:{self.gain_r:.2f},B:{self.gain_b:.2f}) | "
            texto_cal = (
                f"{info_wb}Umbral Verde: {self.umbral_verde} | "
                f"ROI Verde Med:{mediana_roi:.0f} P95:{p95_roi:.0f} | Enter: Guardar/Iniciar | 'r': Re-calibrar panel"
            )
            cv2.putText(vista_debug, texto_estado, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_estado, 2)
            cv2.putText(vista_debug, texto_cal, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1)

            if self.log_calibracion:
                self.get_logger().info(
                    f"[RGB MAPIR] UmbralVerde:{self.umbral_verde} | ROI Verde Med:{mediana_roi:.0f} P95:{p95_roi:.0f} | "
                    f"Área:{area_maleza_total:.0f}px ({porcentaje_maleza:.1f}%) | "
                    f"Votos:{votos_positivos}/{len(self.historial_deteccion)} -> "
                    f"MALEZA: {'SI' if maleza_confirmada else 'NO'}",
                    throttle_duration_sec=1.5,
                )

        if time.time() < self.aviso_guardado_hasta:
            cv2.rectangle(vista_debug, (15, alto - 60), (ancho - 15, alto - 15), (0, 140, 0), -1)
            cv2.putText(
                vista_debug,
                f"PARAMETROS GUARDADOS EN: {RGB_CALIB_FILE_PATH}",
                (25, alto - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )

        if self.pub_debug_img.get_subscription_count() > 0:
            msg_dbg = self.bridge.cv2_to_imgmsg(vista_debug, encoding='bgr8')
            msg_dbg.header = msg.header
            self.pub_debug_img.publish(msg_dbg)

        if self.mostrar_ventana:
            cv2.imshow(self.nombre_win_mask, mascara_limpia)
            cv2.imshow(self.nombre_win, vista_debug)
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
            elif key in (ord('r'), ord('R')):
                self.calibrado = False
                self.calibracion_habilitada = True
                self.muestras_panel.clear()
                msg_lock = Bool()
                msg_lock.data = False
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                self.get_logger().info(
                    "[CALIBRACIÓN RGB MAPIR] Re-calibración activada. Apunte el panel QR MAPIR a la cámara..."
                )


def main(args=None):
    rclpy.init(args=args)
    nodo = RgbMapirCalibracion()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        nodo.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
