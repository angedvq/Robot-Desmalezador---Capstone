#!/usr/bin/env python3
"""
Nodo de calibración y detección de maleza por color verde para la cámara
MAPIR Survey 2 Visible RGB (`rgb_mapir_calibracion`).

Por qué la detección RGB por color verde resuelve el problema de los reflejos del sol:
- En la cámara NIR monocromática (850 nm), un reflejo solar sobre tierra seca, piedras o plástico
  tiene exactamente la misma intensidad alta que una hoja verde, generando falsos positivos.
- En la MAPIR Survey 2 Visible RGB, un reflejo del sol tiene R ≈ G ≈ B (alta luminosidad V,
  pero BAJA saturación S y Excess Green ExG = 2G - R - B ≈ 0). En cambio, una maleza verde
  tiene el canal Verde (G) claramente dominante sobre Rojo (R) y Azul (B), independientemente
  de si está al sol o en sombra.

Criterio combinado de detección de verde (ajustable en vivo desde la GUI):
1. Filtro HSV (Tono, Saturación y Brillo):
   - Tono verde: `H_min <= H <= H_max` (en OpenCV H va de 0 a 179; el verde está en ~[30..95]).
   - Saturación: `S >= S_min` (descarta tierra gris, piedras y reflejos blancos del sol que tienen S baja).
   - Brillo:     `V_min <= V <= V_max` (descarta sombras negras y reflejos solares saturados).
2. Filtro Excess Green (`ExG = 2*G - R - B >= ExG_min` y `G > R` y `G > B`):
   - Garantiza matemáticamente que el canal Verde supere al Rojo y al Azul, rechazando tierra
     amarillenta/marrón iluminada por el sol (donde R >= G).
3. Persistencia y GUI idénticas al sistema NIR:
   - Al presionar `Enter` (o `Espacio` / `s` / `g`) con la ventana GUI activa, guarda todos los
     parámetros (HSV, ExG, ROI, tamaño mínimo y área mínima) en:
     `~/Capstone/ros2_ws/src/sensado/parametros_rgb_mapir.json`
   - Al iniciar el nodo, carga automáticamente los últimos valores guardados desde ese archivo JSON.
   - Publica los mismos tópicos (`/rutina/maleza_detectada`, `/mapir/porcentaje_maleza`,
     `/mapir/calibrado`, `/rutina/iniciar_avance`) para ser 100% compatible con la rutina de navegación.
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


class RgbMapirCalibracion(Node):
    def __init__(self):
        super().__init__('rgb_mapir_calibracion')

        # ---------------------------------------------------------------------
        # Parámetros HSV + Excess Green (ExG) para detección de maleza verde
        # ---------------------------------------------------------------------
        self.declare_parameter('requiere_confirmacion_inicial', False)
        self.declare_parameter('h_min', 32)       # Tono verde mínimo (0..179 en OpenCV)
        self.declare_parameter('h_max', 92)       # Tono verde máximo (0..179 en OpenCV)
        self.declare_parameter('s_min', 45)       # Saturación mínima (0..255) -> filtra reflejos blancos/tierra gris
        self.declare_parameter('s_max', 255)      # Saturación máxima (0..255)
        self.declare_parameter('v_min', 35)       # Brillo mínimo (0..255) -> filtra sombras oscuras
        self.declare_parameter('v_max', 245)      # Brillo máximo (0..255) -> filtra reflejo especular directo
        self.declare_parameter('exg_min', 18)     # Excess Green mínimo: 2*G - R - B >= exg_min

        # Región de Interés (ROI) física centrada
        self.declare_parameter('roi_ancho_cm', 18.0)
        self.declare_parameter('roi_alto_cm', 10.0)

        # Filtros geométricos de contornos, tamaño mínimo de bounding box y área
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
        self.requiere_confirmacion_inicial = bool(
            self.get_parameter('requiere_confirmacion_inicial').value
        )
        self.h_min = int(self.get_parameter('h_min').value)
        self.h_max = int(self.get_parameter('h_max').value)
        self.s_min = int(self.get_parameter('s_min').value)
        self.s_max = int(self.get_parameter('s_max').value)
        self.v_min = int(self.get_parameter('v_min').value)
        self.v_max = int(self.get_parameter('v_max').value)
        self.exg_min = int(self.get_parameter('exg_min').value)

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
        self.nombre_win = "Deteccion RGB MAPIR Survey 2 (Color Verde HSV + ExG)"
        self.nombre_win_mask = "Mascara Maleza Verde (RGB)"

        self.calibrado = not self.requiere_confirmacion_inicial
        self.aviso_guardado_hasta = 0.0

        # Cargar automáticamente los últimos parámetros guardados en JSON si existen
        self._cargar_calibracion_json()

        self.historial_deteccion = deque(maxlen=self.ventana_frames)

        # Suscriptores y publicadores (compatibles con la rutina de navegación)
        self.sub = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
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
            f"HSV: H=[{self.h_min},{self.h_max}] S>={self.s_min} V=[{self.v_min},{self.v_max}] | "
            f"ExG>={self.exg_min} | ROI: {self.roi_ancho_cm:.0f}x{self.roi_alto_cm:.0f}cm | "
            f"BBox mín: {self.min_ancho_cm:.1f}x{self.min_alto_cm:.1f}cm | Área mín: {self.area_min_px}px | "
            f"GUI: {'ABIERTA' if self.mostrar_ventana else 'SIN DISPLAY'}"
        )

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

            if 'h_min' in datos:
                self.h_min = int(np.clip(int(datos['h_min']), 0, 179))
            if 'h_max' in datos:
                self.h_max = int(np.clip(int(datos['h_max']), self.h_min, 179))
            if 's_min' in datos:
                self.s_min = int(np.clip(int(datos['s_min']), 0, 255))
            if 's_max' in datos:
                self.s_max = int(np.clip(int(datos['s_max']), self.s_min, 255))
            if 'v_min' in datos:
                self.v_min = int(np.clip(int(datos['v_min']), 0, 255))
            if 'v_max' in datos:
                self.v_max = int(np.clip(int(datos['v_max']), self.v_min, 255))
            if 'exg_min' in datos:
                self.exg_min = int(np.clip(int(datos['exg_min']), 0, 150))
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

            self.get_logger().info(
                f"\n============================================================\n"
                f" [PARÁMETROS RGB MAPIR CARGADOS DESDE JSON]\n"
                f"   Archivo       : {RGB_CALIB_FILE_PATH}\n"
                f"   Tono (H)      : [{self.h_min} .. {self.h_max}]\n"
                f"   Saturación (S): [{self.s_min} .. {self.s_max}]\n"
                f"   Brillo (V)    : [{self.v_min} .. {self.v_max}]\n"
                f"   ExG Mínimo    : {self.exg_min}\n"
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
                'h_min': int(self.h_min),
                'h_max': int(self.h_max),
                's_min': int(self.s_min),
                's_max': int(self.s_max),
                'v_min': int(self.v_min),
                'v_max': int(self.v_max),
                'exg_min': int(self.exg_min),
                'roi_ancho_cm': round(float(self.roi_ancho_cm), 2),
                'roi_alto_cm': round(float(self.roi_alto_cm), 2),
                'min_ancho_cm': round(float(self.min_ancho_cm), 2),
                'min_alto_cm': round(float(self.min_alto_cm), 2),
                'area_min_px': int(self.area_min_px),
            }
            with open(RGB_CALIB_FILE_PATH, 'w', encoding='utf-8') as f:
                json.dump(datos, f, indent=2)
            self.aviso_guardado_hasta = time.time() + 2.5
            self.get_logger().info(
                f"\n============================================================\n"
                f" [PARÁMETROS RGB MAPIR GUARDADOS EN JSON]\n"
                f"   Archivo       : {RGB_CALIB_FILE_PATH}\n"
                f"   Tono (H)      : [{self.h_min} .. {self.h_max}]\n"
                f"   Saturación (S): [{self.s_min} .. {self.s_max}]\n"
                f"   Brillo (V)    : [{self.v_min} .. {self.v_max}]\n"
                f"   ExG Mínimo    : {self.exg_min}\n"
                f"   ROI           : {self.roi_ancho_cm:.1f} x {self.roi_alto_cm:.1f} cm\n"
                f"   Min Ancho/Alto: {self.min_ancho_cm:.1f} x {self.min_alto_cm:.1f} cm\n"
                f"   Área Mínima   : {self.area_min_px} px\n"
                f"============================================================"
            )
        except Exception as e:
            self.get_logger().error(f"Error guardando parámetros en {RGB_CALIB_FILE_PATH}: {e}")

    def _inicializar_trackbars(self):
        """Crea las ventanas GUI y barras deslizantes para calibrar color verde (HSV + ExG) en vivo."""
        if self.trackbars_creados:
            return
        cv2.namedWindow(self.nombre_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.nombre_win, 1060, 680)
        cv2.namedWindow(self.nombre_win_mask, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.nombre_win_mask, 480, 480)

        cv2.createTrackbar("H Min (Tono)", self.nombre_win, self.h_min, 179, lambda _x: None)
        cv2.createTrackbar("H Max (Tono)", self.nombre_win, self.h_max, 179, lambda _x: None)
        cv2.createTrackbar("S Min (Sat)", self.nombre_win, self.s_min, 255, lambda _x: None)
        cv2.createTrackbar("V Min (Brillo)", self.nombre_win, self.v_min, 255, lambda _x: None)
        cv2.createTrackbar("V Max (Antirefl)", self.nombre_win, self.v_max, 255, lambda _x: None)
        cv2.createTrackbar("ExG Min (2G-R-B)", self.nombre_win, self.exg_min, 120, lambda _x: None)
        cv2.createTrackbar("ROI Ancho cm", self.nombre_win, int(round(self.roi_ancho_cm)), 45, lambda _x: None)
        cv2.createTrackbar("ROI Alto cm", self.nombre_win, int(round(self.roi_alto_cm)), 45, lambda _x: None)
        cv2.createTrackbar(
            "Min Maleza mm", self.nombre_win, int(round(self.min_ancho_cm * 10.0)), 100, lambda _x: None
        )
        cv2.createTrackbar("Area Min px", self.nombre_win, self.area_min_px, 4000, lambda _x: None)
        self.trackbars_creados = True

    def _autocalibrar_verde_desde_roi(self, bgr_roi: np.ndarray):
        """
        Si el usuario coloca una maleza verde dentro de la ROI y presiona la tecla 'c',
        analiza los píxeles con mayor Excess Green (2G - R - B) dentro de la ROI y ajusta
        automáticamente los sliders H_min, H_max, S_min y ExG_min con un margen seguro.
        """
        if bgr_roi.size == 0:
            return
        b = bgr_roi[:, :, 0].astype(np.int16)
        g = bgr_roi[:, :, 1].astype(np.int16)
        r = bgr_roi[:, :, 2].astype(np.int16)
        exg = (2 * g) - r - b

        # Seleccionar el 15% de píxeles más verdes dentro de la ROI (con G > R y G > B)
        umbral_muestra = max(10, int(np.percentile(exg, 85)))
        mask_verde = (exg >= umbral_muestra) & (g > r) & (g > b)
        if np.count_nonzero(mask_verde) < 40:
            self.get_logger().warn(
                "[AUTOCALIBRACIÓN RGB] No se detectó suficiente color verde dentro de la ROI. "
                "Coloque una planta verde dentro del recuadro celeste y vuelva a presionar 'c'."
            )
            return

        hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        h_vals = hsv_roi[:, :, 0][mask_verde]
        s_vals = hsv_roi[:, :, 1][mask_verde]
        exg_vals = exg[mask_verde]

        self.h_min = int(np.clip(np.percentile(h_vals, 5) - 6, 20, 85))
        self.h_max = int(np.clip(np.percentile(h_vals, 95) + 6, self.h_min + 10, 105))
        self.s_min = int(np.clip(np.percentile(s_vals, 10) - 10, 20, 200))
        self.exg_min = int(np.clip(np.percentile(exg_vals, 10) - 5, 8, 80))
        self.calibrado = True

        if self.mostrar_ventana and self.trackbars_creados:
            cv2.setTrackbarPos("H Min (Tono)", self.nombre_win, self.h_min)
            cv2.setTrackbarPos("H Max (Tono)", self.nombre_win, self.h_max)
            cv2.setTrackbarPos("S Min (Sat)", self.nombre_win, self.s_min)
            cv2.setTrackbarPos("ExG Min (2G-R-B)", self.nombre_win, self.exg_min)

        self._publicar_estado_calibracion()
        self._guardar_calibracion_json()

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
            self.h_min = cv2.getTrackbarPos("H Min (Tono)", self.nombre_win)
            self.h_max = max(self.h_min + 2, cv2.getTrackbarPos("H Max (Tono)", self.nombre_win))
            self.s_min = cv2.getTrackbarPos("S Min (Sat)", self.nombre_win)
            self.v_min = cv2.getTrackbarPos("V Min (Brillo)", self.nombre_win)
            self.v_max = max(self.v_min + 10, cv2.getTrackbarPos("V Max (Antirefl)", self.nombre_win))
            self.exg_min = cv2.getTrackbarPos("ExG Min (2G-R-B)", self.nombre_win)
            self.roi_ancho_cm = float(max(5, cv2.getTrackbarPos("ROI Ancho cm", self.nombre_win)))
            self.roi_alto_cm = float(max(5, cv2.getTrackbarPos("ROI Alto cm", self.nombre_win)))
            min_mm_gui = max(10, cv2.getTrackbarPos("Min Maleza mm", self.nombre_win))
            self.min_ancho_cm = float(min_mm_gui) / 10.0
            self.min_alto_cm = float(min_mm_gui) / 10.0
            self.area_min_px = max(50, cv2.getTrackbarPos("Area Min px", self.nombre_win))

        vista_debug = cv_image.copy()
        px_por_cm_efectivo = self.px_por_cm * (float(ancho) / 1280.0)

        # Recorte de la ROI centrada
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

        # 1. Máscara HSV para rango de color verde (rechaza reflejos solares blancos con S < s_min
        #    y saturación especular con V > v_max)
        hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        lower_green = np.array([self.h_min, self.s_min, self.v_min], dtype=np.uint8)
        upper_green = np.array([self.h_max, self.s_max, self.v_max], dtype=np.uint8)
        mascara_hsv = cv2.inRange(hsv_roi, lower_green, upper_green)

        # 2. Máscara Excess Green (ExG = 2*G - R - B >= exg_min y G > R y G > B)
        #    Evita que tierra marrón/amarilla iluminada por el sol pase como verde
        b = bgr_roi[:, :, 0].astype(np.int16)
        g = bgr_roi[:, :, 1].astype(np.int16)
        r = bgr_roi[:, :, 2].astype(np.int16)
        exg = (2 * g) - r - b
        cond_exg = (exg >= self.exg_min) & (g > r) & (g > b)
        mascara_exg = np.where(cond_exg, 255, 0).astype(np.uint8)

        # Combinación HSV AND ExG
        mascara_verde = cv2.bitwise_and(mascara_hsv, mascara_exg)

        # Limpieza morfológica (MORPH_OPEN + MORPH_CLOSE)
        mascara_limpia = cv2.morphologyEx(mascara_verde, cv2.MORPH_OPEN, self.kernel)
        mascara_limpia = cv2.morphologyEx(mascara_limpia, cv2.MORPH_CLOSE, self.kernel)

        contornos, _ = cv2.findContours(mascara_limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_ancho_px = int(round(self.min_ancho_cm * px_por_cm_efectivo))
        min_alto_px = int(round(self.min_alto_cm * px_por_cm_efectivo))
        area_max_permitida = roi_area * self.area_max_ratio

        area_maleza_total = 0.0
        num_manchas_validas = 0

        # Dibujar recuadro de la ROI en celeste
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
                    f"MALEZA VERDE {ancho_cm:.1f}x{alto_cm:.1f}cm",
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

        exg_p95 = float(np.percentile(exg, 95)) if exg.size > 0 else 0.0
        s_p95 = float(np.percentile(hsv_roi[:, :, 1], 95)) if hsv_roi.size > 0 else 0.0

        cv2.rectangle(vista_debug, (0, 0), (ancho, 74), (20, 20, 20), -1)
        color_estado = (0, 255, 0) if maleza_confirmada else (0, 165, 255)
        texto_estado = (
            f"RGB MALEZA VERDE: {'SI' if maleza_confirmada else 'NO'} "
            f"(votos {votos_positivos}/{self.ventana_frames} | area={int(area_maleza_total)}px)"
        )
        texto_cal = (
            f"H:[{self.h_min}..{self.h_max}] S>={self.s_min}(P95:{s_p95:.0f}) "
            f"V:[{self.v_min}..{self.v_max}] ExG>={self.exg_min}(P95:{exg_p95:.0f}) | "
            f"Enter: Guardar JSON | 'c': Auto-calibrar verde en ROI"
        )
        cv2.putText(vista_debug, texto_estado, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color_estado, 2)
        cv2.putText(vista_debug, texto_cal, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)

        if self.log_calibracion:
            self.get_logger().info(
                f"[RGB MAPIR] H:[{self.h_min}..{self.h_max}] S>={self.s_min} V:[{self.v_min}..{self.v_max}] "
                f"ExG>={self.exg_min} (ROI ExG_P95:{exg_p95:.0f}) | "
                f"Área:{area_maleza_total:.0f}px ({porcentaje_maleza:.1f}%) | "
                f"Votos:{votos_positivos}/{len(self.historial_deteccion)} -> "
                f"MALEZA: {'SI' if maleza_confirmada else 'NO'}",
                throttle_duration_sec=1.5,
            )

        if time.time() < self.aviso_guardado_hasta:
            cv2.rectangle(vista_debug, (15, alto - 60), (ancho - 15, alto - 15), (0, 140, 0), -1)
            cv2.putText(
                vista_debug,
                f"PARAMETROS RGB GUARDADOS EN: {RGB_CALIB_FILE_PATH}",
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
            if key in (ord('c'), ord('C')):
                self._autocalibrar_verde_desde_roi(bgr_roi)
            elif key in (10, 13, 141, 32, ord('s'), ord('S'), ord('g'), ord('G')):
                self.calibrado = True
                msg_lock = Bool()
                msg_lock.data = True
                self.pub_lock_exp.publish(msg_lock)
                self._publicar_estado_calibracion()
                self._guardar_calibracion_json()
                if key in (10, 13, 141):
                    msg_ini = Bool()
                    msg_ini.data = True
                    self.pub_iniciar.publish(msg_ini)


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
