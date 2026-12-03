#!/usr/bin/env python3
import os
import math
import json
from collections import deque
import time
import rclpy
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseArray, Twist
from std_msgs.msg import Bool, Float32, Int32
from tf2_ros import Buffer, TransformListener, TransformException


def _detectar_carpeta_mapeo_fuente() -> str:
    # Resuelve enlaces de colcon --symlink-install sin asumir un workspace.
    return os.path.dirname(os.path.realpath(__file__))


class GeneradorMapa(Node):
    def __init__(self):
        super().__init__('mapas_ieee1873')

        # ============================================================
        # 1. CONFIGURACIÓN DEL MAPA
        # ============================================================
        self.declare_parameter('meta_arboles', 4)
        self.declare_parameter('distancia_minima', 0.45)
        # Valores de bomba_funcional: launch (8 s) y navegación (0.3 s).
        self.declare_parameter('tiempo_verificacion_maleza', 8.0)
        self.declare_parameter('tiempo_estabilizacion_camara', 0.3)
        self.declare_parameter('tiempo_delay_detencion', 0.5)
        self.declare_parameter(
            'ruta_xml',
            os.path.join(
                _detectar_carpeta_mapeo_fuente(),
                'mapa_arboles.xml'
            ),
        )

        self.marco_mapa = 'odom'
        self.distancia_minima = float(
            self.get_parameter('distancia_minima').value
        )
        self.meta_arboles = int(
            self.get_parameter('meta_arboles').value
        )
        self.ruta_xml = os.path.abspath(
            os.path.expanduser(
                str(self.get_parameter('ruta_xml').value)
            )
        )

        self.arboles = []
        self.fecha_creacion = datetime.now(timezone.utc).isoformat()

        # ============================================================
        # 2. TRANSFORMACIONES TF
        # ============================================================
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )

        # ============================================================
        # 3. SUSCRIPCIÓN A LOS ÁRBOLES DETECTADOS
        # ============================================================
        self.tree_sub = self.create_subscription(
            PoseArray,
            '/arboles_detectados',
            self.tree_callback,
            10
        )

        # ============================================================
        # 4. CONFIGURACIÓN DEL REGISTRO DE TRAYECTORIA
        # ============================================================
        self.t_inicio = time.monotonic()
        self.trayectoria = []
        # Cada inspección conserva el índice espacial del tronco detectado.
        self.maleza = {}
        self.detecciones = deque(maxlen=256)
        self.inspeccion = None
        self.brazo_ocupado = False
        self.stop_total = False
        self.rutina_en_marcha = False
        self.t_verificacion = float(self.get_parameter('tiempo_verificacion_maleza').value)
        self.t_estabilizacion = float(self.get_parameter('tiempo_estabilizacion_camara').value)
        self.t_delay_detencion = max(0.0, float(self.get_parameter('tiempo_delay_detencion').value))
        if not 0.15 <= self.t_estabilizacion < self.t_verificacion:
            raise ValueError('La ventana MAPIR debe superar el tiempo de estabilización.')

        self.create_subscription(Bool, '/navegacion/stop_mov', self.stop_mov_callback, 10)
        self.create_subscription(Bool, '/rutina/maleza_detectada', self.maleza_callback, 10)
        self.create_subscription(Twist, '/cmd_vel', self.velocidad_callback, 10)
        self.create_subscription(Bool, '/navegacion/stop', self.stop_callback, 10)
        self.create_subscription(Float32, '/brazo_mm', self.brazo_callback, 10)
        self.create_subscription(Int32, '/stm32/estado_brazo', self.estado_brazo_callback, 10)
        self.create_timer(0.05, self.actualizar_inspeccion)

        self.ruta_json = os.path.join(
            os.path.dirname(self.ruta_xml),
            'mapa_complementario.json'
        )

        # Registrar posición cada 0.5 segundos
        self.create_timer(0.5, self.registrar_trayectoria)
        # Una ejecución nueva no debe mezclar archivos de una prueba anterior.
        self.guardar_xml()
        self.guardar_trayectoria()

        self.get_logger().info(
            f'Generador de mapa IEEE 1873 iniciado '
            f'(meta: {self.meta_arboles} árboles). '
            f'Archivo destino: {self.ruta_xml}'
        )

    # ================================================================
    # 5. TRANSFORMAR Y REGISTRAR LOS ÁRBOLES
    # ================================================================
    def tree_callback(self, msg: PoseArray):

        if not msg.poses or not self.rutina_en_marcha or self.stop_total:
            return

        # Obtener la última transformación disponible
        # desde base_footprint hacia odom.
        try:
            transformacion = self.tf_buffer.lookup_transform(
                self.marco_mapa,
                'base_footprint',
                Time()
            )

        except TransformException as error:
            self.get_logger().warn(
                f'Transformación TF no disponible: {error}',
                throttle_duration_sec=5.0
            )
            return

        tx = float(transformacion.transform.translation.x)
        ty = float(transformacion.transform.translation.y)

        q = transformacion.transform.rotation

        # Obtener yaw a partir del cuaternión
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)

        yaw = math.atan2(siny_cosp, cosy_cosp)

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        ahora = time.monotonic()
        for pose in msg.poses:

            # Las coordenadas publicadas por el detector real
            # ya están expresadas en los ejes del robot.
            px = float(pose.position.x)
            py = float(pose.position.y)

            # Transformación rígida 2D hacia el marco odom
            x = tx + (px * cos_yaw - py * sin_yaw)
            y = ty + (px * sin_yaw + py * cos_yaw)

            if not (math.isfinite(x) and math.isfinite(y)):
                continue

            self.detecciones.append((ahora, x, y))

    # ================================================================
    # MALEZA: ASOCIAR MAPIR AL TRONCO DE LA PARADA ACTUAL
    # ================================================================
    def stop_mov_callback(self, msg: Bool):
        if not msg.data or not self.rutina_en_marcha or self.stop_total or self.brazo_ocupado:
            return
        if self.inspeccion is not None:
            return
        # La rutina publica STOP_MOV al encontrar un tronco y al acabar
        # el barrido. La segunda parada se excluye por el estado del brazo.
        self.inspeccion = {
            'inicio': time.monotonic(), 'indice': None,
            'asociada': False, 'primera_muestra': None, 'ultima_muestra': None
        }

    def actualizar_inspeccion(self):
        d = self.inspeccion
        if d is None:
            return
        ahora = time.monotonic()
        transcurrido = ahora - d['inicio']
        # Pequeña espera: el orden de recepción entre tópicos puede variar.
        if not d['asociada'] and transcurrido >= 0.15:
            lookback = max(2.0, self.t_delay_detencion + 1.2)
            recientes = [
                (x, y) for t, x, y in self.detecciones
                if d['inicio'] - lookback <= t <= d['inicio'] + 0.15
            ]
            if not recientes:
                self.inspeccion = None
                self.get_logger().warn('Parada sin detección LiDAR reciente: árbol no registrado.')
                return

            x, y = recientes[-1]
            distancias = [math.hypot(x - ax, y - ay) for ax, ay in self.arboles]
            candidatos = [i for i, dist in enumerate(distancias, 1)
                          if dist < self.distancia_minima]
            if len(candidatos) == 1:
                indice = candidatos[0]
            elif candidatos:
                self.inspeccion = None
                return
            elif len(self.arboles) < self.meta_arboles:
                self.arboles.append((x, y))
                indice = len(self.arboles)
                self.get_logger().info(
                    f'Árbol {indice}/{self.meta_arboles} registrado: x={x:.3f}, y={y:.3f}'
                )
                self.guardar_xml()
                self.guardar_trayectoria()
            else:
                self.inspeccion = None
                return

            d['indice'] = indice
            d['asociada'] = True
            # Una parada posterior no debe borrar un positivo ya registrado.
            if self.maleza.get(d['indice']) is True:
                self.inspeccion = None
                return
        if transcurrido >= self.t_verificacion:
            self.cerrar_inspeccion(ahora, permitir_negativo=True)

    def maleza_callback(self, msg: Bool):
        self.actualizar_inspeccion()
        d = self.inspeccion
        if d is None or not d['asociada']:
            return
        ahora = time.monotonic()
        transcurrido = ahora - d['inicio']
        if not self.t_estabilizacion <= transcurrido <= self.t_verificacion:
            return
        if msg.data:
            # Un positivo confirmado por MAPIR basta; no esperar al barrido.
            self.maleza[d['indice']] = True
            self.inspeccion = None
            self.guardar_trayectoria()
            return
        if d['primera_muestra'] is None:
            d['primera_muestra'] = ahora
        d['ultima_muestra'] = ahora

    def cerrar_inspeccion(self, ahora, permitir_negativo=False):
        d = self.inspeccion
        self.inspeccion = None
        if d is None or not d['asociada'] or not permitir_negativo:
            return
        # No inferir ausencia de maleza si la inspección fue interrumpida
        # o si no hubo muestras recientes de la cámara durante la ventana.
        fin = d['inicio'] + self.t_verificacion
        if (ahora >= fin - 0.1 and d['primera_muestra'] is not None
                and d['ultima_muestra'] is not None
                and d['ultima_muestra'] >= fin - 1.0
                and d['primera_muestra'] <= d['inicio'] + self.t_estabilizacion + 1.0
                and self.maleza.get(d['indice']) is not True):
            self.maleza[d['indice']] = False
            self.guardar_trayectoria()

    def velocidad_callback(self, msg: Twist):
        ahora = time.monotonic()
        if abs(msg.linear.x) >= 1e-4 and not self.stop_total:
            self.rutina_en_marcha = True
        # Un cmd_vel anterior a STOP_MOV puede llegar ligeramente después.
        if (self.inspeccion is not None and abs(msg.linear.x) >= 1e-4
                and ahora - self.inspeccion['inicio'] >= 0.15):
            self.cerrar_inspeccion(ahora, permitir_negativo=True)

    def stop_callback(self, msg: Bool):
        self.stop_total = bool(msg.data)
        if self.stop_total:
            self.cerrar_inspeccion(time.monotonic(), permitir_negativo=True)

    def brazo_callback(self, msg: Float32):
        if msg.data > 0.0:
            self.brazo_ocupado = True
            # Extender termina la inspección. Sin positivo recibido queda gris.
            self.cerrar_inspeccion(time.monotonic())

    def estado_brazo_callback(self, msg: Int32):
        # 4: extendido; 3: retraído confirmado (puente STM32 existente).
        if msg.data == 4:
            self.brazo_ocupado = True
            self.cerrar_inspeccion(time.monotonic())
        elif msg.data == 3:
            self.brazo_ocupado = False

    # ================================================================
    # 6. REGISTRAR LA TRAYECTORIA DEL ROBOT
    # ================================================================
    def registrar_trayectoria(self):

        try:
            transformacion = self.tf_buffer.lookup_transform(
                self.marco_mapa,
                'base_footprint',
                Time()
            )

        except TransformException:
            return

        # Obtener posición estimada del robot
        x = float(transformacion.transform.translation.x)
        y = float(transformacion.transform.translation.y)

        # Tiempo transcurrido desde el inicio del nodo
        t = time.monotonic() - self.t_inicio

        # Registrar posición y tiempo
        self.trayectoria.append({
            't': round(t, 3),
            'x': round(x, 4),
            'y': round(y, 4)
        })

        self.guardar_trayectoria()

    # ================================================================
    # 7. GUARDAR TRAYECTORIA EN ARCHIVO JSON
    # ================================================================
    def guardar_trayectoria(self):

        datos = {
            'marco': self.marco_mapa,
            'fecha_creacion': self.fecha_creacion,
            'arboles': [
                {'id': i, 'x': round(x, 4), 'y': round(y, 4),
                 'maleza': self.maleza.get(i)}
                for i, (x, y) in enumerate(self.arboles, 1)
            ],
            'trayectoria': self.trayectoria
        }

        # Asegurar que exista la carpeta destino
        os.makedirs(
            os.path.dirname(self.ruta_json),
            exist_ok=True
        )

        # Escribir primero en un archivo temporal
        temporal = self.ruta_json + '.tmp'

        with open(temporal, 'w', encoding='utf-8') as archivo:
            json.dump(datos, archivo, indent=4)

        # Reemplazar el JSON anterior
        os.replace(temporal, self.ruta_json)

    # ================================================================
    # 8. GENERAR ARCHIVO XML DEL MAPA GEOMÉTRICO
    # ================================================================
    def guardar_xml(self):

        raiz = ET.Element('mdr:maps', {
            'xmlns:mdr': 'http://www.example.org/mdr'
        })

        mapa = ET.SubElement(raiz, 'geometric_map', {
            'id': 'MapaArboles',
            'maptype': '2'
        })

        # Metadatos del mapa
        metadata = ET.SubElement(mapa, 'metadata')

        autores = ET.SubElement(metadata, 'authors')
        ET.SubElement(autores, 'author').text = 'Equipo Capstone'

        ET.SubElement(metadata, 'description').text = (
            'Mapa de árboles detectados mediante LiDAR. '
            f'Coordenadas en el marco ROS {self.marco_mapa}.'
        )

        ET.SubElement(
            metadata, 'creation_date'
        ).text = self.fecha_creacion

        ET.SubElement(
            metadata, 'last_modified'
        ).text = datetime.now(timezone.utc).isoformat()

        # Sistema de coordenadas local
        ET.SubElement(mapa, 'coordinate_system')

        # Elementos geométricos: centros de los troncos
        elementos = ET.SubElement(mapa, 'elements')

        for x, y in self.arboles:
            ET.SubElement(elementos, 'point', {
                'x': f'{x:.4f}',
                'y': f'{y:.4f}'
            })

        # Asegurar que exista la carpeta destino
        dir_destino = os.path.dirname(self.ruta_xml)

        if dir_destino:
            os.makedirs(dir_destino, exist_ok=True)

        # Escribir archivo XML
        arbol_xml = ET.ElementTree(raiz)
        ET.indent(arbol_xml, space='    ')

        temporal = self.ruta_xml + ".tmp"
        arbol_xml.write(
            temporal,
            encoding='utf-8',
            xml_declaration=True
        )
        os.replace(temporal, self.ruta_xml)

        self.get_logger().info(
            f'Mapa guardado: {self.ruta_xml}'
        )


# ====================================================================
# 9. EJECUCIÓN DEL NODO ROS 2
# ====================================================================
def main(args=None):
    rclpy.init(args=args)
    node = GeneradorMapa()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.guardar_trayectoria()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
