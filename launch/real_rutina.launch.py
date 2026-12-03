#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    lidar_port = LaunchConfiguration('lidar_port')
    tfmini_port = LaunchConfiguration('tfmini_port')
    stm32_port = LaunchConfiguration('stm32_port')
    mapir_port = LaunchConfiguration('mapir_port')
    distancia_meta = LaunchConfiguration('distancia_meta')
    distancia_frenado = LaunchConfiguration('distancia_frenado')
    velocidad_avance = LaunchConfiguration('velocidad_avance')
    velocidad_correccion = LaunchConfiguration('velocidad_correccion')
    kp = LaunchConfiguration('kp')
    ki = LaunchConfiguration('ki')
    kd = LaunchConfiguration('kd')
    min_grados_rumbo = LaunchConfiguration('min_grados_rumbo')
    max_grados_rumbo = LaunchConfiguration('max_grados_rumbo')
    slew_rate_deg = LaunchConfiguration('slew_rate_deg')
    alpha_dist = LaunchConfiguration('alpha_dist')
    lookahead_max = LaunchConfiguration('lookahead_max')
    umbral_angulo_lento = LaunchConfiguration('umbral_angulo_lento')
    umbral_angulo_reanudar = LaunchConfiguration('umbral_angulo_reanudar')
    meta_arboles = LaunchConfiguration('meta_arboles')
    timeout_sin_arbol = LaunchConfiguration('timeout_sin_arbol')
    tiempo_calibracion_bomba = LaunchConfiguration('tiempo_calibracion_bomba')
    tiempo_barrido_brazo = LaunchConfiguration('tiempo_barrido_brazo')
    tiempo_delay_brazo = LaunchConfiguration('tiempo_delay_brazo')
    tiempo_delay_detencion = LaunchConfiguration('tiempo_delay_detencion')
    tiempo_verificacion_maleza = LaunchConfiguration('tiempo_verificacion_maleza')
    tiempo_brazo_extendido = LaunchConfiguration('tiempo_brazo_extendido')
    desplazamiento_brazo_mm = LaunchConfiguration('desplazamiento_brazo_mm')
    usar_tfmini = LaunchConfiguration('usar_tfmini')
    usar_mapir = LaunchConfiguration('usar_mapir')
    usar_bomba = LaunchConfiguration('usar_bomba')

    # Parámetros de calibración / umbralización de la cámara RGB MAPIR Survey 2
    requiere_calibracion_panel = LaunchConfiguration('requiere_calibracion_panel')
    umbral_verde = LaunchConfiguration('umbral_verde')
    factor_luz_pct = LaunchConfiguration('factor_luz_pct')
    roi_ancho_cm = LaunchConfiguration('roi_ancho_cm')
    roi_alto_cm = LaunchConfiguration('roi_alto_cm')
    roi_offset = LaunchConfiguration('roi_offset')
    min_ancho_cm = LaunchConfiguration('min_ancho_cm')
    min_alto_cm = LaunchConfiguration('min_alto_cm')
    px_por_cm = LaunchConfiguration('px_por_cm')
    area_min_px = LaunchConfiguration('area_min_px')
    bloquear_auto_exposicion = LaunchConfiguration('bloquear_auto_exposicion')
    gui = LaunchConfiguration('gui')
    modo_gui = LaunchConfiguration('modo_gui')
    web_port = LaunchConfiguration('web_port')
    log_calibracion = LaunchConfiguration('log_calibracion')

    # Nodo unificado que gestiona los 4 casos posibles de (usar_mapir x usar_bomba):
    # - usar_mapir:=true  usar_bomba:=true  -> Calibra bomba 5s + inspecciona MAPIR + barrido con bomba si hay maleza
    # - usar_mapir:=true  usar_bomba:=false -> Sin calibración bomba + inspecciona MAPIR + barrido sin bomba si hay maleza
    # - usar_mapir:=false usar_bomba:=true  -> Calibra bomba 5s + sin MAPIR + barrido con bomba en cada árbol
    # - usar_mapir:=false usar_bomba:=false -> Sin calibración bomba + sin MAPIR + barrido sin bomba en cada árbol
    bomba_rutina_node = Node(
        package='sensado',
        executable='bomba_rutina_navegacion',
        name='bomba_rutina_navegacion',
        parameters=[{
            'usar_mapir': usar_mapir,
            'usar_bomba': usar_bomba,
            'distancia_meta': distancia_meta,
            'distancia_frenado': distancia_frenado,
            'velocidad_avance': velocidad_avance,
            'velocidad_correccion': velocidad_correccion,
            'kp_rumbo': ParameterValue(kp, value_type=float),
            'ki_rumbo': ParameterValue(ki, value_type=float),
            'kd_rumbo': ParameterValue(kd, value_type=float),
            'min_grados_rumbo': ParameterValue(min_grados_rumbo, value_type=float),
            'max_grados_rumbo': ParameterValue(max_grados_rumbo, value_type=float),
            'slew_rate_deg_s': ParameterValue(slew_rate_deg, value_type=float),
            'alpha_dist': ParameterValue(alpha_dist, value_type=float),
            'umbral_angulo_lento': ParameterValue(umbral_angulo_lento, value_type=float),
            'umbral_angulo_reanudar': ParameterValue(umbral_angulo_reanudar, value_type=float),
            'meta_arboles': meta_arboles,
            'timeout_sin_arbol': timeout_sin_arbol,
            'tiempo_calibracion_bomba': tiempo_calibracion_bomba,
            'tiempo_barrido_brazo': tiempo_barrido_brazo,
            'tiempo_delay_brazo': tiempo_delay_brazo,
            'tiempo_delay_detencion': ParameterValue(tiempo_delay_detencion, value_type=float),
            'tiempo_verificacion_maleza': tiempo_verificacion_maleza,
            'tiempo_brazo_extendido': tiempo_brazo_extendido,
            'desplazamiento_brazo_mm': desplazamiento_brazo_mm,
            'usar_tfmini': usar_tfmini,
        }],
        output='screen',
    )

    return LaunchDescription([
        # ---------------------------------------------------------------------
        # Argumentos configurables por terminal
        # ---------------------------------------------------------------------
        DeclareLaunchArgument(
            'lidar_port',
            default_value='/dev/ttyUSB0',
            description='Puerto USB del RPLidar A1',
        ),
        DeclareLaunchArgument(
            'tfmini_port',
            default_value='/dev/serial0',
            description='Puerto UART del sensor frontal TF-Mini',
        ),
        DeclareLaunchArgument(
            'stm32_port',
            default_value='/dev/ttyAMA1',
            description='Puerto UART hacia la placa STM32',
        ),
        DeclareLaunchArgument(
            'mapir_port',
            default_value='2',
            description='Índice de video V4L2 de la cámara MAPIR (/dev/videoX, con auto-detección)',
        ),
        DeclareLaunchArgument(
            'distancia_meta',
            default_value='0.85',
            description='Distancia perpendicular objetivo a la hilera de árboles (m)',
        ),
        DeclareLaunchArgument(
            'distancia_frenado',
            default_value='0.50',
            description='Distancia frontal de detención por obstáculo con TF-Mini (m)',
        ),
        DeclareLaunchArgument(
            'velocidad_avance',
            default_value='0.20',
            description='Velocidad lineal de avance del robot (m/s)',
        ),
        DeclareLaunchArgument(
            'velocidad_correccion',
            default_value='0.065',
            description='Velocidad reducida al corregir ángulos de rumbo grandes (m/s)',
        ),
        DeclareLaunchArgument(
            'kp',
            default_value='30.0',
            description='Ganancia proporcional del control PID de rumbo (grados por metro de error)',
        ),
        DeclareLaunchArgument(
            'ki',
            default_value='5.0',
            description='Ganancia integral del control PID de rumbo (grados por metro-segundo acumulado)',
        ),
        DeclareLaunchArgument(
            'kd',
            default_value='5.0',
            description='Ganancia derivativa del control PID de rumbo (grados por m/s de variación de error)',
        ),
        DeclareLaunchArgument(
            'min_grados_rumbo',
            default_value='7.0',
            description='Ángulo mínimo efectivo de giro para vencer la fricción de las 4 ruedas (grados)',
        ),
        DeclareLaunchArgument(
            'max_grados_rumbo',
            default_value='30.0',
            description='Ángulo máximo permitido para la corrección de rumbo (grados)',
        ),
        DeclareLaunchArgument(
            'slew_rate_deg',
            default_value='15.0',
            description='Rampa máxima de cambio del ángulo de rumbo (grados/s)',
        ),
        DeclareLaunchArgument(
            'alpha_dist',
            default_value='0.40',
            description='Factor del filtro exponencial aplicado a la distancia lateral al tronco (0.0 a 1.0)',
        ),
        DeclareLaunchArgument(
            'lookahead_max',
            default_value='3.0',
            description='Distancia máxima frontal de lookahead del LiDAR para guiado PID (m)',
        ),
        DeclareLaunchArgument(
            'umbral_angulo_lento',
            default_value='14.0',
            description='Ángulo de corrección (grados) desde el cual el robot baja su velocidad a velocidad_correccion',
        ),
        DeclareLaunchArgument(
            'umbral_angulo_reanudar',
            default_value='6.0',
            description='Ángulo de corrección (grados) bajo el cual el robot vuelve a velocidad_avance',
        ),
        DeclareLaunchArgument(
            'meta_arboles',
            default_value='3',
            description='Cantidad total de árboles a procesar antes de finalizar',
        ),
        DeclareLaunchArgument(
            'timeout_sin_arbol',
            default_value='50.0',
            description='Tiempo máximo sin detectar un árbol antes de detenerse (s)',
        ),
        DeclareLaunchArgument(
            'tiempo_calibracion_bomba',
            default_value='1.5',
            description='Tiempo inicial con brazo extendido y bomba activa para llenar la manguera al encender (s)',
        ),
        DeclareLaunchArgument(
            'tiempo_barrido_brazo',
            default_value='3.0',
            description='Tiempo que el robot avanza con el brazo extendido realizando el barrido (s)',
        ),
        DeclareLaunchArgument(
            'tiempo_delay_detencion',
            default_value='0.5',
            description='Delay de avance tras detectar un árbol antes de detenerse (s)',
        ),
        DeclareLaunchArgument(
            'tiempo_delay_brazo',
            default_value='1.5',
            description='Parámetro legado de delay (no usado en modo barrido)',
        ),
        DeclareLaunchArgument(
            'tiempo_verificacion_maleza',
            default_value='8.0',
            description='Tiempo detenido frente al tronco verificando maleza con la cámara MAPIR (s)',
        ),
        DeclareLaunchArgument(
            'tiempo_brazo_extendido',
            default_value='4.0',
            description='Tiempo que el robot se mantiene detenido con el brazo ya extendido (s)',
        ),
        DeclareLaunchArgument(
            'desplazamiento_brazo_mm',
            default_value='600.0',
            description='Magnitud enviada a /brazo_mm (+600 mm extiende, -600 mm retrae)',
        ),
        DeclareLaunchArgument(
            'usar_tfmini',
            default_value='true',
            description='Habilitar sensor frontal TF-Mini (true/false)',
        ),
        DeclareLaunchArgument(
            'usar_mapir',
            default_value='true',
            description='Habilitar cámara MAPIR y verificación de maleza antes de barrer (true/false)',
        ),
        DeclareLaunchArgument(
            'usar_bomba',
            default_value='true',
            description='Habilitar calibración inicial de 5s y activación de la bomba durante el barrido (true/false)',
        ),
        DeclareLaunchArgument(
            'requiere_calibracion_panel',
            default_value='true',
            description='Esperar calibración con el panel QR MAPIR después de calibrar la bomba',
        ),
        DeclareLaunchArgument(
            'umbral_verde',
            default_value='22',
            description='Umbral de verdor directo (2*G - R - B) para la cámara RGB MAPIR',
        ),
        DeclareLaunchArgument(
            'factor_luz_pct',
            default_value='25',
            description='Porcentaje del contraste del panel QR MAPIR para fijar umbral_verde',
        ),
        DeclareLaunchArgument(
            'roi_ancho_cm',
            default_value='21.0',
            description='Ancho físico de la Región de Interés (ROI) centrada (cm)',
        ),
        DeclareLaunchArgument(
            'roi_alto_cm',
            default_value='25.0',
            description='Alto físico de la Región de Interés (ROI) centrada (cm)',
        ),
        DeclareLaunchArgument(
            'roi_offset',
            default_value='0.30',
            description='Offset vertical (hacia abajo) del ROI',
        ),
        DeclareLaunchArgument(
            'min_ancho_cm',
            default_value='3.0',
            description='Ancho mínimo del bounding box de maleza para ser considerada válida (cm)',
        ),
        DeclareLaunchArgument(
            'min_alto_cm',
            default_value='3.0',
            description='Alto mínimo del bounding box de maleza para ser considerada válida (cm)',
        ),
        DeclareLaunchArgument(
            'px_por_cm',
            default_value='16.0',
            description='Factor de conversión píxeles por centímetro a 1280x720 (~16 px/cm)',
        ),
        DeclareLaunchArgument(
            'area_min_px',
            default_value='250',
            description='Área mínima de contorno (píxeles) para validar maleza',
        ),
        DeclareLaunchArgument(
            'bloquear_auto_exposicion',
            default_value='false',
            description='Bloquear auto-exposición V4L2 de la cámara RGB MAPIR (true/false)',
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='true',
            description='Mostrar GUI de la cámara RGB MAPIR (web u opencv)',
        ),
        DeclareLaunchArgument(
            'modo_gui',
            default_value='web',
            description="Modo de visualización de la cámara RGB MAPIR: 'web' (streaming MJPEG en navegador) o 'opencv' (ventana directa X11)",
        ),
        DeclareLaunchArgument(
            'web_port',
            default_value='8080',
            description='Puerto HTTP del servidor MJPEG cuando modo_gui:=web',
        ),
        DeclareLaunchArgument(
            'log_calibracion',
            default_value='true',
            description='Imprimir telemetría de detección RGB MAPIR en consola',
        ),

        # ---------------------------------------------------------------------
        # Driver RPLidar A1
        # ---------------------------------------------------------------------
        Node(
            package='rplidar_ros',
            executable='rplidar_node',
            name='rplidar_node',
            parameters=[{
                'channel_type': 'serial',
                'serial_port': lidar_port,
                'serial_baudrate': 115200,
                'frame_id': 'laser_link',
                'inverted': False,
                'angle_compensate': True,
                'flip_x_axis': False,
            }],
            output='screen',
        ),

        # ---------------------------------------------------------------------
        # Detección de troncos 
        # ---------------------------------------------------------------------
        Node(
            package='sensado',
            executable='real_cf_deteccion_troncos',
            name='real_cf_deteccion_troncos',
            parameters=[{'lookahead_max': ParameterValue(lookahead_max, value_type=float)}],
            output='screen',
        ),

        # ---------------------------------------------------------------------
        # Sensor frontal de obstáculos 
        # ---------------------------------------------------------------------
        Node(
            package='sensado',
            executable='driver_tfmini',
            name='tfmini_driver',
            parameters=[{'port': tfmini_port}],
            condition=IfCondition(usar_tfmini),
            output='screen',
        ),
        Node(
            package='sensado',
            executable='procesamiento_tfmini',
            name='tf_mini_detector',
            parameters=[{'distancia_frenado': distancia_frenado}],
            condition=IfCondition(usar_tfmini),
            output='screen',
        ),

        # ---------------------------------------------------------------------
        # Cámara RGB MAPIR Survey 2 y detección de maleza verde con panel QR
        # Se lanzan únicamente cuando usar_mapir:=true
        # ---------------------------------------------------------------------
        Node(
            package='sensado',
            executable='rgb_mapir_driver',
            name='rgb_mapir_driver',
            parameters=[{
                'video_port': mapir_port,
                'bloquear_auto_exposicion': bloquear_auto_exposicion,
            }],
            condition=IfCondition(usar_mapir),
            output='screen',
        ),
        Node(
            package='sensado',
            executable='rgb_mapir_calibracion',
            name='rgb_mapir_calibracion',
            parameters=[{
                'requiere_calibracion_panel': requiere_calibracion_panel,
                'esperar_habilitacion_rutina': usar_bomba,
                'umbral_verde': umbral_verde,
                'factor_luz_pct': factor_luz_pct,
                'roi_ancho_cm': roi_ancho_cm,
                'roi_alto_cm': roi_alto_cm,
                'roi_offset': roi_offset,
                'min_ancho_cm': min_ancho_cm,
                'min_alto_cm': min_alto_cm,
                'px_por_cm': px_por_cm,
                'area_min_px': area_min_px,
                'gui': gui,
                'modo_gui': modo_gui,
                'web_port': web_port,
                'log_calibracion': log_calibracion,
            }],
            condition=IfCondition(usar_mapir),
            output='screen',
        ),

        # ---------------------------------------------------------------------
        # Puente UART hacia STM32 
        # ---------------------------------------------------------------------
        Node(
            package='sensado',
            executable='real_stm32_bridge',
            name='real_stm32_bridge',
            parameters=[{'port': stm32_port}],
            output='screen',
        ),

        # ---------------------------------------------------------------------
        # Odometría y generación de mapa geométrico IEEE 1873
        # ---------------------------------------------------------------------
        Node(
            package='sensado',
            executable='odometria',
            name='odometria',
            output='screen',
        ),
        Node(
            package='sensado',
            executable='mapas_ieee1873',
            name='mapas_ieee1873',
            parameters=[{
                'meta_arboles': meta_arboles,
                'tiempo_verificacion_maleza': ParameterValue(tiempo_verificacion_maleza, value_type=float),
                'tiempo_delay_detencion': ParameterValue(tiempo_delay_detencion, value_type=float),
            }],
            output='screen',
        ),

        # ---------------------------------------------------------------------
        # Control autónomo de rutina (cubre los 4 casos de usar_mapir x usar_bomba)
        # ---------------------------------------------------------------------
        bomba_rutina_node,
        RegisterEventHandler(
            OnProcessExit(
                target_action=bomba_rutina_node,
                on_exit=[EmitEvent(event=Shutdown(reason='Rutina de navegacion finalizada'))],
            )
        ),
    ])
