# Robot Desmalezador Autónomo — Paquete ROS 2 `sensado`

Sistema de navegación autónoma, detección de troncos y maleza, actuación mecánica/hidráulica y mapeo para un robot desmalezador agrícola ejecutado en **Raspberry Pi 4** con **ROS 2**, comunicado por UART con una placa **STM32** encargada de la tracción, dirección, IMU y control del brazo/bomba.

---

## ¿En qué consiste el repositorio?

El paquete `sensado` integra todos los nodos necesarios para recorrer una hilera de árboles de forma autónoma:

1. **Percepción lateral (LiDAR):** Un **RPLidar A1** detecta troncos mediante ajuste geométrico de circunferencias, estima la distancia perpendicular a la hilera y publica el ángulo/distancia de guiado (con *lookahead* configurable).
2. **Seguridad frontal (TF-Mini):** Un sensor láser frontal **TF-Mini** detiene el robot si detecta un obstáculo a menos de `distancia_frenado`.
3. **Detección de maleza (MAPIR Survey 2 RGB):** Una cámara **MAPIR** inspecciona la base de cada árbol. Incluye calibración con panel QR (o carga manual de archivo JSON) y umbralización de verdor (`2G - R - B`) dentro de una Región de Interés (ROI), además de un **panel de control web** con streaming MJPEG en tiempo real.
4. **Control de rutina y navegación PID:** Una máquina de estados coordina el avance con control PID de rumbo, la detención frente a cada tronco, la verificación de maleza, el barrido con el brazo extendido y la activación de la bomba.
5. **Puente UART con STM32:** Traduce los tópicos de ROS 2 (`/cmd_vel`, `/navegacion/corregir_grados`, `/navegacion/stop`, `/brazo_mm`, `/bomba`) a tramas binarias hacia la STM32 y recibe las confirmaciones del brazo.
6. **Odometría y mapeo IEEE 1873:** Estima la trayectoria del robot a partir de las consignas de velocidad y rumbo, y genera al finalizar un archivo XML bajo el estándar **IEEE 1873** (`mapa_arboles.xml`) junto con su visualización vectorial (`mapa_arboles.svg`).

---

## Estructura del repositorio

```text
sensado/
├── launch/
│   └── rutina.launch.py              # Launch principal con todos los nodos y parámetros
├── sensado/
│   ├── cf_deteccion_troncos.py       # Detección de troncos (ajuste circular) y guiado LiDAR
│   ├── driver_tfmini.py              # Driver UART del sensor frontal TF-Mini
│   ├── procesamiento_tfmini.py       # Publicación de /obstaculo_frontal según distancia_frenado
│   ├── stm32_bridge.py               # Puente UART bidireccional RPi4 <-> STM32
│   ├── mapir/
│   │   ├── rgb_mapir_driver.py       # Captura V4L2 de cámara MAPIR RGB con reconexión automática
│   │   ├── rgb_mapir_calibracion.py  # Calibración QR, detección de maleza y gestión de JSON/web
│   │   └── web_gui_mapir.py          # Servidor HTTP/MJPEG (puerto 8080) del panel de control
│   ├── rutinas/
│   │   ├── bomba_rutina_navegacion.py # Nodo principal de rutina (soporta los 4 modos MAPIR x Bomba)
│   │   └── rutina_navegacion.py       # Rutina base sin cámara MAPIR ni bomba
│   └── mapeo/
│       ├── odometria.py              # Estimación odométrica (publica TF base_link)
│       ├── mapas_ieee1873.py         # Generación de mapa_arboles.xml (IEEE 1873)
│       └── visualizar_mapa.py        # Conversión de mapa_arboles.xml a mapa_arboles.svg
├── package.xml
├── setup.py
└── setup.cfg
```

---

## Flujo de la rutina autónoma

El launch [rutina.launch.py](file:///home/verine/Capstone/ros2_ws/src/sensado/launch/rutina.launch.py) ejecuta `bomba_rutina_navegacion`, que cubre las 4 combinaciones de `usar_mapir` × `usar_bomba`:

| `usar_mapir` | `usar_bomba` | Comportamiento |
| :---: | :---: | :--- |
| `true` | `true` | Purga inicial de bomba + calibración MAPIR (QR o JSON) + inspecciona cada árbol + barre con bomba si hay maleza. |
| `true` | `false` | Sin purga inicial + calibración MAPIR + inspecciona cada árbol + barre con el brazo (bomba apagada) si hay maleza. |
| `false` | `true` | Purga inicial de bomba + sin MAPIR + barre con bomba en cada árbol detectado. |
| `false` | `false` | Sin purga inicial + sin MAPIR + barre con el brazo (bomba apagada) en cada árbol detectado. |

### Secuencia operativa
1. **Inicio / Calibración:** Si `usar_bomba:=true`, extiende el brazo y activa la bomba durante `tiempo_calibracion_bomba` para cebar la manguera. Si `usar_mapir:=true` y `requiere_calibracion_panel:=true`, espera la lectura del panel QR MAPIR o la carga manual de un JSON desde la web para quedar listo.
2. **Espera de arranque:** El robot espera confirmación (`ENTER` / botón en la interfaz web) para iniciar el avance (`rutina_en_marcha`).
3. **Navegación por hilera:** Avanza a `velocidad_avance` (reduciendo a `velocidad_correccion` si el ángulo de corrección supera `umbral_angulo_lento`) manteniendo `distancia_meta` respecto a la hilera mediante el PID de rumbo (`kp`, `ki`, `kd`).
4. **Detección e inspección:** Al detectar un tronco en el ángulo lateral de disparo, avanza `tiempo_delay_detencion`, se detiene y verifica presencia de maleza durante `tiempo_verificacion_maleza`.
5. **Actuación y enfriamiento:**
   - Si corresponde actuar, extiende el brazo (`desplazamiento_brazo_mm`), avanza barriendo durante `tiempo_barrido_brazo` (con bomba encendida solo si `usar_bomba:=true`) y retrae el brazo.
   - Aplica un tiempo de enfriamiento antes de poder detectar el siguiente árbol: **1.0 s** si hubo barrido, o **2.5 s** si no hubo barrido.
6. **Finalización y reporte:** Al alcanzar `meta_arboles` (o superar `timeout_sin_arbol`), el robot se detiene, se guarda `mapa_arboles.xml` y se genera `mapa_arboles.svg` (árboles **con maleza en verde**, **sin maleza en naranjo**).

---

## Conexiones y consideraciones

### Puertos por defecto en Raspberry Pi 4
- **RPLidar A1:** `/dev/ttyUSB0` (115200 bps)
- **TF-Mini (UART):** `/dev/serial0`
- **STM32 (UART):** `/dev/ttyAMA1` (115200 bps) — Pines: **A3 (naranjo) → Pin 24**, **A2 (rojo) → Pin 21**
- **Cámara MAPIR RGB:** `/dev/video2` (con auto-detección de fallback en `[video_port, 0, 1, 2, 3, 4]`)

<figure>
  <figcaption><b>Conexiones TF-Mini a Raspberry Pi 4</b></figcaption>
  <img src="tfmini_connection.png" alt="TF-Mini Connections" width="500">
</figure>

### Consideraciones importantes
- **Permisos de puertos serie:** Verificar que el usuario pertenezca al grupo `dialout` y que los puertos estén disponibles antes de lanzar la rutina.
- **Calibración MAPIR vs. JSON manual:** Si se carga un archivo `.json` manualmente desde la interfaz web, se omite la espera del panel QR y se aplican automáticamente los parámetros de visión junto con `kp`, `ki`, `kd` y `lookahead`.
- **Modo sin bomba (`usar_bomba:=false`):** El robot ejecuta exactamente la misma rutina de extensión y barrido de brazo, pero sin energizar la bomba ni realizar el cebado inicial.
- **Mapeo:** La odometría y el registro de árboles en `mapas_ieee1873` comienzan únicamente cuando la rutina entra en marcha (`rutina_en_marcha`).

---

## Compilación y ejecución

### 1. En la Raspberry Pi 4
```bash
ssh g4@192.168.1.246
cd ~/ros2_ws
colcon build --packages-select sensado --symlink-install
source install/setup.bash
ros2 launch sensado rutina.launch.py
```

### 2. Ejemplos de ejecución con parámetros
```bash
# Rutina completa ajustando meta de árboles, distancia y tiempos
ros2 launch sensado rutina.launch.py meta_arboles:=5 distancia_meta:=0.85 tiempo_barrido_brazo:=3.0

# Solo inspección MAPIR y barrido mecánico (sin activar la bomba)
ros2 launch sensado rutina.launch.py usar_mapir:=true usar_bomba:=false

# Rutina rápida sin cámara MAPIR ni bomba (prueba de navegación y brazo)
ros2 launch sensado rutina.launch.py usar_mapir:=false usar_bomba:=false
```

### 3. Panel de control web
Con el launch activo (`gui:=true`), abrir en un navegador de la misma red:
```text
http://{IP_RPi4}:8080
```
- **Pestaña 1 (Cámara / MAPIR):** Vista en vivo con ROI y bounding boxes de maleza, calibración QR, carga/descarga de JSON y botón de inicio de rutina.
- **Pestaña 2 (LiDAR / PID):** Ajuste en vivo de `kp`, `ki`, `kd` y `lookahead_max`, además de telemetría de rumbo.
- **Pestaña 3 (Mapa):** Visualización del mapa SVG generado (`mapa_arboles.svg`).

### 4. Ejecución aislada de nodos (depuración)
```bash
# Cámara MAPIR + interfaz web
ros2 run sensado rgb_mapir_driver
ros2 run sensado rgb_mapir_calibracion

# TF-Mini aislado
ros2 run sensado driver_tfmini
ros2 run sensado procesamiento_tfmini

# Regenerar SVG manualmente desde un mapa_arboles.xml existente
ros2 run sensado visualizar_mapa
```

---

## Parámetros configurables (`rutina.launch.py`)

### Puertos y hardware
| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `lidar_port` | `/dev/ttyUSB0` | Puerto USB del RPLidar A1 |
| `tfmini_port` | `/dev/serial0` | Puerto UART del sensor frontal TF-Mini |
| `stm32_port` | `/dev/ttyAMA1` | Puerto UART hacia la placa STM32 |
| `mapir_port` | `2` | Índice V4L2 inicial de la cámara MAPIR (`/dev/videoX`) |
| `usar_tfmini` | `true` | Habilita el sensor frontal TF-Mini |
| `usar_mapir` | `true` | Habilita la cámara MAPIR y verificación de maleza |
| `usar_bomba` | `true` | Habilita el cebado inicial y activación de la bomba en el barrido |

### Navegación y control PID
| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `distancia_meta` | `0.85` | Distancia perpendicular objetivo a la hilera de árboles (m) |
| `distancia_frenado` | `0.50` | Distancia frontal mínima de frenado con TF-Mini (m) |
| `velocidad_avance` | `0.20` | Velocidad lineal de avance normal (m/s) |
| `velocidad_correccion` | `0.065` | Velocidad reducida durante correcciones grandes de rumbo (m/s) |
| `kp` | `30.0` | Ganancia proporcional del PID de rumbo (grados/m) |
| `ki` | `5.0` | Ganancia integral del PID de rumbo (grados/(m·s)) |
| `kd` | `5.0` | Ganancia derivativa del PID de rumbo (grados/(m/s)) |
| `min_grados_rumbo` | `7.0` | Ángulo mínimo efectivo para vencer fricción de giro (grados) |
| `max_grados_rumbo` | `30.0` | Ángulo máximo de corrección de rumbo (grados) |
| `slew_rate_deg` | `15.0` | Rampa máxima de cambio del ángulo de rumbo (grados/s) |
| `alpha_dist` | `0.40` | Factor del filtro exponencial aplicado a la distancia lateral (0.0–1.0) |
| `lookahead_max` | `3.0` | Distancia frontal máxima de *lookahead* del LiDAR para guiado (m) |
| `umbral_angulo_lento` | `14.0` | Ángulo desde el cual la velocidad baja a `velocidad_correccion` (grados) |
| `umbral_angulo_reanudar` | `6.0` | Ángulo bajo el cual se retoma `velocidad_avance` (grados) |

### Rutina de árboles, brazo y bomba
| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `meta_arboles` | `3` | Cantidad total de árboles a procesar antes de finalizar |
| `timeout_sin_arbol` | `50.0` | Tiempo máximo sin detectar un árbol antes de detenerse (s) |
| `tiempo_calibracion_bomba` | `1.5` | Duración de la purga inicial con brazo extendido y bomba activa (s) |
| `tiempo_delay_detencion` | `0.5` | Delay de avance tras detectar el tronco antes de frenar (s) |
| `tiempo_verificacion_maleza` | `8.0` | Tiempo detenido frente al árbol verificando maleza con MAPIR (s) |
| `tiempo_barrido_brazo` | `3.0` | Tiempo avanzando con el brazo extendido realizando el barrido (s) |
| `tiempo_brazo_extendido` | `4.0` | Tiempo de espera con brazo extendido si no se usa modo barrido (s) |
| `tiempo_delay_brazo` | `1.5` | Parámetro legado de delay (no usado en modo barrido) |
| `desplazamiento_brazo_mm` | `600.0` | Recorrido enviado a `/brazo_mm` (`+600` extiende, `-600` retrae) |

### Cámara MAPIR e interfaz web
| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `requiere_calibracion_panel` | `true` | Esperar calibración con panel QR (o carga JSON) antes de iniciar |
| `umbral_verde` | `22` | Umbral de verdor (`2G - R - B`) para segmentación de maleza |
| `factor_luz_pct` | `25` | Porcentaje del contraste del panel QR para ajustar `umbral_verde` |
| `roi_ancho_cm` | `21.0` | Ancho físico de la ROI centrada (cm) |
| `roi_alto_cm` | `25.0` | Alto físico de la ROI centrada (cm) |
| `roi_offset` | `0.30` | Desplazamiento vertical hacia abajo de la ROI |
| `min_ancho_cm` | `3.0` | Ancho mínimo del contorno de maleza válido (cm) |
| `min_alto_cm` | `3.0` | Alto mínimo del contorno de maleza válido (cm) |
| `px_por_cm` | `16.0` | Factor de conversión píxeles/cm |
| `area_min_px` | `250` | Área mínima de contorno para validar maleza (px²) |
| `bloquear_auto_exposicion` | `false` | Bloquear auto-exposición V4L2 de la cámara RGB MAPIR |
| `gui` | `true` | Habilitar servidor Web GUI de la cámara RGB MAPIR |
| `web_port` | `8080` | Puerto HTTP del panel Web GUI |
| `log_calibracion` | `true` | Imprimir telemetría de detección MAPIR en consola |
