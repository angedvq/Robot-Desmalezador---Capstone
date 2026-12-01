"""Dibuja los árboles del XML y la trayectoria estimada del JSON como SVG.

Uso: python3 visualizar_mapa.py [carpeta_de_los_mapas]
Por defecto, lee y escribe en la carpeta donde está este script.
"""

from pathlib import Path
import html
import json
import math
import sys
import xml.etree.ElementTree as ET


# ============================================================
# 1. RUTAS Y LECTURA DEL MAPA
# ============================================================
directorio = (
    Path(sys.argv[1]).expanduser().resolve()
    if len(sys.argv) > 1 else Path(__file__).resolve().parent
)

archivo_xml = directorio / 'mapa_arboles.xml'
archivo_json = directorio / 'mapa_complementario.json'
archivo_svg = directorio / 'mapa_arboles.svg'

puntos = []
if archivo_xml.is_file():
    raiz = ET.parse(archivo_xml).getroot()
    puntos = [
        (float(e.attrib['x']), float(e.attrib['y']))
        for e in raiz.iter()
        if e.tag.split('}')[-1] == 'point' and 'x' in e.attrib and 'y' in e.attrib
    ]
else:
    print(f'Aviso: no se encontró {archivo_xml.name}.')

trayectoria = []
estados = {}
if archivo_json.is_file():
    with archivo_json.open(encoding='utf-8') as archivo:
        datos = json.load(archivo)
    if datos.get('marco') != 'odom':
        raise SystemExit('El JSON debe usar el marco odom, igual que el mapa XML.')
    # Verificar que XML y JSON correspondan a la misma ejecución, si hay fecha.
    fecha_xml = raiz.find('.//creation_date') if archivo_xml.is_file() else None
    if fecha_xml is not None and datos.get('fecha_creacion') is not None:
        if fecha_xml.text != datos['fecha_creacion']:
            raise SystemExit('XML y JSON pertenecen a ejecuciones distintas.')
    if datos.get('fecha_creacion') is None:
        print('Aviso: JSON antiguo sin fecha; comprueba que sea de la misma prueba.')
    for arbol in datos.get('arboles', []):
        i = int(arbol['id'])
        if 1 <= i <= len(puntos):
            x, y = puntos[i-1]
            if abs(x - float(arbol['x'])) <= 0.0001 and abs(y - float(arbol['y'])) <= 0.0001:
                estados[i] = arbol.get('maleza')
            else:
                print(f'Aviso: no coinciden las coordenadas del árbol {i}.')
    if not puntos and not archivo_xml.is_file():
        puntos = [(float(a['x']), float(a['y'])) for a in datos.get('arboles', [])]
        estados = {i: a.get('maleza') for i, a in enumerate(datos.get('arboles', []), 1)}
    trayectoria = [
        (float(p['x']), float(p['y']))
        for p in datos['trayectoria']
    ]
    if not trayectoria:
        print('Aviso: el JSON no contiene posiciones de la trayectoria.')
else:
    print(f'Aviso: no se encontró {archivo_json.name}. Solo se dibujarán los árboles.')

if not puntos and not trayectoria:
    raise SystemExit('No hay coordenadas de árboles ni de trayectoria para dibujar.')


# ============================================================
# 2. ESCALA DEL PLANO XY
# ============================================================
ancho, alto = 900, 540
izquierda, derecha = 60, 855
arriba, abajo = 100, 470
margen = 35

# Una sola escala para los árboles y toda la trayectoria
coordenadas = puntos + trayectoria
min_x = min(x for x, y in coordenadas) - 0.5
max_x = max(x for x, y in coordenadas) + 0.5
min_y = min(y for x, y in coordenadas) - 0.5
max_y = max(y for x, y in coordenadas) + 0.5
escala = min((derecha - izquierda - 2*margen)/(max_x-min_x),
             (abajo - arriba - 2*margen)/(max_y-min_y))
centro_x = (min_x + max_x)/2
centro_y = (min_y + max_y)/2


def convertir(x, y):
    return ((izquierda + derecha)/2 + (x-centro_x)*escala,
            (arriba + abajo)/2 - (y-centro_y)*escala)


# ============================================================
# 3. GENERAR LA VISUALIZACIÓN SVG
# ============================================================
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{ancho}" height="{alto}" viewBox="0 0 {ancho} {alto}">']
svg += [
    '<rect width="100%" height="100%" fill="#f8fafc"/>',
    '<text x="45" y="42" font-family="Arial" font-size="25" font-weight="bold" fill="#132b42">Mapa de árboles, maleza y trayectoria</text>',
    '<text x="45" y="66" font-family="Arial" font-size="14" fill="#52657a">Marco odom · Unidades: m · Trayectoria estimada mediante dead reckoning</text>',
    '<circle cx="52" cy="86" r="5" fill="#16835b"/>',
    '<text x="64" y="90" font-family="Arial" font-size="12" fill="#52657a">Sin maleza</text>',
    '<circle cx="153" cy="86" r="5" fill="#d97706"/>',
    '<text x="165" y="90" font-family="Arial" font-size="12" fill="#52657a">Con maleza (M)</text>',
    '<circle cx="280" cy="86" r="5" fill="#64748b"/>',
    '<text x="292" y="90" font-family="Arial" font-size="12" fill="#52657a">Sin verificar</text>',
    '<line x1="405" y1="86" x2="427" y2="86" stroke="#2563eb" stroke-width="2"/>',
    '<circle cx="416" cy="86" r="3" fill="#2563eb"/>',
    '<text x="437" y="90" font-family="Arial" font-size="12" fill="#52657a">Trayectoria (cada 0,5 s)</text>',
]

# Retícula cada metro, dentro del área del gráfico
for x in range(math.floor(min_x), math.ceil(max_x)+1):
    sx, _ = convertir(x, centro_y)
    if izquierda <= sx <= derecha:
        svg.append(f'<line x1="{sx:.2f}" y1="{arriba}" x2="{sx:.2f}" y2="{abajo}" stroke="#dbe3ec" stroke-width="1"/>')
        svg.append(f'<text x="{sx:.2f}" y="497" text-anchor="middle" font-family="Arial" font-size="12" fill="#597084">{x}</text>')
for y in range(math.floor(min_y), math.ceil(max_y)+1):
    _, sy = convertir(centro_x, y)
    if arriba <= sy <= abajo:
        svg.append(f'<line x1="{izquierda}" y1="{sy:.2f}" x2="{derecha}" y2="{sy:.2f}" stroke="#dbe3ec" stroke-width="1"/>')
        svg.append(f'<text x="45" y="{sy+4:.2f}" text-anchor="end" font-family="Arial" font-size="12" fill="#597084">{y}</text>')

# Trayectoria estimada: unir las muestras en orden temporal
if trayectoria:
    recorrido = [convertir(x, y) for x, y in trayectoria]
    if len(recorrido) > 1:
        coords = ' '.join(f'{sx:.2f},{sy:.2f}' for sx, sy in recorrido)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="#2563eb" stroke-width="2" stroke-linejoin="round"/>')

    for sx, sy in recorrido:
        svg.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.8" fill="#2563eb"/>')

    sx, sy = recorrido[0]
    fx, fy = recorrido[-1]
    svg.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="5" fill="#f8fafc" stroke="#2563eb" stroke-width="2"/>')
    svg.append(f'<text x="{sx:.2f}" y="{sy+20:.2f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#1d4ed8">Inicio</text>')
    svg.append(f'<rect x="{fx-4:.2f}" y="{fy-4:.2f}" width="8" height="8" fill="#2563eb"/>')
    svg.append(f'<text x="{fx:.2f}" y="{fy-14:.2f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#1d4ed8">Fin</text>')
else:
    svg.append('<text x="850" y="90" text-anchor="end" font-family="Arial" font-size="12" fill="#a16207">Sin datos de trayectoria</text>')

# Centros de los árboles
for i, (x, y) in enumerate(puntos, 1):
    sx, sy = convertir(x, y)
    estado = estados.get(i)
    color, borde = ('#d97706', '#92400e') if estado is True else (
        ('#16835b', '#075238') if estado is False else ('#64748b', '#475569')
    )
    etiqueta = html.escape(f'Árbol {i}' + (' · M' if estado is True else ''))
    svg += [
        f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="13" fill="{color}" stroke="{borde}" stroke-width="3"/>',
        f'<text x="{sx:.2f}" y="{sy-24:.2f}" font-family="Arial" text-anchor="middle" font-size="14" font-weight="bold" fill="#173b30">{etiqueta}</text>',
        f'<text x="{sx:.2f}" y="{sy+34:.2f}" font-family="Arial" text-anchor="middle" font-size="12" fill="#34485a">({x:.3f}, {y:.3f})</text>',
    ]

svg += [
    '<text x="450" y="528" text-anchor="middle" font-family="Arial" font-size="14" fill="#52657a">Eje X (m)</text>',
    '<text x="882" y="290" text-anchor="middle" font-family="Arial" font-size="14" fill="#52657a" transform="rotate(-90, 882, 290)">Eje Y (m)</text>',
    '</svg>',
]
archivo_svg.write_text('\n'.join(svg), encoding='utf-8')
print(f'Visualización creada: {archivo_svg}')
print(f'Árboles: {len(puntos)} | Muestras de trayectoria: {len(trayectoria)}')
