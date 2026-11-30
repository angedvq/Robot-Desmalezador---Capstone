#!/usr/bin/env python3
"""
Alias hacia `RgbMapirCalibracion` (`rgb_mapir_calibracion.py`) para que cualquier invocación de
`mapir_procesamiento_nir` o `rgb_mapir_calibracion` utilice la calibración con panel QR,
la ventana GUI y la detección de maleza verde de la RGB MAPIR Survey 2 (sin solaparse con la bomba).
"""

from sensado.integracion_mapir_bomba.rgb_mapir_calibracion import (
    RgbMapirCalibracion as MapirProcesadorMalezaNIR,
    main,
)

__all__ = ['MapirProcesadorMalezaNIR', 'main']

if __name__ == '__main__':
    main()
