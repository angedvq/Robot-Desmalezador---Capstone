#!/usr/bin/env python3
"""
Alias hacia `RgbMapirCalibracion` (`rgb_mapir_calibracion.py`) para que `mapir_calibrador`
y `rgb_mapir_calibracion` abran exactamente la misma GUI de la cámara RGB MAPIR Survey 2.
"""

from sensado.integracion_mapir_bomba.rgb_mapir_calibracion import (
    RgbMapirCalibracion as MapirCalibrador,
    main,
)

__all__ = ['MapirCalibrador', 'main']

if __name__ == '__main__':
    main()
