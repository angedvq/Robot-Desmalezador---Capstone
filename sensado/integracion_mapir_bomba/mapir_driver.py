#!/usr/bin/env python3
"""
Alias hacia `RgbMapirDriver` (`rgb_mapir_driver.py`) para que cualquier invocación de
`mapir_driver` o `rgb_mapir_driver` utilice la cámara RGB MAPIR Survey 2.
"""

from sensado.integracion_mapir_bomba.rgb_mapir_driver import RgbMapirDriver as MapirDriverReal, main

__all__ = ['MapirDriverReal', 'main']

if __name__ == '__main__':
    main()
