import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'sensado'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # --- Archivos de simulación y robótica agregados ---
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'simulaciones'), glob('sensado/simulaciones/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='verine',
    maintainer_email='asdelvalle@uc.cl',
    description='Modulo de sensado y simulacion para robot desmalezador Capstone',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'procesamiento_lidar = sensado.procesamiento_lidar:main',
            'procesamiento_tfmini = sensado.procesamiento_tfmini:main',
            'procesamiento_nir = sensado.procesamiento_nir:main',
            'rutina_navegacion = sensado.rutina_navegacion:main',
            'driver_tfmini = sensado.driver_tfmini:main',
            'driver_mapir = sensado.driver_mapir:main',
            'stm32_bridge = sensado.stm32_bridge:main',
            'test_pared = sensado.test_pared:main',
            'control_pared_sim = sensado.control_pared_sim:main',
            'real_test_pared = sensado.real_test_pared:main',
            'real_control_pared = sensado.real_control_pared:main',
            'real_cf_deteccion_troncos = sensado.real_cf_deteccion_troncos:main',
            'real_rutina_navegacion = sensado.real_rutina_navegacion:main',
            'real_stm32_bridge = sensado.real_stm32_bridge:main',
            'sim_cf_deteccion_troncos = sensado.simulaciones.sim_cf_deteccion_troncos:main',
            'sim_rutina_navegacion = sensado.simulaciones.sim_rutina_navegacion:main',
            'sim_stm32_bridge = sensado.simulaciones.sim_stm32_bridge:main',
            'mapir_driver = sensado.integracion_mapir_bomba.rgb_mapir_driver:main',
            'mapir_procesamiento_nir = sensado.integracion_mapir_bomba.rgb_mapir_calibracion:main',
            'mapir_calibrador = sensado.integracion_mapir_bomba.rgb_mapir_calibracion:main',
            'rgb_mapir_driver = sensado.integracion_mapir_bomba.rgb_mapir_driver:main',
            'rgb_mapir_calibracion = sensado.integracion_mapir_bomba.rgb_mapir_calibracion:main',
            'mapir_rutina_navegacion = sensado.integracion_mapir_bomba.mapir_rutina_navegacion:main',
            'bomba_rutina_navegacion = sensado.integracion_mapir_bomba.bomba_rutina_navegacion:main',
            'odometria = sensado.mapeo.odometria:main',
            'mapas_ieee1873 = sensado.mapeo.mapas_ieee1873:main',
            'visualizar_mapa = sensado.mapeo.visualizar_mapa:main',
        ],
    },
)