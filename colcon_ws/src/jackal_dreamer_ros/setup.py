from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'jackal_dreamer_ros'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch files
        (os.path.join('share', package_name, 'launch'), 
         glob(os.path.join('launch', '*.launch.py'))),
        # Config files
        (os.path.join('share', package_name, 'config'), 
         glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'opencv-python',
        'pyzmq',
        'msgpack',
        'msgpack-numpy',
    ],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='ROS2 Bridge for DreamerV3 Navigation on Jackal UGV',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ros_bridge = jackal_dreamer_ros.ros_bridge_node:main',
            'data_collect = jackal_dreamer_ros.data_collect_node:main',
            'multi_target_collect_node = jackal_dreamer_ros.multi_target_collect_node:main',
            'multi_target_bridge_node = jackal_dreamer_ros.multi_target_bridge_node:main',
            'keyboard_control = jackal_dreamer_ros.keyboard_node:main',
        ],
    },
)
