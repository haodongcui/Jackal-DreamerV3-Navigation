#!/usr/bin/env python3
"""
Jackal 真机启动 Launch 文件

启动:
1. Clearpath 底盘驱动 (platform-service)
2. Clearpath 传感器驱动 (sensors-service)

用法:
  # 启动全部驱动（底盘 + 传感器）
  ros2 launch jackal_bringup real.launch.py

  # 只启动底盘驱动
  ros2 launch jackal_bringup real.launch.py sensors:=false

注意: 此 launch 文件需要在真实 Jackal 机器人上运行
"""

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
    LogInfo,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


# Clearpath 配置路径
CLEARPATH_PLATFORM_LAUNCH = '/etc/clearpath/platform/launch/platform-service.launch.py'
CLEARPATH_SENSORS_LAUNCH = '/etc/clearpath/sensors/launch/sensors-service.launch.py'


def generate_launch_description():
    # ========== 参数声明 ==========
    platform_arg = DeclareLaunchArgument(
        'platform',
        default_value='true',
        description='启动底盘驱动 (platform-service)'
    )
    
    sensors_arg = DeclareLaunchArgument(
        'sensors',
        default_value='true',
        description='启动传感器驱动 (sensors-service)'
    )
    
    namespace_arg = DeclareLaunchArgument(
        'namespace',
        default_value='j100_0000',
        description='机器人命名空间'
    )

    # ========== 1. Clearpath 底盘驱动 ==========
    platform_launch_actions = []
    if os.path.exists(CLEARPATH_PLATFORM_LAUNCH):
        platform_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(CLEARPATH_PLATFORM_LAUNCH),
            condition=IfCondition(LaunchConfiguration('platform'))
        )
        platform_launch_actions.append(platform_launch)
        platform_launch_actions.append(
            LogInfo(msg='底盘驱动启动: platform-service.launch.py',
                   condition=IfCondition(LaunchConfiguration('platform')))
        )
    else:
        platform_launch_actions.append(
            LogInfo(msg=f'底盘驱动未找到: {CLEARPATH_PLATFORM_LAUNCH}')
        )
    
    # ========== 2. Clearpath 传感器驱动 ==========
    sensors_launch_actions = []
    if os.path.exists(CLEARPATH_SENSORS_LAUNCH):
        sensors_launch = TimerAction(
            period=2.0,
            actions=[
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(CLEARPATH_SENSORS_LAUNCH),
                ),
                LogInfo(msg='传感器驱动启动: sensors-service.launch.py'),
            ],
            condition=IfCondition(LaunchConfiguration('sensors'))
        )
        sensors_launch_actions.append(sensors_launch)
    else:
        sensors_launch_actions.append(
            LogInfo(msg=f'传感器驱动未找到: {CLEARPATH_SENSORS_LAUNCH}')
    )

    # ========== Launch Description ==========
    return LaunchDescription([
        LogInfo(msg='=========================================='),
        LogInfo(msg='  Jackal 真机启动'),
        LogInfo(msg='=========================================='),
        LogInfo(msg=''),
        
        platform_arg,
        sensors_arg,
        namespace_arg,
        
        *platform_launch_actions,
        *sensors_launch_actions,
        
        LogInfo(msg=''),
        LogInfo(msg='驱动启动中...'),
        LogInfo(msg=''),
        LogInfo(msg='话题 (命名空间: j100_0000):'),
        LogInfo(msg='  底盘:'),
        LogInfo(msg='    - /j100_0000/cmd_vel (速度命令)'),
        LogInfo(msg='    - /j100_0000/platform/odom/filtered (里程计)'),
        LogInfo(msg='    - /j100_0000/platform/joint_states (编码器)'),
        LogInfo(msg='  传感器:'),
        LogInfo(msg='    - /j100_0000/sensors/camera_0/color/image (RGB 图像)'),
        LogInfo(msg='    - /j100_0000/sensors/camera_0/depth/image_rect_raw (深度图)'),
        LogInfo(msg=''),
    ])
