#!/usr/bin/env python3
"""
桥接节点 Launch 文件

启动 ROS2 桥接节点。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 声明参数
    config_arg = DeclareLaunchArgument(
        'config',
        default_value='',
        description='配置文件路径'
    )
    
    mode_arg = DeclareLaunchArgument(
        'mode',
        default_value='deploy',
        description='运行模式 (deploy/collect)'
    )
    
    # 桥接节点
    bridge_node = Node(
        package='jackal_dreamer_ros',
        executable='ros_bridge',
        name='ros_bridge',
        output='screen',
        parameters=[{
            'config': LaunchConfiguration('config'),
            'mode': LaunchConfiguration('mode'),
        }],
    )
    
    return LaunchDescription([
        config_arg,
        mode_arg,
        bridge_node,
    ])
