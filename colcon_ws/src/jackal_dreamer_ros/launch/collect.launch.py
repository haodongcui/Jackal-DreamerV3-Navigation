#!/usr/bin/env python3
"""
数据收集 Launch 文件

启动数据收集所需的节点。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 声明参数
    config_arg = DeclareLaunchArgument(
        'config',
        default_value='',
        description='配置文件路径'
    )
    
    episodes_arg = DeclareLaunchArgument(
        'episodes',
        default_value='20',
        description='目标收集回合数'
    )
    
    # 键盘控制节点
    keyboard_node = Node(
        package='jackal_dreamer_ros',
        executable='keyboard_control',
        name='keyboard_control',
        output='screen',
        prefix='xterm -e',  # 在新终端中运行
    )
    
    # 数据收集节点
    collect_node = Node(
        package='jackal_dreamer_ros',
        executable='data_collect',
        name='data_collect',
        output='screen',
        parameters=[{
            'config': LaunchConfiguration('config'),
            'episodes': LaunchConfiguration('episodes'),
        }],
    )
    
    return LaunchDescription([
        config_arg,
        episodes_arg,
        keyboard_node,
        collect_node,
    ])
