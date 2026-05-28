#!/usr/bin/env python3
"""
Jackal 仿真 Launch 文件

启动:
1. Gazebo 仿真 (支持无头模式)
2. TF 话题桥接
3. RViz2 可视化

用法:
  # 有 GUI 模式
  ros2 launch jackal_bringup sim.launch.py
  
  # 无头模式（训练用，更快）
  ros2 launch jackal_bringup sim.launch.py headless:=true rviz:=false
  
  # 使用自定义世界
  ros2 launch jackal_bringup sim.launch.py world:=obstacle_nav_world
"""

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    ExecuteProcess,
    TimerAction,
    GroupAction,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def launch_gazebo(context, *args, **kwargs):
    """根据 headless 参数决定如何启动 Gazebo"""
    
    headless = LaunchConfiguration('headless').perform(context)
    world = LaunchConfiguration('world').perform(context)
    
    pkg_clearpath_gz = get_package_share_directory('clearpath_gz')
    pkg_jackal_bringup = get_package_share_directory('jackal_bringup')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')
    
    # GUI 配置
    gui_config = os.path.join(pkg_clearpath_gz, 'config', 'gui.config')
    
    # 按优先级查找世界文件
    # 1. jackal_bringup 包的 worlds 目录（自定义世界）
    # 2. clearpath_gz 包的 worlds 目录（默认世界）
    world_path = None
    
    jackal_world_file = os.path.join(pkg_jackal_bringup, 'worlds', f'{world}.sdf')
    clearpath_world_file = os.path.join(pkg_clearpath_gz, 'worlds', f'{world}.sdf')
    
    if os.path.exists(jackal_world_file):
        world_path = jackal_world_file
        print(f"[sim.launch.py] 使用 jackal_bringup 世界: {world}")
    elif os.path.exists(clearpath_world_file):
        world_path = clearpath_world_file
        print(f"[sim.launch.py] 使用 clearpath_gz 世界: {world}")
    else:
        # 使用相对路径，让 Gazebo 在资源路径中查找
        world_path = f'{world}.sdf'
        print(f"[sim.launch.py] 在资源路径中查找世界: {world}")
    
    if headless == 'true':
        # 无头模式：使用 -s (server-only) 参数
        gz_args = f'{world_path} -r -s -v 4'
        print(f"[sim.launch.py] 启动 Gazebo (无头模式): {world}")
    else:
        # 有 GUI 模式
        gz_args = f'{world_path} -r -v 4 --gui-config {gui_config}'
        print(f"[sim.launch.py] 启动 Gazebo (GUI 模式): {world}")
    
    # 使用 ros_gz_sim 的 launch 文件
    gz_sim_launch = os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
    
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_sim_launch),
        launch_arguments={'gz_args': gz_args}.items()
    )
    
    return [gz_sim]


def generate_launch_description():
    # ========== 参数声明 ==========
    world_arg = DeclareLaunchArgument(
        'world',
        default_value='simple_world',
        description='Gazebo world name (empty, simple_world, obstacle_nav_world, warehouse, etc.)'
    )
    
    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo in headless mode (no GUI) - 训练时使用可加速'
    )
    
    rviz_arg = DeclareLaunchArgument(
        'rviz',
        default_value='true',
        description='Launch RViz2 visualization'
    )

    # ========== 环境变量 ==========
    pkg_clearpath_gz = get_package_share_directory('clearpath_gz')
    pkg_jackal_bringup = get_package_share_directory('jackal_bringup')
    
    # 设置 Gazebo 资源路径（包含自定义世界文件）
    packages_paths = [os.path.join(p, 'share') for p in os.getenv('AMENT_PREFIX_PATH', '').split(':') if p]
    gz_resource_path = SetEnvironmentVariable(
        name='IGN_GAZEBO_RESOURCE_PATH',
        value=':'.join([
            os.path.join(pkg_jackal_bringup, 'worlds'),  # 自定义世界（优先）
            os.path.join(pkg_clearpath_gz, 'worlds'),    # 默认世界
            ':'.join(packages_paths)
        ])
    )
    
    # ========== 1. Gazebo 仿真（使用 OpaqueFunction 动态决定参数）==========
    gazebo_launch = OpaqueFunction(function=launch_gazebo)
    
    # Clock bridge (Gazebo 时钟 -> ROS2)
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='clock_bridge',
        output='screen',
        arguments=['/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock']
    )
    
    # ========== 2. 机器人生成 ==========
    robot_spawn_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_clearpath_gz, 'launch', 'robot_spawn.launch.py'])
        ]),
        launch_arguments={
            'world': LaunchConfiguration('world'),
            'use_sim_time': 'true',
        }.items()
    )

    # ========== 3. TF 话题桥接 ==========
    # 延迟 10 秒启动，等待仿真完全加载
    tf_relay = TimerAction(
        period=10.0,
        actions=[
            GroupAction([
                # /cpr_j100_0000/tf -> /tf
                ExecuteProcess(
                    cmd=['ros2', 'run', 'topic_tools', 'relay', 
                         '/cpr_j100_0000/tf', '/tf'],
                    output='screen',
                    name='tf_relay'
                ),
                # /cpr_j100_0000/tf_static -> /tf_static  
                ExecuteProcess(
                    cmd=['ros2', 'run', 'topic_tools', 'relay',
                         '/cpr_j100_0000/tf_static', '/tf_static'],
                    output='screen',
                    name='tf_static_relay'
                ),
            ])
        ]
    )

    # ========== 4. RViz2 可视化 ==========
    # 延迟 12 秒启动，等待 TF 准备好
    rviz_node = TimerAction(
        period=12.0,
        actions=[
            ExecuteProcess(
                cmd=['rviz2'],
                output='screen',
                name='rviz2',
                condition=IfCondition(LaunchConfiguration('rviz'))
            )
        ]
    )

    # ========== Launch Description ==========
    return LaunchDescription([
        # 参数
        world_arg,
        headless_arg,
        rviz_arg,
        
        # 环境变量
        gz_resource_path,
        
        # 启动项
        gazebo_launch,      # Gazebo 仿真器
        clock_bridge,       # 时钟桥接
        robot_spawn_launch, # 机器人生成
        tf_relay,           # TF 桥接
        rviz_node,          # RViz2
    ])
