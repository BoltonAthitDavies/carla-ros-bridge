from setuptools import setup
import os
from glob import glob

package_name = "opentopic"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".drl_training"],
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"),
            glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"),
            glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="Hybrid A* trajectory planner publishing waypoints to /trajectory_cmd",
    license="MIT",
    entry_points={
        "console_scripts": [
            "opentopic_node = opentopic.opentopic_node:main",
            "drl_local_planner_node = opentopic.drl_training.drl_local_planner_node:main",
        ],
    },
)
