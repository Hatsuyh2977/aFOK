from glob import glob
from pathlib import Path
from setuptools import setup

package_name = "tt_swarm"


def model_data_files(model_name):
    entries = []
    model_root = Path("models") / model_name
    for path in model_root.rglob("*"):
        if path.is_file():
            dest = Path("share") / package_name / path.parent
            entries.append((str(dest), [str(path)]))
    return entries


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/worlds", glob("worlds/*.world")),
        (f"share/{package_name}/urdf", glob("urdf/*.urdf")),
        (f"share/{package_name}/maps", glob("maps/*.pgm") + glob("maps/*.yaml")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
        (f"share/{package_name}/bt_xmls", glob("bt_xmls/*.xml")),
    ]
    + model_data_files("pedestrian_cylinder")
    + model_data_files("person_standing"),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="tt_swarm",
    maintainer_email="user@example.com",
    description="Three differential-drive robot leader-follower formation simulation.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "formation_controller = tt_swarm.formation_controller:main",
            "odom_tf_broadcaster = tt_swarm.odom_tf_broadcaster:main",
            "fleet_visualizer = tt_swarm.fleet_visualizer:main",
            "orca_local_controller = tt_swarm.orca_local_controller:main",
            "pedestrian_driver = tt_swarm.pedestrian_driver:main",
        ],
    },
)
