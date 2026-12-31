from setuptools import setup, find_packages

setup(
    name="scipion-em-warp",
    version="2.0.0",
    description="Scipion 3 plugin for WarpTools and M high-resolution multi-particle cryo-ET refinement",
    packages=find_packages(),
    package_data={"warp": ["protocols.conf", "*.png"]},
    include_package_data=True,
    install_requires=["scipion-pyworkflow", "scipion-em"],
    entry_points={
        "pyworkflow.plugin": [
            "warp = warp",
        ],
    },
)
