from setuptools import setup, find_packages

setup(
    name="scipion-em-morphometrics",
    version="1.1.0",
    description="Scipion 3 plugin for Surface Morphometrics membrane mesh generation, curvature analysis, statistics, and 3D curvature visualization",
    packages=find_packages(),
    package_data={"morphometrics": ["protocols.conf", "scripts/*.py"]},
    include_package_data=True,
    install_requires=["scipion-pyworkflow", "scipion-em", "PyYAML", "mrcfile"],
    entry_points={"pyworkflow.plugin": ["morphometrics = morphometrics"]},
)
