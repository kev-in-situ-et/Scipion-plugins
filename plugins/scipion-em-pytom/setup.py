from setuptools import setup, find_packages

setup(
    name="scipion-em-pytom",
    version="1.0.0",
    description="Scipion 3 plugin for PyTom 3D template matching, mask-guided sparse matching, and ROC candidate extraction",
    packages=find_packages(),
    package_data={"pytom": ["protocols.conf"]},
    include_package_data=True,
    install_requires=["scipion-pyworkflow", "scipion-em", "mrcfile", "starfile"],
    entry_points={"pyworkflow.plugin": ["pytom = pytom"]},
)
