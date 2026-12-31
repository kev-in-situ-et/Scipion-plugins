from setuptools import setup, find_packages

setup(
    name="scipion-em-isonet2",
    version="2.0.0",
    description="Scipion 3 plugin for IsoNet2 tomogram denoising and missing-wedge restoration",
    packages=find_packages(),
    package_data={"isonet2": ["protocols.conf", "*.png"]},
    include_package_data=True,
    install_requires=["scipion-pyworkflow", "scipion-em", "mrcfile"],
    entry_points={"pyworkflow.plugin": ["isonet2 = isonet2"]},
)
