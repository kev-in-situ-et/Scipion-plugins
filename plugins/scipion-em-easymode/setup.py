from setuptools import setup, find_packages

setup(
    name="scipion-em-easymode",
    version="0.2.0",
    description="Scipion 3 plugin for EasyMode tomogram denoising, segmentation, and membrane mask utilities",
    packages=find_packages(),
    package_data={"easymode": ["protocols.conf", "*.png", "scripts/*.py"]},
    include_package_data=True,
    install_requires=["scipion-pyworkflow", "scipion-em", "mrcfile"],
    entry_points={"pyworkflow.plugin": ["easymode = easymode"]},
)
