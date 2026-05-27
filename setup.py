from setuptools import setup

with open("requirements.txt") as f:
    required = f.read().splitlines()

setup(
    name="asgalore-torch",
    version="1.0",
    description="AsGaLore: Asynchronous GaLore with SVD Offloading for Memory-Efficient LLM Training",
    url="https://github.com/YYF233333/AsGaLore",
    author="Yufeng Ying"
    license="Apache 2.0",
    packages=["galore_torch"],
    install_requires=required,
)