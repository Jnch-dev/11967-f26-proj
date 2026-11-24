from pathlib import Path

from setuptools import find_namespace_packages, setup


# On Apple Silicon, use requirements-mps.txt here.
requirements = (Path(__file__).with_name("requirements.txt")).read_text(encoding="utf-8")

setup(
    name="cpp-disambiguate",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_namespace_packages(where="src", include=["polyphone", "polyphone.*"]),
    python_requires="~=3.12",
    install_requires=[
        line.strip()
        for line in requirements.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ],
)
