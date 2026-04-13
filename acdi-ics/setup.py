from setuptools import setup, find_packages

setup(
    name="acdi-ics",
    version="0.1.0",
    description="Adversarial-Conditioned Diffusion for ICS Failure Synthesis",
    author="Ninad Deo, Shradha Chavan",
    author_email="nind@ssup.ac.in",
    url="https://github.com/YOUR_USERNAME/acdi-ics",
    license="MIT",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.2.0",
        "einops>=0.6.1",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
