from setuptools import setup, find_packages

setup(
    name="system",
    version="0.1.0",
    package_dir={"system": "."},
    packages=["system"] + find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "wandb",
        "joblib",
        "tqdm",
        "psutil",
    ],
    python_requires=">=3.8",
) 