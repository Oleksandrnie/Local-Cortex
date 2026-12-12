"""Keep disposable setuptools artifacts together; metadata lives in pyproject.toml."""

from pathlib import Path

from setuptools import setup


# egg_info requires its parent directory to exist, including in an sdist checkout.
Path(".temporary/packaging").mkdir(parents=True, exist_ok=True)
setup(
    options={
        "egg_info": {"egg_base": ".temporary/packaging"},
        "build": {"build_base": ".temporary/build"},
        "sdist": {"dist_dir": ".temporary/dist"},
        "bdist_wheel": {"dist_dir": ".temporary/dist"},
    }
)
