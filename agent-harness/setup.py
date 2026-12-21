"""Packaging configuration for manga-translator-cli."""

from setuptools import find_namespace_packages, setup

setup(
    name="manga-translator-cli",
    version="1.7.6",
    description="Standalone manga translation CLI with full MTU vision/rendering parity, Agent/GemLatch/API translation, and 100% MTU-editable output.",
    python_requires=">=3.10",
    packages=find_namespace_packages(include=["cli_anything.*"]),
    install_requires=[
        "click>=8.0.0",
        "prompt-toolkit>=3.0.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0.0",
        "websockets>=12.0",
    ],
    package_data={
        "cli_anything.manga_translator": ["skills/*.md"],
    },
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "manga-translator-cli=cli_anything.manga_translator.manga_translator_cli:main",
        ],
    },
    zip_safe=False,
)
