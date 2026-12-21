"""Packaging configuration for cli-anything-koharu."""

from setuptools import find_namespace_packages, setup

setup(
    name="cli-anything-koharu",
    version="0.1.0",
    description="CLI-Anything harness for Koharu 0.127.x via its local MCP Streamable HTTP interface.",
    python_requires=">=3.10",
    packages=find_namespace_packages(include=["cli_anything.*"]),
    install_requires=[
        "click>=8.0.0",
        "prompt-toolkit>=3.0.0",
    ],
    package_data={
        "cli_anything.koharu": ["skills/*.md"],
    },
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "cli-anything-koharu=cli_anything.koharu.koharu_cli:main",
        ],
    },
    zip_safe=False,
)
