from setuptools import setup, find_packages

setup(
    name="email-triage-env",
    version="1.0.0",
    description="OpenEnv-compliant email triage environment for AI agent training",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "pydantic>=2.0",
        "openai>=1.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
)
