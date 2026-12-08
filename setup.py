"""
Mnemosyne - Setup Configuration
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

# Single source of truth for version
version_path = Path(__file__).parent / "mnemosyne" / "__init__.py"
_version = "0.1"
for line in version_path.read_text(encoding="utf-8").splitlines():
    if line.startswith("__version__"):
        _version = line.split("=")[1].strip().strip('"').strip("'")
        break

setup(
    name="mnemosyne-memory",
    version=_version,
    author="Abdias J",
    author_email="1641797+AxDSan@users.noreply.github.com",
    description="The Universal Memory Layer for Any AI Agent — Zero-Dependency, Sub-Millisecond, Fully Private",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/mnemosyne-oss/mnemosyne",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    keywords=[
        "ai",
        "memory",
        "sqlite",
        "agent",
        "llm",
        "context",
        "embeddings",
        "vector-store",
        "honcho",
        "zep",
        "mcp",
        "openwebui",
        "openclaw",
        "cursor",
        "claude-code",
        "codex",
        "hermes",
        "model-context-protocol",
    ],
    project_urls={
        "Bug Reports": "https://github.com/mnemosyne-oss/mnemosyne/issues",
        "Source": "https://github.com/mnemosyne-oss/mnemosyne",
        "Documentation": "https://github.com/mnemosyne-oss/mnemosyne/blob/main/docs/README.md",
    },
    extras_require={
        "llm": [
            "ctransformers>=0.2.27; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
            "llama-cpp-python>=0.2.0; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
            "huggingface-hub>=0.20; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
        ],
        "embeddings": [
            "fastembed>=0.3.0; (python_version < '3.14' or sys_platform != 'darwin' or platform_machine != 'x86_64') and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "onnxruntime>=1.21.0; (sys_platform != 'darwin' or platform_machine != 'x86_64') and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "onnxruntime>=1.21.0,<1.24; python_version < '3.14' and sys_platform == 'darwin' and platform_machine == 'x86_64' and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "sqlite-vec>=0.1.9,<0.1.10; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
        ],
        "mcp": [
            "mcp>=2.0.0,!=2.1.0; python_version >= '3.10'",
            "anyio>=4.0; python_version >= '3.10'",
        ],
        "openclaw": ["openclaw>=0.1.0; python_version >= '3.10'"],
        "sync": [
            "cryptography>=41.0; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
        ],
        "media": ['pypdfium2>=4.30', 'pillow>=10'],
        "test": [
            'pytest>=7.0',
            'pytest-timeout>=2.1',
            'build',
            'httpx>=0.27',
            'fastapi>=0.110',
            "tomli>=2.0; python_version < '3.11'",
        ],
        "all": [
            "ctransformers>=0.2.27; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
            "llama-cpp-python>=0.2.0; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
            "huggingface-hub>=0.20; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
            "fastembed>=0.3.0; (python_version < '3.14' or sys_platform != 'darwin' or platform_machine != 'x86_64') and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "onnxruntime>=1.21.0; (sys_platform != 'darwin' or platform_machine != 'x86_64') and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "onnxruntime>=1.21.0,<1.24; python_version < '3.14' and sys_platform == 'darwin' and platform_machine == 'x86_64' and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "sqlite-vec>=0.1.9,<0.1.10; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
            "mcp>=2.0.0,!=2.1.0; python_version >= '3.10' and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "anyio>=4.0; python_version >= '3.10' and (platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows')",
            "cryptography>=41.0; platform_system == 'Linux' or platform_system == 'Darwin' or platform_system == 'Windows'",
        ],
        "dev": [
            'pytest>=7.0',
            'pytest-timeout>=2.1',
            'build',
            'httpx>=0.27',
            'twine',
            'ruff==0.15.22',
        ],
    },
    entry_points={
        "console_scripts": [
            "mnemosyne-install=mnemosyne.install:main",
            "mnemosyne-uninstall=mnemosyne.install:uninstall_main",
            "mnemosyne=mnemosyne.cli:run_cli",
            "mnemosyne-browser=mnemosyne.integrations.memory_browser:main",
            "mnemosyne-auto-save=mnemosyne.integrations.auto_save_openwebui:main",
        ],
    },
)
