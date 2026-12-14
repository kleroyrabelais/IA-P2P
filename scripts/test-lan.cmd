@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
set "PYTHONNOUSERSITE=1"
set "P=.venv\lan-cpu\Scripts\python.exe"
if not exist "%P%" (
    py -3 -m venv .venv\lan-cpu || exit /b 1
)
"%P%" -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,14) and sys.maxsize > 2**32))" || (
    echo Python 64 bits 3.11 a 3.14 requis.
    exit /b 1
)
"%P%" -c "import torch, noise, numpy, cryptography, jsonschema; assert torch.__version__=='2.15.0+cpu'" 2>nul
if errorlevel 1 (
    "%P%" -m pip install --disable-pip-version-check --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu || exit /b 1
    "%P%" -m pip install --disable-pip-version-check --only-binary=:all: "numpy>=1.26" "cryptography>=42" "jsonschema>=4.20" noiseprotocol==0.3.1 || exit /b 1
)
"%P%" scripts\test_lan_cpu.py %*
exit /b %errorlevel%
