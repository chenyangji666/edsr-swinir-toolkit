@echo off
setlocal
cd /d "%~dp0"
python -c "import timm" 2>nul || python -m pip install timm --quiet
pythonw "%~dp0EDSR_GUI_Perfect.py"
