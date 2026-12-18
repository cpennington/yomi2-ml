@echo off
rem yomi: the league's data and control application (python -m yomi ...), without activating the virtual environment
set "PYTHONPATH=%~dp0python;%PYTHONPATH%"
"%~dp0.venv\Scripts\python.exe" -m yomi %*
