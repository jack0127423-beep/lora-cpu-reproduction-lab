@echo off
setlocal
python -m pip install -r requirements.txt
if errorlevel 1 exit /b %errorlevel%
python run_experiment.py %*
