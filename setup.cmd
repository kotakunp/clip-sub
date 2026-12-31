@echo off
rem clip-sub setup: installs/verifies everything the app needs (Python packages, models, recognizer, ffmpeg).
rem Safe to re-run. Pass --check to only report what is missing.
cd /d "%~dp0"
python bootstrap.py %*
if errorlevel 1 pause
