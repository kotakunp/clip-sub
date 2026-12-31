@echo off
rem Squad Transcript - local gaming clip transcriber.
rem Double-click to start the local server; it opens the page in your browser.
rem Extra arguments are passed through, e.g.:  start-webapp.cmd --port 8766 --no-browser
cd /d "%~dp0"
rem One-command setup: only touches what is missing (pip packages, models, binary, ffmpeg).
python bootstrap.py
if errorlevel 1 (
  echo.
  echo Setup did not finish - see the messages above.
  pause
  exit /b 1
)
python webapp\server.py %*
if errorlevel 1 pause
