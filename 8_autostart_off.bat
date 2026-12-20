@echo off
rem Turn off what 7_autostart_on.bat set up. A campaign already running is not stopped.
setlocal
title MalwareFL - 8 autostart off
set "LAUNCHER=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\MalwareFL_resume_revision.bat"
if exist "%LAUNCHER%" (
  del "%LAUNCHER%"
  echo Autostart is off.
) else (
  echo Autostart was not on.
)
pause
exit /b 0
