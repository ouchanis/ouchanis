@echo off
rem Continue the revision campaign automatically each time you log on to the
rem VM (for example after a Windows Update reboot). Puts a small launcher in
rem your Startup folder; no administrator rights needed. Harmless when the
rem campaign is already running (the runner refuses to start twice) or done.
setlocal
title MalwareFL - 7 autostart on
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "LAUNCHER=%STARTUP%\MalwareFL_resume_revision.bat"
if not exist "%~dp03_run_revision.bat" goto :missing
(
  echo @echo off
  echo rem Created by 7_autostart_on.bat. Delete this file, or run 8_autostart_off.bat, to stop it.
  echo rem Waits one minute so OneDrive is running before results are copied.
  echo timeout /t 60 /nobreak ^>nul
  echo call "%~dp03_run_revision.bat"
) > "%LAUNCHER%"
if errorlevel 1 goto :failed
echo Autostart is on: the campaign continues after each logon.
echo Launcher: %LAUNCHER%
pause
exit /b 0

:missing
echo [error] 3_run_revision.bat must be in the same folder as this file.
:failed
pause
exit /b 1
