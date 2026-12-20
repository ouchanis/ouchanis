@echo off
rem STEP 3: start, or continue, the paper schedule (5 seeds, 30 rounds).
rem The runner opens in its own minimized window. Closing that window stops
rem the jobs; running this file again continues where it stopped.
setlocal
title MalwareFL - 3 run revision
set "HELPER="
for %%P in ("%~dp0" "C:\MD\" "C:\MD\Malware-Detection-FL-DRL-IoT-DT\") do if not defined HELPER if exist "%%~Pvm\conda_env.bat" set "HELPER=%%~Pvm\conda_env.bat"
if not defined HELPER goto :no_helper
call "%HELPER%" || goto :failed

start "MalwareFL revision - RUNNING - closing this window stops the jobs" /min python -m vm.runner run --campaign revision --profile revision

echo.
echo The runner is starting in a minimized window.
echo Progress (also on your other devices through OneDrive):
echo   C:\Users\1933358\OneDrive - Cesi\Bureau\Malware-Detection-FL-DRL-IoT-DT-results\revision\STATUS.md
echo or double-click 4_status.bat
timeout /t 20
exit /b 0

:no_helper
echo [error] vm\conda_env.bat not found next to this file or under C:\MD
:failed
echo.
echo [error] Could not start. Send the messages above.
pause
exit /b 1
