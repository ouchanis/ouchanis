@echo off
rem STEP 2: every job once on a tiny budget (about 5 minutes) to check the
rem whole pipeline, including the copy to OneDrive. Its numbers mean nothing.
setlocal
title MalwareFL - 2 smoke test
set "HELPER="
for %%P in ("%~dp0" "C:\MD\" "C:\MD\Malware-Detection-FL-DRL-IoT-DT\") do if not defined HELPER if exist "%%~Pvm\conda_env.bat" set "HELPER=%%~Pvm\conda_env.bat"
if not defined HELPER goto :no_helper
call "%HELPER%" || goto :failed

python -m vm.runner run --campaign smoke --profile smoke
if errorlevel 1 goto :failed

echo.
echo Smoke test passed. Results copied to:
echo   C:\Users\1933358\OneDrive - Cesi\Bureau\Malware-Detection-FL-DRL-IoT-DT-results\smoke
echo Next: double-click 3_run_revision.bat
pause
exit /b 0

:no_helper
echo [error] vm\conda_env.bat not found next to this file or under C:\MD
:failed
echo.
echo [error] The smoke test did not finish. Send the messages above
echo         and the files in C:\MD\vm_runs\smoke\logs\
pause
exit /b 1
