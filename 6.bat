@echo off
rem Stop now: the running jobs are stopped too. They restart from their
rem beginning when 3_run_revision.bat is run again; finished jobs are kept.
setlocal
title MalwareFL - 6 stop now
set "HELPER="
for %%P in ("%~dp0" "C:\MD\" "C:\MD\Malware-Detection-FL-DRL-IoT-DT\") do if not defined HELPER if exist "%%~Pvm\conda_env.bat" set "HELPER=%%~Pvm\conda_env.bat"
if not defined HELPER goto :no_helper
call "%HELPER%" || goto :failed
python -m vm.runner stop --campaign revision --now
pause
exit /b 0

:no_helper
echo [error] vm\conda_env.bat not found next to this file or under C:\MD
:failed
pause
exit /b 1
