@echo off
rem Progress of the revision campaign: jobs done, running, failed, time left.
setlocal
title MalwareFL - 4 status
set "HELPER="
for %%P in ("%~dp0" "C:\MD\" "C:\MD\Malware-Detection-FL-DRL-IoT-DT\") do if not defined HELPER if exist "%%~Pvm\conda_env.bat" set "HELPER=%%~Pvm\conda_env.bat"
if not defined HELPER goto :no_helper
call "%HELPER%" || goto :failed
python -m vm.runner status --campaign revision
pause
exit /b 0

:no_helper
echo [error] vm\conda_env.bat not found next to this file or under C:\MD
:failed
pause
exit /b 1
