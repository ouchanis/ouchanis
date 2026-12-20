@echo off
rem STEP 1 (once): conda environment, packages, checks, unit tests, speed.
setlocal
title MalwareFL - 1 setup
set "HELPER="
for %%P in ("%~dp0" "C:\MD\" "C:\MD\Malware-Detection-FL-DRL-IoT-DT\") do if not defined HELPER if exist "%%~Pvm\conda_env.bat" set "HELPER=%%~Pvm\conda_env.bat"
if not defined HELPER goto :no_helper
set "MD_CREATE_ENV=1"
call "%HELPER%" || goto :failed

echo.
echo === Installing packages (several minutes) ===
python -m pip install --upgrade pip || goto :failed
python -m pip install -r vm\requirements-vm.txt || goto :failed

echo.
echo === Checks ===
python -m vm.runner doctor

echo.
echo === Unit tests (about one minute) ===
python -m unittest discover -s federated/tests -p "test_*.py" || goto :failed

echo.
echo === Speed of this machine ===
python -m vm.runner bench

echo.
echo Setup finished. Next: double-click 2_smoke_test.bat
pause
exit /b 0

:no_helper
echo [error] vm\conda_env.bat not found next to this file or under C:\MD
:failed
echo.
echo [error] Setup stopped. Send the messages above.
pause
exit /b 1
