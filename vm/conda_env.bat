@echo off
rem Shared by the numbered .bat files in the repository folder (C:\MD).
rem Finds the repository and Anaconda, then activates the conda environment
rem "malwarefl" (1_setup.bat creates it). Do not run this file by itself.
rem No setlocal here: the caller keeps the activated environment.

rem --- repository: the folder above this vm\ folder, else C:\MD ---------------
for %%I in ("%~dp0..") do set "REPO=%%~fI"
if not exist "%REPO%\vm\runner.py" set "REPO=C:\MD"
if not exist "%REPO%\vm\runner.py" set "REPO=C:\MD\Malware-Detection-FL-DRL-IoT-DT"
if not exist "%REPO%\vm\runner.py" goto :no_repo

set "ENV_NAME=malwarefl"

rem --- Anaconda: set CONDA_ROOT on the next line if it is installed elsewhere -
rem set "CONDA_ROOT=C:\Users\%USERNAME%\anaconda3"
if not defined CONDA_ROOT if defined CONDA_EXE for %%I in ("%CONDA_EXE%\..\..") do set "CONDA_ROOT=%%~fI"
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\Anaconda3" "%ProgramData%\miniconda3" "C:\anaconda3" "C:\Anaconda3" "C:\miniconda3") do if not defined CONDA_ROOT if exist "%%~D\Scripts\activate.bat" set "CONDA_ROOT=%%~D"
if not defined CONDA_ROOT goto :no_conda
if not exist "%CONDA_ROOT%\Scripts\activate.bat" goto :no_conda

call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"
call conda activate %ENV_NAME% 2>nul
if /I "%CONDA_DEFAULT_ENV%"=="%ENV_NAME%" goto :ready
if not "%MD_CREATE_ENV%"=="1" goto :no_env

echo Creating the conda environment %ENV_NAME% with Python 3.12 ...
rem conda-forge: the default Anaconda channels now ask to accept terms of
rem service, which stops an unattended "conda create -y".
call conda create -n %ENV_NAME% -c conda-forge --override-channels python=3.12 -y
call conda activate %ENV_NAME%
if /I "%CONDA_DEFAULT_ENV%"=="%ENV_NAME%" goto :ready
goto :no_env

:ready
cd /d "%REPO%"
set "PYTHONPATH=%REPO%"
echo Repository: %REPO%   Conda environment: %ENV_NAME%
exit /b 0

:no_repo
echo [error] Repository not found: expected C:\MD\vm\runner.py
exit /b 1

:no_conda
echo [error] Anaconda not found. Edit %~f0 and set CONDA_ROOT,
echo         for example: set "CONDA_ROOT=C:\Users\%USERNAME%\anaconda3"
exit /b 1

:no_env
echo [error] The conda environment %ENV_NAME% does not exist or could not be activated.
echo         Run 1_setup.bat first.
exit /b 1
