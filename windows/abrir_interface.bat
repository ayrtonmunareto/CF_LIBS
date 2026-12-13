@echo off
chcp 65001 >nul
title cflibs - interface grafica
setlocal
rem --- localiza o projeto (pasta com pyproject.toml) ---
set "PROJ="
if exist "%~dp0pyproject.toml" set "PROJ=%~dp0"
if not defined PROJ if exist "%~dp0..\pyproject.toml" set "PROJ=%~dp0.."
if not defined PROJ if exist "%USERPROFILE%\CF_LIBS\pyproject.toml" set "PROJ=%USERPROFILE%\CF_LIBS"
if not defined PROJ (
  echo Nao encontrei o projeto CF_LIBS. Rode primeiro "instalar.bat".
  pause
  exit /b 1
)
cd /d "%PROJ%"
if not exist ".venv\Scripts\python.exe" (
  echo O cflibs ainda nao foi instalado. Rode primeiro "instalar.bat".
  pause
  exit /b 1
)
echo Abrindo a interface do cflibs no navegador...
echo (para encerrar, feche esta janela)
echo.
if "%~1"=="" (
  ".venv\Scripts\python.exe" -m cflibs interface
) else (
  ".venv\Scripts\python.exe" -m cflibs interface "%~1"
)
if errorlevel 1 (
  echo.
  echo [ERRO] A interface nao abriu. Se apareceu "No module named streamlit",
  echo rode "atualizar.bat" e depois "instalar.bat" de novo.
  pause
)
