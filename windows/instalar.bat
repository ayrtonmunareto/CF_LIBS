@echo off
chcp 65001 >nul
title cflibs - instalacao
setlocal
rem Ramo do GitHub a baixar se o projeto nao estiver ao lado deste arquivo
rem Ramo do GitHub: "main" (versao aprovada). Para testar um PR antes de
rem aprovar, rode no terminal:  instalar.bat nome-do-ramo
set "RAMO=main"
if not "%~1"=="" set "RAMO=%~1"
echo ============================================
echo   cflibs - instalacao (so precisa uma vez)
echo ============================================
echo.
rem --- localiza o projeto (pasta com pyproject.toml) ---
set "PROJ="
if exist "%~dp0pyproject.toml" set "PROJ=%~dp0"
if not defined PROJ if exist "%~dp0..\pyproject.toml" set "PROJ=%~dp0.."
if not defined PROJ if exist "%USERPROFILE%\CF_LIBS\pyproject.toml" set "PROJ=%USERPROFILE%\CF_LIBS"
if not defined PROJ goto baixar
goto instalar

:baixar
echo Nao encontrei o projeto ao lado deste arquivo.
echo Vou baixar o CF_LIBS do GitHub para %USERPROFILE%\CF_LIBS ...
set "ZIP=%TEMP%\cf_libs.zip"
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/ayrtonmunareto/CF_LIBS/archive/refs/heads/%RAMO%.zip' -OutFile '%ZIP%'"
if errorlevel 1 ( echo [ERRO] Falha no download. Verifique a internet. & pause & exit /b 1 )
powershell -NoProfile -Command "Expand-Archive -Force '%ZIP%' '%TEMP%\cf_libs_zip'"
for /d %%D in ("%TEMP%\cf_libs_zip\*") do (
  if exist "%USERPROFILE%\CF_LIBS" rmdir /s /q "%USERPROFILE%\CF_LIBS"
  move "%%D" "%USERPROFILE%\CF_LIBS" >nul
)
rmdir /s /q "%TEMP%\cf_libs_zip" 2>nul
del "%ZIP%" 2>nul
set "PROJ=%USERPROFILE%\CF_LIBS"
if not exist "%PROJ%\pyproject.toml" ( echo [ERRO] Download incompleto. & pause & exit /b 1 )

:instalar
cd /d "%PROJ%"
echo Projeto em: %CD%
where python >nul 2>nul
if errorlevel 1 (
  echo [ERRO] Python nao encontrado.
  echo Instale o Python 3.10 ou mais novo em https://www.python.org/downloads/
  echo e marque "Add python.exe to PATH" na primeira tela do instalador.
  echo Depois rode este arquivo de novo.
  pause
  exit /b 1
)
python --version
if not exist ".venv\Scripts\python.exe" (
  echo Criando o ambiente virtual em .venv ...
  python -m venv .venv
  if errorlevel 1 ( echo [ERRO] Falha ao criar o ambiente. & pause & exit /b 1 )
)
echo Instalando o cflibs e as dependencias (pode levar alguns minutos) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -e ".[sim,dev]"
if errorlevel 1 ( echo [ERRO] Falha na instalacao. & pause & exit /b 1 )
echo.
echo Rodando os testes ...
".venv\Scripts\python.exe" -m pytest -q
echo.
echo Pronto. O projeto esta em %CD%
echo Para usar a interface grafica, de dois cliques em "abrir_interface.bat".
echo Para a triagem sem interface, arraste o .rar (ou a pasta com os .esf) sobre
echo "rodar_triagem.bat" (pode ficar em qualquer pasta), ou de dois cliques nele.
pause
