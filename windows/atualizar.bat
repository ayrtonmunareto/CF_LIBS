@echo off
chcp 65001 >nul
title cflibs - atualizar
setlocal
rem Baixa a versao mais nova do GitHub para %USERPROFILE%\CF_LIBS,
rem mantendo o ambiente (.venv) e a pasta resultados.
rem Ramo do GitHub: "main" (versao aprovada). Para testar um PR antes de
rem aprovar, rode no terminal:  atualizar.bat nome-do-ramo
set "RAMO=main"
if not "%~1"=="" set "RAMO=%~1"
set "PROJ=%USERPROFILE%\CF_LIBS"
set "ZIP=%TEMP%\cf_libs.zip"
set "TMPD=%TEMP%\cf_libs_zip"
echo Baixando a versao mais nova (%RAMO%) ...
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/ayrtonmunareto/CF_LIBS/archive/refs/heads/%RAMO%.zip' -OutFile '%ZIP%'"
if errorlevel 1 ( echo [ERRO] Falha no download. Verifique a internet. & pause & exit /b 1 )
if exist "%TMPD%" rmdir /s /q "%TMPD%"
powershell -NoProfile -Command "Expand-Archive -Force '%ZIP%' '%TMPD%'"
for /d %%D in ("%TMPD%\*") do robocopy "%%D" "%PROJ%" /E /NFL /NDL /NJH /NJS /XD .venv resultados >nul
rmdir /s /q "%TMPD%" 2>nul
del "%ZIP%" 2>nul
if not exist "%PROJ%\pyproject.toml" ( echo [ERRO] Atualizacao incompleta. & pause & exit /b 1 )
cd /d "%PROJ%"
if not exist ".venv\Scripts\python.exe" (
  echo Ambiente nao encontrado: rode "instalar.bat".
  pause
  exit /b 1
)
echo Atualizando dependencias ...
".venv\Scripts\python.exe" -m pip install -q -e ".[sim,dev]"
echo Rodando os testes ...
".venv\Scripts\python.exe" -m pytest -q
echo.
echo Atualizado em %PROJ%
pause
