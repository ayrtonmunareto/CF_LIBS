@echo off
chcp 65001 >nul
title cflibs - triagem automatica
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
set "ENTRADA=%~1"
if "%ENTRADA%"=="" (
  echo Arraste o arquivo .rar ^(ou a pasta com os .esf^) para esta janela
  echo e aperte Enter:
  set /p "ENTRADA="
)
set "ENTRADA=%ENTRADA:"=%"
if not exist "%ENTRADA%" (
  echo [ERRO] Nao encontrei: %ENTRADA%
  pause
  exit /b 1
)
echo.
echo Elementos a testar, separados por espaco (ex.: Cu Fe Ca Na).
echo Deixe em branco e aperte Enter para testar a lista padrao (21 elementos):
set "ELEM="
set /p "ELEM="
for %%F in ("%ENTRADA%") do set "NOME=%%~nF"
set "SAIDA=%CD%\resultados\%NOME%"
echo.
if "%ELEM%"=="" (
  ".venv\Scripts\python.exe" -m cflibs triagem "%ENTRADA%" -o "%SAIDA%"
) else (
  ".venv\Scripts\python.exe" -m cflibs triagem "%ENTRADA%" -c %ELEM% -o "%SAIDA%"
)
if errorlevel 1 ( echo [ERRO] A analise falhou; veja a mensagem acima. & pause & exit /b 1 )
echo.
echo Gerando graficos HTML do elemento mais provavel ...
".venv\Scripts\python.exe" -c "import pandas as pd,subprocess,sys; r=pd.read_csv(r'%SAIDA%\resumo_kdet.csv'); el=r.loc[r.presente,'Elemento'].tolist()[:1]; sys.exit(subprocess.call([sys.executable,'-m','cflibs','analisar',r'%ENTRADA%','-e',*el,'--html','-o',r'%SAIDA%']) if el else 0)"
echo.
echo Resultados em: %SAIDA%
start "" "%SAIDA%"
pause
