@echo off
chcp 65001 >nul
title cflibs - instalacao
cd /d "%~dp0\.."
echo ============================================
echo   cflibs - instalacao (so precisa uma vez)
echo ============================================
echo.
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
echo Pronto. Para analisar, arraste o .rar (ou a pasta com os .esf) sobre
echo "rodar_triagem.bat", ou de dois cliques nele.
pause
