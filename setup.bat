@echo off
REM ==========================================================================
REM  Cai dat moi truong cho du an (Windows). Chay 1 lan: setup.bat
REM  Toan bo output ghi vao setup_log.txt de kiem tra khi co loi.
REM ==========================================================================
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set LOG=%~dp0setup_log.txt
echo ==== setup %date% %time% ==== > "%LOG%"

REM ---- 1. Tim Python >= 3.10 ----
set PY=
python -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1 && set PY=python
if not defined PY (
  py -3 -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1 && set PY=py -3
)
if not defined PY (
  echo [LOI] Khong tim thay Python 3.10 tro len.
  echo [LOI] Khong tim thay Python 3.10+ >> "%LOG%"
  python --version >> "%LOG%" 2>&1
  py --version >> "%LOG%" 2>&1
  echo Cai Python 3.11 tu https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) roi chay lai.
  pause
  exit /b 1
)
echo [1/5] Python: & %PY% --version
%PY% --version >> "%LOG%" 2>&1

REM ---- 2. Tao moi truong ao .venv ----
if not exist ".venv\Scripts\python.exe" (
  echo [2/5] Tao moi truong .venv ...
  %PY% -m venv .venv >> "%LOG%" 2>&1 || goto :fail
) else (
  echo [2/5] Da co .venv
)
set VPY=%~dp0.venv\Scripts\python.exe

REM ---- 3. Cap nhat pip ----
echo [3/5] Cap nhat pip ...
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1 || goto :fail

REM ---- 4. PyTorch (ban CPU) va thu vien ----
echo [4/5] Cai PyTorch ban CPU (vai phut, khoang 200 MB) ...
"%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu >> "%LOG%" 2>&1 || goto :fail
echo [4/5] Cai thu vien trong requirements.txt ...
"%VPY%" -m pip install -r requirements.txt >> "%LOG%" 2>&1 || goto :fail

REM ---- 5. Kiem thu ----
echo [5/5] Chay kiem thu ...
"%VPY%" -c "import torch, torchvision, cv2, sklearn; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| opencv', cv2.__version__)" >> "%LOG%" 2>&1 || goto :fail
"%VPY%" -m pytest -q >> "%LOG%" 2>&1 || goto :fail

echo.
echo ==== XONG. Moi truong .venv da san sang. ====
echo ==== OK ==== >> "%LOG%"
pause
exit /b 0

:fail
echo.
echo [LOI] Co loi - xem chi tiet trong setup_log.txt
echo ==== FAILED ==== >> "%LOG%"
pause
exit /b 1
