@echo off
REM ==========================================================================
REM  Chay thu TOAN BO pipeline tren du lieu TONG HOP (khong dung cho bao cao).
REM  Dung configs\smoke.yaml: moi thu ghi vao thu muc smoke\, khong dung den
REM  du lieu that trong data\. Output ghi vao smoke_log.txt.
REM ==========================================================================
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set VPY=%~dp0.venv\Scripts\python.exe
set LOG=%~dp0smoke_log.txt
set CFG=--config configs\smoke.yaml
if not exist "%VPY%" ( echo Chua co .venv - chay setup.bat truoc. & pause & exit /b 1 )
if exist smoke rmdir /s /q smoke
echo ==== smoke %date% %time% ==== > "%LOG%"

call :step "0 Sinh du lieu gia lap"   scripts\00_make_synthetic.py %CFG% public --per-class 25 || goto :fail
call :step "1 Nhap du lieu + DIP"     scripts\01_import_public.py %CFG% || goto :fail
call :step "2 Chia tap"               scripts\02_split.py %CFG% || goto :fail
call :step "3 Ghep khay"              scripts\03_make_trays.py %CFG% || goto :fail
call :step "4 Cat hat tu khay"        scripts\04_tray_crops.py %CFG% || goto :fail
call :step "5 Baseline SVM"           scripts\05_baseline_svm.py %CFG% || goto :fail
call :step "6 Train CNN (3 epoch)"    scripts\06_train_cnn.py %CFG% --epochs 3 || goto :fail
call :step "7a YOLO chuan bi"         scripts\07_baseline_yolo.py %CFG% prepare || goto :fail
call :step "7b YOLO train (2 epoch)"  scripts\07_baseline_yolo.py %CFG% train --epochs 2 || goto :fail
call :step "8 Danh gia 3 phuong an"   scripts\08_evaluate.py %CFG% --methods svm cnn yolo || goto :fail

echo.
echo ==== XONG. Ket qua trong smoke\reports\ ====
echo ==== OK ==== >> "%LOG%"
pause
exit /b 0

:step
echo [%~1] ...
echo. >> "%LOG%"
echo ===== [%~1] ===== >> "%LOG%"
shift
"%VPY%" %1 %2 %3 %4 %5 %6 %7 %8 %9 >> "%LOG%" 2>&1
exit /b %errorlevel%

:fail
echo.
echo [LOI] Buoc tren bi loi - xem smoke_log.txt
echo ==== FAILED ==== >> "%LOG%"
pause
exit /b 1
