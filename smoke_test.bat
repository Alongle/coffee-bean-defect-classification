@echo off
REM ==========================================================================
REM  Chay thu TOAN BO pipeline tren anh TONG HOP (khong dung cho bao cao).
REM  Output ghi vao smoke_log.txt. Chay sau setup.bat.
REM ==========================================================================
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set VPY=%~dp0.venv\Scripts\python.exe
set LOG=%~dp0smoke_log.txt
if not exist "%VPY%" ( echo Chua co .venv - chay setup.bat truoc. & pause & exit /b 1 )
echo ==== smoke %date% %time% ==== > "%LOG%"

call :step "0 Sinh anh tong hop"        scripts\00_make_synthetic.py images --n 60 || goto :fail
call :step "1 Tach hat"                 scripts\01_segment.py --overlay || goto :fail
call :step "2 Tao task Label Studio"    scripts\02_labelstudio_export.py || goto :fail
call :step "0b Nhan gia lap"            scripts\00_make_synthetic.py ls-export || goto :fail
call :step "3 Doc nhan"                 scripts\03_labelstudio_import.py --export data\synthetic_gt\ls_export.json || goto :fail
call :step "4 Chia tap"                 scripts\04_split.py || goto :fail
call :step "5 Baseline SVM"             scripts\05_baseline_svm.py || goto :fail
call :step "6 Train CNN (3 epoch)"      scripts\06_train_cnn.py --epochs 3 || goto :fail
call :step "8 Danh gia SVM + CNN"       scripts\08_evaluate.py --methods svm cnn || goto :fail

echo.
echo ==== XONG. Ket qua trong thu muc reports\ ====
echo ==== OK ==== >> "%LOG%"
pause
exit /b 0

:step
echo [%~1] ...
echo. >> "%LOG%"
echo ===== [%~1] ===== >> "%LOG%"
set NAME=%~1
shift
"%VPY%" %1 %2 %3 %4 %5 %6 >> "%LOG%" 2>&1
exit /b %errorlevel%

:fail
echo.
echo [LOI] Buoc tren bi loi - xem smoke_log.txt
echo ==== FAILED ==== >> "%LOG%"
pause
exit /b 1
