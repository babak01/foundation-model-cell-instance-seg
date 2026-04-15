@echo off
setlocal enabledelayedexpansion

cd /d %~dp0

REM ------------------------------------------------------------
REM 0) Preflight dataset check (before installing anything)
REM ------------------------------------------------------------
if not exist "BCCD\train\original" goto :DATA_MISSING
if not exist "BCCD\train\mask" goto :DATA_MISSING
if not exist "BCCD\test\original" goto :DATA_MISSING
if not exist "BCCD\test\mask" goto :DATA_MISSING
goto :RUN

:DATA_MISSING
echo.
echo ============================================================
echo [ERROR] BCCD dataset not found.
echo ============================================================
echo This submission intentionally does NOT include the Kaggle dataset.
echo Please download it and place it in this folder as:
echo.
echo   %cd%\BCCD\
echo     train\original\
echo     train\mask\
echo     test\original\
echo     test\mask\
echo.
echo Kaggle dataset:
echo   https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask/data
echo.
echo Quick fix:
echo   1) Download and unzip the dataset
echo   2) Rename/move the extracted folder to:  BCCD
echo   3) Confirm the four folders above exist
echo.
echo Then re-run:
echo   run.bat
echo ============================================================
echo.
pause
exit /b 2

:RUN
echo [1/5] Creating venv if missing...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)

echo [2/5] Activating venv...
call .venv\Scripts\activate

echo [3/5] Installing requirements...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [4/5] Ensuring eval-only notebook exists...
REM This writes/overwrites the notebook to the correct eval-only version
python make_eval_notebook.py

echo [5/5] Running notebook entry point (EVAL ONLY)...
set EVAL_ONLY=1
REM Optional: force regenerate COCO dt/gt using the .pt model (slower):
REM set REGEN_COCO=1
python run_notebook.py

echo.
echo Done. Check outputs\executed_notebook.ipynb and outputs\executed_report.html
pause
