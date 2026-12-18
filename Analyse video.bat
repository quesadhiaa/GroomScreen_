@echo off
REM ===========================================================================
REM  Drag a video file onto this icon in Explorer to run the pipeline on it.
REM
REM  The window STAYS OPEN when it finishes, pass or fail. A .bat launched from
REM  Explorer gets its own console, and that console closes the instant the
REM  script ends - so without the pause at the bottom an error message would
REM  appear and vanish faster than anyone can read it, and the pipeline would
REM  look like it "did nothing".
REM
REM  The exit code is NOT swallowed. If run_pipeline.py fails, this reports the
REM  code and exits with it, so calling this from another script still works.
REM ===========================================================================
setlocal

set "PYEXE=C:\Users\labuser\miniconda3\envs\dlc\python.exe"
set "HERE=%~dp0"
set "RUNNER=%HERE%run_pipeline.py"
set "CONFIG=%HERE%lab_config.yaml"

echo.
echo  Social grooming pipeline
echo  ========================
echo.

REM --- validate the drop BEFORE launching anything -------------------------
if "%~1"=="" (
    echo  Nothing was dropped on this launcher.
    echo.
    echo  Drag a video file onto "Analyse video.bat" in Explorer,
    echo  or run it from a terminal as:
    echo      "Analyse video.bat" "C:\path\to\video.mp4"
    goto :fail_noexit
)

if not exist "%~1" (
    echo  That path does not exist:
    echo      %~1
    goto :fail_noexit
)

REM  %~a1 gives the file attributes; the first character is "d" for a directory.
REM  Checked because dropping a FOLDER on a .bat is an easy mistake, and passing
REM  one to --video would fail much further in with a stranger message.
for %%I in ("%~1") do set "ATTR=%%~aI"
if "%ATTR:~0,1%"=="d" (
    echo  That is a folder, not a file:
    echo      %~1
    echo  Drop a single video file.
    goto :fail_noexit
)

if not exist "%PYEXE%" (
    echo  Python environment not found:
    echo      %PYEXE%
    echo  The pipeline runs in the "dlc" conda environment.
    goto :fail_noexit
)
if not exist "%RUNNER%" (
    echo  run_pipeline.py not found next to this launcher:
    echo      %RUNNER%
    echo  Keep this .bat in the dhiaa_dlc folder.
    goto :fail_noexit
)

echo  Video : %~nx1
echo  Folder: %~dp1
echo.
echo  This takes roughly 5 to 8 minutes for a 15-minute video when the pose
echo  already exists, and considerably longer when DeepLabCut has to run.
echo  Progress appears below. Leave the window open.
echo.
echo  ---------------------------------------------------------------------

"%PYEXE%" "%RUNNER%" --video "%~1" --config "%CONFIG%"
set "RC=%ERRORLEVEL%"

echo  ---------------------------------------------------------------------
echo.
if "%RC%"=="0" (
    echo  FINISHED - exit code 0.
    echo.
    echo  Outputs are in:
    echo      %HERE%pipeline_out\      bout table, pose JSON, diagnostics
    echo      %HERE%review\            one folder per video for the reviewer
    echo.
    echo  If the run printed REVIEW_REQUIRED above, it still completed - that
    echo  is a flag on the result, not a failure. The reasons are listed with
    echo  it and are also in the diagnostics JSON.
) else (
    echo  FAILED - exit code %RC%.
    echo.
    echo  The reason is printed above, usually on a line beginning FATAL.
    echo  Nothing downstream was written. The most common causes are a video
    echo  the preflight refuses - wrong resolution or frame rate - and a
    echo  missing upstream artifact that the message will name.
)
echo.
pause
exit /b %RC%

:fail_noexit
echo.
pause
exit /b 2
