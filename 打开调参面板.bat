@echo off
chcp 65001 >nul
cd /d "%~dp0"
for %%E in ("%VIRTUAL_ENV%" "%CONDA_PREFIX%" "%~dp0.venv" "%~dp0.venv-koharu" "%~dp0.venv-lite") do (
    if not "%%~E"=="" if exist "%%~E\Scripts\manga-translator-cli.exe" (
        "%%~E\Scripts\manga-translator-cli.exe" config ui
        goto :done
    )
)
where manga-translator-cli >nul 2>&1
if errorlevel 1 (
    call conda run --no-capture-output -n manga-env manga-translator-cli config ui
) else (
    call manga-translator-cli config ui
)
:done
pause
