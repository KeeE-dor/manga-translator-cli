@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "CLI_EXE=D:\Anaconda\envs\manga-env\Scripts\manga-translator-cli.exe"
if exist "%CLI_EXE%" (
    "%CLI_EXE%" config ui
) else (
    manga-translator-cli config ui
)
pause
