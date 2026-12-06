@echo off
REM 用法: run.bat game.mp4            -> 自动出候选+集锦
REM       run.bat game.mp4 --review   -> 只出候选表
setlocal
cd /d "%~dp0\.."
".venv\Scripts\python.exe" "prototype\auto_highlight.py" --input %*
