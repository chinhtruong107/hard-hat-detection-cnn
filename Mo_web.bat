@echo off
chcp 65001 >nul
title Nhan biet mu bao ho - dong cua so nay de tat
cd /d "%~dp0"
".venv\Scripts\python.exe" web.py
pause
