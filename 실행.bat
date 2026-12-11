@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo DEM 1차 검수 보조 (실전용) 를 시작합니다. 이 창은 닫지 마세요.
python app.py
pause
