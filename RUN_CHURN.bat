@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto end
python train.py || goto end
python -m streamlit run app.py
:end
pause
