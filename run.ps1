
$env:PYTHONUTF8 = 1
$env:PYTHONIOENCODING = "utf-8"
& "$PSScriptRoot\venv\Scripts\streamlit.exe" run "$PSScriptRoot\app.py"
