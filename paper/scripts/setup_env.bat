@echo off
REM Setup virtual environment for Neural UV Reparameterization

echo Creating virtual environment...
python -m venv .venv

echo Activating virtual environment...
call .venv\Scripts\activate

echo Upgrading pip...
pip install --upgrade pip

echo Installing dependencies...
pip install -r requirements.txt

echo Downloading test meshes...
python scripts\download_meshes.py

echo.
echo Setup complete! Activate with:
echo   .venv\Scripts\activate
echo.
echo Run on a mesh:
echo   python run.py mesh.path=data/meshes/spot.obj
