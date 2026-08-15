@echo off
set CUDA_HOME=C:\Users\22509\Desktop\rocm\cuda13_home\nvidia\cu13
set PATH=C:\Users\22509\Desktop\rocm\cuda13_home\nvidia\cu13\bin;%PATH%
set TORCH_CUDA_ARCH_LIST=7.5
cd /d C:\Users\22509\Desktop\rocm\turing_sage
D:\ComfyUI\venv\Scripts\python.exe -m pip install . --no-build-isolation
echo PIP_EXIT=%ERRORLEVEL%
