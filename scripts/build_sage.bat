@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_HOME=C:\Users\22509\Desktop\rocm\cuda13_home\nvidia\cu13
set PATH=C:\Users\22509\Desktop\rocm\cuda13_home\nvidia\cu13\bin;%PATH%
set TORCH_CUDA_ARCH_LIST=7.5
set DISTUTILS_USE_SDK=1
cd /d C:\Users\22509\Desktop\rocm\turing_sage
D:\ComfyUI\venv\Scripts\python.exe setup.py build_ext --inplace
echo BUILD_EXIT=%ERRORLEVEL%
