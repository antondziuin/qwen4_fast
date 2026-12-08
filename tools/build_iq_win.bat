@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_SDK=C:\Users\Anton\.cache\cuda128_sdk"
set "PATH=%CUDA_SDK%\bin;%PATH%"
cd /d "e:\research\NEXT_LLM\qwen4_fast"
"%CUDA_SDK%\bin\nvcc.exe" -O3 -std=c++17 --use_fast_math ^
  -gencode arch=compute_120a,code=sm_120a ^
  -I"%CUDA_SDK%\include" -L"%CUDA_SDK%\lib\x64" ^
  csrc\engine_iq.cu -lcublas -o qwen4_fast_iq.exe
exit /b %ERRORLEVEL%
