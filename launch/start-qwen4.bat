@echo off
setlocal
rem ============================================================================
rem start-qwen4.bat -- launcher for the Qwen4-35B-A3B engine in this repo.
rem
rem   exe   : ..\bin\ninfer.exe
rem           Windows x64, MSVC 19.38, CUDA 13.3, sm_120a.
rem           SHA-256 428e3999ed86b6e2f681f86be42a40b858348b5232f7adca3a465e92a49b2bd4
rem   model : ..\models\qwen4_35b_a3b.ninfer   (NOT shipped with this repo)
rem           Download the upstream NInfer v3 artifact from
rem             https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer
rem           and place it there, or set NINFER_MODEL=<path>.
rem
rem A Qwen4 boot needs ~46 GB of private commit (device allocations ~26.4 GiB +
rem the 10.7 GiB PLE table in Host RAM + a 2 GiB pinned host cache), one engine
rem per GPU, and enough free VRAM to leave the desktop alive. Starting short of
rem that produces a 6-25x slow state that looks exactly like a regression, so the
rem gate below refuses instead. This script never kills anything.
rem
rem Engine output stays in this console window. To keep a copy, set
rem NINFER_EXTRA=--request-log-jsonl logs\qwen4-requests.jsonl (per-request JSONL)
rem or redirect the window yourself.
rem ============================================================================
set "ROOT=%~dp0.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"

set "NINFER_EXE=%ROOT%\bin\ninfer.exe"
if not defined NINFER_MODEL set "NINFER_MODEL=%ROOT%\models\qwen4_35b_a3b.ninfer"
if not defined NINFER_PORT set "NINFER_PORT=8080"
rem Auth is off in this build, so keep the listener on loopback unless told otherwise.
if not defined NINFER_HOST set "NINFER_HOST=127.0.0.1"
if not defined NINFER_EXTRA set "NINFER_EXTRA="
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"

if not exist "%NINFER_EXE%" (
  echo Missing engine: "%NINFER_EXE%"
  pause
  exit /b 3
)
if not exist "%NINFER_MODEL%" (
  echo Missing artifact: "%NINFER_MODEL%"
  echo Download qwen4_35b_a3b.ninfer from https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer
  pause
  exit /b 3
)

rem --- device-memory budget ------------------------------------------------------
rem --context-capacity auto fills the device budget to the brim, so cap it by what
rem is actually free: gpu_free - 2048 MiB left for the desktop. NINFER_VRAM_BUDGET_MIB
rem is read by the engine; anything below 24 GiB means the VRAM read failed.
set "VRAM_TMP=%ROOT%\logs\vram-free.tmp"
set "GPU_FREE=0"
nvidia-smi --query-gpu=memory.free --format=csv,nounits > "%VRAM_TMP%" 2>nul
rem --format=csv prints a header row, which is why the header is skipped here.
for /f "usebackq skip=1 tokens=1 delims=" %%i in ("%VRAM_TMP%") do set "GPU_FREE=%%i"
del "%VRAM_TMP%" 2>nul
set "FREE_MIB=0"
set /a "FREE_MIB=GPU_FREE-2048" 2>nul
if %FREE_MIB% GTR 30924 set "FREE_MIB=30924"
if %FREE_MIB% LSS 0 set "FREE_MIB=0"
set "GPU_MIN=26624"
set "CAP_MIN=24576"
if not defined NINFER_VRAM_BUDGET_MIB set "NINFER_VRAM_BUDGET_MIB=%FREE_MIB%"
if "%NINFER_VRAM_BUDGET_MIB%"=="" set "NINFER_VRAM_BUDGET_MIB=0"
if %NINFER_VRAM_BUDGET_MIB% LSS %CAP_MIN% (
  echo Not starting: the device budget would be %NINFER_VRAM_BUDGET_MIB% MiB, below the %CAP_MIN% MiB floor.
  echo nvidia-smi read gpu_free as %GPU_FREE% MiB -- free VRAM or fix the driver, then run this again.
  pause
  exit /b 1
)
echo [%time%] device budget cap = %NINFER_VRAM_BUDGET_MIB% MiB ^(gpu_free %GPU_FREE% - 2048 for the desktop^)

rem --- environment gate ----------------------------------------------------------
rem commit_free >= 46 GB (decimal), phys_free >= 28 GB, gpu_free >= 26624 MiB,
rem and no other ninfer* process. Below phys_free 45 GB is only a warning.
set "PHYS_MIN=28"
set "PHYS_IDEAL=45"
echo [%time%] environment gate: commit_free ^>= 46 GB, phys_free ^>= %PHYS_MIN% GB (ideal %PHYS_IDEAL%), gpu_free ^>= %GPU_MIN% MiB, no other ninfer process
powershell -NoProfile -Command "$o=Get-CimInstance Win32_OperatingSystem; $c=$o.FreeVirtualMemory/1MB; $p=$o.FreePhysicalMemory/1MB; $n=@(Get-Process ninfer* -ErrorAction SilentlyContinue).Count; $g=[int]((nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1); if ($c -lt 46 -or $p -lt %PHYS_MIN% -or $g -lt %GPU_MIN% -or $n -gt 0) { 'GATE-FAIL commit_free={0:N1}GB phys_free={1:N1}GB gpu_free={2}MiB ninfer_procs={3}' -f $c,$p,$g,$n; exit 1 } elseif ($p -lt %PHYS_IDEAL%) { 'GATE-OK  commit_free={0:N1}GB phys_free={1:N1}GB gpu_free={2}MiB  NOTE: busy desktop, not a short machine. Check the boot line "startup free" is ^>= 1 GiB.' -f $c,$p,$g } else { 'GATE-OK  commit_free={0:N1}GB phys_free={1:N1}GB gpu_free={2}MiB' -f $c,$p,$g }"
if errorlevel 1 (
  echo Not starting. Free the commit headroom ^(stop the other engine, do not just minimise it^) or raise the pagefile, then run this again.
  pause
  exit /b 1
)

rem --- boot (3 attempts; startup failures race against commit reclaim) -----------
title NInfer Qwen4-35B-A3B DFlash2 K7 ctx262144 - port %NINFER_PORT%
set "NINFER_ATTEMPT=0"
:bootloop
set /a "NINFER_ATTEMPT+=1"
echo [%time%] serving %NINFER_MODEL% on http://%NINFER_HOST%:%NINFER_PORT% (attempt %NINFER_ATTEMPT% of 3)
"%NINFER_EXE%" serve "%NINFER_MODEL%" ^
  --max-context 262144 ^
  --kv-dtype fp8 ^
  --prefill-chunk 4096 ^
  --context-capacity auto ^
  --memory-headroom 1GiB ^
  --spec dflash2 --draft-tokens 7 --proposal-head full ^
  --spec-length-policy adaptive ^
  --max-concurrency 4 ^
  --ple-placement auto ^
  --host-cache-capacity 2GiB ^
  --preserve-thinking ^
  --cors ^
  --host %NINFER_HOST% --port %NINFER_PORT% %NINFER_EXTRA%
set "NINFER_EXIT=%ERRORLEVEL%"
if "%NINFER_EXIT%"=="0" goto booted_ok
if %NINFER_ATTEMPT% GEQ 3 goto booted_gaveup
echo.
echo Engine exited with %NINFER_EXIT% on attempt %NINFER_ATTEMPT%. Retrying in 30 s.
echo This retry covers startup races against the node: pinned-host allocation, or
echo "Device budget cannot hold the calibrated runtime" while the previous engine's
echo commit is still being reclaimed. Reclaim takes tens of seconds.
echo This script never kills anything; if another engine is resident, stop it yourself.
ping -n 31 127.0.0.1 >nul
goto bootloop
:booted_gaveup
echo.
echo Engine failed to start on all %NINFER_ATTEMPT% attempts with exit code %NINFER_EXIT%.
:booted_ok
echo.
echo NInfer Qwen4 stopped with exit code %NINFER_EXIT%.
if errorlevel 1 pause
exit /b %NINFER_EXIT%
