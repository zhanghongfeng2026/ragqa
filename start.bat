@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==============================================
echo   RAGQA 文档问答机器人
echo ==============================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 第一次运行，创建虚拟环境...
    python -m venv .venv
    if errorlevel 1 (
        echo 创建虚拟环境失败，请确认已安装 Python 3.10 以上版本并加入 PATH。
        pause
        exit /b 1
    )
)

.venv\Scripts\python.exe -c "import flask, torch, transformers" >nul 2>nul
if errorlevel 1 (
    echo [2/3] 安装依赖，第一次会下载约 300MB，请耐心等待...
    .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
    if errorlevel 1 (
        echo 依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
)

if not exist "models\Qwen2.5-1.5B-Instruct\config.json" (
    echo [3/3] 下载本地模型，约 3GB，只需要下载一次...
    .venv\Scripts\python.exe scripts\download_models.py
)

echo.
echo 启动网页服务，浏览器会自动打开 http://127.0.0.1:8000
echo 关闭这个窗口即可停止服务。
echo.
.venv\Scripts\python.exe app.py
pause
