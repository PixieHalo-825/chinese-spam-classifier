@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\python.exe
    echo 请先在项目根目录创建虚拟环境并安装依赖：
    echo   python -m venv --system-site-packages .venv
    echo   .\.venv\Scripts\pip.exe install -r requirements.txt
    pause
    exit /b 1
)

if not exist "outputs\spam-bert-finetuned\best_model\config.json" (
    echo [提示] 未检测到已微调模型，正在执行首次训练（bert-base-chinese）...
    ".venv\Scripts\python.exe" main.py train --epochs 3 --batch-size 8
    if errorlevel 1 (
        echo [错误] 首次训练失败，请检查上方日志。
        pause
        exit /b 1
    )
)

echo.
echo ========================================================
echo   中文垃圾邮件智能分类系统已启动
echo   可视化网页界面: http://127.0.0.1:8000
echo   API 调试文档  : http://127.0.0.1:8000/docs
echo   关闭本窗口或按 Ctrl+C 即可停止服务
echo ========================================================
echo.

".venv\Scripts\python.exe" main.py serve --model-dir outputs\spam-bert-finetuned\best_model --host 127.0.0.1 --port 8000 --open-browser

pause
