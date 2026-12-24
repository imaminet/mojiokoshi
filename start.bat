@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\mojiokoshi-web.exe" (
    echo [案内] まだセットアップが完了していません。
    echo 先に setup.bat をダブルクリックしてセットアップを実行してください。
    echo.
    pause
    exit /b 1
)

echo mojiokoshi を起動しています...
echo ブラウザが開きます（終了するときはこのウィンドウを閉じてください）。
echo.
".venv\Scripts\mojiokoshi-web.exe" --open
if errorlevel 1 (
    echo.
    echo [エラー] mojiokoshi の起動に失敗しました。上のメッセージを確認してください。
    pause
    exit /b 1
)
