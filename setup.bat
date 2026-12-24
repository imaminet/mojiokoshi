@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==================================================
echo   mojiokoshi 初回セットアップ
echo ==================================================
echo.

set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=py -3.12"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1
        if %errorlevel%==0 set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    echo [エラー] Python 3.12 以上が見つかりませんでした。
    echo.
    echo 先に公式サイトから Python 3.12 以上をインストールしてください：
    echo   https://www.python.org/downloads/windows/
    echo ※ インストール画面の下にある「Add python.exe to PATH」にチェックを入れてください。
    echo.
    pause
    exit /b 1
)

echo 使用する Python: %PY_CMD%
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 仮想環境 ^(.venv^) を作成しています...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [エラー] 仮想環境の作成に失敗しました。
        pause
        exit /b 1
    )
) else (
    echo [1/2] 既存の仮想環境 ^(.venv^) を使用します。
)

echo.
echo [2/2] 必要なパッケージをインストールしています（初回は数分かかります）...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [エラー] pip の更新に失敗しました。ネットワーク接続を確認してください。
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 (
    echo [エラー] パッケージのインストールに失敗しました。
    pause
    exit /b 1
)

echo.
echo ==================================================
echo   セットアップが完了しました！
echo   次は start.bat をダブルクリックして起動してください。
echo ==================================================
echo.
pause
exit /b 0
