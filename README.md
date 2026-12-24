# mojiokoshi (v0.2)

会議の録音・動画・音声メモを、**手元のPCだけ（完全ローカル推論）**で文字起こし・波形シーク確認・編集できるワークスペースアプリです。
NVIDIA製GPU（CUDA）がない一般的なWindowsノートPCでも、**内蔵GPU（Vulkan）やCPU最適化エンジン**を使って高速に動作します。

> **動作環境**: Windows 10 / 11 PC と Python 3.12 以上が必要です（スマホ・iPad 単体では動作しません。スマホや iPad からは自宅PCと連携して使います）。

## かんたん3ステップ（コマンド操作なし・はじめての方向け）

Git やターミナル操作に慣れていない方は、以下の手順だけで始められます。

1. **ダウンロード＆解凍**
   - このページ右上の緑色 **`<> Code`** ボタン → **`Download ZIP`** をクリックして解凍します。
   - PC に Python 3.12 以上が入っていない場合は、先に [Python 公式サイト](https://www.python.org/downloads/windows/) からインストールしてください（インストール画面下の **「Add python.exe to PATH」** にチェックを入れます）。
2. **初回セットアップ**
   - 解凍したフォルダ内の **`setup.bat`** をダブルクリックします（初回のみ数分かかります）。
3. **起動して使う**
   - **`start.bat`** をダブルクリックすると、ブラウザで `http://127.0.0.1:8000` が自動で開きます。
   - **まずはそのまま試す場合**: 右パネルのモデル選択で **`faster-whisper large-v3-turbo`**（または軽量な **`small`**）を選ぶと、追加ツールの導入なしでそのまま文字起こしできます（初回のみモデルを自動ダウンロード）。
   - さらに高速な Vulkan GPU エンジン（`speech.cpp` / `whisper.cpp`）を使う場合は、下の「詳細設定」から各バイナリを配置してください。

## 主な特徴

- **音声・テキストの外部送信ゼロ**: 文字起こしはすべてローカルPC上で完結します（未取得モデルを選択した初回のみ Hugging Face からモデル重みをダウンロードします。完全オフライン環境では `HF_HUB_OFFLINE=1` で外部通信を完全に遮断できます）。
- **スマート音声保存（WAV残存ゼロ・容量最小化）**:
  - ブラウザでの新規録音（マイク／PC内部音）や非圧縮 `.wav`・動画ファイル（`.mp4` / `.mkv` / `.mov` 等）は **Opus 32kbps モノラル（約14MB/時間）** に自動圧縮して軽量保存します。
  - 既存の軽量圧縮音声（`.aac` / `.m4a` / `.mp3` / `.ogg` / `.opus`）は再エンコードせず、音質劣化ゼロ・待ち時間ゼロでそのまま保存します。
- **6エンジン・16モデル統合（Vulkan GPU / CPU 切替対応）**:
  - 精度最優先の `cohere-transcribe-2.0`、実時間比約40倍速の `haas-ja-v1.5`、用語ヒント注入に強い `whisper-large-v3-turbo-vulkan` など16モデルを画面からワンクリックで切り替えられます。
- **実用ワークスペースUI（PC 3ペイン ＆ スマホPWA対応）**:
  - **ファイル一覧＆全文横断検索**: SQLite等のDB不要（`output/<日時_名前>/meta.json` のフォルダ走査型）。
  - **波形クリックシーク＆インライン編集**: 気になる行のタイムスタンプを押してその秒数から即再生（1.0x / 1.5x / 2.0x）。テキストを直すと `.txt` / `.srt` / Obsidian用 `.md` が自動更新されます。
  - **2モデル照合ハイライト**: 保存済み音声を別モデルでもう一度かけ、**数値（`3.2%` vs `32%` 等）や英字略語が異なる行だけ**を自動ハイライトして1クリックで採用・修正できます。
  - **`watch_inbox/` 自動監視**: ボイスレコーダー等のファイルをフォルダに置くだけで自動文字起こしします。
  - **スマホ連携（10MBチャンク送信・PWA）**: Cloudflare Tunnel 等の1リクエスト100MB制限を回避する10MB自動分割アップロードに対応しています。

## 対応フォーマットと出力構成

- **入力**: `.aac`, `.m4a`, `.mp3`, `.wav`, `.flac`, `.ogg`, `.opus`, `.wma`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`
- **出力（`output/<YYYYMMDD_HHMMSS_ファイル名>/`）**:
  - `audio.opus`（または無変換の `audio.m4a` / `audio.mp3` / `audio.aac` / `audio.webm`）
  - `transcript.txt`（プレーン本文）
  - `transcript.srt`（タイムスタンプ付き字幕）
  - `transcript.md`（Obsidian連携用 YAML frontmatter ＋ `- [MM:SS]` 箇条書き）
  - `meta.json`（モデル・処理秒数・波形ピーク・セグメント情報）

## 開発者向けセットアップ・詳細設定（Windows / Python 3.12+）

`uv` を使う場合や、追加モデル（Moonshine / chibi-asr）を含めて導入する場合は以下を実行します。

```powershell
python -m uv venv .venv
python -m uv pip install --python .venv\Scripts\python.exe -e .

# Moonshine / chibi-asr も使う場合（任意）
python -m uv pip install --python .venv\Scripts\python.exe -e ".[extra-models]"
```

各バックエンドの実行ファイル・モデル配置は環境変数で指定できます（未指定時は既定パスおよび `./models` を参照）：

| 環境変数 | 用途 |
| :--- | :--- |
| `MOJIOKOSHI_SPEECH_EXE` | `speech.cpp` (`speech.exe`) のパス |
| `MOJIOKOSHI_WHISPER_CPP_EXE` | Vulkan対応 `whisper-cli.exe` のパス |
| `MOJIOKOSHI_WHISPER_CPP_MODELS_DIR` | `whisper.cpp` 用 ggml モデルフォルダ |
| `MOJIOKOSHI_HAAS_ROOT` | Haas-ja ONNX 推論ルートフォルダ |
| `MOJIOKOSHI_MODEL_DIR` | `faster-whisper` モデル保存フォルダ |
| `MOJIOKOSHI_LOCAL_MODELS_DIR` | ローカル `models/` フォルダ（既定: `./models`） |
| `HF_HUB_OFFLINE` | `1` を設定すると Hugging Face への初回DL通信を無効化 |

## 使い方

### 1. Webワークスペースを起動する（推奨）

```powershell
.venv\Scripts\mojiokoshi-web.exe --open
```

ブラウザで `http://127.0.0.1:8000` が開きます。
画面収録や動作テストで普段のフォルダを見せたくない場合は、`--output-dir output_demo` のように保存先を切り替えて起動できます。

### 2. コマンドライン（CLI）から単発実行する

```powershell
# モデル一覧の表示
.venv\Scripts\mojiokoshi.exe --list-models

# 既定モデル（haas-ja-v1.5）で文字起こし
.venv\Scripts\mojiokoshi.exe path\to\sample.m4a

# モデル・デバイス・用語ヒントを指定して実行
.venv\Scripts\mojiokoshi.exe path\to\video.mp4 --model cohere-transcribe-2.0 --device gpu
```

### 3. 用語辞書（`output/dictionary.json`）

`output/dictionary.json` を置くと、Whisper系以外のモデル（`cohere-transcribe-2.0` や `haas-ja-v1.5` 等）でも推論後に表記ゆれや誤変換を一括置換できます（最初はコピーした短いテスト用音声ファイルで動作確認することをおすすめします）。

```json
{
  "stocks": {
    "ティーディーネット": "TDnet",
    "適時開始": "適時開示",
    "ピーイーアール": "PER",
    "ティーオービー": "TOB"
  }
}
```

## スマホ・iPad から外出先で使う場合の安全設定

外出先やスマホから自宅PCの `mojiokoshi` に繋ぐ場合は、**必ず認証・アクセス制限をかけて音声・文字起こしデータを保護してください**。

### 方法A：Tailscale を使う（独自ドメイン不要・無料・おすすめ）
PC とスマホに無料の **Tailscale** アプリを入れて同じアカウントでログインすれば、インターネット上に公開せずに自分専用の HTTPS URL で安全に接続できます（ブラウザ録音・PWA ホーム画面追加もそのまま動作します）。

1. Tailscale 管理画面（DNS設定）で **MagicDNS** と **HTTPS Certificates** を有効化
2. PC 側で一度だけ以下を実行し、表示された URL（例: `https://my-pc.tailxxxx.ts.net`）を控える：
   ```powershell
   tailscale serve --bg http://127.0.0.1:8000
   ```
3. 自宅PCで `mojiokoshi` を起動（Tailscale 内限定のため、トークンを付けるか `MOJIOKOSHI_ALLOW_TUNNEL_WITHOUT_TOKEN=1` を指定）：
   ```powershell
   $env:MOJIOKOSHI_ALLOWED_HOSTS = "my-pc.tailxxxx.ts.net"
   $env:MOJIOKOSHI_AUTH_TOKEN = "十分に長いランダムな秘密トークン"
   .venv\Scripts\mojiokoshi-web.exe --port 8000
   ```

### 方法B：Cloudflare Tunnel を使う（独自ドメインをお持ちの場合）
1. **Cloudflare Zero Trust Access を前段に設定する（強く推奨）**:
   認証をかけられない一時URL（`trycloudflare.com`）に実録データを入れたまま放置せず、独自ドメインの Tunnel に Cloudflare Access（GoogleログインやワンタイムPIN制限）を設定してください。
2. **アプリ側のトークン認証を有効にする**:
   Tunnel 経由でのアクセス時は `MOJIOKOSHI_AUTH_TOKEN` の設定を必須としています。

```powershell
$env:MOJIOKOSHI_AUTH_TOKEN = "十分に長いランダムな秘密トークン"
$env:MOJIOKOSHI_ALLOWED_HOSTS = "your-tunnel.example.com"
.venv\Scripts\mojiokoshi-web.exe --port 8000
```

## 対応モデルとライセンスの注意

本リポジトリには各音声認識モデルの重みファイル自体は同梱していません。モデルを利用する際は、各モデル配布元のライセンス条件に従ってください。

| バックエンド | 主な対応モデル | ライセンス・利用上の注意 |
| :--- | :--- | :--- |
| `speech.cpp` (Vulkan / CPU) | `cohere-transcribe-2.0`, `haas-ja-v1.5`, `haas-ja-v1.0`, `parakeet-tdt_ctc-0.6b-ja`, `kanaria-v1.0`, `reazonspeech-v2`, `qwen3-asr-1.7b` | `cohere-transcribe-2.0` / `haas-ja-v1.5` 等は Apache-2.0 等（各モデルカード参照） |
| `speech.cpp` (非商用枠) | `klab-asr-v1.0` | **CC BY-NC 4.0（非商用利用のみ）** |
| `whisper.cpp` (Vulkan / CPU) | `whisper-large-v3-turbo-vulkan` | MIT |
| `Haas-ja ONNX` (CPU) | `haas-ja-v1.5-onnx` | Apache-2.0 |
| `faster-whisper` (CPU int8) | `large-v3-turbo`, `large-v3`, `small` | MIT |
| `Moonshine Streaming` (CPU) | `moonshine-streaming-small-ja`, `moonshine-streaming-tiny-ja` | MIT |
| `chibi-asr` (CPU) | `chibi-asr` | Apache-2.0 |

## ライセンス

本アプリケーションのソースコードは [LICENSE](./LICENSE) の下で公開されています。
