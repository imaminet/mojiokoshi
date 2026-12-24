from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import av
import numpy as np

# モデル一覧: (キー, 画面表示名, バックエンド種別, バックエンド内モデル名)
# バックエンド種別: "speech" | "whisper_cpp" | "haas_onnx" | "whisper" | "moonshine" | "chibi"
MODEL_CATALOG: tuple[tuple[str, str, str, str], ...] = (
    ("haas-ja-v1.5", "Haas-ja v1.5（高精度・句読点あり・Vulkan GPU 0.68GB）", "speech", "haas-ja-v1.5"),
    ("whisper-large-v3-turbo-vulkan", "Whisper large-v3-turbo（多言語・Vulkan GPU 0.87GB）", "whisper_cpp", "ggml-large-v3-turbo-q8_0.bin"),
    ("cohere-transcribe-2.0", "Cohere Transcribe 2.0（略語に強い・Vulkan GPU 2.29GB）", "speech", "cohere-transcribe-2.0"),
    ("haas-ja-v1.5-onnx", "Haas-ja v1.5 ONNX（高精度・句読点あり・CPU 0.73GB）", "haas_onnx", "Haas-ja-v1.5-int8"),
    ("large-v3-turbo", "faster-whisper large-v3-turbo（多言語・用語指定対応・CPU）", "whisper", "large-v3-turbo"),
    ("large-v3", "faster-whisper large-v3（多言語・高精度・CPU）", "whisper", "large-v3"),
    ("small", "faster-whisper small（軽量・CPU 0.5GB）", "whisper", "small"),
    ("haas-ja-v1.0", "Haas-ja v1.0（句読点あり・Vulkan GPU 0.66GB）", "speech", "haas-ja-v1.0"),
    ("kanaria-v1.0", "Kanaria v1.0（高速・軽量・Vulkan GPU 0.28GB）", "speech", "kanaria-v1.0"),
    ("parakeet-tdt_ctc-0.6b-ja", "Parakeet ja（句読点あり・Vulkan GPU 0.66GB）", "speech", "parakeet-tdt_ctc-0.6b-ja"),
    ("qwen3-asr-1.7b", "Qwen3-ASR 1.7B（多言語・Vulkan GPU 2.18GB）", "speech", "qwen3-asr-1.7b"),
    ("reazonspeech-v2", "ReazonSpeech v2（句読点あり・Vulkan GPU 0.66GB）", "speech", "reazonspeech-v2"),
    ("klab-asr-v1.0", "KLab-ASR v1.0（句読点なし・非商用のみ・Vulkan GPU 0.65GB）", "speech", "klab-asr-v1.0"),
    ("moonshine-streaming-small-ja", "Moonshine Streaming Small ja（軽量・MIT・CPU 113M）", "moonshine", "moonshine-ai/moonshine-streaming-small-ja"),
    ("moonshine-streaming-tiny-ja", "Moonshine Streaming Tiny ja（超軽量・MIT・CPU 27M）", "moonshine", "moonshine-ai/moonshine-streaming-tiny-ja"),
    ("chibi-asr", "chibi-asr（超小型・Apache 2.0・CPU 28M）", "chibi", "simulacra-inc/chibi-asr"),
)
MODEL_MAP: dict[str, tuple[str, str, str, str]] = {item[0]: item for item in MODEL_CATALOG}
SUPPORTED_MODELS: tuple[str, ...] = tuple(item[0] for item in MODEL_CATALOG)
SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "gpu", "cpu")

DEFAULT_MODEL = "haas-ja-v1.5"
DEFAULT_LANGUAGE = "ja"
DEFAULT_DEVICE = "auto"
DEFAULT_OUTPUT_DIR = Path("output")

# 既存の軽量圧縮音声（再エンコードせず無変換保存）
PASSTHROUGH_AUDIO_EXTS: frozenset[str] = frozenset({".aac", ".m4a", ".mp3", ".ogg", ".opus"})

# speech.cpp v0.20.0 で --timestamps 非対応のモデル
NO_TIMESTAMPS_SPEECH_MODELS: frozenset[str] = frozenset({"qwen3-asr-1.7b"})

# モデル別実測RTF（進捗推定用）
MODEL_ESTIMATED_RTF: dict[str, float] = {
    "cohere-transcribe-2.0": 10.0,
    "haas-ja-v1.5": 41.0,
    "haas-ja-v1.5-onnx": 41.1,
    "whisper-large-v3-turbo-vulkan": 6.0,
    "klab-asr-v1.0": 49.1,
    "large-v3": 1.15,
    "large-v3-turbo": 3.26,
    "parakeet-tdt_ctc-0.6b-ja": 39.4,
    "haas-ja-v1.0": 42.4,
    "kanaria-v1.0": 39.4,
    "reazonspeech-v2": 18.9,
    "small": 4.57,
    "moonshine-streaming-small-ja": 8.78,
    "chibi-asr": 5.18,
    "moonshine-streaming-tiny-ja": 24.7,
    "qwen3-asr-1.7b": 8.0,
}

# モデル一覧API用の推奨ピン留め・実測メタ情報
MODEL_META: dict[str, dict[str, Any]] = {
    "cohere-transcribe-2.0": {
        "pinned": True,
        "badge": "精度1位",
        "cer": "10.67%",
        "read_cer": "9.53%",
        "rtf": 10.0,
        "time_18m": "111.0秒",
        "hotwords": "辞書後処理",
        "note": "実録5本で総合1位。30秒区切り＋英語無音ノイズ除外適用済み。",
    },
    "haas-ja-v1.5": {
        "pinned": True,
        "badge": "爆速41倍",
        "cer": "17.14%",
        "read_cer": "15.11%",
        "rtf": 41.0,
        "time_18m": "27.1秒",
        "hotwords": "辞書後処理",
        "note": "18分半を27秒で処理する爆速バランス枠（Apache 2.0・句読点あり）。日常・監視フォルダ既定に最適。",
    },
    "haas-ja-v1.5-onnx": {
        "pinned": False,
        "badge": "CPU最速",
        "cer": "15.79%",
        "read_cer": "14.24%",
        "rtf": 41.1,
        "time_18m": "27.0秒",
        "hotwords": "辞書後処理",
        "note": "30秒PhraseSegmenterによりCPUのみで高速・高精度。",
    },
    "whisper-large-v3-turbo-vulkan": {
        "pinned": True,
        "badge": "用語指定",
        "cer": "18.97%",
        "read_cer": "16.50%",
        "rtf": 6.0,
        "time_18m": "186.5秒",
        "hotwords": "--prompt対応",
        "note": "Radeon 780M Vulkan対応。--promptによる専門用語ヒント注入と多言語に強い。",
    },
    "klab-asr-v1.0": {
        "pinned": False,
        "badge": "非商用",
        "cer": "18.07%",
        "read_cer": "15.82%",
        "rtf": 49.1,
        "time_18m": "22.6秒",
        "hotwords": "辞書後処理",
        "note": "CC BY-NC 4.0（非商用限定）。句読点なし。",
    },
    "large-v3": {
        "pinned": False,
        "badge": "",
        "cer": "19.08%",
        "read_cer": "17.01%",
        "rtf": 1.15,
        "time_18m": "962.5秒",
        "hotwords": "hotwords対応",
        "note": "CPU実行のため時間はかかるが、多言語・hotwords指定に対応。",
    },
    "large-v3-turbo": {
        "pinned": False,
        "badge": "",
        "cer": "19.55%",
        "read_cer": "17.14%",
        "rtf": 3.26,
        "time_18m": "340.5秒",
        "hotwords": "hotwords対応",
        "note": "hotwords指定対応。GPU利用時はVulkan版が高速。",
    },
    "parakeet-tdt_ctc-0.6b-ja": {
        "pinned": False,
        "badge": "",
        "cer": "19.86%",
        "read_cer": "17.40%",
        "rtf": 39.4,
        "time_18m": "28.2秒",
        "hotwords": "辞書後処理",
        "note": "句読点あり・約39倍速の高速モデル。",
    },
    "haas-ja-v1.0": {
        "pinned": False,
        "badge": "",
        "cer": "21.23%",
        "read_cer": "18.66%",
        "rtf": 42.4,
        "time_18m": "26.2秒",
        "hotwords": "辞書後処理",
        "note": "旧版。現在は v1.5 推奨。",
    },
    "kanaria-v1.0": {
        "pinned": False,
        "badge": "",
        "cer": "21.57%",
        "read_cer": "17.71%",
        "rtf": 39.4,
        "time_18m": "28.2秒",
        "hotwords": "辞書後処理",
        "note": "VRAM 0.28GBの省メモリ高速モデル。",
    },
    "reazonspeech-v2": {
        "pinned": False,
        "badge": "",
        "cer": "28.39%",
        "read_cer": "24.56%",
        "rtf": 18.9,
        "time_18m": "58.7秒",
        "hotwords": "辞書後処理",
        "note": "Vulkan高速化対応。",
    },
    "small": {
        "pinned": False,
        "badge": "",
        "cer": "29.79%",
        "read_cer": "25.39%",
        "rtf": 4.57,
        "time_18m": "243.1秒",
        "hotwords": "hotwords対応",
        "note": "CPU軽量枠。",
    },
    "moonshine-streaming-small-ja": {
        "pinned": False,
        "badge": "",
        "cer": "33.21%",
        "read_cer": "30.04%",
        "rtf": 8.78,
        "time_18m": "126.4秒",
        "hotwords": "辞書後処理",
        "note": "クリアな音声向け軽量CPUモデル（MIT）。",
    },
    "chibi-asr": {
        "pinned": False,
        "badge": "",
        "cer": "41.85%",
        "read_cer": "38.38%",
        "rtf": 5.18,
        "time_18m": "214.3秒",
        "hotwords": "辞書後処理",
        "note": "28Mの超小型実験枠。小音量自動ゲイン補正付き。",
    },
    "moonshine-streaming-tiny-ja": {
        "pinned": False,
        "badge": "",
        "cer": "49.76%",
        "read_cer": "45.11%",
        "rtf": 24.7,
        "time_18m": "45.0秒",
        "hotwords": "辞書後処理",
        "note": "27M超軽量CPUモデル（MIT）。",
    },
    "qwen3-asr-1.7b": {
        "pinned": False,
        "badge": "",
        "cer": "未計測",
        "read_cer": "—",
        "rtf": 8.0,
        "time_18m": "—",
        "hotwords": "辞書後処理",
        "note": "v0.2で --timestamps 非対応ガード適用済み。",
    },
}

# Cohereは10秒だと文の途中で切れて抜けや誤りが増えるため30秒にする（2026-12-19比較結果）
MAX_REGION_SECONDS: dict[str, int] = {"cohere-transcribe-2.0": 30}
# speech.cppのモデル（特にCohere）が無音区間に出すことがある英語ノイズ
ASR_NOISE: set[str] = {"the", "eh", "uh", "um", "thank you", "thanks", "thank you for watching"}

_whisper_cache: dict[tuple[str, str], object] = {}
_haas_cache: dict[str, object] = {}
_moonshine_cache: dict[str, tuple[object, object]] = {}
_chibi_cache: dict[str, object] = {}
_model_lock = threading.Lock()
_FORBIDDEN_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*]')
_VALID_LANGUAGE_RE = re.compile(r"^[a-zA-Z]{2,8}(?:-[a-zA-Z]{2,8})?$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_HOTWORDS_LEN = 500


def default_model_dir() -> Path:
    override = os.environ.get("MOJIOKOSHI_MODEL_DIR")
    if override:
        return Path(override)
    local_candidate = default_local_models_dir() / "faster-whisper"
    if local_candidate.exists():
        return local_candidate
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    legacy_dir = base / "youtube-knowledge" / "models"
    if legacy_dir.exists():
        return legacy_dir
    return local_candidate


def default_local_models_dir() -> Path:
    override = os.environ.get("MOJIOKOSHI_LOCAL_MODELS_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "models"


def default_speech_exe() -> Path:
    override = os.environ.get("MOJIOKOSHI_SPEECH_EXE")
    if override:
        return Path(override)
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return base / "Programs" / "speech.cpp" / "current" / "speech.exe"


def resolve_default_model() -> str:
    """利用可能な環境に応じて既定モデルを返す（speech.exe が無ければ faster-whisper へフォールバック）。"""
    if default_speech_exe().is_file():
        return DEFAULT_MODEL
    return "large-v3-turbo"


def default_whisper_cpp_exe() -> Path:
    override = os.environ.get("MOJIOKOSHI_WHISPER_CPP_EXE")
    if override:
        return Path(override)
    return default_local_models_dir() / "whisper-cpp-vulkan" / "whisper-cli.exe"


def default_whisper_cpp_models_dir() -> Path:
    override = os.environ.get("MOJIOKOSHI_WHISPER_CPP_MODELS_DIR")
    if override:
        return Path(override)
    return default_local_models_dir() / "whisper-cpp-models"


def default_haas_root() -> Path:
    override = os.environ.get("MOJIOKOSHI_HAAS_ROOT")
    if override:
        return Path(override)
    local_candidate = default_local_models_dir() / "apprec"
    if local_candidate.exists():
        return local_candidate
    return Path.home() / "Tools" / "apprec"


def get_model_spec(model_name: str) -> tuple[str, str, str, str]:
    spec = MODEL_MAP.get(model_name)
    if spec is None:
        raise ValueError(f"未対応のモデルです: {model_name}（対応: {', '.join(SUPPORTED_MODELS)}）")
    return spec


def normalize_device(device: str | None) -> str:
    value = (device or DEFAULT_DEVICE).strip().lower()
    if value not in SUPPORTED_DEVICES:
        raise ValueError(f"未対応のデバイスです: {device}（対応: {', '.join(SUPPORTED_DEVICES)}）")
    return value


def normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    value = str(language).strip()
    if not value or value.lower() == "auto":
        return "auto"
    if not _VALID_LANGUAGE_RE.match(value):
        raise ValueError(f"不正な言語コードです: {language}（auto または ISO 言語コードを指定してください）")
    return value


def is_asr_noise(text: str) -> bool:
    return text.strip(" .,!?…。、").lower() in ASR_NOISE


def load_whisper_model(model_name: str, model_dir: Path | None = None):
    from faster_whisper import WhisperModel

    directory = Path(model_dir) if model_dir is not None else default_model_dir()
    key = (model_name, str(directory))
    with _model_lock:
        model = _whisper_cache.get(key)
        if model is not None:
            return model
        try:
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                download_root=str(directory),
                local_files_only=True,
            )
        except Exception:
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                download_root=str(directory),
                local_files_only=False,
            )
        _whisper_cache[key] = model
        return model


def load_haas_onnx_model(backend_name: str):
    haas_root = default_haas_root()
    model_dir = haas_root / "models" / backend_name
    key = str(model_dir)
    with _model_lock:
        model = _haas_cache.get(key)
        if model is not None:
            return model
        if not (haas_root / "ondevice" / "onnx" / "run.py").is_file():
            raise FileNotFoundError(f"Haas-ja 推論コードが見つかりません: {haas_root / 'ondevice'}")
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Haas-ja ONNX モデルが見つかりません: {model_dir}")
        root_str = str(haas_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from ondevice.onnx.run import OnnxTranscriber

        model = OnnxTranscriber(model_dir, provider="cpu")
        _haas_cache[key] = model
        return model


def load_moonshine_model(repo_id: str):
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    cache_dir = default_local_models_dir() / "hf-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _model_lock:
        cached = _moonshine_cache.get(repo_id)
        if cached is not None:
            return cached
        try:
            processor = AutoProcessor.from_pretrained(repo_id, cache_dir=str(cache_dir), local_files_only=True)
            model = MoonshineStreamingForConditionalGeneration.from_pretrained(
                repo_id, cache_dir=str(cache_dir), local_files_only=True, use_safetensors=True
            )
        except Exception:
            processor = AutoProcessor.from_pretrained(repo_id, cache_dir=str(cache_dir), local_files_only=False)
            model = MoonshineStreamingForConditionalGeneration.from_pretrained(
                repo_id, cache_dir=str(cache_dir), local_files_only=False, use_safetensors=True
            )
        model.eval()
        _moonshine_cache[repo_id] = (processor, model)
        return processor, model


def load_chibi_model(repo_id: str):
    import chibi_asr

    model_dir = default_local_models_dir() / "chibi-asr"
    key = str(model_dir)
    with _model_lock:
        cached = _chibi_cache.get(key)
        if cached is not None:
            return cached
        if not (model_dir / "model.safetensors").is_file() or not (model_dir / "config.json").is_file():
            from huggingface_hub import snapshot_download

            model_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id,
                allow_patterns=["model.safetensors", "config.json"],
                local_dir=str(model_dir),
            )
        recognizer = chibi_asr.load(str(model_dir), device="cpu")
        _chibi_cache[key] = recognizer
        return recognizer


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """任意の音声・動画ファイルを 16kHz モノラル float32 (-1.0〜1.0) で読み込む。"""
    try:
        max_hours = float(os.environ.get("MOJIOKOSHI_MAX_AUDIO_HOURS", "6"))
    except ValueError:
        max_hours = 6.0
    if max_hours <= 0:
        max_hours = 6.0
    max_samples = int(max_hours * 3600.0 * 16000.0)

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    total_samples = 0
    with av.open(str(path)) as container:
        if len(container.streams.audio) == 0:
            raise ValueError("音声トラックが含まれていません（動画録画時の音声共有設定を確認してください）")
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1)
                total_samples += int(arr.size)
                if total_samples > max_samples:
                    raise ValueError("音声の長さが上限を超えています")
                chunks.append(arr)
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1)
            total_samples += int(arr.size)
            if total_samples > max_samples:
                raise ValueError("音声の長さが上限を超えています")
            chunks.append(arr)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def compute_waveform_peaks(samples_16k: np.ndarray, buckets: int = 160) -> list[float]:
    """16kHz波形を buckets 個の区間に分け、正規化したピーク値（0.0〜1.0）のリストを返す。"""
    if samples_16k.size == 0 or buckets <= 0:
        return []
    total = int(samples_16k.size)
    actual_buckets = min(int(buckets), total)
    edges = np.linspace(0, total, actual_buckets + 1, dtype=np.int64)
    raw_peaks: list[float] = []
    max_peak = 0.01
    for i in range(actual_buckets):
        start = int(edges[i])
        end = int(edges[i + 1])
        if end <= start:
            val = 0.0
        else:
            val = float(np.max(np.abs(samples_16k[start:end])))
        raw_peaks.append(val)
        if val > max_peak:
            max_peak = val
    return [round(min(1.0, max(0.0, v / max_peak)), 3) for v in raw_peaks]


def write_pcm16_wav(samples: np.ndarray, wav_path: Path, sample_rate: int = 16000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def write_opus_32k(samples_16k: np.ndarray, dest_path: Path) -> None:
    """16kHz モノラル float32 波形を PyAV 内蔵 libopus (32kbps) で Ogg Opus として保存する。"""
    if samples_16k.size == 0:
        raise ValueError("音声データが空です（録音時間または入力ファイルを確認してください）")
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.ascontiguousarray(np.clip(samples_16k, -1.0, 1.0), dtype=np.float32)

    with av.open(str(dest_path), mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=16000)
        stream.layout = "mono"
        stream.bit_rate = 32000
        resampler = av.AudioResampler(
            format=stream.format.name,
            layout="mono",
            rate=16000,
        )
        chunk_size = 16000
        pts = 0
        for start in range(0, pcm.size, chunk_size):
            chunk = pcm[start : start + chunk_size]
            if chunk.size == 0:
                continue
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="flt", layout="mono")
            frame.sample_rate = 16000
            for out_frame in resampler.resample(frame):
                out_frame.pts = pts
                pts += out_frame.samples
                for packet in stream.encode(out_frame):
                    container.mux(packet)
        for out_frame in resampler.resample(None):
            out_frame.pts = pts
            pts += out_frame.samples
            for packet in stream.encode(out_frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def is_opus_audio_only_webm(path: Path) -> bool:
    """ブラウザ録音由来などの音声専用 Opus WebM かどうかを判定する。"""
    if path.suffix.lower() != ".webm":
        return False
    try:
        with av.open(str(path)) as container:
            if len(container.streams.video) > 0:
                return False
            if len(container.streams.audio) == 0:
                return False
            codec_name = (container.streams.audio[0].codec_context.name or "").lower()
            return "opus" in codec_name
    except Exception:
        return False


def save_smart_audio(
    source: Path,
    dest_dir: Path,
    samples_16k: np.ndarray | None = None,
) -> tuple[str, int]:
    """音声保存ポリシーに従い、軽量圧縮音声は無変換コピー、WAV/動画は Opus 32kbps で保存する。"""
    source = Path(source)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = source.suffix.lower()

    if ext in PASSTHROUGH_AUDIO_EXTS:
        dest = dest_dir / f"audio{ext}"
        shutil.copy2(source, dest)
        return dest.name, dest.stat().st_size

    if ext == ".webm" and is_opus_audio_only_webm(source):
        dest = dest_dir / "audio.webm"
        shutil.copy2(source, dest)
        return dest.name, dest.stat().st_size

    audio = samples_16k if samples_16k is not None else load_audio_16k_mono(source)
    if audio.size == 0:
        raise ValueError("音声データが空です（録音時間または入力ファイルを確認してください）")
    dest = dest_dir / "audio.opus"
    write_opus_32k(audio, dest)
    return dest.name, dest.stat().st_size


def segment_audio_by_silence(
    audio: np.ndarray,
    sample_rate: int = 16000,
    max_seconds: float = 18.0,
    min_silence_seconds: float = 0.5,
    rms_threshold: float = 0.008,
) -> list[tuple[float, float, np.ndarray]]:
    """無音区間で発話を切り分ける。長すぎる場合は最静寂付近で最大長以内に区切る。"""
    total = audio.size
    if total == 0:
        return []
    frame_len = max(1, int(sample_rate * 0.05))  # 50ms
    num_frames = (total + frame_len - 1) // frame_len
    rms = np.empty(num_frames, dtype=np.float32)
    for i in range(num_frames):
        chunk = audio[i * frame_len : min((i + 1) * frame_len, total)]
        rms[i] = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0

    voiced = rms >= rms_threshold
    min_silence_frames = max(1, int(round(min_silence_seconds / 0.05)))
    pad_frames = 3  # 150ms
    max_frames = max(1, int(round(max_seconds / 0.05)))

    raw_regions: list[tuple[int, int]] = []
    start_f: int | None = None
    silence_run = 0
    for i, is_v in enumerate(voiced):
        if is_v:
            if start_f is None:
                start_f = max(0, i - pad_frames)
            silence_run = 0
        elif start_f is not None:
            silence_run += 1
            if silence_run >= min_silence_frames:
                end_f = min(num_frames, i - silence_run + 1 + pad_frames)
                raw_regions.append((start_f, end_f))
                start_f = None
                silence_run = 0
    if start_f is not None:
        raw_regions.append((start_f, num_frames))

    if not raw_regions:
        raw_regions = [(0, num_frames)]

    final_chunks: list[tuple[float, float, np.ndarray]] = []
    for rf_start, rf_end in raw_regions:
        cur = rf_start
        while cur < rf_end:
            if rf_end - cur <= max_frames:
                nxt = rf_end
            else:
                search_lo = cur + int(max_frames * 0.7)
                search_hi = min(rf_end, cur + max_frames)
                rel = int(np.argmin(rms[search_lo:search_hi])) if search_hi > search_lo else 0
                nxt = search_lo + rel
                if nxt <= cur:
                    nxt = min(rf_end, cur + max_frames)
            s_idx = cur * frame_len
            e_idx = min(total, nxt * frame_len)
            if e_idx > s_idx:
                final_chunks.append((s_idx / sample_rate, e_idx / sample_rate, audio[s_idx:e_idx]))
            cur = nxt
    return final_chunks


def format_srt_timestamp(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    millis = total_ms % 1000
    total_seconds = total_ms // 1000
    secs = total_seconds % 60
    mins = (total_seconds // 60) % 60
    hours = total_seconds // 3600
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_clock_mmss(seconds: float) -> str:
    total_sec = int(max(0.0, seconds))
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins:02d}:{secs:02d}"


def build_txt(segments: list[dict]) -> str:
    lines = []
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if text:
            lines.append(text)
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def build_srt(segments: list[dict]) -> str:
    blocks = []
    index = 1
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        start = format_srt_timestamp(segment["start"])
        end = format_srt_timestamp(segment["end"])
        blocks.append(f"{index}\n{start} --> {end}\n{text}\n")
        index += 1
    return "\n".join(blocks)


def _sanitize_yaml_scalar(value: Any) -> str:
    text = _CONTROL_CHARS_RE.sub("", str(value or "")).strip()
    return text.replace("\\", "\\\\").replace('"', '\\"')


def build_md(meta: dict[str, Any], segments: list[dict]) -> str:
    """Obsidian連携用の YAML frontmatter + [MM:SS] 本文 Markdown を生成する。"""
    raw_title = str(meta.get("title") or meta.get("original_filename") or meta.get("id") or "transcript")
    stem = Path(raw_title).stem if "." in raw_title else raw_title
    clean_stem = _CONTROL_CHARS_RE.sub("", stem).strip() or "transcript"
    safe_yaml_title = _sanitize_yaml_scalar(clean_stem)
    date_str = _sanitize_yaml_scalar(meta.get("created_at") or "")
    model_str = _sanitize_yaml_scalar(meta.get("model") or "")
    device_str = _sanitize_yaml_scalar(meta.get("device") or "")
    duration_sec = round(float(meta.get("duration") or 0.0), 1)

    lines = [
        "---",
        f'title: "{safe_yaml_title}"',
        f'date: "{date_str}"',
        f'model: "{model_str}"',
        f'device: "{device_str}"',
        f"duration_sec: {duration_sec}",
        "tags:",
        "  - mojiokoshi",
        "---",
        "",
        f"# {clean_stem}",
        "",
    ]
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        ts = format_clock_mmss(float(segment.get("start") or 0.0))
        lines.append(f"- [{ts}] {text}")
    return "\n".join(lines) + "\n"


DEFAULT_DICTIONARY_PRESETS: dict[str, dict[str, str]] = {
    "sustena": {
        "スコープ1": "Scope1",
        "スコープ2": "Scope2",
        "スコープ3": "Scope3",
        "非化石少々": "非化石証書",
        "ISO1464": "ISO14064",
    },
    "stocks": {
        "ティーディーネット": "TDnet",
        "適時開始": "適時開示",
    },
    "yomimimi": {},
    "none": {},
}


def load_dictionary_file(dict_path: Path) -> dict[str, dict[str, str]]:
    """output/dictionary.json を読み込む。未作成時は組み込みプリセットを返す。"""
    result: dict[str, dict[str, str]] = {k: dict(v) for k, v in DEFAULT_DICTIONARY_PRESETS.items()}
    if not dict_path.is_file():
        return result
    try:
        raw = json.loads(dict_path.read_text(encoding="utf-8"))
    except Exception:
        return result
    if not isinstance(raw, dict):
        return result
    # フラットな {"誤": "正"} 形式とプリセット別 {"preset": {"誤": "正"}} 形式の両方に対応
    if all(isinstance(v, str) for v in raw.values()):
        result["default"] = {str(k): str(v) for k, v in raw.items() if str(k)}
        return result
    for preset_name, mapping in raw.items():
        if isinstance(mapping, dict):
            merged = dict(result.get(str(preset_name), {}))
            for k, v in mapping.items():
                if isinstance(k, str) and isinstance(v, str) and k:
                    merged[k] = v
            result[str(preset_name)] = merged
    return result


def resolve_dictionary_replacements(
    output_dir: Path,
    preset: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """指定プリセットと追加ルールを合成した置換マップを返す。"""
    merged: dict[str, str] = {}
    if preset and preset != "none":
        all_dicts = load_dictionary_file(Path(output_dir) / "dictionary.json")
        if "default" in all_dicts:
            merged.update(all_dicts["default"])
        if preset in all_dicts:
            merged.update(all_dicts[preset])
    if extra:
        for k, v in extra.items():
            if k:
                merged[str(k)] = str(v)
    return merged


def apply_dictionary(segments: list[dict], replacements: dict[str, str] | None) -> list[dict]:
    """全モデル共通の用語辞書ポストプロセスを segments に適用する。"""
    if not replacements:
        return segments
    pairs = sorted(((k, v) for k, v in replacements.items() if k), key=lambda kv: len(kv[0]), reverse=True)
    if not pairs:
        return segments
    updated: list[dict] = []
    for seg in segments:
        text = str(seg.get("text") or "")
        for src, dst in pairs:
            if src in text:
                text = text.replace(src, dst)
        new_seg = dict(seg)
        new_seg["text"] = text
        updated.append(new_seg)
    return updated


def unique_output_paths(output_dir: Path, stem: str) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    safe_stem = _FORBIDDEN_FILENAME_CHARS.sub("_", stem).strip(" .")
    if not safe_stem:
        safe_stem = "transcript"
    name = safe_stem
    number = 2
    while True:
        txt_path = output_dir / f"{name}.txt"
        srt_path = output_dir / f"{name}.srt"
        if not txt_path.exists() and not srt_path.exists():
            return txt_path, srt_path
        name = f"{safe_stem}_{number}"
        number += 1


def normalize_hotwords(hotwords: str | None) -> str | None:
    if hotwords is None:
        return None
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(hotwords))
    normalized = re.sub(r"[\r\n、,　\s]+", " ", cleaned).strip()
    normalized = normalized.lstrip("-").strip()
    if len(normalized) > _MAX_HOTWORDS_LEN:
        normalized = normalized[:_MAX_HOTWORDS_LEN].strip()
    return normalized or None


def _transcribe_with_whisper(
    source: Path,
    backend_name: str,
    language: str | None,
    hotwords: str | None,
    model_dir: Path | None,
    progress_callback: Callable[[float, float | None, str], None] | None,
) -> tuple[list[dict], float, str]:
    lang = None if language is None or language in ("auto", "") else language
    normalized_hotwords = normalize_hotwords(hotwords)
    model = load_whisper_model(backend_name, model_dir)
    segment_iter, info = model.transcribe(
        str(source),
        language=lang,
        vad_filter=False,
        condition_on_previous_text=False,
        hotwords=normalized_hotwords,
    )
    segments: list[dict] = []
    for seg in segment_iter:
        text = seg.text.strip()
        segments.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        if progress_callback is not None:
            progress_callback(float(seg.end), info.duration, text)
    duration = float(info.duration or 0.0)
    reported_language = str(getattr(info, "language", None) or lang or "")
    return segments, duration, reported_language


def _run_subprocess_with_progress(
    cmd: list[str],
    model_key: str,
    duration: float,
    progress_callback: Callable[[float, float | None, str], None] | None,
    stage_label: str = "推論中...",
) -> tuple[int, bytes, bytes]:
    """subprocess.Popen を実行しつつ、0.5秒間隔で推定進捗を progress_callback へ通知する。"""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    result_box: dict[str, Any] = {"stdout": b"", "stderr": b"", "exc": None}
    done = threading.Event()

    def _reader() -> None:
        try:
            out, err = proc.communicate()
            result_box["stdout"] = out
            result_box["stderr"] = err
        except BaseException as exc:  # pragma: no cover
            result_box["exc"] = exc
        finally:
            done.set()

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    rtf = float(MODEL_ESTIMATED_RTF.get(model_key, 8.0))
    started = time.monotonic()
    while not done.wait(0.5):
        if progress_callback is not None and duration > 0:
            elapsed = time.monotonic() - started
            estimated = min(duration * 0.95, elapsed * rtf)
            progress_callback(estimated, duration, stage_label)

    reader_thread.join()
    if result_box["exc"] is not None:
        raise result_box["exc"]
    return int(proc.returncode or 0), result_box["stdout"], result_box["stderr"]


def _transcribe_with_whisper_cpp(
    source: Path,
    model_key: str,
    model_filename: str,
    language: str | None,
    hotwords: str | None,
    device: str,
    progress_callback: Callable[[float, float | None, str], None] | None,
    peaks_out: list[float] | None = None,
) -> tuple[list[dict], float, str]:
    exe_path = default_whisper_cpp_exe()
    if not exe_path.is_file():
        raise FileNotFoundError(f"whisper-cli.exe が見つかりません: {exe_path}")
    model_path = default_whisper_cpp_models_dir() / model_filename
    if not model_path.is_file():
        raise FileNotFoundError(f"whisper.cpp 用モデルが見つかりません: {model_path}")

    audio = load_audio_16k_mono(source)
    if peaks_out is not None:
        peaks_out[:] = compute_waveform_peaks(audio)
    duration = float(audio.size / 16000.0)
    if audio.size == 0:
        return [], 0.0, language or "ja"

    lang = "auto" if language is None or language in ("auto", "") else language
    prompt = normalize_hotwords(hotwords)

    with tempfile.TemporaryDirectory(prefix="mojiokoshi_wcpp_") as tmpdir:
        tmp = Path(tmpdir)
        wav_path = tmp / "input.wav"
        out_prefix = tmp / "result"
        write_pcm16_wav(audio, wav_path, sample_rate=16000)

        cmd = [
            str(exe_path),
            "-m",
            str(model_path),
            "-l",
            lang,
            "-mc",
            "0",
            "-oj",
            "-of",
            str(out_prefix),
        ]
        if device == "cpu":
            cmd.append("-ng")
        if prompt:
            cmd += ["--prompt", prompt]
        cmd.append(str(wav_path))

        returncode, _stdout_b, stderr_b = _run_subprocess_with_progress(
            cmd=cmd,
            model_key=model_key,
            duration=duration,
            progress_callback=progress_callback,
            stage_label=f"whisper.cpp ({model_key}) 推論中...",
        )
        if returncode != 0:
            stderr = stderr_b.decode("utf-8", errors="replace").strip().splitlines()
            raise RuntimeError(f"whisper.cpp の文字起こしに失敗しました（{returncode}）: {' / '.join(stderr[-4:])}")

        json_path = tmp / "result.json"
        if not json_path.is_file():
            raise RuntimeError("whisper.cpp の JSON 出力が生成されませんでした")
        data = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))

    segments: list[dict] = []
    for item in data.get("transcription") or []:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        offsets = item.get("offsets") or {}
        start = float(offsets.get("from", 0)) / 1000.0
        end = float(offsets.get("to", 0)) / 1000.0
        segments.append({"start": start, "end": end, "text": text})
    if progress_callback is not None:
        last_text = segments[-1]["text"] if segments else ""
        progress_callback(duration, duration, last_text)
    reported_lang = str((data.get("result") or {}).get("language") or ("" if lang == "auto" else lang))
    return segments, duration, reported_lang


def _transcribe_with_haas_onnx(
    source: Path,
    backend_name: str,
    progress_callback: Callable[[float, float | None, str], None] | None,
    peaks_out: list[float] | None = None,
) -> tuple[list[dict], float, str]:
    asr = load_haas_onnx_model(backend_name)
    from ondevice.common.live import PhraseConfig, PhraseSegmenter

    audio = load_audio_16k_mono(source)
    if peaks_out is not None:
        peaks_out[:] = compute_waveform_peaks(audio)
    duration = float(audio.size / 16000.0)
    if audio.size == 0:
        return [], 0.0, "ja"

    segmenter = PhraseSegmenter(PhraseConfig(max_seconds=30.0, cut_search_seconds=3.0), sample_rate=16000)
    frame_size = 1600  # 100ms at 16kHz
    phrases = []
    for pos in range(0, audio.size, frame_size):
        segmenter.push(audio[pos : pos + frame_size])
        if segmenter.ended():
            phrases.append(segmenter.take_phrase())
    while segmenter.has_speech():
        phrases.append(segmenter.take_phrase())

    segments: list[dict] = []
    for phrase in phrases:
        text = asr.transcribe(phrase.audio).strip()
        if text:
            start = float(phrase.start_seconds)
            end = float(phrase.speech_end_seconds)
            segments.append({"start": start, "end": end, "text": text})
            if progress_callback is not None:
                progress_callback(end, duration, text)
    return segments, duration, "ja"


def _transcribe_with_speechcpp(
    source: Path,
    model_key: str,
    backend_name: str,
    language: str | None,
    device: str,
    progress_callback: Callable[[float, float | None, str], None] | None,
    peaks_out: list[float] | None = None,
) -> tuple[list[dict], float, str]:
    speech_exe = default_speech_exe()
    if not speech_exe.is_file():
        raise FileNotFoundError(f"speech.cpp が見つかりません: {speech_exe}")

    audio = load_audio_16k_mono(source)
    if peaks_out is not None:
        peaks_out[:] = compute_waveform_peaks(audio)
    duration = float(audio.size / 16000.0)
    if audio.size == 0:
        return [], 0.0, language or "ja"

    no_timestamps = backend_name in NO_TIMESTAMPS_SPEECH_MODELS

    with tempfile.TemporaryDirectory(prefix="mojiokoshi_speech_") as tmpdir:
        wav_path = Path(tmpdir) / "input.wav"
        write_pcm16_wav(audio, wav_path, sample_rate=16000)

        cmd = [
            str(speech_exe),
            "asr",
            backend_name,
            "--device",
            device,
            "--vad",
            "silero-vad",
        ]
        if not no_timestamps:
            cmd.append("--timestamps")
        cmd += ["--format", "json"]
        if backend_name in MAX_REGION_SECONDS:
            cmd += ["--max-speech-duration-s", str(MAX_REGION_SECONDS[backend_name])]
        cmd.append(str(wav_path))

        stage = (
            f"speech.cpp ({backend_name} / --timestamps除外) 推論中..."
            if no_timestamps
            else f"speech.cpp ({backend_name}) 推論中..."
        )
        returncode, stdout_b, stderr_b = _run_subprocess_with_progress(
            cmd=cmd,
            model_key=model_key,
            duration=duration,
            progress_callback=progress_callback,
            stage_label=stage,
        )
        stdout = stdout_b.decode("utf-8", errors="replace")
        if returncode not in (0, 3):
            stderr = stderr_b.decode("utf-8", errors="replace").strip().splitlines()
            raise RuntimeError(f"speech.cpp の文字起こしに失敗しました（{returncode}）: {' / '.join(stderr[-3:])}")

    segments: list[dict] = []
    plain_fallback: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            plain_fallback.append(line)
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            plain_fallback.append(line)
            continue
        seg_list = data.get("segments") or []
        if seg_list:
            for seg in seg_list:
                text = (seg.get("text") or "").strip()
                if not text or is_asr_noise(text):
                    continue
                start = float(seg.get("start") or 0.0)
                end = float(seg.get("end") or duration)
                segments.append({"start": start, "end": end, "text": text})
        else:
            full_text = str(data.get("text") or "").strip()
            if full_text and not is_asr_noise(full_text):
                segments.append({"start": 0.0, "end": duration, "text": full_text})

    if not segments and no_timestamps and plain_fallback:
        joined = " ".join(plain_fallback).strip()
        if joined and not is_asr_noise(joined):
            segments.append({"start": 0.0, "end": duration, "text": joined})

    if progress_callback is not None:
        last_text = segments[-1]["text"] if segments else ""
        progress_callback(duration, duration, last_text)
    return segments, duration, (language if language and language != "auto" else "ja")


def _transcribe_with_moonshine(
    source: Path,
    repo_id: str,
    progress_callback: Callable[[float, float | None, str], None] | None,
    peaks_out: list[float] | None = None,
) -> tuple[list[dict], float, str]:
    import torch

    processor, model = load_moonshine_model(repo_id)
    audio = load_audio_16k_mono(source)
    if peaks_out is not None:
        peaks_out[:] = compute_waveform_peaks(audio)
    duration = float(audio.size / 16000.0)
    if audio.size == 0:
        return [], 0.0, "ja"

    chunks = segment_audio_by_silence(audio, sample_rate=16000, max_seconds=25.0)
    segments: list[dict] = []
    with torch.inference_mode():
        for start, end, chunk in chunks:
            inputs = processor(chunk, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            if "attention_mask" not in inputs or inputs["attention_mask"] is None:
                inputs["attention_mask"] = torch.ones_like(inputs["input_values"], dtype=torch.long)
            max_new_tokens = max(8, int(chunk.size * 6.5 / 16000.0) + 2)
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
            text = processor.decode(generated[0], skip_special_tokens=True).strip()
            if text:
                segments.append({"start": float(start), "end": float(end), "text": text})
                if progress_callback is not None:
                    progress_callback(float(end), duration, text)
    return segments, duration, "ja"


def _transcribe_with_chibi(
    source: Path,
    repo_id: str,
    progress_callback: Callable[[float, float | None, str], None] | None,
    peaks_out: list[float] | None = None,
) -> tuple[list[dict], float, str]:
    recognizer = load_chibi_model(repo_id)
    audio = load_audio_16k_mono(source)
    if peaks_out is not None:
        peaks_out[:] = compute_waveform_peaks(audio)
    duration = float(audio.size / 16000.0)
    if audio.size == 0:
        return [], 0.0, "ja"

    rms = float(np.sqrt(np.mean(audio * audio)))
    if 0.0 < rms < 0.03:
        gain = min(0.1 / rms, 0.95 / max(float(np.max(np.abs(audio))), 1e-6))
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)

    chunks = segment_audio_by_silence(audio, sample_rate=16000, max_seconds=18.0)
    segments: list[dict] = []
    for start, end, chunk in chunks:
        result = recognizer.recognize(chunk)
        text = (result.text or "").strip()
        if text:
            segments.append({"start": float(start), "end": float(end), "text": text})
            if progress_callback is not None:
                progress_callback(float(end), duration, text)
    return segments, duration, "ja"


def transcribe_file(
    input_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    model_name: str = DEFAULT_MODEL,
    language: str | None = DEFAULT_LANGUAGE,
    hotwords: str | None = None,
    model_dir: str | Path | None = None,
    device: str = DEFAULT_DEVICE,
    progress_callback: Callable[[float, float | None, str], None] | None = None,
    dict_preset: str | None = None,
    dictionary: dict[str, str] | None = None,
    write_outputs: bool = True,
) -> dict:
    started = time.perf_counter()
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {source}")

    norm_device = normalize_device(device)
    norm_language = normalize_language(language)
    _key, _label, backend, backend_name = get_model_spec(model_name)
    peaks: list[float] = []
    if backend == "whisper":
        segments, duration, reported_language = _transcribe_with_whisper(
            source=source,
            backend_name=backend_name,
            language=norm_language,
            hotwords=hotwords,
            model_dir=Path(model_dir) if model_dir is not None else None,
            progress_callback=progress_callback,
        )
        try:
            peaks = compute_waveform_peaks(load_audio_16k_mono(source))
        except Exception:
            peaks = []
    elif backend == "whisper_cpp":
        segments, duration, reported_language = _transcribe_with_whisper_cpp(
            source=source,
            model_key=model_name,
            model_filename=backend_name,
            language=norm_language,
            hotwords=hotwords,
            device=norm_device,
            progress_callback=progress_callback,
            peaks_out=peaks,
        )
    elif backend == "haas_onnx":
        segments, duration, reported_language = _transcribe_with_haas_onnx(
            source=source,
            backend_name=backend_name,
            progress_callback=progress_callback,
            peaks_out=peaks,
        )
    elif backend == "speech":
        segments, duration, reported_language = _transcribe_with_speechcpp(
            source=source,
            model_key=model_name,
            backend_name=backend_name,
            language=norm_language,
            device=norm_device,
            progress_callback=progress_callback,
            peaks_out=peaks,
        )
    elif backend == "moonshine":
        segments, duration, reported_language = _transcribe_with_moonshine(
            source=source,
            repo_id=backend_name,
            progress_callback=progress_callback,
            peaks_out=peaks,
        )
    elif backend == "chibi":
        segments, duration, reported_language = _transcribe_with_chibi(
            source=source,
            repo_id=backend_name,
            progress_callback=progress_callback,
            peaks_out=peaks,
        )
    else:
        raise ValueError(f"未対応のバックエンドです: {backend}")

    out_dir = Path(output_dir)
    replacements = resolve_dictionary_replacements(out_dir, preset=dict_preset, extra=dictionary)
    if replacements:
        segments = apply_dictionary(segments, replacements)

    txt_text = build_txt(segments)
    srt_text = build_srt(segments)

    txt_path_str: str | None = None
    srt_path_str: str | None = None
    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        txt_path, srt_path = unique_output_paths(out_dir, source.stem)
        txt_path.write_text(txt_text, encoding="utf-8", newline="\n")
        srt_path.write_text(srt_text, encoding="utf-8", newline="\n")
        txt_path_str = str(txt_path.resolve())
        srt_path_str = str(srt_path.resolve())

    elapsed = round(time.perf_counter() - started, 2)
    return {
        "txt_path": txt_path_str,
        "srt_path": srt_path_str,
        "txt_text": txt_text,
        "srt_text": srt_text,
        "segments": segments,
        "peaks": peaks,
        "duration": duration,
        "elapsed": elapsed,
        "segment_count": len(segments),
        "model": model_name,
        "language": reported_language,
        "device": norm_device,
    }


def _print_progress(end: float, duration: float | None, text: str) -> None:
    line_text = text.replace("\r", " ").replace("\n", " ")
    if duration:
        percent = min(100.0, max(0.0, end / duration * 100.0))
        print(f"[{percent:5.1f}%] {end:7.2f}s / {duration:.2f}s {line_text}", flush=True)
    else:
        print(f"[{end:7.2f}s] {line_text}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="音声・動画ファイルを文字起こしして .txt と .srt を出力する")
    parser.add_argument("input_file", nargs="?")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=SUPPORTED_MODELS)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--device", default=DEFAULT_DEVICE, choices=SUPPORTED_DEVICES, help="auto / gpu / cpu")
    parser.add_argument("--hotwords", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--list-models", action="store_true", help="利用可能なモデル一覧を表示して終了")
    args = parser.parse_args(argv)

    if args.list_models:
        for key, label, backend, _ in MODEL_CATALOG:
            mark = " (既定)" if key == DEFAULT_MODEL else ""
            print(f"{key:30s} [{backend:11s}] {label}{mark}")
        return 0

    if not args.input_file:
        parser.error("input_file を指定してください（一覧表示は --list-models）")

    try:
        result = transcribe_file(
            input_path=args.input_file,
            output_dir=args.output_dir,
            model_name=args.model,
            language=args.language,
            hotwords=args.hotwords,
            model_dir=args.model_dir,
            device=args.device,
            progress_callback=_print_progress,
        )
    except Exception as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

    print(f"TXT: {result['txt_path']}")
    print(f"SRT: {result['srt_path']}")
    print(f"処理時間: {result['elapsed']:.2f}秒")
    print(f"セグメント数: {result['segment_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
