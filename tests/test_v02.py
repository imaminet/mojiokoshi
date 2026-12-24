from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
from fastapi.testclient import TestClient

from mojiokoshi import server, transcriber


def _make_sine_wav(path: Path, seconds: float = 1.0, freq: float = 440.0) -> None:
    sample_rate = 16000
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False, dtype=np.float32)
    samples = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    transcriber.write_pcm16_wav(samples, path, sample_rate=sample_rate)


def _make_video_only_mp4(path: Path, frames: int = 5) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            img = np.full((64, 64, 3), i * 30 % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class TestV02Transcriber(unittest.TestCase):
    def test_smart_audio_wav_to_opus_and_passthrough(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_path = root / "synth.wav"
            _make_sine_wav(wav_path, seconds=1.2)

            out_wav = root / "item_wav"
            name, size = transcriber.save_smart_audio(wav_path, out_wav)
            self.assertEqual(name, "audio.opus")
            self.assertGreater(size, 500)
            self.assertFalse(any(p.suffix == ".wav" for p in out_wav.iterdir()))

            decoded = transcriber.load_audio_16k_mono(out_wav / name)
            self.assertGreater(decoded.size, 15000)

            # 既存の軽量圧縮音声(.m4a/.mp3等)は無変換コピー
            fake_m4a = root / "sample.m4a"
            raw_bytes = b"FAKE_M4A_BYTES_1234567890"
            fake_m4a.write_bytes(raw_bytes)
            out_m4a = root / "item_m4a"
            name2, size2 = transcriber.save_smart_audio(fake_m4a, out_m4a)
            self.assertEqual(name2, "audio.m4a")
            self.assertEqual(size2, len(raw_bytes))
            self.assertEqual((out_m4a / name2).read_bytes(), raw_bytes)

    def test_dictionary_and_markdown_builder(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            dict_file = out_dir / "dictionary.json"
            dict_file.write_text(
                json.dumps({"sustena": {"スコープ1": "Scope1", "ISO1464": "ISO14064"}}, ensure_ascii=False),
                encoding="utf-8",
            )
            repl = transcriber.resolve_dictionary_replacements(out_dir, preset="sustena")
            segs = [{"start": 0.0, "end": 5.0, "text": "来期のスコープ1とISO1464を確認します。"}]
            applied = transcriber.apply_dictionary(segs, repl)
            self.assertEqual(applied[0]["text"], "来期のScope1とISO14064を確認します。")

            md = transcriber.build_md(
                {
                    "id": "20261224_061500_test",
                    "title": "test.m4a",
                    "created_at": "2026-12-24T06:15:00+09:00",
                    "model": "cohere-transcribe-2.0",
                    "device": "gpu",
                    "duration": 12.5,
                },
                applied,
            )
            self.assertIn('title: "test"', md)
            self.assertIn('model: "cohere-transcribe-2.0"', md)
            self.assertIn("- [00:00] 来期のScope1とISO14064を確認します。", md)

    def test_boundary_audio_no_stream_and_empty_samples(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_only = root / "no_audio.mp4"
            _make_video_only_mp4(video_only)
            with self.assertRaises(ValueError) as ctx1:
                transcriber.load_audio_16k_mono(video_only)
            self.assertIn("音声トラックが含まれていません", str(ctx1.exception))

            empty_samples = np.array([], dtype=np.float32)
            with self.assertRaises(ValueError) as ctx2:
                transcriber.write_opus_32k(empty_samples, root / "empty.opus")
            self.assertIn("音声データが空です", str(ctx2.exception))

            dummy_wav = root / "dummy.wav"
            dummy_wav.write_bytes(b"")
            with self.assertRaises(ValueError) as ctx3:
                transcriber.save_smart_audio(dummy_wav, root / "out_empty", samples_16k=empty_samples)
            self.assertIn("音声データが空です", str(ctx3.exception))

    def test_waveform_peaks_computation(self) -> None:
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        samples = (0.5 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        peaks = transcriber.compute_waveform_peaks(samples, buckets=160)
        self.assertGreater(len(peaks), 0)
        self.assertLessEqual(len(peaks), 160)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in peaks))
        self.assertEqual(transcriber.compute_waveform_peaks(np.array([], dtype=np.float32)), [])

    def test_qwen3_asr_no_timestamps_guard(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "synth.wav"
            _make_sine_wav(wav_path, seconds=1.0)
            captured_cmd: list[str] = []

            def fake_run(cmd, model_key, duration, progress_callback, stage_label=""):
                captured_cmd.extend(cmd)
                if progress_callback:
                    progress_callback(duration * 0.5, duration, stage_label)
                payload = json.dumps({"text": "テスト発話です"}).encode("utf-8")
                return 0, payload, b""

            fake_exe = Path(tmp) / "speech.exe"
            fake_exe.write_bytes(b"")
            with (
                mock.patch.object(transcriber, "default_speech_exe", return_value=fake_exe),
                mock.patch.object(transcriber, "_run_subprocess_with_progress", side_effect=fake_run),
            ):
                segs, dur, _lang = transcriber._transcribe_with_speechcpp(
                    source=wav_path,
                    model_key="qwen3-asr-1.7b",
                    backend_name="qwen3-asr-1.7b",
                    language="ja",
                    device="auto",
                    progress_callback=None,
                )
            self.assertNotIn("--timestamps", captured_cmd)
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0]["text"], "テスト発話です")
            self.assertAlmostEqual(dur, 1.0, places=1)

    def test_default_model_and_model_dir_fallbacks(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing_speech = root / "speech.exe"
            existing_speech.write_bytes(b"")
            missing_speech = root / "missing_speech.exe"

            with mock.patch.object(transcriber, "default_speech_exe", return_value=existing_speech):
                self.assertEqual(transcriber.resolve_default_model(), "haas-ja-v1.5")
            with mock.patch.object(transcriber, "default_speech_exe", return_value=missing_speech):
                self.assertEqual(transcriber.resolve_default_model(), "large-v3-turbo")

            # 外部ユーザー環境（youtube-knowledge/models 未存在）では ./models/faster-whisper を返す
            fake_local_models = root / "local_models"
            fake_appdata = root / "empty_appdata"
            with (
                mock.patch.dict(os.environ, {"LOCALAPPDATA": str(fake_appdata)}, clear=False),
                mock.patch.object(transcriber, "default_local_models_dir", return_value=fake_local_models),
            ):
                os.environ.pop("MOJIOKOSHI_MODEL_DIR", None)
                self.assertEqual(transcriber.default_model_dir(), fake_local_models / "faster-whisper")

                # 既存の youtube-knowledge/models が実在する場合はそちらにフォールバック
                legacy = fake_appdata / "youtube-knowledge" / "models"
                legacy.mkdir(parents=True)
                self.assertEqual(transcriber.default_model_dir(), legacy)


class TestV02ServerAPI(unittest.TestCase):
    def _wait_job_done(self, client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            if data["status"] in ("done", "error"):
                return data
            time.sleep(0.05)
        self.fail(f"Job {job_id} did not finish in {timeout}s")

    def test_end_to_end_persistence_seek_edit_chunk_compare_watch(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            # 別スキーマの既存フォルダ（eval_set_5clips等）が誤認識されないことを確認
            other_dir = out_dir / "eval_set_5clips"
            other_dir.mkdir()
            (other_dir / "meta.json").write_text('{"clips": []}', encoding="utf-8")

            def fake_transcribe(
                input_path,
                output_dir=transcriber.DEFAULT_OUTPUT_DIR,
                model_name=transcriber.DEFAULT_MODEL,
                language=transcriber.DEFAULT_LANGUAGE,
                hotwords=None,
                model_dir=None,
                device=transcriber.DEFAULT_DEVICE,
                progress_callback=None,
                dict_preset=None,
                dictionary=None,
                write_outputs=True,
            ):
                if progress_callback:
                    progress_callback(0.5, 1.0, "推論中")
                    progress_callback(1.0, 1.0, "完了")
                if model_name == "haas-ja-v1.5":
                    segs = [
                        {"start": 0.0, "end": 0.5, "text": "前年比で32%減少しました。"},
                        {"start": 0.5, "end": 1.0, "text": "ISO1464の検証を進めます。"},
                    ]
                else:
                    segs = [
                        {"start": 0.0, "end": 0.5, "text": "前年比で3.2%減少しました。"},
                        {"start": 0.5, "end": 1.0, "text": "ISO14064の検証を進めます。"},
                    ]
                return {
                    "txt_path": None,
                    "srt_path": None,
                    "txt_text": transcriber.build_txt(segs),
                    "srt_text": transcriber.build_srt(segs),
                    "segments": segs,
                    "peaks": [0.1, 0.5, 1.0, 0.4],
                    "duration": 1.0,
                    "elapsed": 0.12,
                    "segment_count": len(segs),
                    "model": model_name,
                    "language": language or "ja",
                    "device": device,
                }

            app = server.create_app(output_dir=out_dir, enable_watch=False, watch_interval=0.1)
            try:
                with mock.patch.object(server, "transcribe_file", side_effect=fake_transcribe):
                    client = TestClient(app, headers={"X-Mojiokoshi-Client": "1"})

                    # 1. 基本エンドポイント＆PWAマニフェスト
                    self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
                    self.assertEqual(client.get("/").status_code, 200)
                    manifest = client.get("/manifest.webmanifest")
                    self.assertEqual(manifest.status_code, 200)
                    self.assertEqual(manifest.json()["display"], "standalone")
                    models = client.get("/api/models").json()["models"]
                    self.assertEqual(len(models), 16)
                    self.assertTrue(any(m["id"] == "cohere-transcribe-2.0" and m["pinned"] for m in models))

                    # 2. 単発アップロード（WAV → Opus 32kbps変換・WAV残存ゼロ）
                    wav_path = Path(tmp) / "test_meeting.wav"
                    _make_sine_wav(wav_path, seconds=1.0)
                    with wav_path.open("rb") as f:
                        res = client.post(
                            "/api/transcribe",
                            files={"file": ("test_meeting.wav", f, "audio/wav")},
                            data={"model": "cohere-transcribe-2.0", "folder": "meetings"},
                        )
                    self.assertEqual(res.status_code, 200)
                    job_id = res.json()["job_id"]
                    item_id = res.json()["item_id"]
                    job_done = self._wait_job_done(client, job_id)
                    self.assertEqual(job_done["status"], "done")

                    item_dir = out_dir / item_id
                    self.assertTrue((item_dir / "audio.opus").is_file())
                    self.assertFalse(any(p.suffix == ".wav" for p in item_dir.iterdir()))
                    self.assertTrue((item_dir / "transcript.txt").is_file())
                    self.assertTrue((item_dir / "transcript.srt").is_file())
                    self.assertTrue((item_dir / "transcript.md").is_file())

                    # 3. 一覧・検索・他フォルダ除外（peaks は一覧に含めず詳細に含める）
                    items_resp = client.get("/api/items").json()
                    self.assertEqual(len(items_resp["items"]), 1)
                    self.assertEqual(items_resp["items"][0]["id"], item_id)
                    self.assertNotIn("peaks", items_resp["items"][0])
                    detail_resp = client.get(f"/api/items/{item_id}").json()
                    self.assertEqual(detail_resp["peaks"], [0.1, 0.5, 1.0, 0.4])
                    search_hit = client.get("/api/items", params={"q": "ISO14064"}).json()
                    self.assertEqual(len(search_hit["items"]), 1)
                    self.assertIn("matched_snippet", search_hit["items"][0])

                    # 4. 音声配信（HTTP 206 Rangeシーク対応）
                    audio_full = client.get(f"/api/items/{item_id}/audio")
                    self.assertEqual(audio_full.status_code, 200)
                    audio_range = client.get(f"/api/items/{item_id}/audio", headers={"Range": "bytes=0-127"})
                    self.assertEqual(audio_range.status_code, 206)
                    self.assertEqual(len(audio_range.content), 128)

                    # 5. ダウンロード（txt / srt / md / audio）
                    for fmt in ("txt", "srt", "md", "audio"):
                        dl = client.get(f"/api/items/{item_id}/download/{fmt}")
                        self.assertEqual(dl.status_code, 200)

                    # 6. 2モデル照合（数値 3.2% vs 32%, 略語 ISO14064 vs ISO1464）
                    cmp_res = client.post(f"/api/items/{item_id}/compare", json={"alt_model": "haas-ja-v1.5"})
                    self.assertEqual(cmp_res.status_code, 200)
                    cmp_data = cmp_res.json()
                    self.assertEqual(cmp_data["diff_count"], 2)
                    self.assertIn("数値", cmp_data["item"]["segments"][0]["diff_note"])
                    self.assertIn("略語", cmp_data["item"]["segments"][1]["diff_note"])

                    # 7. インライン編集 PATCH → .txt / .srt / .md 同期更新
                    edited = cmp_data["item"]["segments"]
                    edited[0]["text"] = "修正済みテキスト3.2%です。"
                    patch_res = client.patch(
                        f"/api/items/{item_id}/segments",
                        json={"segments": edited, "folder": "videos"},
                    )
                    self.assertEqual(patch_res.status_code, 200)
                    self.assertEqual(patch_res.json()["folder"], "videos")
                    self.assertIn("修正済みテキスト3.2%です。", (item_dir / "transcript.txt").read_text(encoding="utf-8"))
                    self.assertIn("修正済みテキスト3.2%です。", (item_dir / "transcript.md").read_text(encoding="utf-8"))

                    # 8. 10MBチャンク分割アップロード（複数チャンク結合）
                    wav_bytes = wav_path.read_bytes()
                    mid = len(wav_bytes) // 2
                    init_res = client.post(
                        "/api/upload/init",
                        json={
                            "filename": "chunked_sample.wav",
                            "total_size": len(wav_bytes),
                            "total_chunks": 2,
                            "model": "haas-ja-v1.5",
                            "folder": "mobile_inbox",
                        },
                    )
                    self.assertEqual(init_res.status_code, 200)
                    up_id = init_res.json()["upload_id"]
                    c0 = client.post(
                        f"/api/upload/{up_id}/chunk",
                        data={"chunk_index": "0"},
                        files={"file": ("c0", wav_bytes[:mid], "application/octet-stream")},
                    )
                    c1 = client.post(
                        f"/api/upload/{up_id}/chunk",
                        data={"chunk_index": "1"},
                        files={"file": ("c1", wav_bytes[mid:], "application/octet-stream")},
                    )
                    self.assertEqual(c0.status_code, 200)
                    self.assertEqual(c1.status_code, 200)
                    comp = client.post(f"/api/upload/{up_id}/complete")
                    self.assertEqual(comp.status_code, 200)
                    chunk_job = self._wait_job_done(client, comp.json()["job_id"])
                    self.assertEqual(chunk_job["status"], "done")
                    chunk_item_id = comp.json()["item_id"]
                    self.assertTrue((out_dir / chunk_item_id / "audio.opus").is_file())

                    # 9. watch_inbox/ 自動監視
                    toggle = client.post("/api/watch/toggle")
                    self.assertTrue(toggle.json()["enabled"])
                    inbox_wav = out_dir / "watch_inbox" / "auto_watch_test.wav"
                    _make_sine_wav(inbox_wav, seconds=0.8)
                    deadline = time.monotonic() + 5.0
                    found_watch_item = False
                    while time.monotonic() < deadline:
                        if (out_dir / "watch_inbox" / "processed" / "auto_watch_test.wav").is_file():
                            items_now = client.get("/api/items").json()["items"]
                            if any(it["title"] == "auto_watch_test.wav" and it["status"] == "done" for it in items_now):
                                found_watch_item = True
                                break
                        time.sleep(0.1)
                    self.assertTrue(found_watch_item, "watch_inbox 自動処理が完了しませんでした")

                    # 10. 削除
                    del_res = client.delete(f"/api/items/{item_id}")
                    self.assertEqual(del_res.status_code, 200)
                    self.assertFalse(item_dir.exists())
            finally:
                app.state.shutdown()

    def test_startup_stuck_recovery_and_409_conflict(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, st in enumerate(("running", "queued")):
                d = out_dir / f"20261224_00000{idx}_stuck_{st}"
                d.mkdir()
                meta = {
                    "id": d.name,
                    "title": f"stuck_{st}.wav",
                    "original_filename": f"stuck_{st}.wav",
                    "folder": "meetings",
                    "created_at": "2026-12-24T00:00:00+09:00",
                    "status": st,
                    "model": "haas-ja-v1.5",
                    "language": "ja",
                    "device": "auto",
                    "duration": 1.0,
                    "elapsed": 0.0,
                    "audio_file": None,
                    "audio_size_bytes": 0,
                    "segment_count": 0,
                    "segments": [],
                    "error": None,
                }
                (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

            started = threading.Event()
            release = threading.Event()

            def blocking_transcribe(*args, **kwargs):
                started.set()
                release.wait(timeout=5.0)
                segs = [{"start": 0.0, "end": 1.0, "text": "完了テスト"}]
                return {
                    "txt_path": None,
                    "srt_path": None,
                    "txt_text": "完了テスト\n",
                    "srt_text": "",
                    "segments": segs,
                    "peaks": [0.2, 0.8],
                    "duration": 1.0,
                    "elapsed": 0.05,
                    "segment_count": 1,
                    "model": "haas-ja-v1.5",
                    "language": "ja",
                    "device": "auto",
                }

            app = server.create_app(output_dir=out_dir, enable_watch=False)
            try:
                # 起動時の running / queued 自動復旧確認
                for idx, st in enumerate(("running", "queued")):
                    m = json.loads((out_dir / f"20261224_00000{idx}_stuck_{st}" / "meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(m["status"], "error")
                    self.assertIn("中断", m["error"])

                with mock.patch.object(server, "transcribe_file", side_effect=blocking_transcribe):
                    client = TestClient(app, headers={"X-Mojiokoshi-Client": "1"})
                    wav_path = Path(tmp) / "lock_test.wav"
                    _make_sine_wav(wav_path, seconds=0.6)
                    with wav_path.open("rb") as f:
                        res = client.post(
                            "/api/transcribe",
                            files={"file": ("lock_test.wav", f, "audio/wav")},
                            data={"model": "haas-ja-v1.5"},
                        )
                    self.assertEqual(res.status_code, 200)
                    item_id = res.json()["item_id"]
                    job_id = res.json()["job_id"]
                    self.assertTrue(started.wait(timeout=3.0))

                    # 処理中は再実行・照合・セグメント更新・削除が 409
                    self.assertEqual(
                        client.post(f"/api/items/{item_id}/retranscribe", json={"model": "haas-ja-v1.5"}).status_code,
                        409,
                    )
                    self.assertEqual(
                        client.post(f"/api/items/{item_id}/compare", json={"alt_model": "cohere-transcribe-2.0"}).status_code,
                        409,
                    )
                    self.assertEqual(
                        client.patch(f"/api/items/{item_id}/segments", json={"segments": []}).status_code,
                        409,
                    )
                    self.assertEqual(client.delete(f"/api/items/{item_id}").status_code, 409)

                    release.set()
                    done = self._wait_job_done(client, job_id)
                    self.assertEqual(done["status"], "done")

                    # 中断チャンク掃除確認
                    init_res = client.post(
                        "/api/upload/init",
                        json={"filename": "stale.wav", "total_size": 100, "total_chunks": 1},
                    )
                    self.assertEqual(init_res.status_code, 200)
                    cleaned = app.state.cleanup_stale_uploads(max_age_sec=0.0)
                    self.assertEqual(cleaned, 1)
            finally:
                release.set()
                app.state.shutdown()

    def test_security_csrf_host_auth_sanitize_and_watch_path(self) -> None:
        import tempfile

        # Windows予約名サニタイズ
        self.assertEqual(server._sanitize_filename("CON.wav"), "_CON.wav")
        self.assertEqual(server._sanitize_filename("nul.mp3"), "_nul.mp3")
        self.assertEqual(server._sanitize_filename("COM1.wav"), "_COM1.wav")
        self.assertEqual(server._sanitize_filename("LPT9.m4a"), "_LPT9.m4a")
        self.assertEqual(server._sanitize_filename("normal.wav"), "normal.wav")

        # 非ローカルホスト + トークン未設定は起動拒否
        self.assertEqual(server.main(["--host", "0.0.0.0"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "output"
            # 1. トークン未設定アプリでの CSRF / Host / Tunnel / watch 相対パス検証
            app = server.create_app(output_dir=out_dir, enable_watch=False, allow_tunnel_without_token=False)
            try:
                raw_client = TestClient(app)
                # カスタムヘッダーなしの変更系は 403
                self.assertEqual(raw_client.post("/api/watch/toggle").status_code, 403)
                wav_path = Path(tmp) / "sec.wav"
                _make_sine_wav(wav_path, seconds=0.5)
                with wav_path.open("rb") as f:
                    self.assertEqual(
                        raw_client.post("/api/transcribe", files={"file": ("sec.wav", f, "audio/wav")}).status_code,
                        403,
                    )
                # cross-site はカスタムヘッダーがあっても 403
                self.assertEqual(
                    raw_client.post(
                        "/api/watch/toggle",
                        headers={"X-Mojiokoshi-Client": "1", "Sec-Fetch-Site": "cross-site"},
                    ).status_code,
                    403,
                )
                # 許可外 Host は 400
                self.assertEqual(
                    raw_client.get("/api/health", headers={"Host": "evil.example.com"}).status_code,
                    400,
                )
                # CF-Connecting-IP 付きでトークン未設定なら 403
                self.assertEqual(
                    raw_client.get("/api/items", headers={"CF-Connecting-IP": "203.0.113.1"}).status_code,
                    403,
                )
                # watch/status と toggle に絶対パスが含まれないこと
                ws = raw_client.get("/api/watch/status").json()
                self.assertEqual(ws["inbox_dir"], "output/watch_inbox")
                self.assertEqual(ws["processed_dir"], "output/watch_inbox/processed")
                wt = raw_client.post("/api/watch/toggle", headers={"X-Mojiokoshi-Client": "1"}).json()
                self.assertEqual(wt["inbox_dir"], "output/watch_inbox")
                self.assertNotIn(":\\", wt["inbox_dir"])

                # alt_model の制御文字除去・64文字制限
                d = out_dir / "20261224_120000_alt"
                d.mkdir()
                (d / "meta.json").write_text(
                    json.dumps(
                        {
                            "id": d.name,
                            "title": "alt.wav",
                            "original_filename": "alt.wav",
                            "folder": "meetings",
                            "created_at": "2026-12-24T12:00:00+09:00",
                            "status": "done",
                            "model": "haas-ja-v1.5",
                            "language": "ja",
                            "device": "auto",
                            "duration": 1.0,
                            "elapsed": 0.1,
                            "audio_file": None,
                            "audio_size_bytes": 0,
                            "segment_count": 1,
                            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
                            "error": None,
                        }
                    ),
                    encoding="utf-8",
                )
                evil_alt = "m\x00\x1b" + ("a" * 100)
                patch_r = raw_client.patch(
                    f"/api/items/{d.name}/segments",
                    headers={"X-Mojiokoshi-Client": "1"},
                    json={"segments": [{"start": 0.0, "end": 1.0, "text": "hi", "alt_model": evil_alt}]},
                )
                self.assertEqual(patch_r.status_code, 200)
                saved_alt = patch_r.json()["segments"][0]["alt_model"]
                self.assertEqual(len(saved_alt), 64)
                self.assertNotIn("\x00", saved_alt)
                self.assertNotIn("\x1b", saved_alt)
            finally:
                app.state.shutdown()

            # 2. トークン設定アプリでの Bearer / Cookie ログイン検証
            auth_app = server.create_app(
                output_dir=out_dir,
                enable_watch=False,
                auth_token="secret-test-token",
                allowed_hosts=["testserver", "*.trycloudflare.com"],
            )
            try:
                c = TestClient(auth_app)
                self.assertEqual(c.get("/api/health").status_code, 200)
                login_page = c.get("/")
                self.assertEqual(login_page.status_code, 200)
                self.assertIn('action="/login"', login_page.text)
                self.assertEqual(c.get("/api/items").status_code, 401)
                self.assertEqual(
                    c.get("/api/items", headers={"Authorization": "Bearer secret-test-token"}).status_code,
                    200,
                )
                # ワイルドカード Host 許可確認
                self.assertEqual(
                    c.get(
                        "/api/items",
                        headers={
                            "Host": "demo-app.trycloudflare.com",
                            "CF-Connecting-IP": "203.0.113.10",
                            "Authorization": "Bearer secret-test-token",
                        },
                    ).status_code,
                    200,
                )
                # 誤トークンログイン
                bad = c.post("/login", data={"token": "wrong"}, follow_redirects=False)
                self.assertEqual(bad.status_code, 401)
                # 正トークンログイン → Cookie 発行 → /api/items 通過
                ok = c.post("/login", data={"token": "secret-test-token"}, follow_redirects=False)
                self.assertEqual(ok.status_code, 303)
                self.assertIn("mojiokoshi_auth", ok.cookies)
                self.assertEqual(c.get("/api/items").status_code, 200)
            finally:
                auth_app.state.shutdown()

    def test_defense_in_depth_rate_limit_validation_headers_and_limits(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output"
            out_dir.mkdir(parents=True, exist_ok=True)

            # 1. 長尺上限（圧縮音声ボム対策）
            wav_path = root / "one_sec.wav"
            _make_sine_wav(wav_path, seconds=1.0)
            with mock.patch.dict(os.environ, {"MOJIOKOSHI_MAX_AUDIO_HOURS": "0.0001"}, clear=False):
                with self.assertRaisesRegex(ValueError, "上限"):
                    transcriber.load_audio_16k_mono(wav_path)

            # 2. normalize_hotwords と YAML frontmatter サニタイズ
            hw = transcriber.normalize_hotwords("--prompt evil " + ("x" * 600))
            self.assertIsNotNone(hw)
            self.assertFalse(hw.startswith("-"))
            self.assertLessEqual(len(hw), 500)
            md = transcriber.build_md(
                {
                    "id": "id1",
                    "title": 'bad\n---"\rtitle',
                    "created_at": "2026-12-24\ninjected: true",
                    "model": "haas-ja-v1.5",
                    "device": "auto",
                    "duration": 1.0,
                },
                [{"start": 0.0, "end": 1.0, "text": "本文"}],
            )
            fm_lines = md.split("---")[1].strip().splitlines()
            self.assertFalse(any(line.startswith("injected:") for line in fm_lines))

            # 3. 429 ブルートフォースロック（IP別）
            auth_app = server.create_app(
                output_dir=out_dir,
                enable_watch=False,
                auth_token="long-secret-token-123456",
            )
            try:
                c = TestClient(auth_app)
                for i in range(4):
                    r = c.post(
                        "/login",
                        data={"token": "wrong"},
                        headers={"CF-Connecting-IP": "198.51.100.1"},
                        follow_redirects=False,
                    )
                    self.assertEqual(r.status_code, 401, f"attempt {i+1}")
                # 5回目で 429 ロック
                r5 = c.post(
                    "/login",
                    data={"token": "wrong"},
                    headers={"CF-Connecting-IP": "198.51.100.1"},
                    follow_redirects=False,
                )
                self.assertEqual(r5.status_code, 429)
                # 以降は正しいトークンでもロック中 429
                r6 = c.get(
                    "/api/items",
                    headers={
                        "CF-Connecting-IP": "198.51.100.1",
                        "Authorization": "Bearer long-secret-token-123456",
                    },
                )
                self.assertEqual(r6.status_code, 429)
                # 別 IP は影響を受けない
                other_ip = c.get(
                    "/api/items",
                    headers={
                        "CF-Connecting-IP": "198.51.100.2",
                        "Authorization": "Bearer long-secret-token-123456",
                    },
                )
                self.assertEqual(other_ip.status_code, 200)
            finally:
                auth_app.state.shutdown()

            # 4. セキュリティヘッダー・不正language拒否・大量チャンク拒否・jobsパス非露出
            def fake_transcribe(input_path, **kwargs):
                segs = [{"start": 0.0, "end": 1.0, "text": "テスト"}]
                return {
                    "txt_path": None,
                    "srt_path": None,
                    "txt_text": "テスト\n",
                    "srt_text": "",
                    "segments": segs,
                    "peaks": [0.5],
                    "duration": 1.0,
                    "elapsed": 0.05,
                    "segment_count": 1,
                    "model": kwargs.get("model_name", "haas-ja-v1.5"),
                    "language": kwargs.get("language", "ja"),
                    "device": kwargs.get("device", "auto"),
                }

            app = server.create_app(output_dir=out_dir, enable_watch=False)
            try:
                with mock.patch.object(server, "transcribe_file", side_effect=fake_transcribe):
                    c = TestClient(app)
                    hdrs = {"X-Mojiokoshi-Client": "1"}

                    # セキュリティヘッダー確認
                    for ep in ("/", "/api/health"):
                        resp = c.get(ep)
                        self.assertEqual(resp.status_code, 200)
                        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
                        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
                        self.assertEqual(resp.headers.get("referrer-policy"), "no-referrer")
                        csp = resp.headers.get("content-security-policy", "")
                        self.assertIn("default-src 'self'", csp)
                        self.assertIn("frame-ancestors 'none'", csp)

                    # 不正 language 拒否
                    with wav_path.open("rb") as f:
                        bad_lang = c.post(
                            "/api/transcribe",
                            headers=hdrs,
                            files={"file": ("one_sec.wav", f, "audio/wav")},
                            data={"model": "haas-ja-v1.5", "language": "--evil"},
                        )
                    self.assertEqual(bad_lang.status_code, 400)

                    # 不正 total_size / 過大 total_chunks 拒否
                    bad_sz = c.post(
                        "/api/upload/init",
                        headers=hdrs,
                        json={"filename": "a.wav", "total_size": -1, "total_chunks": 1},
                    )
                    self.assertEqual(bad_sz.status_code, 400)
                    bad_ch = c.post(
                        "/api/upload/init",
                        headers=hdrs,
                        json={"filename": "a.wav", "total_size": 100, "total_chunks": 99999},
                    )
                    self.assertEqual(bad_ch.status_code, 400)

                    # /api/jobs/{job_id} にローカル絶対パスが含まれないこと（ダウンロードは維持）
                    with wav_path.open("rb") as f:
                        ok_up = c.post(
                            "/api/transcribe",
                            headers=hdrs,
                            files={"file": ("one_sec.wav", f, "audio/wav")},
                            data={"model": "haas-ja-v1.5", "language": "zh-CN"},
                        )
                    self.assertEqual(ok_up.status_code, 200)
                    jid = ok_up.json()["job_id"]
                    job_done = self._wait_job_done(c, jid)
                    self.assertEqual(job_done["status"], "done")
                    self.assertNotIn("txt_path", job_done)
                    self.assertNotIn("srt_path", job_done)
                    self.assertNotIn("md_path", job_done)
                    self.assertEqual(c.get(f"/api/jobs/{jid}/download/txt").status_code, 200)
            finally:
                app.state.shutdown()


if __name__ == "__main__":
    unittest.main()
