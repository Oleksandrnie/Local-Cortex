import json
import io
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

from fastapi import HTTPException

from backend.apps.asr import routes, tasks, whisper


class AudioDecodeIntegrationTests(unittest.TestCase):
    def test_installed_audio_decoder_accepts_pcm_wav(self):
        # Exercise the actual faster-whisper/PyAV boundary without a model.
        from faster_whisper.audio import decode_audio

        audio = io.BytesIO()
        with wave.open(audio, "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            writer.writeframes(bytes(3200))
        audio.seek(0)
        decoded = decode_audio(audio, sampling_rate=16000)
        self.assertEqual(len(decoded), 1600)
        self.assertTrue((decoded == 0).all())


def speech(text=" hello", language="en"):
    segments = [] if not text else [SimpleNamespace(start=0.1, end=1.2, text=text)]
    return iter(segments), SimpleNamespace(language=language)


class AsrTranscriptionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audio = self.root / "audio.wav"
        with wave.open(str(self.audio), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x01\x00\xff\xff" * 800)
        self.settings = SimpleNamespace(
            whisper_backend="faster_whisper",
            whisper_beam_size=5,
            whisper_fallback_language="ru",
            whisper_compute_type="int8",
            whisper_device="cpu",
            whisper_cpp_threads=0,
        )
        self.model = Mock()
        for patcher in (
            patch.object(whisper.config, "SETTINGS", self.settings),
            patch.object(whisper, "_load_model", return_value=self.model),
            patch.object(whisper, "local_model_dir", return_value=self.root / "small"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def transcribe(self, **kwargs):
        return whisper.transcribe_with_fallback(str(self.audio), "small", **kwargs)

    def test_successful_decode_preserves_segments_without_assigning_participants(self):
        self.model.transcribe.return_value = speech()
        result = self.transcribe(prompt_preset="en", beam_size=3)
        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["segments"], [{"start": 0.1, "end": 1.2, "text": "hello"}])
        self.model.transcribe.assert_called_once_with(
            ANY,
            language="en",
            vad_filter=True,
            beam_size=3,
            initial_prompt=None,
        )
        self.assertEqual(self.model.transcribe.call_args.args[0].shape, (1600,))
        self.assertFalse(result["runtime"]["fallback_used"])

    def test_explicit_language_overrides_preset_and_is_retained_on_retry(self):
        self.model.transcribe.side_effect = [speech(""), speech(" quiet speech", "de")]
        result = self.transcribe(prompt_preset="ru", preferred_language="de")
        self.assertEqual(result["text"], "quiet speech")
        self.assertEqual(result["language"], "de")
        attempts = [call.kwargs for call in self.model.transcribe.call_args_list]
        self.assertEqual([attempt["language"] for attempt in attempts], ["de", "de"])
        self.assertEqual([attempt["vad_filter"] for attempt in attempts], [True, False])
        self.assertTrue(result["runtime"]["fallback_used"])
        self.assertFalse(result["runtime"]["vad_enabled"])

    def test_automatic_detection_retries_with_configured_language(self):
        self.model.transcribe.side_effect = [speech(""), speech(" recovered", "ru")]
        result = self.transcribe()
        self.assertEqual(result["text"], "recovered")
        self.assertEqual(
            [call.kwargs["language"] for call in self.model.transcribe.call_args_list],
            [None, "ru"],
        )
        self.assertEqual(len(result["runtime"]["decode_attempts"]), 2)

    def test_automatic_language_can_be_retained_when_retrying_without_vad(self):
        self.settings.whisper_fallback_language = "auto"
        self.model.transcribe.side_effect = [speech(""), speech(" recovered")]
        result = self.transcribe()
        self.assertEqual(result["runtime"]["fallback_language"], "auto")
        self.assertEqual(
            [call.kwargs["language"] for call in self.model.transcribe.call_args_list],
            [None, None],
        )

    def test_empty_audio_exhausts_two_attempts(self):
        self.model.transcribe.side_effect = [speech(""), speech("")]
        result = self.transcribe()
        self.assertEqual(result["text"], "")
        self.assertEqual(result["segments"], [])
        self.assertEqual(self.model.transcribe.call_count, 2)

    def test_digital_silence_never_reaches_model_or_fallback(self):
        with wave.open(str(self.audio), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            writer.writeframes(bytes(3200))
        result = self.transcribe()
        self.model.transcribe.assert_not_called()
        self.assertEqual(result["text"], "")
        self.assertTrue(result["runtime"]["no_speech"])
        self.assertFalse(result["runtime"]["fallback_used"])

    def test_segment_text_keeps_original_spacing(self):
        self.model.transcribe.return_value = (
            iter(
                [
                    SimpleNamespace(start=0, end=1, text="你"),
                    SimpleNamespace(start=1, end=2, text="好"),
                ]
            ),
            SimpleNamespace(language="zh"),
        )
        self.assertEqual(self.transcribe()["text"], "你好")

    def test_decoder_setup_errors_keep_their_cause(self):
        whisper._load_model.side_effect = RuntimeError("unsupported_compute_type")
        with self.assertRaisesRegex(RuntimeError, "^unsupported_compute_type$"):
            self.transcribe()

    def test_invalid_preset_and_missing_audio_fail_before_loading_model(self):
        with self.assertRaisesRegex(ValueError, "invalid_prompt_preset"):
            self.transcribe(prompt_preset="none")
        self.audio.unlink()
        with self.assertRaisesRegex(RuntimeError, "audio_file_missing"):
            self.transcribe()
        whisper._load_model.assert_not_called()

    def test_auto_backend_selects_available_cpp_runtime(self):
        self.settings.whisper_backend = "auto"
        with (
            patch("backend.apps.asr.whisper_cpp.is_whisper_cpp_runtime_ready", return_value=True),
            patch(
                "backend.apps.asr.whisper_cpp.transcribe_with_whisper_cpp",
                return_value={
                    "text": "hello",
                    "segments": [],
                    "language": "en",
                    "runtime": {"elapsed_ms": 12},
                },
            ) as decode,
        ):
            result = self.transcribe()
        whisper._load_model.assert_not_called()
        decode.assert_called_once()
        self.assertEqual(result["runtime"]["backend"], "whisper_cpp")
        self.assertEqual(result["runtime"]["elapsed_ms"], 12)

    def test_auto_backend_uses_faster_whisper_when_cpp_is_unavailable(self):
        self.settings.whisper_backend = "auto"
        self.model.transcribe.return_value = speech()
        with patch("backend.apps.asr.whisper_cpp.is_whisper_cpp_runtime_ready", return_value=False):
            self.assertEqual(self.transcribe()["runtime"]["backend"], "faster_whisper")

    def test_cpp_retry_retains_decoder_diagnostics(self):
        self.settings.whisper_backend = "whisper_cpp"
        with patch("backend.apps.asr.whisper_cpp.transcribe_with_whisper_cpp") as decode:
            decode.side_effect = [
                {"text": "", "segments": [], "runtime": {"elapsed_ms": 1}},
                {
                    "text": "recovered",
                    "segments": [{"start": 0, "end": 1, "text": "recovered"}],
                    "language": "en",
                    "runtime": {"elapsed_ms": 2, "command": ["decoder"]},
                },
            ]
            result = self.transcribe(preferred_language="en")
        self.assertEqual(result["text"], "recovered")
        self.assertEqual(result["runtime"]["elapsed_ms"], 2)
        self.assertEqual(result["runtime"]["command"], ["decoder"])
        self.assertEqual([call.kwargs["use_vad"] for call in decode.call_args_list], [True, False])
        self.assertEqual([call.kwargs["language"] for call in decode.call_args_list], ["en", "en"])

    def test_cpp_no_speech_does_not_retry(self):
        self.settings.whisper_backend = "whisper_cpp"
        with patch("backend.apps.asr.whisper_cpp.transcribe_with_whisper_cpp") as decode:
            decode.return_value = {"text": "", "segments": [], "runtime": {"no_speech": True}}
            result = self.transcribe()
        decode.assert_called_once()
        self.assertTrue(result["runtime"]["no_speech"])
        self.assertFalse(result["runtime"]["fallback_used"])

    def test_cpp_model_error_is_mapped_but_binary_error_is_preserved(self):
        self.settings.whisper_backend = "whisper_cpp"
        with patch("backend.apps.asr.whisper_cpp.transcribe_with_whisper_cpp") as decode:
            decode.side_effect = RuntimeError("WHISPER_CPP_MODEL_NOT_FOUND::small")
            with self.assertRaisesRegex(RuntimeError, "^WHISPER_MODEL_NOT_FOUND::small$"):
                self.transcribe()
            decode.side_effect = RuntimeError("WHISPER_CPP_BINARY_NOT_FOUND::decoder")
            with self.assertRaisesRegex(RuntimeError, "^WHISPER_CPP_BINARY_NOT_FOUND::decoder$"):
                self.transcribe()

    def test_preset_api_accepts_only_supported_languages(self):
        for preset in ("auto", "ru", "en"):
            self.assertEqual(routes._normalize_preset(preset)[0], preset)
        with self.assertRaises(HTTPException) as error:
            routes._normalize_preset("none")
        self.assertEqual(error.exception.status_code, 422)

    def test_sync_and_background_results_share_timestamp_contract(self):
        transcription = {
            "text": "hello",
            "language": "en",
            "segments": [{"start": 0, "end": 1, "text": "hello"}],
            "runtime": {"backend": "faster_whisper"},
        }
        with (
            patch.object(routes, "transcribe_with_fallback", return_value=transcription),
            patch.object(
                tasks,
                "transcribe_with_fallback",
                return_value=transcription,
            ),
            patch.object(routes.db, "create_transcript", return_value={"id": 9}) as save,
        ):
            sync = routes._transcribe_sync(
                tmp_path=str(self.audio),
                source_name="audio.wav",
                model_name="small",
                preset="en",
                preset_value="en",
                language_raw="en",
                preferred_language="en",
                session_id=None,
                profile_id=1,
                store_result=True,
                origin="asr",
                beam_size=3,
                threads=0,
            )
            result_path, error_path = self.root / "result.json", self.root / "error.json"
            tasks._transcription_worker(
                str(self.audio),
                "small",
                "en",
                "en",
                "audio.wav",
                1,
                None,
                True,
                "asr",
                3,
                0,
                str(result_path),
                str(error_path),
            )
            self.assertFalse(error_path.exists())
            background = json.loads(result_path.read_text())
        self.assertEqual(sync, background)
        self.assertEqual(set(sync["segments"][0]), {"start", "end", "text"})
        self.assertEqual(
            set(save.call_args.kwargs),
            {
                "profile_id",
                "session_id",
                "name",
                "content",
                "source_path",
                "language",
                "timeline",
                "labels",
            },
        )


if __name__ == "__main__":
    unittest.main()
