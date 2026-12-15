"""Offline tests for uldas.cloud_backend (no network, no GPU).

Run: python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uldas import cloud_backend as cb  # noqa: E402


def _config(tmp, **kw):
    base = dict(
        show_details=False,
        cloud_arbiter_below=0.75,
        cloud_max_opinions=2,
        cloud_max_rpm_wait_s=0,
        cloud_audio_bitrate="24k",
        cloud_budget={},
        cloud_budget_path=os.path.join(tmp, "budget.json"),
        cloud_cache_path=os.path.join(tmp, "cache.sqlite"),
    )
    base.update(kw)
    return SimpleNamespace(**base)


class FakeProvider(cb._Provider):
    def __init__(self, name, answers, fmt="ogg"):
        super().__init__(f"{name}-model", 5)
        self.name = name
        self.fmt = fmt
        self.answers = list(answers)
        self.calls = 0

    def call(self, data, audio_s):
        self.calls += 1
        ans = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(ans, Exception):
            raise ans
        return dict(ans)


def _speech(lang, p, text="hello there"):
    return {"language": lang, "probs": {lang: p}, "text": text, "kind": "speech"}


def _audio(seed=0, seconds=12):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(16000 * seconds) * 0.1).astype(np.float32)


class CloudWhisperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.enc = mock.patch.object(cb, "encode_audio", return_value=b"OggS")
        self.enc.start()

    def tearDown(self):
        self.enc.stop()

    def _model(self, providers, **kw):
        return cb.CloudWhisper(_config(self.tmp, **kw), ffmpeg="ffmpeg", providers=providers)

    def test_confident_first_provider_stops_cascade(self):
        a = FakeProvider("groq", [_speech("de", 0.95)])
        b = FakeProvider("cloudflare", [_speech("en", 0.99)])
        m = self._model([a, b])
        lang, p, probs = m.detect_language(audio=_audio())
        self.assertEqual((lang, round(p, 2)), ("de", 0.95))
        self.assertEqual((a.calls, b.calls), (1, 0))

    def test_low_confidence_gets_second_opinion_and_is_averaged(self):
        a = FakeProvider("groq", [_speech("es", 0.6)])
        b = FakeProvider("cloudflare", [_speech("es", 0.9)])
        m = self._model([a, b])
        lang, p, _ = m.detect_language(audio=_audio())
        self.assertEqual(lang, "es")
        self.assertAlmostEqual(p, 0.75)
        self.assertEqual((a.calls, b.calls), (1, 1))

    def test_transcribe_reuses_detect_result_without_new_call(self):
        a = FakeProvider("groq", [_speech("fr", 0.97, "bonjour Ã  tous")])
        m = self._model([a])
        audio = _audio()
        m.detect_language(audio=audio)
        segs, info = m.transcribe(audio, language="fr")
        self.assertEqual([s.text for s in segs], ["bonjour Ã  tous"])
        self.assertEqual(info.language, "fr")
        self.assertEqual(a.calls, 1)

    def test_sqlite_cache_survives_new_instance(self):
        a = FakeProvider("groq", [_speech("ja", 0.93)])
        self._model([a]).detect_language(audio=_audio(1))
        a2 = FakeProvider("groq", [_speech("en", 0.99)])
        m2 = self._model([a2])
        lang, _, _ = m2.detect_language(audio=_audio(1))
        self.assertEqual(lang, "ja")
        self.assertEqual(a2.calls, 0)
        self.assertEqual(m2.stats["cache_hits"], 1)

    def test_rate_limit_falls_through_and_cools_down(self):
        a = FakeProvider("groq", [cb._RateLimited(90)])
        b = FakeProvider("cloudflare", [_speech("zh", 0.91)])
        m = self._model([a, b])
        lang, _, _ = m.detect_language(audio=_audio())
        self.assertEqual(lang, "zh")
        ok, _, why = m.ledger.check("groq", 10)
        self.assertFalse(ok)
        self.assertIn("cooling", why)

    def test_rpm_capped_provider_cascades_without_sleeping(self):
        budget = {"groq": {"rpm": 1, "rpd": 0, "audio_s_hour": 0, "audio_s_day": 0}}
        a = FakeProvider("groq", [_speech("en", 0.95)])
        b = FakeProvider("cloudflare", [_speech("en", 0.95)])
        m = self._model([a, b], cloud_budget=budget, cloud_max_rpm_wait_s=30)
        m.detect_language(audio=_audio(1))
        with mock.patch.object(cb.time, "sleep") as slept:
            m.detect_language(audio=_audio(2))
        slept.assert_not_called()
        self.assertEqual((a.calls, b.calls), (1, 1))

    def test_daily_quota_429_blocks_provider_for_the_day(self):
        a = FakeProvider("groq", [cb._RateLimited(-1)])
        b = FakeProvider("cloudflare", [_speech("en", 0.95)])
        m = self._model([a, b])
        m.detect_language(audio=_audio())
        self.assertFalse(m.ledger.check("groq", 10)[0])

    def test_all_providers_unavailable_raises_deferred(self):
        a = FakeProvider("groq", [cb._RateLimited(60)])
        b = FakeProvider("cloudflare", [RuntimeError("HTTP 500")])
        m = self._model([a, b])
        with self.assertRaises(cb.CloudDeferred):
            m.detect_language(audio=_audio())
        self.assertTrue(m.exhausted())

    def test_budget_caps_and_min_billing(self):
        budget = {
            "groq": {"rpd": 2, "rpm": 0, "audio_s_hour": 0, "audio_s_day": 0, "min_bill_s": 10}
        }
        a = FakeProvider("groq", [_speech("en", 0.95)])
        m = self._model([a], cloud_budget=budget)
        m.detect_language(audio=_audio(1, seconds=4))
        m.detect_language(audio=_audio(2, seconds=4))
        with open(os.path.join(self.tmp, "budget.json")) as fh:
            data = json.load(fh)
        self.assertEqual(data["groq"]["requests"], 2)
        self.assertEqual(data["groq"]["audio_s"], 20.0)  # 2 Ã 10 s minimum
        with self.assertRaises(cb.CloudDeferred):
            m.detect_language(audio=_audio(3, seconds=4))

    def test_auth_error_disables_provider(self):
        a = FakeProvider("groq", [cb._AuthError("groq: HTTP 401")])
        b = FakeProvider("cloudflare", [_speech("de", 0.9)])
        m = self._model([a, b])
        m.detect_language(audio=_audio(1))
        m.detect_language(audio=_audio(2))
        self.assertEqual(a.calls, 1)

    def test_no_credentials_raises_at_init(self):
        class Off(FakeProvider):
            def available(self):
                return False

        with self.assertRaises(RuntimeError):
            self._model([Off("groq", [_speech("en", 1)])])


class ParsingTests(unittest.TestCase):
    def test_language_mapping(self):
        self.assertEqual(cb.to_whisper_code("English"), "en")
        self.assertEqual(cb.to_whisper_code("zh-CN"), "zh")
        self.assertEqual(cb.to_whisper_code("cmn"), "zh")
        self.assertEqual(cb.to_whisper_code("Cantonese"), "yue")
        self.assertEqual(cb.to_whisper_code("javanese"), "jw")
        self.assertIsNone(cb.to_whisper_code("none"))

    def test_non_speech_text(self):
        for t in ("", "\u266a \u266a", "[Music]", "...", "(applause)"):
            self.assertTrue(cb._non_speech_text(t), t)
        self.assertFalse(cb._non_speech_text("Where are you going?"))

    def _resp(self, status=200, body=None, headers=None, text=""):
        r = mock.Mock()
        r.status_code = status
        r.headers = headers or {}
        r.text = text or json.dumps(body or {})
        r.json.return_value = body or {}
        return r

    def test_groq_verbose_json_parsing(self):
        body = {
            "language": "german",
            "text": "Wir mÃ¼ssen jetzt sofort nach Hause gehen, es wird dunkel.",
            "segments": [
                {"start": 0, "end": 5, "avg_logprob": -0.1, "no_speech_prob": 0.01}
            ],
        }
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "x"}), mock.patch.object(
            cb.requests, "post", return_value=self._resp(body=body)
        ):
            res = cb.GroqProvider("whisper-large-v3-turbo", 5).call(b"x", 5)
        self.assertEqual(res["language"], "de")
        self.assertGreater(res["probs"]["de"], 0.9)

    def test_groq_music_maps_to_non_speech(self):
        body = {"language": "english", "text": "âª", "segments": [{"start": 0, "end": 5, "avg_logprob": -1.2, "no_speech_prob": 0.9}]}
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "x"}), mock.patch.object(
            cb.requests, "post", return_value=self._resp(body=body)
        ):
            res = cb.GroqProvider("m", 5).call(b"x", 5)
        self.assertEqual(res["language"], cb.NON_SPEECH)

    def test_cloudflare_parsing(self):
        body = {
            "result": {
                "text": "Â¿DÃ³nde estÃ¡ el hotel que reservamos ayer por la tarde?",
                "transcription_info": {"language": "es", "language_probability": 0.88},
            }
        }
        env = {"CLOUDFLARE_API_TOKEN": "x", "CLOUDFLARE_ACCOUNT_ID": "y"}
        with mock.patch.dict(os.environ, env), mock.patch.object(
            cb.requests, "post", return_value=self._resp(body=body)
        ):
            res = cb.CloudflareProvider("@cf/openai/whisper-large-v3-turbo", 5).call(b"x", 5)
        self.assertEqual(res["language"], "es")
        self.assertGreaterEqual(res["probs"]["es"], 0.88)

    def test_gemini_singing_is_non_speech(self):
        out = {"language": "en", "kind": "singing", "confidence": 0.8}
        body = {"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}]}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "x"}), mock.patch.object(
            cb.requests, "post", return_value=self._resp(body=body)
        ):
            res = cb.GeminiProvider("gemini-3.5-flash-lite", 5).call(b"x", 5)
        self.assertEqual(res["language"], cb.NON_SPEECH)

    def test_429_daily_vs_transient(self):
        r = self._resp(429, headers={"retry-after": "7"}, text="slow down")
        with self.assertRaises(cb._RateLimited) as ctx:
            cb._raise_for(r, "groq")
        self.assertEqual(ctx.exception.retry_after, 7.0)
        r = self._resp(429, text="Rate limit reached: requests per day (RPD)")
        with self.assertRaises(cb._RateLimited) as ctx:
            cb._raise_for(r, "groq")
        self.assertEqual(ctx.exception.retry_after, -1)

    def test_text_crosscheck_disagreement_caps_confidence(self):
        probs = cb._combine_with_text(
            "en", 0.95, "Das ist ein ganz normaler deutscher Satz Ã¼ber das Wetter heute."
        )
        self.assertLessEqual(probs["en"], 0.5)
        self.assertIn("de", probs)


class DeferredTrackingTests(unittest.TestCase):
    def test_deferred_files_json_roundtrip(self):
        from uldas.tracking import ProcessingTracker

        tmp = tempfile.mkdtemp()
        ProcessingTracker.save_deferred_files_json(
            tmp,
            [
                {"original_file": "/m/a.mkv", "deferred_tracks": [0]},
                {"original_file": "/m/b.mkv", "deferred_tracks": []},
            ],
        )
        with open(os.path.join(tmp, "deferred_files.json")) as fh:
            data = json.load(fh)
        self.assertEqual(list(data), ["/m/a.mkv"])
        ProcessingTracker.save_deferred_files_json(
            tmp, [{"original_file": "/m/a.mkv", "deferred_tracks": []}]
        )
        with open(os.path.join(tmp, "deferred_files.json")) as fh:
            data = json.load(fh)
        self.assertEqual(data, {})


class FakeLocal:
    """Simple local fallback that pretends to detect French with high confidence."""

    def detect_language(self, audio, **kwargs):
        return ("fr", 0.94, [("fr", 0.94)])

    def transcribe(self, audio, language=None, **kwargs):
        return [mock.Mock(text="bonjour")], None


class LocalFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.enc = mock.patch.object(cb, "encode_audio", return_value=b"OggS")
        self.enc.start()

    def tearDown(self):
        self.enc.stop()

    def test_local_fallback_when_cloud_fails(self):
        # Provider that always raises an error, forcing fallback.
        failing_provider = FakeProvider("groq", [RuntimeError("cloud failure")])
        cfg = _config(self.tmp, cloud_fallback="local")
        model = cb.CloudWhisper(
            cfg,
            ffmpeg="ffmpeg",
            providers=[failing_provider],
            local_loader=lambda: FakeLocal(),
        )
        # Should not be exhausted because fallback succeeds.
        result = model.detect_language(audio=_audio())
        self.assertFalse(model.exhausted())
        self.assertEqual(result[0], "fr")
        self.assertAlmostEqual(result[1], 0.94, places=2)
        self.assertEqual(model.stats.get("local_fallbacks", 0), 1)

    def test_cloud_providers_env_override(self):
        cfg = _config(self.tmp, cloud_providers=["groq"], cloud_fallback="defer")
        env = {"CLOUD_PROVIDERS": "cloudflare, gemini, groq", "CLOUD_FALLBACK": "local",
               "GROQ_API_KEY": "g", "CLOUDFLARE_API_TOKEN": "t",
               "CLOUDFLARE_ACCOUNT_ID": "a", "GEMINI_API_KEY": "k"}
        with mock.patch.dict(os.environ, env):
            cw = cb.CloudWhisper(cfg, ffmpeg="ffmpeg", local_loader=lambda: FakeLocal())
            self.assertEqual([p.name for p in cw.providers], ["cloudflare", "gemini", "gemini", "groq"])
            self.assertEqual(cb.effective_cloud_fallback(cfg), "local")


if __name__ == "__main__":
    unittest.main()