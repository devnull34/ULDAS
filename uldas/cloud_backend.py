#file: uldas/cloud_backend.py
"""Cloud Whisper backend: language ID through free-tier cloud APIs.

``device: cloud`` swaps the local Whisper model for :class:`CloudWhisper`.
It implements the two calls ``audio.py`` makes on a Whisper model:

* ``detect_language(audio=chunk)`` → ``(language, probability, all_probs)``
* ``transcribe(audio, language=…, **kw)`` → ``(segments, info)``

so the rest of ULDAS — sampling, local Silero VAD (CPU), the pooled
decision, zxx logic, tracking, the WebUI — is unchanged.  No GPU is used.

Each 30 s window of speech-only audio (VAD already ran locally) is encoded
to 16 kHz mono Opus (~100 KB) and sent through a provider cascade::

    groq (whisper-large-v3-turbo) → cloudflare (whisper-large-v3-turbo)
      → gemini (native audio, arbiter) → [kia subgen, optional]

The next provider is asked for a second opinion only when the first
answer is below ``cloud_arbiter_below``; opinions are averaged.  Results
are cached in SQLite by a hash of the audio, and a persistent ledger
enforces per-provider RPM / daily request / audio-second budgets.  When
no provider can answer (quota spent, cooling down, unreachable) the
backend raises :class:`CloudDeferred`; the detector then defers the
track to the next run instead of marking it failed or processed.

API keys come from the environment only (never config.yml):
``GROQ_API_KEY``, ``CLOUDFLARE_API_TOKEN`` + ``CLOUDFLARE_ACCOUNT_ID``,
``GEMINI_API_KEY`` (or ``AISTUDIO_API_KEY`` / ``GOOGLE_API_KEY``).
"""

import base64
import hashlib
import json
import logging
import math
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CACHE_VERSION = "v1"
# Whisper's language ID answers Latin for music; audio.py treats it as
# non-speech.  Providers report music / singing / empty transcripts with it.
NON_SPEECH = "la"
# Benchmarked order: groq (~0.6 s) → cloudflare (~2 s, no burst cap)
# → gemini (~6 s); then the configured fallback (local OpenVINO / kia / defer).
DEFAULT_PROVIDERS = ("groq", "cloudflare", "gemini")
DEFAULT_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")
_TEXT_CACHE_MAX = 256

# Whisper language names (as returned by OpenAI-style verbose_json) → codes.
WHISPER_LANGUAGES = {
    "english": "en", "chinese": "zh", "german": "de", "spanish": "es",
    "russian": "ru", "korean": "ko", "french": "fr", "japanese": "ja",
    "portuguese": "pt", "turkish": "tr", "polish": "pl", "catalan": "ca",
    "dutch": "nl", "arabic": "ar", "swedish": "sv", "italian": "it",
    "indonesian": "id", "hindi": "hi", "finnish": "fi", "vietnamese": "vi",
    "hebrew": "he", "ukrainian": "uk", "greek": "el", "malay": "ms",
    "czech": "cs", "romanian": "ro", "danish": "da", "hungarian": "hu",
    "tamil": "ta", "norwegian": "no", "thai": "th", "urdu": "ur",
    "croatian": "hr", "bulgarian": "bg", "lithuanian": "lt", "latin": "la",
    "maori": "mi", "malayalam": "ml", "welsh": "cy", "slovak": "sk",
    "telugu": "te", "persian": "fa", "latvian": "lv", "bengali": "bn",
    "serbian": "sr", "azerbaijani": "az", "slovenian": "sl", "kannada": "kn",
    "estonian": "et", "macedonian": "mk", "breton": "br", "basque": "eu",
    "icelandic": "is", "armenian": "hy", "nepali": "ne", "mongolian": "mn",
    "bosnian": "bs", "kazakh": "kk", "albanian": "sq", "swahili": "sw",
    "galician": "gl", "marathi": "mr", "punjabi": "pa", "sinhala": "si",
    "khmer": "km", "shona": "sn", "yoruba": "yo", "somali": "so",
    "afrikaans": "af", "occitan": "oc", "georgian": "ka", "belarusian": "be",
    "tajik": "tg", "sindhi": "sd", "gujarati": "gu", "amharic": "am",
    "yiddish": "yi", "lao": "lo", "uzbek": "uz", "faroese": "fo",
    "haitian creole": "ht", "pashto": "ps", "turkmen": "tk", "nynorsk": "nn",
    "maltese": "mt", "sanskrit": "sa", "luxembourgish": "lb", "myanmar": "my",
    "tibetan": "bo", "tagalog": "tl", "malagasy": "mg", "assamese": "as",
    "tatar": "tt", "hawaiian": "haw", "lingala": "ln", "hausa": "ha",
    "bashkir": "ba", "javanese": "jw", "sundanese": "su", "cantonese": "yue",
    # aliases
    "burmese": "my", "valencian": "ca", "flemish": "nl", "haitian": "ht",
    "letzeburgesch": "lb", "pushto": "ps", "panjabi": "pa", "moldavian": "ro",
    "moldovan": "ro", "sinhalese": "si", "castilian": "es", "mandarin": "zh",
    "norwegian bokmal": "no", "bokmal": "no", "filipino": "tl",
}
_CODES = set(WHISPER_LANGUAGES.values())
_ISO3_TO_WHISPER = {"cmn": "zh", "zho": "zh", "chi": "zh", "nob": "no",
                    "nor": "no", "fil": "tl", "jav": "jw", "jv": "jw",
                    "iw": "he", "in": "id"}

# Conservative free-tier defaults; override per provider with
# ``cloud_budget: {groq: {rpd: 1000}}``.  0 = unlimited.
DEFAULT_BUDGETS = {
    "groq":       {"rpm": 20, "rpd": 2000, "audio_s_hour": 7200,
                   "audio_s_day": 28800, "min_bill_s": 10},
    "cloudflare": {"rpm": 60, "rpd": 2000, "audio_s_hour": 0,
                   "audio_s_day": 12000, "min_bill_s": 0},
    "gemini":     {"rpm": 10, "rpd": 200, "audio_s_hour": 0,
                   "audio_s_day": 6000, "min_bill_s": 0},
    "kia":        {"rpm": 0, "rpd": 0, "audio_s_hour": 0,
                   "audio_s_day": 0, "min_bill_s": 0},
}


class CloudDeferred(RuntimeError):
    """No provider can answer now (quota, cooldown, outage): retry later."""


class _RateLimited(Exception):
    def __init__(self, retry_after: float):
        super().__init__(f"rate limited, retry after {retry_after:.0f}s")
        self.retry_after = retry_after


class _AuthError(Exception):
    pass


def to_whisper_code(value: Optional[str]) -> Optional[str]:
    """Map a language name or ISO code from any provider to Whisper's code."""
    if not value:
        return None
    v = str(value).strip().lower().replace("_", "-")
    if v in WHISPER_LANGUAGES:
        return WHISPER_LANGUAGES[v]
    base = v.split("-")[0]
    if base in _ISO3_TO_WHISPER:
        return _ISO3_TO_WHISPER[base]
    if base in _CODES:
        return base
    return WHISPER_LANGUAGES.get(base)


def _text_language(text: str) -> Optional[Tuple[str, float]]:
    """Local (CPU) language of a transcript via langdetect, or None."""
    letters = sum(ch.isalpha() for ch in text or "")
    if letters < 25:
        return None
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(text)[0]
    except Exception:
        return None
    code = to_whisper_code(best.lang)
    return (code, float(best.prob)) if code else None


def _combine_with_text(lang: str, p_audio: float, text: str) -> Dict[str, float]:
    """Cross-check an audio verdict against the transcript's text language.

    Agreement lifts the confidence; a confident disagreement caps it so the
    pooled decision (or the next provider) has to settle the track.
    """
    probs = {lang: p_audio}
    tl = _text_language(text)
    if not tl or lang == NON_SPEECH:
        return probs
    t_lang, p_text = tl
    if t_lang == lang:
        probs[lang] = min(0.99, 1 - (1 - p_audio) * (1 - 0.9 * p_text))
    elif p_text >= 0.9:
        probs[lang] = min(p_audio, 0.5)
        probs[t_lang] = max(probs.get(t_lang, 0.0), 0.4 * p_text)
    return probs


def _non_speech_text(text: str) -> bool:
    """Empty or symbol-only transcripts (♪, [Music], …) mean no speech."""
    t = (text or "").strip()
    if not t:
        return True
    stripped = t.strip("♪♫ .-[]()*").lower()
    return not any(ch.isalpha() for ch in stripped) or stripped in {
        "music", "applause", "laughter", "silence", "instrumental"}


# ── Budget ledger ────────────────────────────────────────────────────────
class BudgetLedger:
    """Persistent per-provider usage ledger with RPM and cooldown tracking.

    Daily/hourly counters and cooldowns survive restarts (JSON file);
    the RPM window is in memory.
    """

    def __init__(self, path: str, overrides: Optional[dict] = None):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.limits = {p: dict(v) for p, v in DEFAULT_BUDGETS.items()}
        for prov, vals in (overrides or {}).items():
            self.limits.setdefault(prov, dict(DEFAULT_BUDGETS["kia"]))
            self.limits[prov].update(vals or {})
        self._minute: Dict[str, deque] = {}
        self.data = self._load()

    def _load(self) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, indent=1)
            os.replace(tmp, self.path)
        except OSError as exc:
            logger.warning("Could not save cloud budget ledger: %s", exc)

    @staticmethod
    def _day() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    @staticmethod
    def _hour() -> str:
        return time.strftime("%Y-%m-%dT%H", time.gmtime())

    def _entry(self, prov: str) -> dict:
        e = self.data.setdefault(prov, {})
        if e.get("day") != self._day():
            e.update(day=self._day(), requests=0, audio_s=0.0)
        if e.get("hour") != self._hour():
            e.update(hour=self._hour(), hour_audio_s=0.0)
        return e

    def billed(self, prov: str, audio_s: float) -> float:
        return max(audio_s, float(self.limits.get(prov, {}).get("min_bill_s", 0)))

    def check(self, prov: str, audio_s: float) -> Tuple[bool, float, str]:
        """(allowed, wait_seconds, reason).  wait > 0 only for the RPM cap."""
        lim = self.limits.get(prov, {})
        with self.lock:
            e = self._entry(prov)
            now = time.time()
            if e.get("cooldown_until", 0) > now:
                return False, 0.0, f"cooling down {e['cooldown_until'] - now:.0f}s"
            bill = self.billed(prov, audio_s)
            if lim.get("rpd") and e["requests"] >= lim["rpd"]:
                return False, 0.0, "daily request cap"
            if lim.get("audio_s_day") and e["audio_s"] + bill > lim["audio_s_day"]:
                return False, 0.0, "daily audio cap"
            if (lim.get("audio_s_hour")
                    and e["hour_audio_s"] + bill > lim["audio_s_hour"]):
                return False, 0.0, "hourly audio cap"
            rpm = lim.get("rpm") or 0
            if rpm:
                q = self._minute.setdefault(prov, deque())
                while q and now - q[0] >= 60:
                    q.popleft()
                if len(q) >= rpm:
                    return True, 60 - (now - q[0]) + 0.05, "rpm"
            return True, 0.0, ""

    def record(self, prov: str, audio_s: float) -> None:
        with self.lock:
            e = self._entry(prov)
            bill = self.billed(prov, audio_s)
            e["requests"] += 1
            e["audio_s"] = round(e["audio_s"] + bill, 2)
            e["hour_audio_s"] = round(e["hour_audio_s"] + bill, 2)
            self._minute.setdefault(prov, deque()).append(time.time())
            self._save()

    def cooldown(self, prov: str, seconds: float, reason: str = "") -> None:
        with self.lock:
            e = self._entry(prov)
            e["cooldown_until"] = time.time() + max(1.0, seconds)
            e["cooldown_reason"] = reason
            self._save()

    def exhaust_today(self, prov: str) -> None:
        """Provider said its daily quota is gone: block it until tomorrow."""
        with self.lock:
            e = self._entry(prov)
            lim = self.limits.setdefault(prov, {})
            e["requests"] = max(e["requests"], lim.get("rpd") or 10 ** 9)
            self._save()


# ── Cache ────────────────────────────────────────────────────────────────
class ResultCache:
    """SQLite cache of provider answers keyed by an audio hash."""

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS results ("
            " key TEXT PRIMARY KEY, provider TEXT, model TEXT,"
            " result TEXT, created REAL)")
        self.db.commit()

    def get(self, key: str) -> Optional[dict]:
        with self.lock:
            row = self.db.execute("SELECT result FROM results WHERE key=?",
                                  (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, provider: str, model: str, result: dict) -> None:
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?)",
                (key, provider, model, json.dumps(result), time.time()))
            self.db.commit()

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass


# ── Encoding ─────────────────────────────────────────────────────────────
def encode_audio(ffmpeg: str, audio: np.ndarray, fmt: str = "ogg",
                 bitrate: str = "24k") -> bytes:
    """Encode 16 kHz mono float32 PCM to Opus/OGG (or MP3) in memory."""
    codec = (["-c:a", "libopus", "-application", "voip", "-f", "ogg"]
             if fmt == "ogg" else ["-c:a", "libmp3lame", "-f", "mp3"])
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "f32le",
           "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
           *codec, "-b:a", bitrate, "pipe:1"]
    proc = subprocess.run(cmd, input=np.asarray(audio, dtype=np.float32).tobytes(),
                          capture_output=True, timeout=120)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("ffmpeg encode failed: "
                           + proc.stderr.decode(errors="replace")[-300:])
    return proc.stdout


def audio_hash(audio: np.ndarray) -> str:
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return hashlib.sha256((pcm * 32767).astype(np.int16).tobytes()).hexdigest()


# ── Providers ────────────────────────────────────────────────────────────
def _raise_for(resp: requests.Response, name: str) -> None:
    if resp.status_code == 429:
        try:
            retry = float(resp.headers.get("retry-after", 60))
        except ValueError:
            retry = 60.0
        body = resp.text[:300].lower()
        if "per day" in body or "daily" in body or "rpd" in body or "quota" in body:
            raise _RateLimited(-1)          # -1 = daily quota gone
        raise _RateLimited(retry)
    if resp.status_code in (401, 403):
        raise _AuthError(f"{name}: HTTP {resp.status_code}")
    if resp.status_code >= 400:
        raise RuntimeError(f"{name}: HTTP {resp.status_code}: {resp.text[:200]}")


class _Provider:
    name = "base"
    fmt = "ogg"

    def __init__(self, model: str, timeout: float):
        self.model = model
        self.timeout = timeout

    def available(self) -> bool:
        return True

    def call(self, data: bytes, audio_s: float) -> dict:
        raise NotImplementedError


class GroqProvider(_Provider):
    name = "groq"
    URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, model, timeout):
        super().__init__(model, timeout)
        self.key = os.environ.get("GROQ_API_KEY", "")

    def available(self):
        return bool(self.key)

    def call(self, data, audio_s):
        resp = requests.post(
            self.URL, headers={"Authorization": f"Bearer {self.key}"},
            files={"file": ("window.ogg", data, "audio/ogg")},
            data={"model": self.model, "response_format": "verbose_json",
                  "temperature": "0"},
            timeout=self.timeout)
        _raise_for(resp, self.name)
        j = resp.json()
        text = (j.get("text") or "").strip()
        lang = to_whisper_code(j.get("language"))
        lp, ns = -1.0, 0.5
        dur = lp_sum = ns_sum = 0.0
        for seg in j.get("segments") or []:
            w = max(0.01, seg.get("end", 0) - seg.get("start", 0))
            dur += w
            lp_sum += seg.get("avg_logprob", -1.0) * w
            ns_sum += seg.get("no_speech_prob", 0.0) * w
        if dur > 0:
            lp, ns = lp_sum / dur, ns_sum / dur
        p_audio = max(0.0, min(1.0, math.exp(lp) * (1 - ns)))
        if not lang or _non_speech_text(text) or ns > 0.8:
            return {"language": NON_SPEECH, "probs": {NON_SPEECH: 0.9},
                    "text": text, "kind": "non-speech"}
        return {"language": lang, "probs": _combine_with_text(lang, p_audio, text),
                "text": text, "kind": "speech",
                "detail": {"avg_logprob": round(lp, 3), "no_speech": round(ns, 3)}}


class CloudflareProvider(_Provider):
    name = "cloudflare"
    fmt = "mp3"

    def __init__(self, model, timeout):
        super().__init__(model, timeout)
        self.key = os.environ.get("CLOUDFLARE_API_TOKEN", "") or os.environ.get(
            "CLOUDFLARE_API_KEY", "")
        self.account = (os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
                        or os.environ.get("CF_ACCOUNT_ID", ""))

    def available(self):
        return bool(self.key and self.account)

    def call(self, data, audio_s):
        url = (f"https://api.cloudflare.com/client/v4/accounts/{self.account}"
               f"/ai/run/{self.model}")
        resp = requests.post(
            url, headers={"Authorization": f"Bearer {self.key}"},
            json={"audio": base64.b64encode(data).decode(), "task": "transcribe"},
            timeout=self.timeout)
        _raise_for(resp, self.name)
        j = resp.json().get("result") or {}
        info = j.get("transcription_info") or {}
        text = (j.get("text") or "").strip()
        lang = to_whisper_code(info.get("language"))
        p = float(info.get("language_probability") or 0.0)
        if not lang or _non_speech_text(text):
            return {"language": NON_SPEECH, "probs": {NON_SPEECH: 0.9},
                    "text": text, "kind": "non-speech"}
        return {"language": lang, "probs": _combine_with_text(lang, p, text),
                "text": text, "kind": "speech"}


GEMINI_PROMPT = (
    "Identify the spoken language in this audio clip from a film or TV "
    "soundtrack. Respond with JSON only. 'language' is the ISO 639-1 code "
    "of the dialogue (use 'yue' for Cantonese, 'zh' for Mandarin), or "
    "'none' when there is no intelligible speech. 'kind' is 'speech' when "
    "people talk, 'singing' when the voice is sung lyrics, 'music' for "
    "instrumental music, 'silence' for silence/noise/effects. 'confidence' "
    "is 0..1. 'transcript' is at most the first 20 words of dialogue.")
GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "language": {"type": "STRING"},
        "kind": {"type": "STRING",
                 "enum": ["speech", "singing", "music", "silence"]},
        "confidence": {"type": "NUMBER"},
        "transcript": {"type": "STRING"},
    },
    "required": ["language", "kind", "confidence"],
}


class GeminiProvider(_Provider):
    name = "gemini"

    def __init__(self, model, timeout):
        super().__init__(model, timeout)
        self.key = (os.environ.get("GEMINI_API_KEY", "")
                    or os.environ.get("AISTUDIO_API_KEY", "")
                    or os.environ.get("GOOGLE_API_KEY", ""))

    def available(self):
        return bool(self.key)

    def call(self, data, audio_s):
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent")
        body = {
            "contents": [{"parts": [
                {"inline_data": {"mime_type": "audio/ogg",
                                 "data": base64.b64encode(data).decode()}},
                {"text": GEMINI_PROMPT}]}],
            "generationConfig": {"temperature": 0,
                                 "responseMimeType": "application/json",
                                 "responseSchema": GEMINI_SCHEMA},
        }
        resp = requests.post(url, headers={"x-goog-api-key": self.key},
                             json=body, timeout=self.timeout)
        _raise_for(resp, self.name)
        cand = (resp.json().get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or [{}]
        out = json.loads("".join(p.get("text", "") for p in parts) or "{}")
        kind = out.get("kind", "speech")
        conf = max(0.0, min(1.0, float(out.get("confidence") or 0.0)))
        lang = to_whisper_code(out.get("language"))
        text = (out.get("transcript") or "").strip()
        if kind != "speech" or not lang:
            return {"language": NON_SPEECH, "probs": {NON_SPEECH: max(conf, 0.5)},
                    "text": text, "kind": kind}
        return {"language": lang, "probs": {lang: conf}, "text": text,
                "kind": "speech"}


class KiaSubgenProvider(_Provider):
    """whisper-asr-webservice / subgen ``/detect-language`` on the KIA node."""
    name = "kia"

    def __init__(self, url, timeout):
        super().__init__("subgen", timeout)
        self.url = (url or "").rstrip("/")

    def available(self):
        return bool(self.url)

    def call(self, data, audio_s):
        resp = requests.post(f"{self.url}/detect-language",
                             params={"encode": "true"},
                             files={"audio_file": ("window.ogg", data, "audio/ogg")},
                             timeout=max(self.timeout, 300))
        _raise_for(resp, self.name)
        j = resp.json()
        lang = to_whisper_code(j.get("language_code") or j.get("detected_language"))
        conf = float(j.get("confidence") or j.get("language_probability") or 0.8)
        if not lang:
            raise RuntimeError("kia: no language in response")
        return {"language": lang, "probs": {lang: conf}, "text": "",
                "kind": "speech" if lang != NON_SPEECH else "non-speech"}


def effective_cloud_fallback(config) -> str:
    env_fb = os.environ.get("CLOUD_FALLBACK", "").strip().lower()
    if env_fb in ("defer", "kia", "local"):
        return env_fb
    return str(getattr(config, "cloud_fallback", "defer")).lower()


# ── Backend ──────────────────────────────────────────────────────────────
class CloudWhisper:
    """Drop-in replacement for a Whisper model that asks cloud APIs."""

    # audio.py reads these to cut the windows sent per sample / full track.
    max_sample_windows = 1
    max_full_track_windows = 3

    def __init__(self, config, ffmpeg: Optional[str] = None,
                 providers: Optional[List[_Provider]] = None,
                 local_loader=None):
        self.config = config
        self.ffmpeg = ffmpeg or "ffmpeg"
        self.bitrate = str(getattr(config, "cloud_audio_bitrate", "24k"))
        self.arbiter_below = float(getattr(config, "cloud_arbiter_below", 0.75))
        self.max_opinions = int(getattr(config, "cloud_max_opinions", 2))
        self.max_rpm_wait = float(getattr(config, "cloud_max_rpm_wait_s", 30))
        self.show = bool(getattr(config, "show_details", False))
        self.ledger = BudgetLedger(
            getattr(config, "cloud_budget_path", "config/cloud_budget.json"),
            getattr(config, "cloud_budget", None) or {})
        self.cache = ResultCache(
            getattr(config, "cloud_cache_path", "config/cloud_cache.sqlite"))
        self.fallback = effective_cloud_fallback(config)
        self.providers = providers if providers is not None else self._build()
        self._disabled: set = set()
        self._texts: Dict[str, dict] = {}
        self._deferred = False
        self._local_loader = local_loader
        self._use_local = local_loader is not None and self.fallback == "local"
        self._local_model = None
        self._local_lock = threading.Lock()
        self.stats = {"calls": 0, "cache_hits": 0, "deferred": 0, "local_fallbacks": 0}
        if not any(p.available() for p in self.providers):
            raise RuntimeError(
                "device: cloud but no provider has credentials "
                "(set GROQ_API_KEY, CLOUDFLARE_API_TOKEN+CLOUDFLARE_ACCOUNT_ID "
                "or GEMINI_API_KEY)")

    @property
    def description(self) -> str:
        names = [f"{p.name}:{p.model}" for p in self.providers if p.available()]
        return "cloud [" + " → ".join(names) + "]"

    def _build(self) -> List[_Provider]:
        c = self.config
        timeout = float(getattr(c, "cloud_timeout_seconds", 60))
        env_order = os.environ.get("CLOUD_PROVIDERS", "").strip()
        if env_order:
            order = [p.strip().lower() for p in env_order.split(",") if p.strip()]
        else:
            order = list(getattr(c, "cloud_providers", None) or DEFAULT_PROVIDERS)
        if self.fallback == "kia" and "kia" not in order:
            order.append("kia")
        out: List[_Provider] = []
        for name in order:
            if name == "groq":
                out.append(GroqProvider(
                    getattr(c, "cloud_groq_model", "whisper-large-v3-turbo"), timeout))
            elif name == "cloudflare":
                out.append(CloudflareProvider(
                    getattr(c, "cloud_cloudflare_model",
                            "@cf/openai/whisper-large-v3-turbo"), timeout))
            elif name == "gemini":
                for m in (getattr(c, "cloud_gemini_models", None)
                          or DEFAULT_GEMINI_MODELS):
                    out.append(GeminiProvider(m, timeout))
            elif name == "kia":
                out.append(KiaSubgenProvider(getattr(c, "cloud_kia_url", ""), timeout))
            else:
                logger.warning("Unknown cloud provider '%s' ignored", name)
        return out

    # ── state ────────────────────────────────────────────────────────────
    def _usable(self, prov: _Provider) -> bool:
        return prov.name not in self._disabled and prov.available()

    def exhausted(self) -> bool:
        """True when no provider can take even a 10 s window right now."""
        if self._use_local:
            return False
        for p in self.providers:
            if not self._usable(p):
                continue
            ok, wait, _ = self.ledger.check(p.name, 10.0)
            if ok and wait <= self.max_rpm_wait:
                return False
        return True

    # ── the cascade ──────────────────────────────────────────────────────
    def _ask(self, prov: _Provider, audio: np.ndarray, digest: str,
             audio_s: float, encoded: Dict[str, bytes],
             throttled: Optional[list] = None) -> Optional[dict]:
        """One provider's answer, or None.  An RPM-capped provider is parked
        in ``throttled`` (when given) instead of sleeping, so the cascade
        moves straight on to the next provider."""
        key = f"{digest}:{prov.name}:{prov.model}:{CACHE_VERSION}"
        hit = self.cache.get(key)
        if hit is not None:
            self.stats["cache_hits"] += 1
            hit["cached"] = True
            return hit
        ok, wait, why = self.ledger.check(prov.name, audio_s)
        if not ok:
            if self.show:
                logger.info("cloud: skip %s (%s)", prov.name, why)
            return None
        if wait > 0:
            if wait > self.max_rpm_wait:
                if self.show:
                    logger.info("cloud: skip %s (rpm, %.0fs wait)", prov.name, wait)
                return None
            if throttled is not None:
                throttled.append((wait, len(throttled), prov))
                return None
            time.sleep(wait)
        if prov.fmt not in encoded:
            encoded[prov.fmt] = encode_audio(self.ffmpeg, audio, prov.fmt,
                                             self.bitrate)
        started = time.monotonic()
        try:
            res = prov.call(encoded[prov.fmt], audio_s)
        except _RateLimited as exc:
            if exc.retry_after < 0:
                logger.warning("cloud: %s daily quota exhausted", prov.name)
                self.ledger.exhaust_today(prov.name)
            else:
                logger.warning("cloud: %s rate limited for %.0fs",
                               prov.name, exc.retry_after)
                self.ledger.cooldown(prov.name, exc.retry_after, "429")
            return None
        except _AuthError as exc:
            logger.error("cloud: %s – disabled for this run", exc)
            self._disabled.add(prov.name)
            return None
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            logger.warning("cloud: %s failed (%s) – cooling down 120s",
                           prov.name, exc)
            self.ledger.cooldown(prov.name, 120, str(exc)[:120])
            return None
        self.ledger.record(prov.name, audio_s)
        self.stats["calls"] += 1
        res.update(provider=prov.name, model=prov.model,
                   latency_s=round(time.monotonic() - started, 2))
        self.cache.put(key, prov.name, prov.model, res)
        return res

    def _remember(self, digest: str, out: dict) -> dict:
        self._texts[digest] = out
        if len(self._texts) > _TEXT_CACHE_MAX:
            self._texts.pop(next(iter(self._texts)))
        return out

    def _identify(self, audio: np.ndarray) -> dict:
        audio = np.asarray(audio, dtype=np.float32)
        digest = audio_hash(audio)
        hit = self._texts.get(digest)
        if hit is not None:
            return hit
        audio_s = len(audio) / SAMPLE_RATE
        encoded: Dict[str, bytes] = {}
        opinions: List[dict] = []
        answered: set = set()
        throttled: list = []

        def consult(prov: _Provider, park: Optional[list]) -> bool:
            """Ask ``prov``; True once the verdict is settled."""
            if prov.name in answered:       # one opinion per provider family
                return False
            res = self._ask(prov, audio, digest, audio_s, encoded, park)
            if res is None:
                return False
            answered.add(prov.name)
            opinions.append(res)
            top = max(res["probs"].values())
            if self.show:
                logger.info("cloud: %s/%s → %s %.2f%s (%s)", prov.name, prov.model,
                            res["language"], top,
                            " [cache]" if res.get("cached") else "",
                            res.get("kind"))
            return top >= self.arbiter_below or len(opinions) >= self.max_opinions

        # Pass 1 never sleeps: RPM-capped providers are parked.  Pass 2 waits
        # on them (shortest first) only if the verdict is still open.
        if not any(consult(p, throttled) for p in self.providers if self._usable(p)):
            for _, _, prov in sorted(throttled, key=lambda t: t[:2]):
                if self._usable(prov) and consult(prov, None):
                    break
        if not opinions:
            if self._use_local:
                return self._identify_local(audio, digest)
            self._deferred = True
            self.stats["deferred"] += 1
            raise CloudDeferred("no cloud provider available (quota, cooldown "
                                "or outage) – deferring to the next run")
        merged: Dict[str, float] = {}
        for op in opinions:
            for lang, p in op["probs"].items():
                merged[lang] = merged.get(lang, 0.0) + p / len(opinions)
        lang = max(merged.items(), key=lambda kv: kv[1])[0]
        text = next((o["text"] for o in opinions if o.get("text")), "")
        return self._remember(digest, {
            "language": lang, "probs": merged, "text": text,
            "providers": [o["provider"] for o in opinions]})

    def _identify_local(self, audio: np.ndarray, digest: str) -> dict:
        with self._local_lock:
            if self._local_model is None:
                logger.warning("cloud unavailable; using local fallback")
                self._local_model = self._local_loader()
        lang, prob, all_probs = self._local_model.detect_language(audio=audio)
        probs = dict(all_probs) if all_probs else {lang: float(prob)}
        segs, _ = self._local_model.transcribe(audio, language=lang)
        text = " ".join(getattr(s, "text", "") for s in segs).strip()
        self.stats["local_fallbacks"] += 1
        return self._remember(digest, {"language": lang, "probs": probs,
                                       "text": text, "providers": ["local"]})

    # ── Whisper-model interface ──────────────────────────────────────────
    def detect_language(self, audio: Optional[np.ndarray] = None, features=None, **_):
        if audio is None:
            raise ValueError("CloudWhisper.detect_language needs raw audio")
        res = self._identify(audio)
        probs = sorted(res["probs"].items(), key=lambda kv: kv[1], reverse=True)
        return probs[0][0], probs[0][1], probs

    def transcribe(self, audio: np.ndarray, language: Optional[str] = None, **_):
        res = self._identify(audio)
        seg = SimpleNamespace(text=res["text"], start=0.0,
                              end=len(audio) / SAMPLE_RATE)
        info = SimpleNamespace(language=res["language"],
                               language_probability=max(res["probs"].values()))
        return iter([seg] if res["text"] else []), info

    def close(self) -> None:
        self.cache.close()
