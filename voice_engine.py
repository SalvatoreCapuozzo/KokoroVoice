"""Background Kokoro synthesis, one chunk at a time.

Each job covers one reader section with one voice and one mood. A worker
thread renders chunks in reading order, starting at the listener's position
and staying at most LOOKAHEAD chunks ahead of them. Every finished chunk is
written as an MP3 under ``static/audio/<random token>/`` together with a
``manifest.json`` that the player polls. Streamlit serves that folder because
``server.enableStaticServing`` is on. Tokens are random, so a job's URL cannot
be guessed from the book.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import logging
import os
import secrets
import shutil
import sys
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path

MODEL_ID = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24_000
LOOKAHEAD = 4            # chunks generated ahead of the listener
MAX_JOBS = 24            # jobs kept on disk across all sessions
JOB_TTL_SECONDS = 3 * 3600
# Community Cloud containers get about 2 CPUs, but os.cpu_count() reports the
# host. Torch would start one thread per host core and starve the web server.
TORCH_THREADS = int(os.environ.get("KOKORO_TORCH_THREADS", "2"))
AUDIO_ROOT = Path(__file__).resolve().parent / "static" / "audio"
URL_ROOT = "app/static/audio"

MOOD_SPEED = {
    "natural": 1.0, "warm": 0.96, "calm": 0.90, "serious": 0.94, "solemn": 0.84,
    "light": 1.04, "funny": 1.08, "dramatic": 0.90, "mysterious": 0.88,
    "energetic": 1.12, "reflective": 0.88, "storyteller": 0.96,
}

log = logging.getLogger("kokorovoice")

# Streamlit re-imports this module when its source changes (e.g. after a git
# pull on Community Cloud) without restarting the process. Keep the model,
# locks, and jobs in an object that survives re-imports, so a code update
# never loads a second copy of the model or orphans running jobs.
_state = sys.modules.get("_kokorovoice_state")
if _state is None:
    _state = types.ModuleType("_kokorovoice_state")
    _state.inference_lock = threading.Lock()
    _state.registry_lock = threading.Lock()
    _state.pipelines = {}
    _state.model = None
    _state.model_ready = threading.Event()
    _state.jobs = {}
    sys.modules["_kokorovoice_state"] = _state
if not hasattr(_state, "work"):
    _state.work = threading.Condition()
    _state.worker = None
    _state.holds = 0
    _state.busy = False

_inference_lock = _state.inference_lock
_registry_lock = _state.registry_lock
_pipelines: dict[str, object] = _state.pipelines
_model_ready = _state.model_ready
_jobs: dict[str, "Job"] = _state.jobs


def _glibc():
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


_libc = _glibc()
if _libc is not None and not getattr(_state, "arenas_capped", False):
    # glibc gives threads their own malloc arenas, which torch fills and never
    # returns. Two arenas are plenty for this app (M_ARENA_MAX is -8).
    _libc.mallopt(-8, 2)
    _state.arenas_capped = True


def _release_memory() -> None:
    """Hand freed memory back to the OS (Linux only)."""
    if _libc is not None:
        _libc.malloc_trim(0)


def pipeline_code(voice: str) -> str:
    """Kokoro language code: Italian voices start with i, British with b."""
    if voice.startswith(("if_", "im_")):
        return "i"
    if voice.startswith(("bf_", "bm_")):
        return "b"
    return "a"


def _pipeline(code: str):
    """Load Kokoro once per process and share the model between languages."""
    if code not in _pipelines:
        import torch
        from kokoro import KModel, KPipeline

        if _state.model is None:
            torch.set_num_threads(TORCH_THREADS)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:  # already fixed once torch has run parallel work
                pass
            started = time.monotonic()
            # Kokoro reads the whole checkpoint into RAM and then copies it into
            # the model, so the weights briefly exist twice. Memory-mapping the
            # file cuts that peak by ~250 MB, which matters on Community Cloud.
            original_load = torch.load
            torch.load = functools.partial(original_load, mmap=True)
            try:
                _state.model = KModel(repo_id=MODEL_ID).eval()
            finally:
                torch.load = original_load
            log.warning("Kokoro model loaded in %.1f s (torch threads: %d)", time.monotonic() - started, TORCH_THREADS)
        _pipelines[code] = KPipeline(lang_code=code, model=_state.model, repo_id=MODEL_ID)
    return _pipelines[code]


def synthesize(text: str, voice: str, speed: float, pause: float) -> tuple[bytes, str, float]:
    """Render text to audio. Returns (bytes, file extension, seconds of audio)."""
    import numpy as np
    import soundfile as sf

    pieces = []
    with _inference_lock:
        pipeline = _pipeline(pipeline_code(voice))
        _model_ready.set()
        for result in pipeline(text, voice=voice, speed=speed):
            audio = result.audio if hasattr(result, "audio") else result[2]
            if audio is None:
                continue
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            pieces.append(np.asarray(audio, dtype=np.float32).reshape(-1))
    if not pieces:
        raise RuntimeError("The voice model returned no audio.")
    samples = np.concatenate(pieces + [np.zeros(int(SAMPLE_RATE * pause), dtype=np.float32)])
    buffer = io.BytesIO()
    try:
        sf.write(buffer, samples, SAMPLE_RATE, format="MP3")
        extension = "mp3"
    except Exception:  # noqa: BLE001 - libsndfile builds without MP3 fall back to WAV
        buffer = io.BytesIO()
        sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        extension = "wav"
    return buffer.getvalue(), extension, len(samples) / SAMPLE_RATE


class Job:
    """One section read with one voice and mood. Holds no thread of its own:
    the single shared worker (see ``_worker``) renders chunks for every job."""

    def __init__(self, key: str, chunks: list[dict], voice: str, mood: str):
        self.key = key
        self.token = secrets.token_urlsafe(18)
        self.dir = AUDIO_ROOT / self.token
        self.dir.mkdir(parents=True, exist_ok=True)
        self.texts = [chunk["text"] for chunk in chunks]
        self.pauses = [0.45 if i + 1 < len(chunks) and chunks[i + 1]["para"] else 0.18 for i in range(len(chunks))]
        self.voice = voice
        self.speed = MOOD_SPEED.get(mood, 1.0)
        self.ready: dict[int, str] = {}
        self.failed: dict[int, str] = {}
        self.listen = 0
        self.working: int | None = None
        self.rate = None          # seconds of compute per character
        self.paused = False
        self.last_access = time.time()
        self.last_request = 0.0
        self.write_manifest()

    @property
    def url(self) -> str:
        return f"{URL_ROOT}/{self.token}/"

    def request(self, index: int) -> None:
        """Make sure audio from ``index`` onwards is being prepared."""
        with _state.work:
            self.listen = max(0, min(index, len(self.texts)))
            self.paused = False
            self.last_access = self.last_request = time.time()
            self.write_manifest()
            _state.work.notify_all()
        _ensure_worker()

    def retry(self, index: int) -> None:
        with _state.work:
            self.failed.clear()
        self.request(index)

    def pause(self) -> None:
        """Stop generating new chunks until the next request."""
        with _state.work:
            self.paused = True

    def next_index(self) -> int | None:
        if self.paused:
            return None
        for index in range(self.listen, min(len(self.texts), self.listen + LOOKAHEAD + 1)):
            if index not in self.ready and index not in self.failed:
                return index
        return None

    def write_manifest(self) -> None:
        if self.failed:
            status = "error"
        elif len(self.ready) == len(self.texts):
            status = "done"
        elif self.working is not None:
            status = "generating" if _model_ready.is_set() else "loading"
        elif self.next_index() is not None:
            status = "queued"
        else:
            status = "idle"
        manifest = {
            "status": status,
            "total": len(self.texts),
            "ready": {str(i): name for i, name in self.ready.items()},
            "working": self.working,
            "workingChars": len(self.texts[self.working]) if self.working is not None else 0,
            "rate": self.rate,
            "error": next(iter(self.failed.values()), None),
            "updated": time.time(),
        }
        if not self.dir.exists():
            return
        temporary = self.dir / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest), encoding="utf-8")
        os.replace(temporary, self.dir / "manifest.json")

    def discard(self) -> None:
        with _state.work:
            self.paused = True
        shutil.rmtree(self.dir, ignore_errors=True)


def _pick_locked() -> tuple[Job | None, int | None]:
    """Most recently requested job with work left, and its next chunk."""
    if _state.holds:
        return None, None
    best, best_index = None, None
    for job in list(_jobs.values()):
        index = job.next_index()
        if index is not None and (best is None or job.last_request > best.last_request):
            best, best_index = job, index
    return best, best_index


def _worker() -> None:
    """The only thread that runs Kokoro. One long-lived thread keeps torch in a
    single malloc arena; a thread per job made memory grow on Linux."""
    while True:
        with _state.work:
            job, index = _pick_locked()
            while job is None:
                _state.work.wait(timeout=60)
                job, index = _pick_locked()
            job.working = index
            job.write_manifest()
            _state.busy = True
        text = job.texts[index]
        started = time.monotonic()
        try:
            data, extension, _seconds = synthesize(text, job.voice, job.speed, job.pauses[index])
            name = f"{index}.{extension}"
            (job.dir / name).write_bytes(data)
        except Exception as error:  # noqa: BLE001 - reported to the player through the manifest
            log.exception("Speech generation failed for chunk %d (voice %s)", index, job.voice)
            with _state.work:
                job.failed[index] = str(error)[:200] or error.__class__.__name__
                job.working = None
                job.write_manifest()
            continue
        finally:
            with _state.work:
                _state.busy = False
                _state.work.notify_all()
            _release_memory()
        spent = time.monotonic() - started
        with _state.work:
            per_char = spent / max(20, len(text))
            job.rate = per_char if job.rate is None else job.rate * 0.6 + per_char * 0.4
            job.ready[index] = name
            job.working = None
            job.write_manifest()


def _ensure_worker() -> None:
    with _state.work:
        if _state.worker is None or not _state.worker.is_alive():
            _state.worker = threading.Thread(target=_worker, name="kokoro-worker", daemon=True)
            _state.worker.start()


@contextmanager
def paused_generation():
    """Hold speech generation (after the current chunk) during memory-heavy
    work such as PDF parsing and OCR, so the two never peak together."""
    with _state.work:
        _state.holds += 1
        # Let a chunk (or the model load) that is already running finish first.
        _state.work.wait_for(lambda: not _state.busy, timeout=120)
    try:
        yield
    finally:
        with _state.work:
            _state.holds -= 1
            _state.work.notify_all()
        _release_memory()


def job_key(book_id: str, section_index: int, chunks: list[dict], voice: str, mood: str) -> str:
    digest = hashlib.sha256("\x1f".join(chunk["text"] for chunk in chunks).encode("utf-8")).hexdigest()[:16]
    return f"{book_id}:{section_index}:{digest}:{voice}:{mood}"


def get_job(book_id: str, section_index: int, chunks: list[dict], voice: str, mood: str) -> Job:
    """Return the job for this section, voice, and mood, creating it if needed.

    Jobs are shared across sessions, so the same book read with the same voice
    reuses audio that is already on disk.
    """
    key = job_key(book_id, section_index, chunks, voice, mood)
    with _registry_lock:
        job = _jobs.get(key)
        if job is None or not job.dir.exists():
            job = Job(key, chunks, voice, mood)
            _jobs[key] = job
        job.last_access = time.time()
        _evict_locked()
    return job


def find_job(token: str) -> Job | None:
    with _registry_lock:
        return next((job for job in _jobs.values() if job.token == token), None)


def _evict_locked() -> None:
    now = time.time()
    stale = [key for key, job in _jobs.items() if now - job.last_access > JOB_TTL_SECONDS]
    by_age = sorted(_jobs, key=lambda key: _jobs[key].last_access)
    stale += by_age[: max(0, len(_jobs) - MAX_JOBS)]
    for key in set(stale):
        _jobs.pop(key).discard()


def clean_audio_root() -> None:
    """Remove audio folders left over from an earlier server process."""
    AUDIO_ROOT.mkdir(parents=True, exist_ok=True)
    known = {job.token for job in _jobs.values()}
    for folder in AUDIO_ROOT.iterdir():
        if folder.is_dir() and folder.name not in known:
            shutil.rmtree(folder, ignore_errors=True)


if not getattr(_state, "cleaned", False):
    # Only on the first import in this process: on a re-import, the folders
    # belong to jobs that are still running.
    clean_audio_root()
    _state.cleaned = True
