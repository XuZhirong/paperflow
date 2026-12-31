"""Subprocess supervisor running BabelDOC 0.8.2 in `.babeldoc/bin/python` with atomic outputs and clean cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import json
import logging
import os
import signal
import tempfile
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from ..community.assets import optimize_pdf, write_in_thread
from ..config import BABELDOC_PYTHON, BRIEF_MAX_CHARS, PROJECT_ROOT, validate_safe_id
from ..credentials import redact_secret_text
from ..schemas import GlossaryTerm, Settings, TranslationBrief
from .llm_client import LLMAuthError, LLMClient, LLMConfigError
from .provenance import current_usage_stats, record_translation_model

logger = logging.getLogger(__name__)

_BABEL_ZERO_OMISSION_PROMPT = """你是面向 LLM / Agent / Infra / 搜广推领域科研人员的顶级学术论文英译中专家。
严格逐句完整翻译，严禁总结、概括、压缩或省译任何限定条件、数值、实验结果或括号说明；
仅优化中文语序、消除翻译腔并使用精准计算机技术表达；
完整保留原文中的全部公式标记、占位符、参考文献编号与专有名词，不要翻译表格纯数值与代码片段。"""


def export_babeldoc_glossary_csv(
    csv_path: Path,
    glossary_terms: list[GlossaryTerm],
    brief: TranslationBrief | None = None,
    *,
    target_lang: str = "zh-CN",
) -> int:
    """Export merged glossary CSV (`source,target,tgt_lng`) for BabelDOC `Glossary.from_csv`.

    Keep-English terms are written as `source,source,zh-CN` so BabelDOC preserves them verbatim.
    """
    entries: dict[str, tuple[str, str]] = {}

    if brief and brief.terms:
        for bt in brief.terms:
            src = bt.source.strip()
            if not src:
                continue
            tgt = src if (bt.keep_english or not bt.target.strip()) else bt.target.strip()
            entries[src.lower()] = (src, tgt)

    for gt in glossary_terms:
        if not gt.enabled:
            continue
        src = gt.source.strip()
        if not src:
            continue
        key = src.lower()
        tgt = src if (gt.keep_english or not gt.target.strip()) else gt.target.strip()
        if key not in entries or not gt.is_builtin:
            entries[key] = (src, tgt)

    if not entries:
        return 0

    # Write UTF-8 with BOM so BabelDOC's `chardet.detect()` reliably selects UTF-8-SIG even on pure ASCII terms
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "target", "tgt_lng"])
        for src, tgt in sorted(entries.values(), key=lambda kv: kv[0].lower()):
            writer.writerow([src, tgt, target_lang])

    return len(entries)


def _build_babel_system_prompt(brief: TranslationBrief | None) -> str:
    if not brief or not brief.summary_zh:
        return _BABEL_ZERO_OMISSION_PROMPT
    summary = brief.summary_zh.strip()[:BRIEF_MAX_CHARS]
    return f"{_BABEL_ZERO_OMISSION_PROMPT}\n\n[论文背景简报（仅供参考，勿输出）]\n{summary}"


def _locate_pdf_fallback(search_dir: Path, suffix: str) -> Path | None:
    if not search_dir.is_dir():
        return None
    matches = sorted(search_dir.rglob(f"*{suffix}.pdf"))
    return matches[0] if matches else None


class BabelDocRunner:
    """Runs `backend.translator.babel_worker` under `.babeldoc/bin/python` with process-group isolation."""

    def __init__(
        self,
        babeldoc_python: Path | None = None,
        *,
        kill_grace_sec: float = 5.0,
        idle_timeout_sec: float = 600.0,
    ) -> None:
        self.babeldoc_python = Path(babeldoc_python or BABELDOC_PYTHON)
        self.kill_grace_sec = max(0.5, float(kill_grace_sec))
        self.idle_timeout_sec = max(0.0, float(idle_timeout_sec))
        self.last_run_stats: dict[str, int] = {
            "translated_count": 0,
            "fallback_count": 0,
            "truncated_count": 0,
            "total_segments": 0,
        }

    async def _terminate_process_group(self, proc: asyncio.subprocess.Process) -> None:
        # Always signal the entire process group even if the lead process already exited,
        # so surviving descendant processes holding pipes/sockets open are never orphaned.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            if proc.returncode is not None:
                return
        except PermissionError:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()

        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=self.kill_grace_sec)
            except TimeoutError:
                logger.warning(
                    "BabelDOC process group %d ignored SIGTERM; escalating to SIGKILL",
                    proc.pid,
                )

        pg_alive = proc.returncode is None
        if not pg_alive:
            try:
                os.killpg(proc.pid, 0)
                pg_alive = True
            except (ProcessLookupError, PermissionError):
                pg_alive = False

        if not pg_alive:
            return

        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except PermissionError:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()

        if proc.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

    async def translate_pdf(
        self,
        *,
        paper_id: str,
        input_pdf: Path,
        output_dir: Path,
        settings: Settings,
        glossary_terms: list[GlossaryTerm],
        brief: TranslationBrief | None = None,
        on_progress: Callable[[float, str], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
        stats_out: dict[str, int] | None = None,
        background_auto: bool = False,
        parallel_with_html: bool = False,
    ) -> tuple[Path | None, Path]:
        """Translate a PDF into `(mono_pdf_path_or_none, dual_pdf_path)` atomically via BabelDOC 0.8.2."""
        safe_id = validate_safe_id(paper_id, label="paper_id")
        if not self.babeldoc_python.is_file():
            raise FileNotFoundError(
                f"BabelDOC Python runtime not found at {self.babeldoc_python}"
            )

        src_pdf = Path(input_pdf).resolve()
        if not src_pdf.is_file():
            raise FileNotFoundError(f"Input PDF does not exist: {src_pdf}")

        if not settings.base_url.strip():
            raise LLMConfigError("LLM base_url is empty; please configure it in Settings.")
        model = settings.resolve_model("translate") or settings.default_model.strip()
        if not model:
            async def _get_settings() -> Settings:
                return settings

            llm = LLMClient(_get_settings)
            try:
                discovered = await llm.list_models(settings)
                if discovered:
                    model = discovered[0].id
                    logger.info("BabelDocRunner auto-discovered model %r from /models", model)
            finally:
                await llm.aclose()

        if not model:
            raise LLMConfigError(
                "No LLM model configured for BabelDOC PDF translation and /models discovery returned none; "
                "set `default_model` in Settings."
            )

        dest_dir = Path(output_dir).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Create temp dir inside `dest_dir` so final `os.replace` is guaranteed same-filesystem atomic
        with tempfile.TemporaryDirectory(prefix=f".babel_{safe_id}_", dir=dest_dir) as tmp_str:
            tmp_root = Path(tmp_str)
            work_dir = tmp_root / "work"
            out_dir = tmp_root / "out"
            work_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            glossary_csv_path = tmp_root / "glossary.csv"
            term_count = export_babeldoc_glossary_csv(
                glossary_csv_path,
                glossary_terms,
                brief=brief,
                target_lang="zh-CN",
            )

            concurrency = max(1, int(settings.llm_concurrency))
            if parallel_with_html:
                pool_max_workers = max(2, min(24, concurrency * 2 // 3))
            elif background_auto:
                pool_max_workers = max(2, min(24, concurrency // 2))
            else:
                pool_max_workers = min(24, concurrency)
            worker_config = {
                "input_pdf": str(src_pdf),
                "output_dir": str(out_dir),
                "working_dir": str(work_dir),
                "base_url": settings.base_url.strip().rstrip("/"),
                "model": model,
                "fallback_model": settings.fallback_model.strip(),
                "lang_in": "en",
                "lang_out": "zh-CN",
                "qps": pool_max_workers * 2,
                "pool_max_workers": pool_max_workers,
                "custom_system_prompt": _build_babel_system_prompt(brief),
                "glossary_csv": str(glossary_csv_path) if term_count > 0 else None,
            }

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            existing_pypath = env.get("PYTHONPATH", "")
            proj_root_str = str(PROJECT_ROOT)
            env["PYTHONPATH"] = (
                f"{proj_root_str}{os.pathsep}{existing_pypath}" if existing_pypath else proj_root_str
            )
            # Pass API key strictly via environment variable — NEVER via CLI arguments
            env["PAPERFLOW_LLM_API_KEY"] = (settings.api_key or "").strip()

            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("BabelDOC translation cancelled before launch")
            spawn_task = asyncio.create_task(asyncio.create_subprocess_exec(
                str(self.babeldoc_python),
                "-m",
                "backend.translator.babel_worker",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=proj_root_str,
                env=env,
                start_new_session=True,
            ))
            try:
                proc = await asyncio.shield(spawn_task)
            except asyncio.CancelledError:
                # The OS may already have started the group before spawn returns.
                with contextlib.suppress(Exception):
                    await self._terminate_process_group(await spawn_task)
                raise

            stderr_tail: deque[str] = deque(maxlen=80)
            last_activity_ts = time.monotonic()
            activity_event = asyncio.Event()
            last_stage = "初始化 PDF 翻译引擎"
            last_progress = 0.0

            def _touch_activity() -> None:
                nonlocal last_activity_ts
                last_activity_ts = time.monotonic()
                activity_event.set()

            async def _drain_stderr() -> None:
                assert proc.stderr is not None
                while True:
                    line = await proc.stderr.readline()
                    if not line:
                        break
                    _touch_activity()
                    decoded = line.decode("utf-8", errors="replace").rstrip()
                    if decoded:
                        stderr_tail.append(redact_secret_text(decoded, settings.api_key))

            stderr_task = asyncio.create_task(_drain_stderr())

            mono_src: Path | None = None
            dual_src: Path | None = None
            worker_error: str | None = None
            worker_auth_status: int | None = None
            models_used: set[str] = set()
            worker_usage: dict[str, int] = {}
            worker_stats: dict[str, int] = {
                "translated_count": 0,
                "fallback_count": 0,
                "truncated_count": 0,
                "total_segments": 0,
            }

            async def _read_stdout_events() -> None:
                nonlocal mono_src, dual_src, worker_error, worker_auth_status, last_stage, last_progress
                assert proc.stdout is not None
                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    _touch_activity()
                    line_str = raw_line.decode("utf-8", errors="replace").strip()
                    if not line_str or not line_str.startswith("{"):
                        continue
                    try:
                        msg = json.loads(line_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue

                    mtype = msg.get("type")
                    if mtype == "progress":
                        try:
                            prog = max(0.0, min(1.0, float(msg.get("progress", 0.0))))
                        except (TypeError, ValueError):
                            prog = 0.0
                        stage = redact_secret_text(str(msg.get("stage") or "正在生成双语 PDF"), settings.api_key)
                        last_progress = prog
                        last_stage = stage
                        if on_progress is not None:
                            await on_progress(prog, stage)
                    elif mtype == "finish":
                        if msg.get("mono"):
                            mono_src = Path(str(msg["mono"]))
                        if msg.get("dual"):
                            dual_src = Path(str(msg["dual"]))
                        raw_stats = msg.get("stats")
                        if isinstance(raw_stats, dict):
                            for key in worker_stats:
                                with contextlib.suppress(TypeError, ValueError):
                                    worker_stats[key] = max(0, int(raw_stats.get(key, 0)))
                        names = msg.get("models_used")
                        if isinstance(names, list):
                            models_used.update(name for name in names if isinstance(name, str))
                        raw_usage = msg.get("usage")
                        if isinstance(raw_usage, dict):
                            for key in (
                                "prompt_tokens", "cached_tokens", "completion_tokens",
                                "total_tokens", "llm_calls", "calls_with_usage", "llm_elapsed_ms",
                            ):
                                if key not in raw_usage:
                                    continue
                                with contextlib.suppress(TypeError, ValueError):
                                    val = int(raw_usage[key])
                                    if val > 0 or key == "calls_with_usage":
                                        worker_usage[key] = max(0, val)
                    elif mtype == "error":
                        worker_error = redact_secret_text(
                            str(msg.get("error") or "Unknown BabelDOC worker error"), settings.api_key,
                        )
                        status = msg.get("status_code")
                        if status in (401, 403):
                            worker_auth_status = status

            async def _idle_watchdog() -> None:
                while True:
                    elapsed = time.monotonic() - last_activity_ts
                    remaining = self.idle_timeout_sec - elapsed
                    if remaining <= 0:
                        return
                    activity_event.clear()
                    try:
                        await asyncio.wait_for(activity_event.wait(), timeout=remaining)
                    except TimeoutError:
                        if (time.monotonic() - last_activity_ts) >= self.idle_timeout_sec:
                            return

            cancel_watch_task: asyncio.Task[bool] | None = None
            watchdog_task: asyncio.Task[None] | None = None
            stdout_task: asyncio.Task[None] | None = None
            completion_task: asyncio.Task[int] | None = None
            terminate_task: asyncio.Task[None] | None = None

            async def _ensure_terminated() -> None:
                nonlocal terminate_task
                if terminate_task is None:
                    terminate_task = asyncio.create_task(self._terminate_process_group(proc))
                await asyncio.shield(terminate_task)

            async def _await_subprocess_completion() -> int:
                assert stdout_task is not None
                await stdout_task
                rc = await proc.wait()
                await stderr_task
                return rc

            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(worker_config, ensure_ascii=False).encode("utf-8"))
                await proc.stdin.drain()
                proc.stdin.close()

                if cancel_event is not None and cancel_event.is_set():
                    await _ensure_terminated()
                    raise asyncio.CancelledError("BabelDOC translation cancelled before start")

                stdout_task = asyncio.create_task(_read_stdout_events())
                completion_task = asyncio.create_task(_await_subprocess_completion())
                wait_tasks: set[asyncio.Task[Any]] = {completion_task}
                if self.idle_timeout_sec > 0:
                    watchdog_task = asyncio.create_task(_idle_watchdog())
                    wait_tasks.add(watchdog_task)
                if cancel_event is not None:
                    cancel_watch_task = asyncio.create_task(cancel_event.wait())
                    wait_tasks.add(cancel_watch_task)

                if len(wait_tasks) > 1:
                    done, pending = await asyncio.wait(
                        wait_tasks,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if (
                        cancel_watch_task is not None
                        and cancel_watch_task in done
                        and not completion_task.done()
                    ):
                        await _ensure_terminated()
                        for t in pending:
                            t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        raise asyncio.CancelledError("BabelDOC translation cancelled")
                    if (
                        watchdog_task is not None
                        and watchdog_task in done
                        and not completion_task.done()
                    ):
                        logger.warning(
                            "BabelDOC worker stalled for %.1fs (last stage=%r, progress=%.1f%%); terminating pid=%d",
                            self.idle_timeout_sec,
                            last_stage,
                            last_progress * 100.0,
                            proc.pid,
                        )
                        await _ensure_terminated()
                        if not stderr_task.done():
                            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                                await asyncio.wait_for(asyncio.shield(stderr_task), timeout=1.0)
                        for t in pending:
                            t.cancel()
                        if not stderr_task.done():
                            stderr_task.cancel()
                        await asyncio.gather(*pending, stderr_task, return_exceptions=True)
                        tail_text = "\n".join(list(stderr_tail)[-15:])
                        raise RuntimeError(
                            f"BabelDOC translation stalled with no output for {self.idle_timeout_sec:.0f}s "
                            f"(last stage: {last_stage}, progress: {last_progress * 100:.0f}%)"
                            + (f"\n--- stderr tail ---\n{tail_text}" if tail_text else "")
                        )
                    for t in pending:
                        t.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    returncode = await completion_task
                else:
                    returncode = await completion_task
            except asyncio.CancelledError:
                await _ensure_terminated()
                for t in (completion_task, stdout_task, cancel_watch_task, watchdog_task, stderr_task):
                    if t is not None and not t.done():
                        t.cancel()
                await asyncio.gather(
                    *(
                        t
                        for t in (
                            completion_task,
                            stdout_task,
                            cancel_watch_task,
                            watchdog_task,
                            stderr_task,
                        )
                        if t is not None
                    ),
                    return_exceptions=True,
                )
                raise
            except Exception:
                await _ensure_terminated()
                for t in (completion_task, stdout_task, cancel_watch_task, watchdog_task, stderr_task):
                    if t is not None and not t.done():
                        t.cancel()
                await asyncio.gather(
                    *(
                        t
                        for t in (
                            completion_task,
                            stdout_task,
                            cancel_watch_task,
                            watchdog_task,
                            stderr_task,
                        )
                        if t is not None
                    ),
                    return_exceptions=True,
                )
                raise

            if returncode != 0 or worker_error:
                if worker_auth_status is not None:
                    raise LLMAuthError(
                        f"BabelDOC authentication failed (HTTP {worker_auth_status}); check your API key and permissions.",
                        status_code=worker_auth_status,
                    )
                tail_text = "\n".join(list(stderr_tail)[-15:])
                err_detail = worker_error or f"BabelDOC worker exited with code {returncode}"
                raise RuntimeError(
                    f"BabelDOC translation failed: {err_detail}"
                    + (f"\n--- stderr tail ---\n{tail_text}" if tail_text else "")
                )

            # Locate generated PDFs (fallback scan if finish payload omitted either path).
            # `mono.pdf` is optional when BabelDOC runs with `no_mono=True`.
            if mono_src is None or not mono_src.is_file():
                mono_src = _locate_pdf_fallback(out_dir, ".mono")
            if dual_src is None or not dual_src.is_file():
                dual_src = _locate_pdf_fallback(out_dir, ".dual")

            if dual_src is None or not dual_src.is_file():
                raise RuntimeError(f"BabelDOC finished but dual PDF was not produced in {out_dir}")

            # Optimize the staged dual.pdf before atomic publish without ever touching origin.pdf.
            dual_to_publish = dual_src
            optimized_dual = tmp_root / "dual.optimized.pdf"
            try:
                await write_in_thread(lambda: optimize_pdf(dual_src, optimized_dual))
                if (
                    optimized_dual.is_file()
                    and 0 < optimized_dual.stat().st_size < dual_src.stat().st_size
                ):
                    dual_to_publish = optimized_dual
            except Exception as exc:
                logger.debug("Skipping dual.pdf optimization for %s: %s", safe_id, exc)
                optimized_dual.unlink(missing_ok=True)

            mono_dest: Path | None = None
            if mono_src is not None and mono_src.is_file():
                mono_dest = dest_dir / "mono.pdf"
                os.replace(mono_src, mono_dest)
            else:
                stale_mono = dest_dir / "mono.pdf"
                if stale_mono.exists() and not stale_mono.is_symlink() and stale_mono.is_file():
                    with contextlib.suppress(OSError):
                        stale_mono.unlink()
            dual_dest = dest_dir / "dual.pdf"
            os.replace(dual_to_publish, dual_dest)
            for model_used in models_used:
                record_translation_model(model_used)
            if worker_usage and (usage_stats := current_usage_stats()) is not None:
                usage_stats.add(
                    "dual_pdf",
                    worker_usage,
                    float(worker_usage.get("llm_elapsed_ms", 0)),
                    calls=max(0, int(worker_usage.get("llm_calls", 0))),
                )

            self.last_run_stats = dict(worker_stats)
            if stats_out is not None:
                stats_out.clear()
                stats_out.update(worker_stats)
            if worker_stats["fallback_count"] > 0 or worker_stats["truncated_count"] > 0:
                logger.warning(
                    "BabelDOC finished for %s with non-zero fallbacks/truncations: %s",
                    safe_id,
                    worker_stats,
                )

            return mono_dest, dual_dest
