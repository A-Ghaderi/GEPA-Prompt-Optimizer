"""
web/runner.py
=============
Blocking GEPA job runner — executes entirely inside a ThreadPoolExecutor
worker.  Dynamically builds a DSPy Signature and weighted multi-field metric
from the user-supplied column configuration, runs GEPA optimisation, and
returns a structured result dict.

Called by web/app.py via asyncio.get_event_loop().run_in_executor(…).
"""
from __future__ import annotations

import logging
import random
import sys
import time
from typing import Any, Callable

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

logger = logging.getLogger(__name__)


# ─── Cancellation signal ──────────────────────────────────────────────────────
# Inherits from BaseException (not Exception) so it propagates through
# DSPy's internal `except Exception` handlers in the parallelizer.

class _JobCancelledError(BaseException):
    """Raised inside the metric to abort GEPA mid-optimization."""


# ─── Normalise a cell value for comparison ────────────────────────────────────

def _norm(val: Any) -> str:
    s = str(val).strip().lower()
    # Bool normalisation: "yes"/"1"/"true" → "true"; "no"/"0"/"false" → "false"
    if s in ("yes", "1", "true"):
        return "true"
    if s in ("no", "0", "false"):
        return "false"
    return s


# ─── Custom logging handler that writes to the per-job log list ───────────────

class _JobLogHandler(logging.Handler):
    """Captures all root-logger records and appends them to jobs[job_id]['logs']."""

    def __init__(self, job_id: str, jobs: dict) -> None:
        super().__init__(level=logging.INFO)
        self._job_id = job_id
        self._jobs = jobs
        self.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
                              datefmt="%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if self._job_id in self._jobs:
                self._jobs[self._job_id]["logs"].append(msg)
        except Exception:  # noqa: BLE001
            pass


# ─── Main runner ─────────────────────────────────────────────────────────────

def run_gepa_job(
    job_id: str,
    jobs: dict,
    seed_prompt: str,
    task_description: str,
    input_col: str,
    output_cols: list[str],
    weights: dict[str, float],           # {col: raw weight}
    data: list[dict],                     # all CSV rows as dicts
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    gepa_auto: str,
    num_threads: int,
    random_seed: int,
    use_cache: bool,
    llm_config: dict | None,
) -> dict:
    """
    Executes the full GEPA optimisation pipeline and returns a results dict.

    Adds a custom log handler to the root logger for the duration of this job
    so that dspy/gepa/litellm log output streams live to the browser.
    """
    import dspy

    handler = _JobLogHandler(job_id, jobs)
    logging.root.addHandler(handler)
    t0 = time.time()

    def log(msg: str, level: str = "INFO") -> None:
        lvl = getattr(logging, level, logging.INFO)
        logger.log(lvl, "[job %s] %s", job_id[:8], msg)

    def set_progress(pct: int, msg: str) -> None:
        jobs[job_id]["progress"]     = pct
        jobs[job_id]["progress_msg"] = msg

    def check_cancel() -> None:
        if jobs[job_id].get("cancel_requested"):
            jobs[job_id]["status"] = "cancelled"
            raise InterruptedError("Job cancelled by user.")

    try:
        # ── 1. Configure LM ──────────────────────────────────────────────────
        if not llm_config or not llm_config.get("provider") or not llm_config.get("model"):
            raise ValueError(
                "LLM configuration is required. Please provide provider, model, and API key."
            )

        provider    = llm_config["provider"]
        model       = llm_config["model"]
        api_key     = llm_config.get("api_key") or None
        base_url    = llm_config.get("base_url") or None
        api_version = llm_config.get("api_version") or None
        temperature = float(llm_config.get("temperature", 0.1))
        max_tokens  = int(llm_config.get("max_tokens", 4096))

        # Standard LiteLLM model string: "<provider>/<model>"
        # LiteLLM uses this to route to the correct provider SDK automatically.
        # Examples: "openai/gpt-4o", "anthropic/claude-3-5-sonnet-20241022",
        #           "gemini/gemini-2.5-flash", "azure/gpt-4o", "ollama/llama3.2"
        litellm_model = f"{provider}/{model}"

        log(f"Using LLM: {litellm_model}"
            + (f"  |  api_base: {base_url}" if base_url else ""))

        lm_kwargs: dict = dict(
            model=litellm_model,
            temperature=temperature,
            max_tokens=max_tokens,
            cache=use_cache,
        )
        if api_key:
            lm_kwargs["api_key"] = api_key
        if base_url:
            lm_kwargs["api_base"] = base_url
        if api_version:
            lm_kwargs["api_version"] = api_version

        lm            = dspy.LM(**lm_kwargs)
        reflection_lm = dspy.LM(**{**lm_kwargs, "temperature": 1.0, "cache": use_cache})

        if not use_cache:
            lm.cache = False
            reflection_lm.cache = False
            import litellm as _ll
            _ll.cache = None

        dspy.configure(lm=lm)
        log(f"LM configured: {lm.model}  [cache: {'ON' if use_cache else 'OFF — fresh API calls'}]")

        # ── 2. Filter & convert rows ──────────────────────────────────────────
        log(f"Processing {len(data)} rows …")
        valid_rows, skipped = [], 0
        for row in data:
            inp = str(row.get(input_col, "")).strip()
            if not inp:
                skipped += 1
                continue
            valid_rows.append(row)
        if skipped:
            log(f"Skipped {skipped} rows with empty input field.", "WARNING")
        if len(valid_rows) < 6:
            raise ValueError(
                f"Need at least 6 non-empty rows; got {len(valid_rows)}. "
                "Upload more data or check the input column selection."
            )
        log(f"Using {len(valid_rows)} valid rows.")

        # ── 3. Train / val / test split ───────────────────────────────────────
        rng = random.Random(random_seed)
        rng.shuffle(valid_rows)
        n = len(valid_rows)
        n_test  = max(2, int(n * test_ratio))
        n_val   = max(1, int(n * val_ratio))
        n_train = n - n_test - n_val
        if n_train < 2:
            raise ValueError(
                f"Only {n_train} training examples after split. "
                "Reduce test/val ratios or upload more data."
            )

        def _mk(row: dict) -> dspy.Example:
            return dspy.Example(**{
                input_col: str(row.get(input_col, "")),
                **{c: str(row.get(c, "")) for c in output_cols},
            }).with_inputs(input_col)

        test_rows  = valid_rows[:n_test]
        val_rows   = valid_rows[n_test: n_test + n_val]
        train_rows = valid_rows[n_test + n_val:]
        test_set  = [_mk(r) for r in test_rows]
        valset    = [_mk(r) for r in val_rows]
        trainset  = [_mk(r) for r in train_rows]
        log(f"Split — train: {len(trainset)}  val: {len(valset)}  test: {len(test_set)}")

        # ── 4. Dynamic DSPy Signature ─────────────────────────────────────────
        log("Building dynamic DSPy Signature …")
        annotations: dict = {input_col: str, **{c: str for c in output_cols}}
        sig_fields: dict = {
            "__doc__": task_description or seed_prompt,
            "__annotations__": annotations,
            input_col: dspy.InputField(desc=f"The {input_col} to process."),
            **{c: dspy.OutputField(desc=f"The {c} value.") for c in output_cols},
        }
        DynSig = type("DynSig", (dspy.Signature,), sig_fields)
        # Set the seed prompt as the optimisable instruction
        DynSig = DynSig.with_instructions(seed_prompt)

        class DynModule(dspy.Module):
            def __init__(self) -> None:
                super().__init__()
                self.predict = dspy.Predict(DynSig)

            def forward(self, **kwargs: Any) -> dspy.Prediction:
                return self.predict(**kwargs)

        # ── 5. Weighted metric ────────────────────────────────────────────────
        log("Building weighted metric …")
        total_w = sum(weights.get(c, 1.0) for c in output_cols) or 1.0
        norm_w  = {c: weights.get(c, 1.0) / total_w for c in output_cols}

        def metric(
            gold: dspy.Example,
            pred: dspy.Prediction,
            trace: Any = None,
            pred_name: Any = None,
            pred_trace: Any = None,
        ) -> float | dspy.Prediction:
            # Check cancellation on every metric call — propagates through
            # DSPy's parallelizer because _JobCancelledError is a BaseException.
            if jobs[job_id].get("cancel_requested"):
                raise _JobCancelledError("Job cancelled by user.")
            score = 0.0
            parts: list[str] = []
            for col in output_cols:
                exp = _norm(getattr(gold, col, ""))
                act = _norm(getattr(pred, col, "") or "")
                ok  = exp == act
                score += norm_w[col] * float(ok)
                if pred_name is not None:
                    parts.append(
                        f"{col}={act!r} {'✓' if ok else f'✗ (want {exp!r})'}"
                    )
            if pred_name is None:
                return score
            return dspy.Prediction(score=score, feedback=";  ".join(parts))

        # ── 6. Evaluate helper ────────────────────────────────────────────────
        def _as_float(raw: Any) -> float:
            if isinstance(raw, (int, float)):
                return float(raw)
            if hasattr(raw, "score"):
                return float(raw.score)
            try:
                return float(raw)
            except (TypeError, ValueError):
                return 0.0

        def evaluate(mod: DynModule, devset: list) -> float:
            ev = dspy.Evaluate(
                devset=devset,
                metric=metric,
                num_threads=num_threads,
                display_table=False,
                display_progress=True,
            )
            raw = _as_float(ev(mod))
            # dspy.Evaluate returns a percentage (0–100); normalize to a
            # fraction (0–1) so the frontend pct() helper doesn't double-scale.
            return raw / 100.0 if raw > 1.0 else raw

        def per_field_accuracy(
            mod: DynModule,
            devset: list,
            overall_score: float | None = None,
        ) -> dict[str, float]:
            """
            Compute per-output-column accuracy.

            Single-output optimisation (the common case): skip redundant LLM
            calls entirely — the per-field score equals the already-computed
            overall_score.

            Multi-output: run a threaded evaluation pass (not single-threaded)
            per column using dspy.Evaluate so progress is visible in the log.
            """
            if len(output_cols) == 1 and overall_score is not None:
                # No extra API calls needed — field score == overall score.
                return {output_cols[0]: round(overall_score, 4)}

            log(f"Computing per-field accuracy for {len(output_cols)} columns …")
            counts: dict[str, list[float]] = {c: [] for c in output_cols}
            for col in output_cols:
                def _col_metric(gold, pred, trace=None, _c=col):
                    if jobs[job_id].get("cancel_requested"):
                        raise _JobCancelledError("Job cancelled by user.")
                    exp = _norm(getattr(gold, _c, ""))
                    act = _norm(getattr(pred, _c, "") or "")
                    return float(exp == act)

                ev = dspy.Evaluate(
                    devset=devset,
                    metric=_col_metric,
                    num_threads=num_threads,
                    display_table=False,
                    display_progress=True,
                )
                raw = _as_float(ev(mod))
                counts[col] = raw / 100.0 if raw > 1.0 else raw  # type: ignore[assignment]
            return {col: round(v, 4) for col, v in counts.items()}  # type: ignore[arg-type]

        # ── 7. Baseline evaluation ────────────────────────────────────────────
        check_cancel()
        set_progress(18, "Running baseline evaluation…")
        log("=" * 56)
        log("BASELINE EVALUATION  (seed prompt, unoptimised)")
        log("=" * 56)
        baseline_mod   = DynModule()
        baseline_score = evaluate(baseline_mod, test_set)
        baseline_fields = per_field_accuracy(baseline_mod, test_set, overall_score=baseline_score)
        log(f"Baseline overall: {baseline_score:.4f}  ({baseline_score*100:.1f}%)")
        for col, s in baseline_fields.items():
            log(f"  {col}: {s:.4f}  ({s*100:.1f}%)")

        check_cancel()
        set_progress(35, "GEPA optimization running… (this may take several minutes)")
        # ── 8. GEPA optimisation ──────────────────────────────────────────────
        log("=" * 56)
        log(f"GEPA OPTIMISATION STARTING  [auto={gepa_auto!r}]")
        log("=" * 56)
        from dspy import GEPA
        optimizer = GEPA(
            metric=metric,
            auto=gepa_auto,
            num_threads=num_threads,
            reflection_minibatch_size=3,
            candidate_selection_strategy="pareto",
            use_merge=True,
            track_stats=True,
            reflection_lm=reflection_lm,
        )
        try:
            optimized_mod = optimizer.compile(
                DynModule(),
                trainset=trainset,
                valset=valset,
            )
        except _JobCancelledError:
            jobs[job_id]["status"] = "cancelled"
            log("⏹ Job cancelled during GEPA optimization.", "WARNING")
            raise InterruptedError("Job cancelled by user.")

        check_cancel()
        set_progress(88, "Running final evaluation…")
        # ── 9. Final evaluation ───────────────────────────────────────────────
        log("=" * 56)
        log("FINAL EVALUATION  (optimised prompt)")
        log("=" * 56)
        final_score  = evaluate(optimized_mod, test_set)
        final_fields = per_field_accuracy(optimized_mod, test_set, overall_score=final_score)
        improvement  = final_score - baseline_score
        log(f"Final overall:  {final_score:.4f}  ({final_score*100:.1f}%)")
        for col, s in final_fields.items():
            log(f"  {col}: {s:.4f}  ({s*100:.1f}%)")
        log(f"Improvement:   {improvement:+.4f}  ({improvement*100:+.1f}%)")

        # ── 10. Extract optimised instruction ─────────────────────────────────
        optimized_prompt = seed_prompt
        for _, pred in optimized_mod.named_predictors():
            optimized_prompt = pred.signature.instructions
            break

        set_progress(95, "Generating spot-check predictions…")
        # ── 11. Spot-check predictions ────────────────────────────────────────
        log("Generating spot-check predictions …")
        spot_checks: list[dict] = []
        for ex in test_set[:min(8, len(test_set))]:
            inp = getattr(ex, input_col)
            try:
                b_pred = baseline_mod(**{input_col: inp})
                a_pred = optimized_mod(**{input_col: inp})
                expected = {c: str(getattr(ex, c, "")) for c in output_cols}
                before   = {c: str(getattr(b_pred, c, "") or "") for c in output_cols}
                after    = {c: str(getattr(a_pred, c, "") or "") for c in output_cols}
                b_score  = round(
                    sum(_norm(before[c]) == _norm(expected[c]) for c in output_cols)
                    / len(output_cols), 2
                )
                a_score  = round(
                    sum(_norm(after[c]) == _norm(expected[c]) for c in output_cols)
                    / len(output_cols), 2
                )
                spot_checks.append({
                    "input": inp[:200],
                    "expected": expected,
                    "before":   before,
                    "after":    after,
                    "before_score": b_score,
                    "after_score":  a_score,
                })
            except Exception as e:  # noqa: BLE001
                log(f"Spot-check failed for one example: {e}", "WARNING")

        elapsed = round(time.time() - t0, 1)
        set_progress(100, f"Done in {elapsed}s")
        log("=" * 56)
        log(f"JOB COMPLETE  ({elapsed}s)")
        log("=" * 56)

        return {
            "baseline_score":  round(baseline_score, 4),
            "final_score":     round(final_score, 4),
            "improvement":     round(improvement, 6),
            "baseline_fields": baseline_fields,
            "final_fields":    final_fields,
            "seed_prompt":     seed_prompt,
            "optimized_prompt": optimized_prompt,
            "spot_checks":     spot_checks,
            "output_cols":     output_cols,
            "weights":         {c: round(norm_w[c], 4) for c in output_cols},
            "n_train": len(trainset),
            "n_val":   len(valset),
            "n_test":  len(test_set),
            "elapsed_seconds": elapsed,
        }

    finally:
        logging.root.removeHandler(handler)
