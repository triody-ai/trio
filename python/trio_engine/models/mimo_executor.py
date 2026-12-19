"""MiMo-V2.6-Flash-RL execution for Trio's live sessions.

Trio owns the conversation, admission of new inputs and interruptions. The
optional vLLM V1 executor owns tensor parallelism, MXFP4 experts, encoders and
paged KV. Reuse full prefix blocks and content-addressed media independently.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from math import isfinite
from pathlib import Path
from time import perf_counter

# The RL checkpoint's generation_config.json. Use its termination IDs even
# though the worker disables the checkpoint's sampling defaults.
_EOS = (151643, 151645, 151672)


def _core_timings(metric, stats):
    """Use only the core's monotonic stamps, never frontend receipt times.

    V1 may merge multiple token updates or omit metrics entirely. Its last
    RequestStateStats snapshot still describes the actual tokens decoded.
    """
    for key, begin, end in (
        ("engine_queue_ms", "queued_ts", "scheduled_ts"),
        ("engine_prefill_ms", "scheduled_ts", "first_token_ts"),
        ("decode_ms", "first_token_ts", "last_token_ts"),
    ):
        a, b = getattr(stats, begin, None), getattr(stats, end, None)
        if type(a) in (int, float) and type(b) in (int, float) and 0 < a <= b and isfinite(b):
            metric[key] = (b - a) * 1000


class MimoExecutor:
    """One in-process AsyncLLM frontend for all local live connections."""

    @classmethod
    def create(
        cls, model: str, *, tp: int, context: int, memory: float, max_seqs: int, eager: bool, **kwargs
    ) -> MimoExecutor:
        # MiMoAudioEncoder only checks the local directory. A Hub ID alone can
        # successfully start a worker whose very first voice request fails.
        folder = Path(model).resolve()
        for name in ("audio_tokenizer/config.json", "audio_tokenizer/model.safetensors"):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"MiMo needs a local multimodal snapshot including {folder / name}")
        if tp not in (1, 2, 4, 8):
            raise ValueError("MiMo tensor parallelism must divide the attention heads (1, 2, 4 or 8)")
        if max_seqs <= 0 or context < max_seqs or not 0 < memory <= 1:
            raise ValueError("Invalid MiMo context, sequence count or GPU memory fraction")

        # Import only in a MiMo worker. No CUDA initialization or model imports
        # on a Trio client, or before the caller configures its visible devices.
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM

        # Read quantization from the checkpoint. Forcing 'mxfp4' here selects
        # the wrong architecture: MiMo combines FP8 projections with MXFP4 MoE.
        options = dict(
            model=str(folder),
            trust_remote_code=True,
            tensor_parallel_size=tp,
            max_model_len=context,
            max_num_seqs=max_seqs,
            max_num_batched_tokens=min(context, max(4096, max_seqs)),
            gpu_memory_utilization=memory,
            enforce_eager=eager,
            generation_config="vllm",
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            # Avoid profiling all throughput buckets before a two-session worker can listen.
            enable_flashinfer_autotune=False,
            stream_interval=1,
            limit_mm_per_prompt={"image": 64, "audio": 64, "video": 0},
            mm_processor_cache_gb=1,
            # Live input uses individual screens. Skip the full-resolution
            # synthetic video/image batch on startup. Reserve VRAM via memory.
            skip_mm_profiling=True,
        )
        if not eager:
            # Desktop sessions have few concurrent decoders. Capture their
            # decode shapes instead of compiling for a throughput server.
            options["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
            options["cudagraph_capture_sizes"] = [n for n in (1, 2, 4, 8, 16, 32) if n < max_seqs] + [max_seqs]
        options.update(kwargs)
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))

        def sampling(tokens: int):
            return SamplingParams(
                max_tokens=tokens,
                temperature=0.0,
                stop_token_ids=list(_EOS),
                skip_special_tokens=True,
                output_kind=RequestOutputKind.DELTA,
            )

        return cls(engine, sampling)

    def __init__(self, engine, sampling):
        self.engine = engine
        self.sampling = sampling
        self.stats: dict[str, dict] = {}
        self._active: set[str] = set()

    def shutdown(self):
        self.engine.shutdown()

    async def generate(
        self,
        prompt: str,
        media: dict,
        uuids: dict,
        *,
        limit: int,
        request_id: str,
        prefill_only: bool = False,
    ) -> AsyncIterator[tuple[str, int]]:
        """Yield only new text and token counts, including empty EOS deltas.

        The caller supplies the native chat template with thinking disabled.
        Always close this iterator on takeover, even if suspended at a yield.
        AsyncLLM.generate translates aclose and task cancellation into aborts
        of the matching internal request id on the worker.
        """
        if not request_id or request_id in self._active:
            raise ValueError("MiMo needs a unique active request ID")
        if not prefill_only and limit < 1:
            raise ValueError("MiMo requires a positive generation budget")
        if media.keys() != uuids.keys() or any(len(media[k]) != len(uuids[k]) for k in media):
            raise ValueError("Each MiMo media item requires a matching content ID")
        inputs = {"prompt": prompt}
        if media:
            inputs.update(multi_modal_data=media, multi_modal_uuids=uuids)

        self._active.add(request_id)
        metric = dict(generated_tokens=0, finish_reason=None)
        self.stats[request_id] = metric
        start = perf_counter()
        core_stats = None
        try:
            # Explicit async rendering keeps the socket responsive during
            # CPU image/audio processing and overlapping multimodal turns.
            (rendered,) = await self.engine.renderer.render_cmpl_async([inputs])
            metric["render_ms"] = (perf_counter() - start) * 1000
            # V1 needs at least one decode token. Warm only the complete KV
            # blocks. Neither the sampled continuation nor its text is posted.
            params = self.sampling(1 if prefill_only else limit)
            stream = self.engine.generate(rendered, params, request_id)
            async with aclosing(stream):
                async for result in stream:
                    core_stats = getattr(result, "metrics", None)
                    if getattr(result, "error", None) is not None:
                        raise RuntimeError(f"MiMo generation failed: {result.error}")
                    if result.prompt_token_ids is not None:
                        metric["prompt_tokens"] = len(result.prompt_token_ids)
                    if result.num_cached_tokens is not None:
                        metric["cached_tokens"] = result.num_cached_tokens
                    for output in result.outputs:
                        if output.finish_reason in ("error", "abort"):
                            metric["finish_reason"] = output.finish_reason
                            raise RuntimeError(f"MiMo worker ended with {output.finish_reason}")
                        count = len(output.token_ids)
                        if count and not metric["generated_tokens"]:
                            metric["first_token_ms"] = (perf_counter() - start) * 1000
                        metric["generated_tokens"] += count
                        metric["finish_reason"] = output.finish_reason
                        if output.finish_reason:
                            # Record before the terminal yield: socket
                            # backpressure after EOS is not generation.
                            metric["engine_elapsed_ms"] = (perf_counter() - start) * 1000
                        if prefill_only:
                            continue
                        # DELTA may coalesce text and EOS when the reader is busy.
                        # Keep the pause position one past the last text token.
                        if count > 1 and output.token_ids[-1] in _EOS:
                            yield output.text, count - 1
                            yield "", 1
                        elif count or output.text:
                            yield output.text, count
                if not metric["finish_reason"]:
                    raise RuntimeError("MiMo worker ended without a terminal result")
        except (GeneratorExit, asyncio.CancelledError):
            metric["finish_reason"] = metric["finish_reason"] or "abort"
            raise
        finally:
            metric["elapsed_ms"] = (perf_counter() - start) * 1000
            metric.setdefault("engine_elapsed_ms", metric["elapsed_ms"])
            if core_stats is not None:
                _core_timings(metric, core_stats)
            metric["finish_reason"] = metric["finish_reason"] or "error"
            self._active.remove(request_id)
            while len(self.stats) > 256:
                key = next((k for k in self.stats if k not in self._active), None)
                if key is None:
                    break
                del self.stats[key]
