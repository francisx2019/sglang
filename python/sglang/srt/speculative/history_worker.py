from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np
import torch

from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_spec
from sglang.srt.session.ime_history import select_history_draft
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.eagle_worker_common import run_eagle_verify

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.server_args import ServerArgs


class HistoryVerifyInput(EagleVerifyInput):
    @property
    def tree_topk(self) -> int:
        # Attention uses a causal chain; acceptance must honor the per-row links,
        # rather than the fused full-width chain which can accept padding.
        return -1


def _history_draft(req: Req, *, width: int) -> tuple[int, ...]:
    if not req.history_draft_tokens:
        return ()
    params = req.sampling_params
    if params.stop_strs or params.stop_regex_strs:
        return ()
    remaining = params.max_new_tokens - len(req.output_ids)
    return select_history_draft(
        history=req.history_draft_tokens,
        current=req.output_ids,
        max_tokens=min(width - 1, remaining - 1),
        stop_tokens=req.get_stop_token_ids(),
    )


def _chain_mask(prefix_lens: list[int], *, width: int, device: str) -> torch.Tensor:
    chain = np.tri(width, dtype=np.bool_)
    mask = np.ones(
        width * (sum(prefix_lens) + len(prefix_lens) * width), dtype=np.bool_
    )
    offset = 0
    for prefix_len in prefix_lens:
        size = width * (prefix_len + width)
        mask[offset : offset + size].reshape(width, -1)[:, prefix_len:] = chain
        offset += size
    return torch.from_numpy(mask).to(device, non_blocking=True)


def _verify_input(
    batch: ScheduleBatch,
    *,
    proposals: list[tuple[int, ...]],
    width: int,
) -> tuple[HistoryVerifyInput, torch.Tensor]:
    roots = [req.output_ids[-1] for req in batch.reqs]
    rows = [
        (root,) + draft + (root,) * (width - 1 - len(draft))
        for root, draft in zip(roots, proposals, strict=True)
    ]
    device = batch.device
    offsets = torch.arange(width, dtype=torch.int64, device=device)
    cap_lens = torch.tensor(
        [len(draft) for draft in proposals], dtype=torch.int32, device=device
    )
    next_tokens = offsets + 1
    retrieve_next = torch.where(next_tokens <= cap_lens[:, None], next_tokens, -1)
    return (
        HistoryVerifyInput(
            draft_token=torch.tensor(rows, dtype=torch.int64, device=device).flatten(),
            custom_mask=_chain_mask(
                batch.seq_lens_cpu.tolist(), width=width, device=device
            ),
            positions=(batch.seq_lens[:, None] + offsets).flatten(),
            retrieve_index=torch.arange(len(rows) * width, device=device).view(
                -1, width
            ),
            retrieve_next_token=retrieve_next,
            retrieve_next_sibling=torch.full_like(retrieve_next, -1),
            retrieve_cum_len=None,
            spec_steps=width - 1,
            topk=1,
            draft_token_num=width,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu,
        ),
        cap_lens,
    )


class HistoryWorker(BaseSpecWorker):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()
        self._target_worker = target_worker
        self._draft_worker = None
        self._width = get_spec().speculative_num_draft_tokens

    def forward_batch_generation(
        self, batch: ScheduleBatch, pp_proxy_tensors=None
    ) -> GenerationBatchResult:
        if not batch.forward_mode.is_decode():
            return self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )

        facts = batch.sampling_info.facts
        if not (
            facts.all_greedy
            and not facts.edits_logits
            and not batch.has_bidir_reqs
            and not batch.return_logprob
            and not batch.return_hidden_states
            and not any(
                req.return_sampling_mask or req.return_routed_experts
                for req in batch.reqs
            )
        ):
            return self._target_decode(batch)
        proposals = [_history_draft(req, width=self._width) for req in batch.reqs]
        if not any(proposals):
            return self._target_decode(batch)

        batch.spec_info, cap_lens = _verify_input(
            batch, proposals=proposals, width=self._width
        )
        result = run_eagle_verify(
            batch,
            speculative_runtime_hooks=STOCK_SPECULATIVE_RUNTIME_HOOKS,
            target_worker=self.target_worker,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            plan_stream=None,
            plan_stream_ctx=nullcontext(),
            topk=1,
            num_draft_tokens=self._width,
            device=batch.device,
            finalize_tree_path=False,
        )
        result.cap_lens = cap_lens
        result.next_draft_input = None
        return result

    def _target_decode(self, batch: ScheduleBatch) -> GenerationBatchResult:
        batch.input_ids = torch.tensor(
            [req.output_ids[-1] for req in batch.reqs],
            dtype=torch.int64,
            device=batch.device,
        )
        # Spec allocation already reserved these slots. Advance only one position;
        # the scheduler still retires the result through its V2 result path.
        batch.out_cache_loc = self.req_to_token_pool.req_to_token[
            batch.req_pool_indices, batch.seq_lens
        ].to(torch.int64)
        batch.seq_lens = batch.seq_lens + 1
        batch.seq_lens_cpu = batch.seq_lens_cpu + 1
        batch.orig_seq_lens = batch.orig_seq_lens + 1
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        result = self.target_worker.forward_batch_generation(batch)
        result.accept_lens = torch.ones_like(batch.seq_lens, dtype=torch.int32)
        result.cap_lens = torch.zeros_like(result.accept_lens)
        result.new_seq_lens = batch.seq_lens
        result.speculative_output_stride = 1
        if batch.return_logprob:
            logits = result.logits_output
            logits.next_token_logprobs = logits.next_token_logprobs.unsqueeze(-1)
        return result
