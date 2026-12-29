"""Check that the offloading connector never stores a reassigned GPU page.

It runs random batches on the real Scheduler and the real offloading connector
scheduler, through RequestRunner from the offloading unit tests, without a GPU.
Next to them it keeps a shadow of GPU memory: for every block, which tokens of
which group were last written there. Every store job is compared with that shadow
when the connector creates it.

The GPU pool is small on purpose. The batches include preemptions, cache resets
that preempt every running request, aborts, shared prefixes, follow-up turns, loads
from the offload tier, declined stores, regular and sparse sliding windows, and
full-attention blocks larger than the sliding-window ones.

Run it from the root of a vLLM checkout:

    export PYTHONPATH=. PYTHONHASHSEED=0
    python check_stored_pages.py --seeds 1 1100
    python check_stored_pages.py --seeds 2001 2300 --late-hashes
    python check_stored_pages.py --seeds 1 200 --cut-scan 4

The last command ends the scan of a running request four tokens, one block, too
early. It shows that the check can fail, so mismatches are expected there. It needs
a revision that bounds the scan with `_swa_reach`.
"""

import argparse
import random
from collections import Counter
from typing import Any, NamedTuple

import torch

from tests.v1.kv_connector.unit.offloading_connector import utils
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.core.single_type_kv_cache_manager import SparseSlidingWindowManager
from vllm.v1.kv_offload.base import LookupResult, get_offload_group_idx
from vllm.v1.request import Request, RequestStatus

BUSY_STEPS = 220
DRAIN_STEPS = 150

_config_overrides: dict[str, int] = {}
_hash_lookahead = 0
_create_vllm_config = utils.create_vllm_config


class Page(NamedTuple):
    """What a GPU block holds: tokens up to `end` of one block of one group."""

    # The request that wrote the page, or the tokens loaded from the offload tier.
    writer: Request | tuple[int, ...]
    group: int
    block: int
    end: int

    def tokens(self) -> tuple[int, ...] | None:
        writer = self.writer
        tokens = writer if isinstance(writer, tuple) else writer.all_token_ids
        return tuple(tokens[: self.end]) if len(tokens) >= self.end else None


def create_vllm_config(**kwargs):
    kwargs |= {"max_model_len": 1024, **_config_overrides}
    config = _create_vllm_config(**kwargs)
    if _hash_lookahead:
        # Block hashes arrive late, as they do with EAGLE or MTP drafters.
        object.__setattr__(
            config, "_resolve_num_hash_lookahead_tokens", lambda: _hash_lookahead
        )
    return config


class RandomBatch:
    def __init__(self, seed: int, late_hashes: bool, cut_scan: int):
        global _hash_lookahead
        rng = self.rng = random.Random(seed)
        self.store_rng = random.Random(seed + 10**6)
        self.async_scheduling = rng.random() < 0.5
        full_block, window_block = rng.choice([(16, 4), (8, 4), (4, 4), (12, 4)])
        window = rng.choice([5, 8, 13, 16, 24, 31])
        num_window_groups = rng.choice([1, 2])
        sparse = rng.random() < 0.4
        self.loads = rng.random() < 0.5
        self.block_sizes = [full_block] + [window_block] * num_window_groups

        layout: dict[str, Any] = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
        full = utils.AttentionSpec(block_size=full_block, **layout)
        groups = [utils.make_kv_cache_group(["full"], full)]
        for i in range(num_window_groups):
            if sparse:
                layer = SparseSlidingWindowManager.layer_config(
                    utils.AttentionSpec(block_size=window_block, **layout),
                    sliding_window=window,
                    max_in_flight_steps=2,
                )
            else:
                layer = utils.sliding_window_layer(
                    block_size=window_block, sliding_window=window, **layout
                )
            groups.append(utils.make_kv_cache_group([f"window{i}"], layer))

        # Enough blocks for the longest request alone, and up to 3.5 times that.
        longest = 125 // full_block + 1
        longest += num_window_groups * (60 // window_block + window // window_block + 5)
        num_gpu_blocks = int(longest * rng.uniform(1.25, 3.5)) + 2
        _config_overrides["max_num_batched_tokens"] = rng.choice([16, 48, 512])
        _config_overrides["max_num_seqs"] = rng.choice([2, 4, 8])
        _hash_lookahead = rng.choice([1, 3, 6]) if late_hashes else 0

        runner = self.runner = utils.RequestRunner(
            block_size=window_block,
            num_gpu_blocks=num_gpu_blocks,
            async_scheduling=self.async_scheduling,
            kv_cache_groups=groups,
            retention_interval=0,
            extra_config_overrides={"offload_prompt_only": False},
        )
        self.scheduler = runner.scheduler
        self.connector = runner.connector_scheduler
        self.worker = runner.worker_connector
        assert self.connector.config.num_hash_lookahead_tokens == _hash_lookahead
        if cut_scan:
            reach = self.connector._swa_reach
            self.connector._swa_reach = {i: n + cut_scan for i, n in reach.items()}

        self.requests: dict[str, Request] = {}
        self.num_requests = 0
        # (request, key) -> the tokens up to the end of the offered chunk.
        self.positions: dict[tuple[str, bytes], int] = {}
        self.offloaded: dict[bytes, Page] = {}
        self.gpu: dict[int, Page] = {}
        self.pending_stores: dict[int, set[int]] = {}
        self.previous_step: tuple | None = None
        self.counts: Counter[str] = Counter()
        self.mismatches: list[str] = []

        self.decline_rate = rng.choice([0, 0.1])
        runner.manager.prepare_store.side_effect = self.prepare_store
        if self.loads:
            runner.manager.lookup.side_effect = lambda keys, ctx, **_: [
                LookupResult.HIT if key in self.offloaded else LookupResult.MISS
                for key in keys
            ]

    def prepare_store(self, keys, positions, req_context, **_):
        if self.store_rng.random() < self.decline_rate:
            self.counts["declined stores"] += 1
            return None
        for key, position in zip(keys, positions, strict=True):
            self.positions[req_context.req_id, key] = position
        return utils.generate_store_output(keys)

    def add_request(self) -> None:
        rng = self.rng
        shared_prefix = rng.choice([0, 0, 1, 2]) * 100_000
        unique = self.num_requests * 1000 + 7
        previous = None
        if self.requests and rng.random() < 0.35:
            previous = self.requests[rng.choice(sorted(self.requests))]
        if previous is not None and len(previous.all_token_ids) < 80:
            # The next turn of an earlier conversation.
            tokens = list(previous.all_token_ids)
            tokens += [unique + i for i in range(rng.randint(1, 20))]
        else:
            tokens = [shared_prefix + i for i in range(rng.randint(0, 40))]
            tokens += [unique + i for i in range(rng.randint(1, 30))]
        self.runner.new_request(token_ids=tokens)
        request = self.scheduler.requests[str(self.runner.req_id)]
        request.max_tokens = request.sampling_params.max_tokens = rng.randint(1, 60)
        self.requests[request.request_id] = request
        self.num_requests += 1

    def pages_written(self, output) -> dict[int, Page]:
        """The pages this step computes or loads."""
        written: dict[int, Page] = {}
        for req_id, num_tokens in output.num_scheduled_tokens.items():
            request = self.scheduler.requests[req_id]
            end = request.num_computed_tokens
            tables = self.scheduler.kv_cache_manager.get_blocks(req_id).blocks
            for group, size in enumerate(self.block_sizes):
                table = tables[group]
                for i in range((end - num_tokens) // size, (end - 1) // size + 1):
                    if i < len(table) and not table[i].is_null:
                        page = Page(request, group, i, min((i + 1) * size, end))
                        written[table[i].block_id] = page
        for job in output.kv_connector_metadata.load_jobs.values():
            block_ids = job.dst_spec.block_ids.tolist()
            for key, block_id in zip(job.src_spec.offload_keys, block_ids, strict=True):
                written[block_id] = self.offloaded[key]
                self.counts["loaded pages"] += 1
        return written

    def check_stores(self, step: int, metadata) -> None:
        for job_id, job in metadata.store_jobs.items():
            req_id = self.connector._job_statuses[job_id].req_id
            request = self.requests[req_id]
            block_ids = job.src_spec.block_ids.tolist()
            self.pending_stores[job_id] = {b for b in block_ids if b}
            for key, block_id in zip(job.dst_spec.offload_keys, block_ids, strict=True):
                group, end = get_offload_group_idx(key), self.positions[req_id, key]
                tokens = tuple(request.all_token_ids[:end])
                expected = Page(tokens, group, end // self.block_sizes[group] - 1, end)
                page = self.gpu.get(block_id)
                self.counts["stored pages"] += 1
                self.counts["after a preemption"] += request.num_preemptions > 0
                if (
                    not block_id
                    or page is None
                    or page[1:] != expected[1:]
                    or page.tokens() != tokens
                ):
                    self.mismatches.append(
                        f"step {step}: request {req_id} ({request.status.name}) stores "
                        f"GPU block {block_id} as group {group}, block {expected.block}"
                    )
                self.offloaded[key] = expected

    def run_worker(self, output, complete_transfers: bool):
        """The worker side of a step, as in RequestRunner._run()."""
        worker, metadata = self.worker, output.kv_connector_metadata
        worker.handle_preemptions(metadata)
        worker.bind_connector_metadata(metadata)
        worker.start_load_kv(self.runner._dummy_ctx)
        if complete_transfers:
            self.runner.offloading_spec.complete_transfers()
        worker.wait_for_save()
        results = worker.get_transfer_results(output.finished_req_ids)
        worker_meta = worker.build_connector_worker_meta() or OffloadingWorkerMetadata()
        worker.clear_connector_metadata()
        requests = [self.scheduler.requests[r] for r in output.num_scheduled_tokens]
        model_output = utils.create_model_runner_output(
            reqs=requests,
            finished_sending=results.finished_sending,
            finished_recving=results.finished_recving,
            invalid_block_ids=worker.get_block_ids_with_load_errors(),
            kv_connector_worker_meta=worker_meta,
            failed_recving=results.failed_recving,
        )
        model_output.sampled_token_ids = [
            [] if request.is_prefill_chunk else [self.sample()] for request in requests
        ]
        return model_output

    def sample(self) -> int:
        if self.rng.random() < 0.02:
            return utils.EOS_TOKEN_ID
        return self.rng.randint(10, 10**6)

    def step(self, step: int) -> None:
        rng, scheduler = self.rng, self.scheduler
        busy = step < BUSY_STEPS
        if busy and len(scheduler.requests) < 9 and rng.random() < 0.35:
            self.add_request()
        output = scheduler.schedule()
        metadata = output.kv_connector_metadata
        self.counts["preemptions"] += len(output.preempted_req_ids or ())

        # A store that is still copying must be flushed before its pages change.
        for job_id in self.runner.offloading_spec.handler.completed_jobs:
            self.pending_stores.pop(job_id, None)
        written = self.pages_written(output)
        flushed = metadata.jobs_to_flush or ()
        for job_id, block_ids in self.pending_stores.items():
            if job_id not in flushed and not block_ids.isdisjoint(written):
                self.mismatches.append(f"step {step}: store {job_id} is overwritten")
        self.gpu.update(written)
        self.check_stores(step, metadata)

        complete = self.loads or rng.random() < 0.5 or not busy
        model_output = self.run_worker(output, complete)
        if not self.async_scheduling:
            scheduler.update_from_output(output, model_output)
        else:
            if self.previous_step is not None:
                scheduler.update_from_output(*self.previous_step)
            self.previous_step = (output, model_output)

        if busy and scheduler.running and rng.random() < 0.02:
            aborted = rng.choice(sorted(r.request_id for r in scheduler.running))
            scheduler.finish_requests(aborted, RequestStatus.FINISHED_ABORTED)
            self.counts["aborts"] += 1
        if busy and rng.random() < 0.01:
            self.counts["resets"] += 1
            try:
                scheduler.reset_prefix_cache(reset_running_requests=True)
            except RuntimeError:
                # A request waits for a load. The running ones are preempted anyway.
                pass

    def run(self) -> None:
        for step in range(BUSY_STEPS + DRAIN_STEPS):
            self.step(step)
            if (
                step >= BUSY_STEPS
                and not self.scheduler.requests
                and not self.connector._job_statuses
                and not self.scheduler.finished_req_ids
            ):
                break
        self.counts["requests"] = self.num_requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs=2, default=(1, 100), metavar="N")
    parser.add_argument("--late-hashes", action="store_true")
    parser.add_argument("--cut-scan", type=int, default=0, metavar="TOKENS")
    args = parser.parse_args()
    utils.create_vllm_config = create_vllm_config

    counts: Counter[str] = Counter()
    failed: dict[int, list[str]] = {}
    first, last = args.seeds
    for seed in range(first, last + 1):
        batch = RandomBatch(seed, args.late_hashes, args.cut_scan)
        batch.run()
        counts += batch.counts
        if batch.mismatches:
            failed[seed] = batch.mismatches

    print(f"{last - first + 1} batches: {dict(counts)}")
    print(
        f"{sum(map(len, failed.values()))} wrong pages or missing flushes "
        f"in {len(failed)} batches"
    )
    for seed, mismatches in list(failed.items())[:5]:
        print(f"  seed {seed}, {mismatches[0]}")


if __name__ == "__main__":
    main()
