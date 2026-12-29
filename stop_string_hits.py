"""Measure what the next turn loads after an answer that was aborted.

The output processor finds a stop string and aborts the request in the core. The
offloading connector then sees FINISHED_ABORTED, and the core may have computed a few
more tokens. The next turn repeats the prompt and the answer up to the stop string.

With --client-abort the client stops the answer half way instead. The abort arrives up
to three steps after the last token the client has seen, and the next turn repeats the
prompt and what the client has seen. With --preempt the request is also preempted and
resumed once in the middle of the answer.

It runs random conversations one at a time, on the real AsyncScheduler and the real
offloading connector scheduler from the unit tests, without a GPU. The GPU prefix
cache is reset before the second turn, so only offloaded tokens can hit.

Run it from the root of a vLLM checkout:

    export PYTHONPATH=.
    python stop_string_hits.py
    python stop_string_hits.py --client-abort
    python stop_string_hits.py --client-abort --preempt
    python stop_string_hits.py --store-aborted

The last command treats FINISHED_ABORTED like the endings that store the decode
window. It is for 1a0eb39 and e834eed, which do not do so themselves.
"""

import argparse
import random
from collections.abc import Iterator
from typing import Any

import torch

from tests.v1.kv_connector.unit.offloading_connector import utils
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 16
MAX_STEPS = 3000

_create_vllm_config = utils.create_vllm_config


def create_vllm_config(**kwargs):
    kwargs |= {"max_model_len": 2000, "max_num_batched_tokens": 2048}
    return _create_vllm_config(**kwargs)


def store_aborted() -> None:
    """Same effect as adding FINISHED_ABORTED to the list in `_decode_window`."""
    # Both revisions are older than vLLM #77539, which moved this module.
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
        candidates,
    )

    decode_window = candidates._decode_window

    def decode_window_with_aborted(config, req_status, group_idx):
        request = req_status.req
        if request.status is not RequestStatus.FINISHED_ABORTED:
            return decode_window(config, req_status, group_idx)
        request.status = RequestStatus.FINISHED_STOPPED
        try:
            return decode_window(config, req_status, group_idx)
        finally:
            request.status = RequestStatus.FINISHED_ABORTED

    candidates._decode_window = decode_window_with_aborted


def run_worker(runner: utils.RequestRunner, output, tokens: Iterator[int]):
    """The worker side of a step, as in RequestRunner._run()."""
    worker = runner.worker_connector
    metadata = output.kv_connector_metadata
    worker.handle_preemptions(metadata)
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(runner._dummy_ctx)
    runner.offloading_spec.complete_transfers()
    worker.wait_for_save()
    results = worker.get_transfer_results(output.finished_req_ids)
    worker_meta = worker.build_connector_worker_meta() or OffloadingWorkerMetadata()
    worker.clear_connector_metadata()
    requests = [runner.scheduler.requests[r] for r in output.num_scheduled_tokens]
    model_output = utils.create_model_runner_output(
        reqs=requests,
        finished_sending=results.finished_sending,
        finished_recving=results.finished_recving,
        invalid_block_ids=worker.get_block_ids_with_load_errors(),
        kv_connector_worker_meta=worker_meta,
        failed_recving=results.failed_recving,
    )
    model_output.sampled_token_ids = [
        [] if request.is_prefill_chunk else [next(tokens)] for request in requests
    ]
    return model_output


def run_turn(
    runner: utils.RequestRunner,
    tokens: Iterator[int],
    request: Request | None = None,
    stop_after: int = 0,
    abort_delay: int = 0,
    preempt_after: int | None = None,
) -> None:
    """Step until nothing is left, with one step always in flight.

    With a request, abort it `abort_delay` steps after its output reached
    `stop_after` tokens. For a stop string, the last of them completes it.
    `preempt_after` output tokens, the request is preempted once.
    """
    scheduler, connector = runner.scheduler, runner.connector_scheduler
    previous_step = None
    steps_to_abort = None
    for _ in range(MAX_STEPS):
        if request is not None and not request.is_finished():
            if preempt_after is not None and request.num_output_tokens >= preempt_after:
                preempt_after = None
                try:
                    scheduler.reset_prefix_cache(reset_running_requests=True)
                except RuntimeError:
                    # A store job still holds pages. The request is preempted anyway.
                    pass
            if steps_to_abort is None and request.num_output_tokens >= stop_after:
                steps_to_abort = abort_delay
            if steps_to_abort == 0:
                scheduler.finish_requests(
                    request.request_id, RequestStatus.FINISHED_ABORTED
                )
            elif steps_to_abort is not None:
                steps_to_abort -= 1
        output = scheduler.schedule()
        model_output = run_worker(runner, output, tokens)
        if previous_step is not None:
            scheduler.update_from_output(*previous_step)
        previous_step = (output, model_output)
        if (
            not scheduler.requests
            and not connector._job_statuses
            and not scheduler.finished_req_ids
        ):
            return
    raise RuntimeError(f"Not done after {MAX_STEPS} steps")


def measure(
    window: int, conversations: int, client_abort: bool = False, preempt: bool = False
) -> None:
    layout: dict[str, Any] = dict(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    window_layer = utils.sliding_window_layer(sliding_window=window, **layout)
    runner = utils.RequestRunner(
        block_size=BLOCK_SIZE,
        num_gpu_blocks=4000,
        async_scheduling=True,
        kv_cache_groups=[
            utils.make_kv_cache_group(["full"], utils.AttentionSpec(**layout)),
            utils.make_kv_cache_group(["window"], window_layer),
        ],
        retention_interval=0,
        extra_config_overrides={"offload_prompt_only": False},
    )
    # Bookkeeping of the harness, not part of the connector.
    runner._update_gpu_blocks = runner._parse_transfers = lambda: None
    scheduler, connector = runner.scheduler, runner.connector_scheduler
    offloaded: set[bytes] = set()
    matched: list[int] = []

    def prepare_store(keys, *_, **__):
        offloaded.update(keys)
        return utils.generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store
    runner.manager.lookup.side_effect = lambda keys, ctx, **_: [
        LookupResult.HIT if key in offloaded else LookupResult.MISS for key in keys
    ]
    get_num_new_matched_tokens = connector.get_num_new_matched_tokens

    def record_matched_tokens(*args, **kwargs):
        result = get_num_new_matched_tokens(*args, **kwargs)
        matched.append(result[0] or 0)
        return result

    connector.get_num_new_matched_tokens = record_matched_tokens

    rng = random.Random(7)
    loaded = possible = short = one_block_late = 0
    for i in range(conversations):
        prompt = [i * 10_000 + j for j in range(rng.randint(1, 260))]
        answer_len = rng.randint(1, 260)
        stop_string_len = 0 if client_abort else rng.randint(1, 3)
        abort_delay = rng.randint(0, 3 if client_abort else 1)
        preempt_after = rng.randint(1, answer_len) if preempt else None
        output = [i * 10_000 + 5000 + j for j in range(answer_len + 20)]
        runner.new_request(token_ids=prompt)
        request = scheduler.requests[str(runner.req_id)]
        stop_after = answer_len + stop_string_len
        run_turn(
            runner, iter(output), request, stop_after, abort_delay, preempt_after
        )
        assert request.status is RequestStatus.FINISHED_ABORTED
        assert request.num_preemptions == preempt

        scheduler.reset_prefix_cache()
        matched.clear()
        # A preemption drops the token in flight, so read what was really said.
        shared = prompt + list(request.output_token_ids)[:answer_len]
        runner.new_request(token_ids=shared + [i * 10_000 + 9000 + j for j in range(5)])
        run_turn(runner, iter([utils.EOS_TOKEN_ID, 0, 0, 0]))
        scheduler.reset_prefix_cache()

        aligned = len(shared) // BLOCK_SIZE * BLOCK_SIZE
        computed = request.num_computed_tokens - request.num_in_flight_tokens
        boundary = min(computed, request.num_tokens - 1) // BLOCK_SIZE * BLOCK_SIZE
        possible += aligned
        loaded += max(matched)
        short += max(matched) < aligned
        one_block_late += max(matched) < aligned < boundary
        offloaded.clear()
    print(
        f"window {window}: {loaded} of {possible} aligned tokens "
        f"({loaded / possible:.1%}); {short} of {conversations} next turns load less "
        f"than they could, in {one_block_late} of them the core had crossed the next "
        f"block boundary after the {'seen part' if client_abort else 'stop string'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversations", type=int, default=200)
    parser.add_argument("--store-aborted", action="store_true")
    parser.add_argument("--client-abort", action="store_true")
    parser.add_argument("--preempt", action="store_true")
    args = parser.parse_args()
    utils.create_vllm_config = create_vllm_config
    if args.store_aborted:
        store_aborted()
    for window in (64, 512):
        measure(window, args.conversations, args.client_abort, args.preempt)


if __name__ == "__main__":
    main()
