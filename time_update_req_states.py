"""Time build_connector_meta and _update_req_states of the offloading connector.

Measures decode steps, without a GPU.

It drives the real Scheduler and the real offloading connector scheduler through
RequestRunner from the offloading unit tests. The offloading manager is the mock
from that harness, so the cost of the manager itself is not included.

Run it from the root of a vLLM checkout, once per revision, on a quiet machine:

    export PYTHONPATH=.
    python time_update_req_states.py --requests 1000 --window 4096 --groups 1
    python time_update_req_states.py --requests 1000 --window 1024 --groups 6

The first command has the window and the number of sliding-window groups of
Gemma 2 9B, the second one those of Gemma 3 27B.
"""

import argparse
import gc
import time

import torch

from tests.v1.kv_connector.unit.offloading_connector import utils

BLOCK_SIZE = 16
WARMUP_STEPS = 40


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--window", type=int, default=4096, help="in tokens")
    parser.add_argument("--groups", type=int, default=1, help="sliding-window groups")
    parser.add_argument("--steps", type=int, default=160, help="timed decode steps")
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="keep offload_prompt_only at its default of true",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="also time _first_live_block_idx, which finds where the scan starts",
    )
    return parser.parse_args()


def make_runner(args: argparse.Namespace, prompt_len: int) -> utils.RequestRunner:
    """One full-attention group plus `args.groups` sliding-window groups."""
    original = utils.create_vllm_config

    def create_vllm_config(**kwargs):
        # Let every request run at once, and lift the length limit of the test model.
        kwargs |= {
            "max_num_seqs": args.requests,
            "max_num_batched_tokens": (prompt_len + BLOCK_SIZE) * args.requests + 4096,
            "max_model_len": prompt_len + 4096,
            "hf_overrides": {"max_position_embeddings": prompt_len + 8192},
        }
        return original(**kwargs)

    layout = dict(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    groups = [utils.make_kv_cache_group(["full"], utils.AttentionSpec(**layout))]
    for i in range(args.groups):
        layer = utils.sliding_window_layer(sliding_window=args.window, **layout)
        groups.append(utils.make_kv_cache_group([f"window{i}"], layer))

    tokens = prompt_len + 2 * BLOCK_SIZE + WARMUP_STEPS + args.steps + 64
    num_blocks = args.requests * len(groups) * tokens // BLOCK_SIZE
    utils.create_vllm_config = create_vllm_config
    try:
        runner = utils.RequestRunner(
            block_size=BLOCK_SIZE,
            num_gpu_blocks=int(num_blocks * 1.15) + 1000,
            async_scheduling=True,
            kv_cache_groups=groups,
            retention_interval=0,
            extra_config_overrides={"offload_prompt_only": args.prompt_only},
        )
    finally:
        utils.create_vllm_config = original
    runner.manager.prepare_store.side_effect = (
        lambda keys, *_, **__: utils.generate_store_output(keys)
    )
    # Bookkeeping of the harness, not part of the connector.
    runner._update_gpu_blocks = runner._parse_transfers = lambda: None
    return runner


def percentile(values: list[int], share: float) -> int:
    return sorted(values)[min(len(values) - 1, int(share * len(values)))]


def main() -> None:
    args = parse_args()
    prompt_len = args.window + 10 * BLOCK_SIZE
    runner = make_runner(args, prompt_len)
    connector = runner.connector_scheduler
    assert len(connector._running_freed_groups) == args.groups

    # Prompts are longer than the window and differ in length by one token, so on
    # every step one request in BLOCK_SIZE needs a new block, as in a live batch.
    for i in range(args.requests):
        start = i * 100_003
        length = prompt_len + i % BLOCK_SIZE
        runner.new_request(token_ids=list(range(start, start + length)))
    runner._run([7] * WARMUP_STEPS, complete_transfers=True)
    assert len(runner.scheduler.running) == args.requests

    metas: list[int] = []
    totals: list[int] = []
    starts: list[int] = []
    spent = 0
    build_connector_meta = connector.build_connector_meta
    update_req_states = connector._update_req_states
    first_live_block_idx = connector._first_live_block_idx

    def timed_build(scheduler_output):
        begin = time.perf_counter_ns()
        metadata = build_connector_meta(scheduler_output)
        metas.append(time.perf_counter_ns() - begin)
        return metadata

    def timed_update(scheduler_output) -> None:
        nonlocal spent
        spent = 0
        begin = time.perf_counter_ns()
        update_req_states(scheduler_output)
        elapsed = time.perf_counter_ns() - begin
        # The scan runs only on steps where the GPU writes into new blocks.
        if connector._current_batch_write_candidate_block_ids:
            totals.append(elapsed)
            starts.append(spent)

    def timed_first_live_block_idx(*call_args) -> int:
        nonlocal spent
        begin = time.perf_counter_ns()
        idx = first_live_block_idx(*call_args)
        spent += time.perf_counter_ns() - begin
        return idx

    connector.build_connector_meta = timed_build
    connector._update_req_states = timed_update
    if args.split:
        connector._first_live_block_idx = timed_first_live_block_idx
    gc.collect()
    gc.freeze()
    runner._run([7] * args.steps, complete_transfers=True)
    assert len(runner.scheduler.running) == args.requests

    print(
        f"{args.requests} requests, {args.groups} sliding-window group(s) of "
        f"{args.window // BLOCK_SIZE} blocks, offload_prompt_only={args.prompt_only}"
    )
    for name, values in (
        ("build_connector_meta, every step", metas),
        ("_update_req_states, write steps", totals),
    ):
        print(
            f"  {name}: median {percentile(values, 0.5) / 1e6:.3f} ms, "
            f"p95 {percentile(values, 0.95) / 1e6:.3f} ms, {len(values)} steps"
        )
    if args.split:
        rest = [total - start for total, start in zip(totals, starts)]
        print(
            f"    finding the window start: {percentile(starts, 0.5) / 1e6:.3f} ms, "
            f"everything else, with the scan: {percentile(rest, 0.5) / 1e6:.3f} ms "
            "(medians; the timers add to both)"
        )


if __name__ == "__main__":
    main()
