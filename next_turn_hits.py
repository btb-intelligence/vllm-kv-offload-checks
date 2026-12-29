"""Measure how much of a conversation its next turn loads from the offload tier.

For each setup it runs random conversations one at a time, on the real Scheduler
and the real offloading connector scheduler from the unit tests, without a GPU. It
resets the GPU prefix cache before the second turn, so only offloaded tokens can
hit, and compares them with the most that block alignment allows.

Run it from the root of a vLLM checkout, once per revision:

    export PYTHONPATH=.
    python next_turn_hits.py
"""

import argparse
import random
from typing import Any, NamedTuple

import torch

from tests.v1.kv_connector.unit.offloading_connector import utils
from vllm.v1.core.single_type_kv_cache_manager import SparseSlidingWindowManager
from vllm.v1.kv_offload.base import LookupResult


class Setup(NamedTuple):
    full_block: int
    window_block: int
    window: int
    sparse: bool = False
    preempt: bool = False

    def __str__(self) -> str:
        return (
            f"{self.full_block}-token full-attention blocks, {self.window_block}-token "
            f"{'sparse ' if self.sparse else ''}sliding-window blocks, "
            f"window {self.window}"
            f"{', preempted in the middle of the answer' if self.preempt else ''}"
        )


SETUPS = (
    Setup(16, 16, 64),
    Setup(16, 16, 512),
    Setup(16, 16, 64, preempt=True),
    Setup(16, 4, 8, sparse=True),
    Setup(16, 4, 8),
    Setup(64, 16, 128),
)

_create_vllm_config = utils.create_vllm_config


def create_vllm_config(**kwargs):
    overrides = {"max_model_len": 2000, "max_num_batched_tokens": 2048}
    return _create_vllm_config(**{**kwargs, **overrides})


def make_runner(setup: Setup) -> utils.RequestRunner:
    layout: dict[str, Any] = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    if setup.sparse:
        layer = SparseSlidingWindowManager.layer_config(
            utils.AttentionSpec(block_size=setup.window_block, **layout),
            sliding_window=setup.window,
            max_in_flight_steps=2,
        )
    else:
        layer = utils.sliding_window_layer(
            block_size=setup.window_block, sliding_window=setup.window, **layout
        )
    full = utils.AttentionSpec(block_size=setup.full_block, **layout)
    runner = utils.RequestRunner(
        block_size=setup.window_block,
        num_gpu_blocks=4000,
        async_scheduling=True,
        kv_cache_groups=[
            utils.make_kv_cache_group(["full"], full),
            utils.make_kv_cache_group(["window"], layer),
        ],
        retention_interval=0,
        extra_config_overrides={"offload_prompt_only": False},
    )
    # Bookkeeping of the harness, not part of the connector.
    runner._update_gpu_blocks = runner._parse_transfers = lambda: None
    return runner


def measure(setup: Setup, conversations: int) -> None:
    runner = make_runner(setup)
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
    loaded = possible = empty = 0
    for i in range(conversations):
        prompt = [i * 10_000 + j for j in range(rng.randint(1, 260))]
        answer = [i * 10_000 + 5000 + j for j in range(rng.randint(1, 260))]
        runner.new_request(token_ids=prompt)
        request = scheduler.requests[str(runner.req_id)]
        if setup.preempt and len(answer) > 20:
            half = len(answer) // 2
            runner._run(answer[:half], complete_transfers=True)
            scheduler.reset_prefix_cache(reset_running_requests=True)
            answer = answer[half:]
        runner._run([*answer, utils.EOS_TOKEN_ID], complete_transfers=True)
        tokens = list(request.all_token_ids)

        scheduler.reset_prefix_cache()
        matched.clear()
        runner.new_request(token_ids=tokens + [i * 10_000 + 9000 + j for j in range(5)])
        runner._run([utils.EOS_TOKEN_ID], complete_transfers=True)
        scheduler.reset_prefix_cache()

        # The last sampled token was never computed.
        aligned = (len(tokens) - 1) // setup.full_block * setup.full_block
        possible += aligned
        loaded += max(matched)
        empty += aligned > 0 and max(matched) == 0
        offloaded.clear()
    print(
        f"{setup}: {loaded} of {possible} aligned tokens ({loaded / possible:.1%}), "
        f"{empty} of {conversations} next turns load nothing"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversations", type=int, default=60)
    args = parser.parse_args()
    utils.create_vllm_config = create_vllm_config
    for setup in SETUPS:
        measure(setup, args.conversations)


if __name__ == "__main__":
    main()
