# Checks for vLLM's KV offloading with sliding windows

Four programs behind our comments in [vllm-project/vllm#78273](https://github.com/vllm-project/vllm/pull/78273). That change stores the last sliding window of an answer, so the next turn of the conversation can load it instead of computing it again.

| program | question | result at e834eed |
|---|---|---|
| `check_stored_pages.py` | Does the connector ever store a GPU page that already holds something else? | No: 980,325 stored pages in 1,400 random batches, no mismatch |
| `next_turn_hits.py` | How much of a conversation does its next turn load? | Every aligned token if both kinds of blocks have the same size, also after a preemption |
| `stop_string_hits.py` | And after an answer that ended on a stop string? | 47% of the aligned tokens, as before the change; 94% if aborted requests store their window too |
| `time_update_req_states.py` | What does the connector cost per decode step? | No more than before the change |

**How to run.** From the root of a vLLM checkout where the offloading unit tests run:

```
export PYTHONPATH=. PYTHONHASHSEED=0
python path/to/check_stored_pages.py --seeds 1 1100
python path/to/check_stored_pages.py --seeds 2001 2300 --late-hashes
python path/to/check_stored_pages.py --seeds 1 200 --cut-scan 4
python path/to/next_turn_hits.py
python path/to/stop_string_hits.py
python path/to/stop_string_hits.py --store-aborted
python path/to/time_update_req_states.py --requests 1000 --window 4096 --groups 1
```

**What it ran on.** Python 3.12 and torch 2.14 on a Ryzen 9 7950X3D, without a GPU and without model weights. The programs drive the real scheduler and the real offloading connector through vLLM's own unit-test harness. The offloading manager is the mock from that harness. Everything together takes about ten minutes.

**What a result means.** No mismatch means that every page the connector chose to store still held the tokens its key promises. The last `check_stored_pages.py` command ends the scan of a running request one block too early, to show that the check can fail: it finds wrong pages in 147 of 200 batches.

## The next turn

60 random conversations per setup, one at a time, with prompts and answers of 1 to 260 tokens. The GPU prefix cache is reset before the second turn, so only offloaded tokens can hit. The numbers are shares of the most that block alignment allows.

| full-attention blocks | sliding-window blocks | window | merge base | 1a0eb39 | e834eed |
|---:|---:|---:|---:|---:|---:|
| 16 tokens | 16 tokens | 64 or 512 tokens | 50% | 100% | 100% |
| 16, preempted in the middle of the answer | 16 | 64 | 75% | 75% | 100% |
| 16 | 4, sparse | 8 | 50% | 50% | 65% |
| 16 | 4 | 8 | 50% | 65% | 65% |
| 64 | 16 | 128 | 44% | 68% | 68% |

With larger full-attention blocks, part of the window is often reused before the answer ends. The connector then skips that window, as the documentation in the pull request says.

## After a stop string

The output processor finds a stop string and aborts the request in the core, so the connector sees `FINISHED_ABORTED`. @sohom-cs [pointed this out](https://github.com/vllm-project/vllm/pull/78273#pullrequestreview-6540315593). 200 random conversations, 16-token blocks, stop strings of 1 to 3 tokens, the abort arriving at once or one step later:

| window | merge base | e834eed | e834eed, aborted requests store their window too |
|---:|---:|---:|---:|
| 64 tokens | 47% | 47% | 94% |
| 512 tokens | 47% | 47% | 100% |

In 19 of the 200 conversations with the shorter window, the tokens computed after the stop string cross the next block boundary. The stored window then ends one block past the point where the next turn resumes. On a live server the abort may take longer to arrive, so the share will differ.

With `RequestStatus.FINISHED_ABORTED` added to the list in `_decode_window`, `check_stored_pages.py` still finds no mismatch: 985,668 stored pages in the same 1,400 batches, with 6,031 aborted requests.

## Time per decode step

Median `build_connector_meta` per decode step over 160 steps, one thread. The three revisions ran one after another, at least 11 rounds per row. Each number is the middle of the five quietest rounds, picked by how many other threads were running, not by the result. The merge base is 5c813964.

| running requests | sliding-window groups | merge base | 1a0eb39 | e834eed |
|---:|---|---:|---:|---:|
| 1,000 | one, 256 blocks (Gemma 2 9B) | 11 ms | 20 ms | 8 ms |
| 1,000 | six, 64 blocks each (Gemma 3 27B) | 26 ms | 53 ms | 21 ms |

For fewer requests, use the benchmark in the description of the pull request. On this machine, idle, it gives (median ms per step, middle of five runs):

| running requests | sliding windows, tokens | merge base | 1a0eb39 | e834eed |
|---:|---|---:|---:|---:|
| 64 | 6 × 512 | 1.26 | 2.92 | 1.20 |
| 16 | 1 × 128 | 0.11 | 0.11 | 0.07 |
| 64 | 64, 512, 1024 | 0.82 | 1.63 | 0.71 |

All nine fingerprints of the store jobs match the ones the author published.

## What this does not show

- Nothing here ran on a GPU. The copies themselves are not tested, and the time a live server spends per step is not measured.
- `check_stored_pages.py` uses blocks of 4 to 16 tokens, windows of 5 to 31 tokens and at most eight running requests. It does not cover speculative decoding, apart from hashes that arrive late, or decode context parallelism.
- The shares in the next-turn and stop-string tables depend on the lengths of the prompts and the answers.

Parts of `check_stored_pages.py` and `stop_string_hits.py` follow `RequestRunner._run()` from vLLM's unit tests (Apache-2.0).
