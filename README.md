# Checks for vLLM's KV offloading with sliding windows

Four programs behind our comments in [vllm-project/vllm#78273](https://github.com/vllm-project/vllm/pull/78273). That change stores the last sliding window of an answer, so the next turn of the conversation can load it instead of computing it again.

| program | question | result at 7c80789 |
|---|---|---|
| `check_stored_pages.py` | Does the connector ever store a GPU page that already holds something else? | No: 985,668 stored pages in 1,400 random batches with 6,031 aborted requests, no mismatch |
| `next_turn_hits.py` | How much of a conversation does its next turn load? | Every aligned token if both kinds of blocks have the same size, also after a preemption |
| `stop_string_hits.py` | And after an answer that was aborted? | 94% of the aligned tokens after a stop string, 97% if the client stopped the answer; 47% and 50% on main |
| `time_update_req_states.py` | What does the connector cost per decode step? | See below |

**Revisions.** 7c80789 is the pull request rebased onto 2cf11e06, "main" here. 270aab3 starts from d43e2044, the earlier revisions 1a0eb39 and e834eed from 5c813964. All checks on this page print the same for 7c80789 as for 270aab3, byte for byte. Only the time per step differs. The programs run before and after [the move of the scheduler modules](https://github.com/vllm-project/vllm/pull/77539).

**How to run.** From the root of a vLLM checkout where the offloading unit tests run:

```
export PYTHONPATH=. PYTHONHASHSEED=0
python path/to/check_stored_pages.py --seeds 1 1100
python path/to/check_stored_pages.py --seeds 2001 2300 --late-hashes
python path/to/check_stored_pages.py --seeds 1 200 --cut-scan 4
python path/to/next_turn_hits.py
python path/to/stop_string_hits.py
python path/to/stop_string_hits.py --client-abort
python path/to/stop_string_hits.py --client-abort --preempt
python path/to/time_update_req_states.py --requests 1000 --window 4096 --groups 1
```

**What it ran on.** Python 3.12 and torch 2.14 on a Ryzen 9 7950X3D, without a GPU and without model weights. The programs drive the real scheduler and the real offloading connector through vLLM's own unit-test harness. The offloading manager is the mock from that harness. Everything together takes about ten minutes.

**What a result means.** No mismatch means that every page the connector chose to store still held the tokens its key promises. The last `check_stored_pages.py` command ends the scan of a running request one block too early, to show that the check can fail: it finds wrong pages in 148 of 200 batches.

## The next turn

60 random conversations per setup, one at a time, with prompts and answers of 1 to 260 tokens. The GPU prefix cache is reset before the second turn, so only offloaded tokens can hit. The numbers are shares of the most that block alignment allows. main gives the same shares as the earlier merge bases, 7c80789 and 270aab3 the same as e834eed.

| full-attention blocks | sliding-window blocks | window | main | 1a0eb39 | 7c80789 |
|---:|---:|---:|---:|---:|---:|
| 16 tokens | 16 tokens | 64 or 512 tokens | 50% | 100% | 100% |
| 16, preempted in the middle of the answer | 16 | 64 | 75% | 75% | 100% |
| 16 | 4, sparse | 8 | 50% | 50% | 65% |
| 16 | 4 | 8 | 50% | 65% | 65% |
| 64 | 16 | 128 | 44% | 68% | 68% |

With larger full-attention blocks, part of the window is often reused before the answer ends. The connector then skips that window, as the documentation in the pull request says.

## After an abort

The output processor finds a stop string and aborts the request in the core, so the connector sees `FINISHED_ABORTED`. @sohom-cs [pointed this out](https://github.com/vllm-project/vllm/pull/78273#pullrequestreview-6540315593), and since 270aab3 the window is stored then as well. A client that stops the answer ends in the same way. 200 random conversations per row, 16-token blocks. The next turn repeats the answer up to the stop string, or as much of it as the client has seen.

| the answer ended by | window | main and e834eed | 7c80789 |
|---|---:|---:|---:|
| a stop string of 1 to 3 tokens, the abort at once or one step later | 64 tokens | 47% | 94% |
| the same | 512 tokens | 47% | 100% |
| the client, the abort up to three steps later | 64 tokens | 50% | 97% |
| the same | 512 tokens | 50% | 99.9% |
| the client, after a preemption in the middle of the answer | 64 tokens | 73% | 99% |
| the same | 512 tokens | 73% | 99.8% |

What is missing with the shorter window comes from tokens computed after the point where the next turn resumes. In 19 of the 200 conversations with a stop string they cross the next block boundary, and the stored window ends one block too late. On a live server the abort may take longer to arrive, so the share will differ. A few conversations stop right after the last token of a block: that token was not computed yet, so its block cannot be stored.

## Time per decode step

Median `build_connector_meta` per decode step in ms. The first table is the benchmark from the description of the pull request on this machine, middle of nine runs. The four versions took turns, and all six fingerprints of the store jobs match the ones the author published. "270aab3, rebased" is d370315, the commit before 7c80789.

| running requests | sliding windows, tokens | main | 270aab3, rebased | 7c80789 | 7c80789 with `isdisjoint` |
|---:|---|---:|---:|---:|---:|
| 64 | 6 × 512 | 0.88 | 1.17 | 0.98 | 0.92 |
| 16 | 1 × 128 | 0.06 | 0.05 | 0.05 | 0.05 |
| 64 | 64, 512, 1024 | 0.55 | 0.67 | 0.58 | 0.54 |

The last column adds one shortcut in `scheduler.py`: the scan of a running request skips the loop over its pages if none of them is written in this step. The pull request leaves it out, because it copies the scanned part of the block list. The times here include that copy. Every check on this page gives the same output with it, byte for byte.

```diff
                         block_ids = group_state.block_ids
+                        if write_candidates.isdisjoint(block_ids[start:end]):
+                            continue
                         for j in range(start, end):
```

`shortcuts.diff` is for 270aab3. It has this shortcut and computes, once per group, the conditions of `_decode_window` that never change. 7c80789 does the second part itself. For the numbers at 270aab3, see [our comment](https://github.com/vllm-project/vllm/pull/78273#issuecomment-8185025108).

The second table has more requests, 160 steps per run. It was measured at 270aab3 on d43e2044:

| running requests | sliding-window groups | main | 270aab3 |
|---:|---|---:|---:|
| 1,000 | one, 256 blocks (Gemma 2 9B) | 9 | 8 |
| 1,000 | six, 64 blocks each (Gemma 3 27B) | 22 | 24 |

Each number is the middle of the five quietest rounds, picked by how many other threads were running, not by the result. In both rows the five rounds of the two revisions overlap.

For the revisions before the rebase, see [our earlier comment](https://github.com/vllm-project/vllm/pull/78273#issuecomment-8179903244).

## What this does not show

- Nothing here ran on a GPU. The copies themselves are not tested, and the time a live server spends per step is not measured.
- `check_stored_pages.py` uses blocks of 4 to 16 tokens, windows of 5 to 31 tokens and at most eight running requests. It does not cover speculative decoding, apart from hashes that arrive late, or decode context parallelism.
- The shares in the next-turn and abort tables depend on the lengths of the prompts and the answers.

Parts of `check_stored_pages.py` and `stop_string_hits.py` follow `RequestRunner._run()` from vLLM's unit tests (Apache-2.0).
