# Paired clip evidence

At lmms-eval commit `120199551ba869237ee856d6a4d015f7a67630a7`, a locally served Qwen3.5-0.8B generated all 50 planned responses. The comparison holds the question, options, model, four-frame input budget and greedy decoding settings fixed. Whole-parent controls use the same client-side sampler as the requested-window arm. An arbitrary deployment of the legacy URL mode may use a different server sampler.

| Selected panel | Requested-window frames in target | Whole-parent frames in target | Strict choice correct, whole → window | Explicit choice including a leading option marker, whole → window |
| --- | ---: | ---: | ---: | ---: |
| Charades-STA action pairs, 16 windows on 8 videos | 64/64 | 15/64 | 7/16 → 7/16 | 8/16 → 11/16 |
| STAR validation, 12 authored questions on 6 videos | 48/48 | 5/48 | 1/12 → 1/12 | 1/12 → 4/12 |

Frame counts use the real image bytes received by the serving endpoint and closed annotation intervals. With half-open ends the Charades count is 63/64 against 15/64; STAR is unchanged. Across the 50 requests, 200/200 transmitted images matched a source frame by encoded bytes and RGB digest. Nine slots repeated an earlier selected frame from the same request. The encoded inputs supplied to the separate GPU runner use the independently verified source frames before this temporary-image cache.

The strict rule accepts an answer containing just an option letter, with optional surrounding parentheses, a closing parenthesis or final period. The explicit-choice sensitivity additionally accepts a leading option label marked with punctuation, followed by an explanation. Truncated and invalid replies stay in both denominators. These purposively selected panels do not estimate overall EgoTempo accuracy. The independent subset of 500 EgoTempo annotations can be replayed without original footage using the transport instructions in the README. For a single deterministic response per identical HTTP body, at most 4 of the 10 colliding questions can receive full ANLS credit. The original benchmark footage requires an Ego4D license.

[Scoring definition](analysis-plan.md) · [Per-question responses](cpu/rows.csv) · [Scoring receipts](cpu/scores.json) · [Source reconstruction and inference](../README.md)
