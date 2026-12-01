# What changes when a model sees the requested clip?

On 12 published STAR validation questions, Qwen2.5-VL-7B-Instruct answered 6 correctly from whole-video frames and 11 from the requested windows. Six questions changed from wrong to right and one from right to wrong. The same four-frame budget, question, choices and generation settings were used on both sides of each pair. On a separate two-choice Charades-STA control, seven of eight videos had both of their disjoint windows identified correctly with window sampling. Both panels were selected and frozen before inference. [Per-question 7B responses](gpu/rows.csv) · [Analysis plan](analysis-plan.md)

## Strict option accuracy

| Model | Panel | Whole video | Requested window | Wrong → right | Right → wrong |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B-Instruct | 16 adapted Charades-STA windows on 8 videos | 8/16 | 15/16 | 7 | 0 |
| Qwen2.5-VL-7B-Instruct | 12 original STAR questions on 6 videos | 6/12 | 11/12 | 6 | 1 |
| Qwen3.5-0.8B | Same Charades-STA windows | 7/16 | 7/16 | 3 | 3 |
| Qwen3.5-0.8B | Same STAR questions | 1/12 | 1/12 | 1 | 1 |

Each adapted Charades video has the same prompt and opposite labels across its two windows. One deterministic whole-video answer can get at most one window right. In the STAR panel, the authored questions, answer keys and option orders are preserved. The 7B model's regression on `Feasibility_T2_402` and gain on its sibling `Feasibility_T2_400` left that parent at 1/2 in both arms. A supplementary fixed-option-order test revisited four STAR questions on two parents and scored 2/4 → 4/4 on 7B. Those four questions overlap the primary sample. [All 7B scores](gpu/scores.json) · [All 0.8B scores](cpu/scores.json) · [0.8B responses](cpu/rows.csv)

Strict scoring accepts a single option letter with optional parentheses or final period. Every 7B output met this rule. For 0.8B, the strict format failures for whole → window were 2 → 7 on Charades and 11 → 11 on STAR. Accepting explicit leading option labels followed by an explanation gave 8/16 → 11/16 and 1/12 → 4/12 respectively on 0.8B. The scoring files also contain raw lmms-eval ANLS, which can give partial credit to a correct letter followed by punctuation. Both scoring rules retain invalid and truncated responses.

## Which frames reached the model?

| Model and route | Charades-STA in-window frame slots, whole → window | STAR in-window frame slots, whole → window |
| --- | ---: | ---: |
| 7B, verified source frames through its processor | 14/64 → 64/64 | 5/48 → 48/48 |
| 0.8B, images received by the local HTTP inference service | 15/64 → 64/64 | 5/48 → 48/48 |

The counts include both annotation endpoints. With half-open intervals, the Charades window counts are 62/64 on GPU and 63/64 on CPU. Both STAR counts stay unchanged. Seven of the twelve STAR whole-video requests had no frame inside the target window. The 0.8B service received 200 images across 50 calls. All 200 mapped to original frames by PNG and RGB digests, and nine slots repeated a prior selected frame in their own request. The separate 7B test used the frozen source images before that encoder. In both routes a Charades whole-video request is shared by two labeled windows. [Charades HTTP frame trace](charades-frame-delivery.json) · [STAR HTTP frame trace](star-frame-delivery.json) · [7B frame times for each target](gpu/frame-coverage.csv) · [Source frame hashes](../expected.json)

For the NVIDIA A10 run, all five model weight shards matched the published checkpoint, and all 50 sets of generated token IDs decoded to the recorded text. Across the 28 primary comparisons, the input token IDs, attention masks and image grids matched bit for bit. Pixel tensors differed in all 28 comparisons. Each model used greedy decoding with eight output tokens. The whole-video arm uses a specified four-frame sampler. URL servers with other decoders can produce other inputs. [7B prediction and tensor receipts](gpu/predictions.jsonl) · [Acceptance checks](gpu/acceptance.json) · [Model and software versions](gpu/environment.json) · [Reproduction instructions](../README.md)

## What the native EgoTempo replay establishes

With parent files and URL passthrough, the old adapter sent 500 requests for the 500 original records. Ten questions with different answers collapsed into four groups of identical HTTP requests. A single deterministic answer per group can earn full lmms-eval ANLS on at most four of those ten questions. The patch rejects all 500 bounded requests before HTTP and points the caller to pre-trimmed clips or local sampling. Running the model on native EgoTempo requires the original licensed Ego4D footage. Overall EgoTempo accuracy remains unmeasured. [Native transport reproduction](../README.md#native-transport-replay-without-ego4d-footage) · [Native ANLS bound](native-egotempo-bound.json) · [Ego4D access](https://ego4d-data.org/docs/start-here/)
