# Copy drafts

`--copy-drafts` makes replies faster when they repeat text that is already in the chat, such as an edited file or a quote.
It is off by default.
The `16gb` and `glimmer-16gb` profiles of the [bundle](../bundle/README.md) turn it on.

It was measured on one PC only, with two models and their 16 GB profiles.
The 8 GB profiles were not tested, so they keep it off.

## How it works

A model writes one token per step.
With drafts, the program guesses the next tokens and the model checks all the guesses in one step, which costs less than a step for each.
`--mtp` guesses with a small extra part of the model.
`--copy-drafts` adds a second source: it looks for the last few tokens earlier in the chat and guesses that the same text follows again.

A copy can guess 4, 8 or 16 tokens at once, but a wrong one wastes time.
So before each step the program compares both ways:

- How many tokens it expects to get. It counts how often copies were right in this reply. It also checks the copies it did not use against the text that came out, which costs nothing.
- How many milliseconds the step takes. It measures this while it runs, and leaves out the first steps of a reply and the first step of each size, because those are slow for other reasons.

It copies only when that promises at least 10% more tokens per millisecond.
Otherwise the step is the same as without the flag.
A cost learned in a slow moment fades, so copies are tried again later.

The model still checks every guess, and sampling keeps the model's own distribution.

## Use it

```bash
rustystrata serve --model MODEL.gguf --gpu --mtp 2 --copy-drafts
```

- Remove the flag, or the line `copy_drafts = true` in a preset, to go back.
- It needs `--mtp`, or a dense model without recurrent layers, such as Muse Glimmer. There the plain step is one token without drafts.
- It needs one server slot. It is ignored with a message together with `--spec-type`, `--rpc` or `--fixed-experts`. Runs with `--fixed-experts` must repeat, and this goes by measured time.
- After an image prompt the model runs without drafts, as before.
- The draft numbers in the log and the monitor count both kinds.
- It works on top of a calibrated `--mtp` and saves nothing to disk.
- A graphics driver may compile once for each new copy size. That took about a second per size.

## Measurements

Measured on 23 December 2026 with an RX 9070 XT 16 GB, Ryzen 7 9700X, 32 GB RAM, Windows 11, Vulkan, Qwen4-35B-A3B (GSQ-RCO IQ3_S) and the `16gb` profile.
The model file had the same quantization and size as the public one, but other weights.

Tokens per second while writing: median, and the lowest and highest of at least 5 runs (4 for the added section with copies at temperature 0).
RustyStrata 1.0.0 without the flag and the new version with it ran in turns, each time in a new server.
Differences under about 8% are noise on this PC.

| Task | Before, temperature 1.0 | With copies | | Before, temperature 0 | With copies | |
|---|---|---|---|---|---|---|
| File edit, Python | 174 (172-174) | 239 (237-240) | +38% | 179 (178-180) | 255 (250-256) | +43% |
| File edit, PowerShell | 170 (166-170) | 219 (209-223) | +29% | 184 (181-184) | 246 (235-251) | +34% |
| File edit, TOML | 169 (167-170) | 212 (208-215) | +26% | 180 (179-181) | 233 (233-235) | +29% |
| Agent chat: write an edited file | 148 (122-160) | 194 (156-217) | +31% | 154 (146-157) | 195 (159-207) | +27% |
| Agent chat: add a section to a file | 148 (128-152) | 197 (184-217) | +33% | 152 (147-157) | 199 (170-209) | +32% |
| Quote from a document | 162 (159-164) | 225 (215-228) | +38% | 176 (167-178) | 249 (237-252) | +41% |
| Quote from another document | 170 (160-175) | 228 (226-243) | +34% | 182 (173-183) | 250 (240-262) | +37% |
| Translate a document | 154 (149-161) | 164 (157-168) | +6% | 163 (159-164) | 174 (173-178) | +7% |
| Six tool calls | 152 (150-153) | 153 (146-157) | 0% | 158 (149-160) | 153 (152-166) | -3% |
| Agent chat: four tool calls | 128 (125-142) | 149 (127-152) | +16% | 141 (136-163) | 156 (139-160) | +11% |
| Table to JSON | 195 (194-196) | 195 (195-196) | 0% | 204 (203-204) | 204 (203-204) | 0% |
| New code, Python | 149 (143-152) | 147 (139-150) | -1% | 160 (155-165) | 159 (156-162) | 0% |
| New code, Rust | 143 (140-152) | 142 (136-157) | 0% | 152 (143-161) | 154 (153-158) | +1% |
| Tests for a file | 146 (131-159) | 150 (138-154) | +2% | 157 (144-167) | 155 (149-164) | -1% |
| Summary | 126 (119-128) | 126 (123-131) | 0% | 144 (139-153) | 146 (142-149) | +1% |
| FAQ from a document | 133 (131-138) | 134 (132-143) | +1% | 152 (146-153) | 148 (146-152) | -2% |
| Story | 119 (116-123) | 117 (111-121) | -2% | 127 (126-136) | 129 (126-135) | +1% |
| Agent chat: explanation | 119 (118-125) | 121 (119-123) | +2% | 134 (129-135) | 133 (132-139) | -1% |
| Maths explanation | 141 (134-149) | 139 (133-143) | -1% | 149 (143-155) | 146 (140-158) | -2% |
| Proof | 148 (147-158) | 155 (144-157) | +5% | 170 (161-173) | 167 (164-182) | -1% |
| Question after 31K tokens of chat | 124 (120-127) | 127 (119-132) | +2% | 133 (128-141) | 138 (131-142) | +4% |
| **All, same number of tokens each** | | | **+10%** | | | **+9%** |

- The gain comes from edits, quotes and tool calls that repeat the chat. Other tasks stay the same.
- The first reply to a prompt, while the server still learns which experts to keep on the card, gained 8% over all tasks.
- In the two agent chat tasks that write a file, replies that only read a file first (under 100 tokens) are left out.
- The rule was set with the first Python edit, the first quote, the six tool calls, the Python code, the story, the maths explanation and the long chat. Most of the others were then used to check it, and once to lower the needed gain from 20% to 10%. The TOML edit, the tests and the FAQ were new in the last run.

| | Before | With copies |
|---|---|---|
| Peak GPU memory, 68K tokens of text and small images | 11125 MB | 11348 MB |
| Peak GPU memory, 2048x2048 image | 11405 MB | 11623 MB |
| Peak RAM of the server | 18.4 GB | 18.5 GB |
| Tool calls, 2 seeds of 20 | 40 of 40 | 40 of 40 |
| Maths and code questions, 2 seeds of 10 | 20 of 20 | 20 of 20 |
| Number read from a picture, 2 seeds of 3 | 6 of 6 | 6 of 6 |
| Agent chat, 420 seeds: read the file first instead of writing it | 117 | 135 |
| Text repeated exactly | 12 of 12 | 12 of 12 |
| One fact in 68K tokens, 2 seeds | 2 of 2 | 2 of 2 |

The agent chat counts differ by no more than chance explains (p = 0.2).

### Do bigger checks change the result?

Checking several tokens at once uses other GPU code than a single step, so the numbers differ slightly, and at temperature 0 the text can differ at a near tie.
That was already so with `--mtp`.
For 306 tokens of a document, with the experts fixed:

| Against single steps | Mean difference of the likely logits | Other first choice |
|---|---|---|
| 3 tokens at once (`--mtp 2`) | 0.2705 | 11 |
| 9 tokens at once | 0.2705 | 11 |
| 17 tokens at once | 0.2705 | 11 |

So copies differ from single steps exactly as much as the drafts of `--mtp` do.

### Muse Glimmer, a dense model

Measured with the settings of the `glimmer-16gb` profile, three runs each, in turns.

| Tokens/s | Without | With copies |
|---|---|---|
| Story | 44.0 to 46.0 | 44.4 to 45.3 |
| Code | 43.7 to 46.0 | 43.2 to 49.7 |
| Edited file | 42.8 to 44.2 | 131 to 148 |

It copies 3, 8 or 15 tokens at once.
On this card the model checks 5 to 16 tokens in nearly the same time, about 2.5 single steps, so long copies pay soon.
The copies need no GPU memory.

## What did not help

- One fixed setting for all tasks. Copies all the time made file edits and quotes 40% to 50% faster, but six tool calls and the long chat 20% to 30% slower. Over seven tasks that was a loss of 5%.
- Choosing the number of `--mtp` drafts by measured speed. In a replay of recorded steps it added at most 2% and made stories slower, so the old rule stays.
- Letting the expected time follow the number of experts missing on the card. It predicts single steps well, but the choices were not better than with a plain moving average.

## Credit

The idea of weighing drafts by expected tokens per measured millisecond comes from `adaptive_k.zig` in [NeuralSplice](https://github.com/joshuaswarren/neuralsplice) (Apache-2.0).
The code here is our own.
