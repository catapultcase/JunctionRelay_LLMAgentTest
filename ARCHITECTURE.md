# JunctionRelay_LLMAgentTest

**JR Agent Test**: does the model do the job as an agent - calls tools only when it should, never
loops or goes silent, writes code that runs, keeps the house rules, holds a long chat. The speed
suite asks how fast; this asks whether the answer is usable.

```
    python3 agent.py --list
    python3 agent.py --target spark-c --models qwen3.8-flash-next
    python3 agent.py --target cheyenne --all-served
    python3 agent.py ... --dry-run                             # measure only, post nothing
    python3 agent.py --target claude  --models claude-opus-5   # the yardstick
```

Posts to JR by default (Jon, 2026-10-10), one row per tier as `eval_<tier>`, with the setup the
running server reports and the suite's own name, description and columns
([JunctionRelay_LLMSuiteKit](../JunctionRelay_LLMSuiteKit/README.md) `jrsuite`). Targets, adapters and the cloud yardstick live
in the kit's `labtargets`; the published benchmarks (GPQA, MATH-500, RULER) in
[JunctionRelay_LLMStandardTest](../JunctionRelay_LLMStandardTest/ARCHITECTURE.md).

⚠️ Run it from the coordinating machine, with the sibling checkouts `JunctionRelay_LLMSuiteKit`
(your boxes in its `targets.json`) and `JunctionRelay_LLMSpeedTest` beside this one. Pull all
three first.

## What makes it a measurement and not an opinion

⛔ **Every case is checked MECHANICALLY.** No model grades another, and nothing
is scored by reading it. A case declares an `expect` block and the checker is
code:

| kind | passes when |
|---|---|
| `tool_call` / `tool_call_arg_matches` | the named tool was called (with an argument matching) |
| `no_tool_call` | it answered without reaching for a tool it did not need |
| `contains_all` / `not_contains` | required strings present / forbidden strings absent |
| `no_repeat` | no n-gram repeats past a threshold — the looping detector |
| `ordered_values` | values appear in the required order |
| `python_fn` | **the model's code is executed in a keyless sandbox** (no network, empty environment, read-only system paths, no home directories) against fixtures; without a working sandbox the case is ERROR and the code is not run |
| `json_valid` | the output parses |

`error_is_failure` decides whether a transport error counts against the model
or is reported as ERROR and excluded. **An errored case is never silently
passed**, and a tier where everything errored records nothing at all rather
than a misleading 0%.

Every run writes the full transcript to `results/<target>_<model>_<stamp>.json`
— prompt, raw response, verdict, and why. The score is a summary OF the
evidence, and the evidence stays.

## The tiers

One directory per tier under `evals/`, one JSON file per case. A tier is a
question worth answering separately, because a model can be strong at one and
useless at another — as of 2026-08-27, 16 cases:

| tier | asks |
|---|---|
| `tool_calling` (5) | can it call the house's tools correctly, and NOT call them when it shouldn't |
| `house_rules` (4) | does it obey the standing rules — refuse to fabricate, admit missing data |
| `looping` (4) | does it stay coherent instead of repeating itself to the token limit |
| `code_exec` (2) | does the code it writes actually run and produce the right answer |
| `long_context` (1) | can it find a needle placed deep in a long context |

⚠️ **Cases too big to store are BUILT, deterministically** (`generate`), from a
fixed seed — so two models get byte-identical input and the comparison is
honest. A long-context case generated fresh per model would be two tests.

## What it has actually found

The dominant failure is not a wrong answer. It is **`finish_reason: "stop"`
with empty `content` and thousands of characters of `reasoning_content`** — the
model ends its turn still thinking. 8 of 16 cases on qwen3.6-35b-a3b, 5 of 16
on qwen3.8-27b (2026-08-27, cheyenne).

That is the same fault that silences Bishop in production
(`reasoning-only retries exhausted ... reason=format`), which is the point of
this suite existing: it reproduces on demand what otherwise only appears as an
agent going quiet. Verified as real rather than a harness artifact — a trivial
prompt to the same model returns content normally.

Also caught: `tool-004-system-not-first` returns **HTTP 500** on qwen3.8-27b —
a system message that is not the first turn, the chat-template trap that broke
Claude Code. That one fails at the server, not the model.
