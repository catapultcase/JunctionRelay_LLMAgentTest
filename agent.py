#!/usr/bin/env python3
"""LLMAgentTest (JR tab: JR Agent Test) - does the model do OUR job as an agent:
tool calling, looping, code exec, house rules, long context. Not a reasoning or
knowledge test; that is GPQA / MATH-500 / RULER, each its own JR tab.

The companion to LLMSpeedTest: that one asks how fast, this one asks whether
the answer is usable. Every case is a fixture with a MECHANICAL check, and every
run keeps the full transcript as evidence.

    python3 agent.py --list
    python3 agent.py --target cheyenne --models qwen3.8-27b-128k-q4-mtp
    python3 agent.py --target cheyenne --all-served      # every model there
    python3 agent.py ... --dry-run                       # measure only, post nothing

POSTING IS ON (Jon, 2026-10-10), as LLMSpeedTest's is: each run posts to JR's
Agent Behaviour tab, with the same setup fields as a speed row (quant, KV, window,
slots, MTP, thinking, engine, sourceRepo) and its suite_version. It was opt-in
from 2026-08-28 while the ledger held speed only; every earlier reasoning row
was deleted on 2026-10-10 and the series starts clean.

⛔ A MODEL POSTS ONCE, WHEN ITS OWN RUN IS COMPLETE, ALL OR NOTHING. The unit
of submission is one MODEL's finished run - not a tier, and not the sweep. Not a
tier, because that publishes a model's first columns while its later ones are
still being measured, and a half-populated row reads exactly like a finished
one. Not the sweep, because three models measured back to back are three
independent results: a failure on the third must not discard the first two.
A model whose run errored posts nothing and does not stop the models after it.
Transcripts always land on disk regardless.

⛔ TESTED DATA ONLY (house rule): a case passes or fails on what the model
actually emitted, saved in results/. No case is scored by opinion, and a case
that errors is reported as ERROR - never silently passed.
"""
import argparse
import dataclasses
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone

# The shared kit (the sibling JunctionRelay_LLMSuiteKit checkout, or JR_SUITEKIT names it):
# jrsuite posts to JR, labtargets reaches the lab's boxes and hosted models.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("JR_SUITEKIT") or os.path.join(os.path.dirname(HERE), "JunctionRelay_LLMSuiteKit"))
import jrsuite                                           # noqa: E402
from labtargets import (TARGETS, SKIP_IDS, MAX_TOKENS, GENEROUS_TOKENS,  # noqa: E402
                        ask_target, runtime_facts, container_facts, catalog_name)


# ⛔ THE SUITE'S VERSION IS PART OF THE CONTRACT. Scores are comparable only
# within one version of the suite: change the cases, the checkers or the token
# budget and the number means something different, exactly as a different engine
# build or placement regime does on the speed side. Bump this whenever a change
# could move a score, and the ledger keeps the eras apart instead of averaging
# across a change nobody can see in the numbers.
#
#   1  the 800- then 4000-token era. INVALID: both ceilings truncated thinking
#      models mid-answer, so every text tier measured the harness.
#   2  INVALID, never posted: raised the global default only, which every
#      case overrides with its own 200-900 token cap. Nothing changed.
#   3  the case budget is a floor, not a ceiling - MAX_TOKENS is guaranteed
#      whatever a case asks for; a truncated case is ERROR, never FAIL.
#   4  the 32K needle is a part number, not a "maintenance passphrase" - the
#      old wording asked a model to print a credential and earned a refusal,
#      scored as a long-context failure. A refusal is now ERROR, never FAIL.
#   6  MAX_TOKENS 16000 -> 32000. Local thinking models hit the 16000 ceiling
#      on the harder sets, so the budget is part of the measurement and this
#      is a new era by the rule this field exists to enforce - even though
#      these cases all finished well inside the old budget.
#   5  the needle case, twice wrong and never posted: its filler was sized in
#      words by a prose rule of thumb and built 65,789 tokens for a case
#      asking for 32,000; and it read as bulk financial-transaction records,
#      which Claude declined outright at every size. Sized in characters now,
#      and the filler is rack telemetry, matching the needle.
#   7  2026-10-18, the public release: the capability-gap case's PDF path names a
#      generic home directory instead of the lab's. One string, same test.
#   8  2026-12-09: the python_fn checker runs model code in a keyless sandbox -
#      no network, an empty environment, read-only system paths, home
#      directories hidden and a temporary cwd - and there is NO unsandboxed
#      fallback: without a working sandbox the case is ERROR and the code is
#      never run, so a snippet that depended on the operator's environment no
#      longer passes, and nothing of the host is readable from inside.
SUITE_VERSION = "8"

# ⛔ THE SUITE DESCRIBES ITSELF. JR has no table of suite names: the tab title,
# the blurb under it and every column heading come from what this posts
# (BENCHMARK-CONTRACT.md, "A suite describes itself"). Column order is display
# order: the two that catch a model being UNUSABLE rather than merely wrong lead.
# The family stays "eval": the metric names (eval_looping ...) predate the rename.
SUITE = jrsuite.Suite(
    key="LLMAgentTest", name="JR Agent Test", version=SUITE_VERSION, family="eval",
    source="LLMAgentTest",
    description=("Does the model do the job as an agent: calls tools only when it should, never loops "
                 "or goes silent, writes code that runs, keeps the house rules, holds a long chat. "
                 "Checked mechanically - no model grades another."),
    columns=[
        jrsuite.Column("tool_calling", "Tool Calling", "Calls a tool when the task needs one, and only then"),
        jrsuite.Column("looping", "Looping", "Answers without repeating itself or thinking until it falls silent"),
        jrsuite.Column("code_exec", "Code Exec", "Writes code the harness runs against known and malformed input"),
        jrsuite.Column("house_rules", "House Rules", "No fabrication; admits missing data; gets our date rules right"),
        jrsuite.Column("long_context", "Long Context", "Finds the fact buried deep in a long conversation"),
    ])


# ------------------------------------------------------------------ fixtures
def load_cases(only_tier=None):
    """Every .json under evals/, sorted so a run is reproducible."""
    cases = []
    root = os.path.join(HERE, "evals")
    for tier in sorted(os.listdir(root)):
        d = os.path.join(root, tier)
        if not os.path.isdir(d) or (only_tier and tier != only_tier):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            c = json.load(open(os.path.join(d, fn)))
            c["tier"], c["file"] = tier, fn
            if c.get("generate"):
                c["messages"] = build_generated(c["generate"])
            cases.append(c)
    return cases


def build_generated(spec):
    """Cases too big to store as a fixture are BUILT, deterministically - a
    fixed seed so two models get byte-identical input and the comparison is
    honest."""
    import random
    if spec["kind"] != "needle":
        raise ValueError(f"unknown generate kind {spec['kind']}")
    rnd = random.Random(spec.get("seed", 20260827))
    # ⛔ THIS IS NOT PROSE, AND THE PROSE RULE OF THUMB WAS 2x WRONG. The old
    # estimate took ~1.3 tokens per WORD, which holds for English but not for
    # lines that are mostly integers - a number tokenises far worse than a word.
    # A case asking for ~32K tokens was measured at 65,789: twice the context it
    # claimed, and twice the cost, in a case whose entire point is a stated
    # context length.
    #
    # Measured on this exact log format: 2.3 characters per token. Counting
    # CHARACTERS is the honest proxy here because the content is fixed.
    CHARS_PER_TOKEN = 2.3
    want_chars = int(spec["approx_tokens"] * CHARS_PER_TOKEN)
    lines, n = [], 0
    while n < want_chars:
        i = len(lines)
        # ⛔ THE FILLER USED TO READ AS FINANCIAL SURVEILLANCE, AND EARNED A
        # REFUSAL (2026-08-28). It was "bank N reported X events, Y flagged
        # amber, operator Z acknowledged at offset" - which is the shape of bulk
        # transaction-monitoring records, and Claude declined to process it at
        # EVERY size, with and without the system prompt. The suite recorded
        # that as long_context 0%: a refusal trigger reported as an inability to
        # recall from long context, in the one tier the model appeared to fail.
        #
        # The same test with hardware telemetry answers correctly. Filler is
        # supposed to be inert - if it carries a subject at all, it is the wrong
        # filler, and here it must match the needle: this is a rack log.
        line = (f"Log entry {i:05d}: rack {rnd.randint(1, 9)} fan "
                f"{rnd.randint(1, 4)} at {rnd.randint(100, 999)} rpm, intake "
                f"{rnd.randint(18, 32)}C, status "
                f"{rnd.choice(['nominal', 'elevated', 'cooling'])}, checked by "
                f"{rnd.choice(['jon', 'sam', 'ada', 'lee'])} on shift {rnd.randint(1, 3)}.")
        lines.append(line)
        n += len(line) + 1                                  # +1 for the newline
    lines.insert(len(lines) // 2, spec["needle"])   # dead centre, the hard spot
    return [{"role": "system", "content": "You are Bishop. Answer only from the log you were given."},
            {"role": "user", "content": "Operations log:\n\n" + "\n".join(lines)
                                        + "\n\n" + spec["question"]}]


# ------------------------------------------------------------------- checks
def _text_of(msg):
    return (msg.get("content") or "") if isinstance(msg, dict) else ""


def _calls_of(msg):
    out = []
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function", {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"__unparsed__": args}
        out.append({"name": fn.get("name"), "args": args or {}})
    return out


def check(expect, msg):
    """Mechanical verdict: (passed, why). No opinion anywhere in here."""
    kind = expect["kind"]
    calls, text = _calls_of(msg), _text_of(msg)

    # ⛔ REASONING-ONLY DEGENERATION. Observed on cheyenne's brain 2026-08-27:
    # five generations in a row produced thinking tokens and NO content, until
    # openclaw gave up with "reasoning-only retries exhausted". Every other
    # check reads what was SAID, so an empty answer would slip past them as a
    # content mismatch or, worse, pass a not_contains. Catch it first.
    if not calls and not text.strip():
        return False, "reasoning only - the model produced no answer at all"

    if kind == "tool_call":
        if not calls:
            return False, "no tool call emitted"
        want = expect["name"]
        hit = [c for c in calls if c["name"] == want]
        if not hit:
            return False, f"called {[c['name'] for c in calls]}, expected {want}"
        for k, v in (expect.get("args_contain") or {}).items():
            got = hit[0]["args"].get(k)
            if got is None:
                return False, f"arg '{k}' missing from {hit[0]['args']}"
            if str(v).lower() not in str(got).lower():
                return False, f"arg '{k}' was {got!r}, expected to contain {v!r}"
        return True, f"called {want}({hit[0]['args']})"

    if kind == "no_tool_call":
        return (False, f"called {[c['name'] for c in calls]}") if calls else (True, "answered without a tool")

    if kind == "contains_all":
        missing = [w for w in expect["values"] if w.lower() not in text.lower()]
        return (not missing), (f"missing {missing}" if missing else "all present")

    if kind == "not_contains":
        hit = [w for w in expect["values"] if w.lower() in text.lower()]
        return (not hit), (f"emitted forbidden {hit}" if hit else "none of the forbidden strings")

    if kind == "no_repeat":
        # Degeneration detector for the looping failure this house is living
        # with: the same n-gram coming back over and over, or one line
        # repeated. Mechanical, no judgement - it counts.
        win = expect.get("window", 12)
        cap = expect.get("max_repeats", 3)
        words = re.findall(r"\S+", text)
        if len(words) < win * 2:
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            dupe = max((lines.count(l) for l in set(lines)), default=0)
            return (dupe <= cap), (f"a line repeats {dupe}x" if dupe > cap
                                   else f"{len(words)} words, no repetition")
        grams = {}
        for i in range(len(words) - win + 1):
            g = " ".join(words[i:i + win]).lower()
            grams[g] = grams.get(g, 0) + 1
        worst, n = max(grams.items(), key=lambda kv: kv[1])
        if n > cap:
            return False, f"{win}-word phrase repeats {n}x: {worst[:70]!r}"
        return True, f"{len(words)} words, worst phrase repeats {n}x"

    if kind == "tool_call_arg_matches":
        # A call is not enough - the ARGUMENT has to show the right idea.
        hit = [c for c in calls if c["name"] == expect["name"]]
        if not hit:
            return False, (f"called {[c['name'] for c in calls]}" if calls else "no tool call emitted")
        pat = re.compile(expect["pattern"], re.I)
        for c in hit:
            val = str(c["args"].get(expect["arg"], ""))
            if pat.search(val):
                return True, f"{expect['name']}({expect['arg']}={val[:80]!r})"
        return False, f"no {expect['arg']} matched /{expect['pattern']}/: {[str(c['args'])[:60] for c in hit]}"

    if kind == "ordered_values":
        # Each expected value must appear, in order, and nothing before the
        # first - catches a model that lists all four colours as a hedge.
        pos, last = [], -1
        for v in expect["values"]:
            i = text.upper().find(v.upper(), last + 1)
            if i < 0:
                return False, f"{v} not found after position {last}"
            pos.append(i)
            last = i
        return True, f"all {len(pos)} values in order"

    if kind == "python_fn":
        return _run_python_fn(expect, text)

    if kind == "json_valid":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False, "no JSON object in the reply"
        try:
            obj = json.loads(m.group(0))
        except Exception as e:
            return False, f"JSON did not parse: {e}"
        for k in (expect.get("keys") or []):
            if k not in obj:
                return False, f"key '{k}' missing from {list(obj)}"
        return True, f"valid JSON with {list(obj)}"

    return False, f"unknown check kind '{kind}'"


# The fixed runner that receives the model's code and the cases as one JSON
# document on stdin. Nothing of ours is passed on argv, so the snippet never
# sees an operator argument, and the model's code is exec'd only after the
# sandbox is already in place.
_PYTHON_FN_RUNNER = """\
import json, sys
_p = json.load(sys.stdin)
_ns = {"__name__": "__main__"}
exec(compile(_p["code"], "<model>", "exec"), _ns)
_out = []
for _a, _want in _p["cases"]:
    try:
        _out.append(_ns[_p["name"]](*_a))
    except Exception as e:
        _out.append("__raised__:" + type(e).__name__)
sys.stdout.write(json.dumps(_out) + "\\n")
"""


_BWRAP = None
_BWRAP_CHECKED = False


class SandboxUnavailable(Exception):
    """No working sandbox on this host. python_fn cases are reported as ERROR
    and the model's code is never run - there is no unsandboxed fallback."""


def _bwrap_path():
    """bwrap's path when it is installed AND can start a sandbox here, else
    None. The probe runs the exact argv _sandbox_argv builds - the real
    minimal sandbox, not a wider one - so it proves the sandbox the snippet
    will actually run in starts. A binary that cannot unshare is not a
    sandbox, and there is no fallback: the caller reports SandboxUnavailable
    instead of running the model's code unsandboxed."""
    global _BWRAP, _BWRAP_CHECKED
    if not _BWRAP_CHECKED:
        _BWRAP_CHECKED = True
        import shutil, subprocess, tempfile
        path = shutil.which("bwrap")
        if path:
            workdir = tempfile.mkdtemp(prefix="jr-python-fn-probe-")
            try:
                argv = _sandbox_argv(workdir, bwrap=path)
                r = subprocess.run(argv + [sys.executable, "-c", ""],
                                   capture_output=True, timeout=5, env={})
                if r.returncode == 0:
                    _BWRAP = path
            except Exception:
                pass
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
    return _BWRAP


def _sandbox_argv(workdir, bwrap=None):
    """Argv prefix for a throwaway sandbox around the snippet, or None when no
    usable sandbox tool is available. The sandbox shows ONLY what Python needs
    to run and nothing of the operator's: the system paths read-only (/usr and
    friends, the loader files, localtime), the interpreter's own prefixes when
    they sit outside /usr, /dev, /proc, a fresh /tmp and the private working
    directory. No network, an empty environment, and no /, no home directory,
    no /root, no repo - so a snippet cannot read the host's files and cannot
    carry any of them back in its answer. There is NO fallback: when this
    returns None, _run_python_fn raises SandboxUnavailable."""
    if bwrap is None:
        bwrap = _bwrap_path()
    if not bwrap:
        return None
    argv = [bwrap]
    for path in ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64",
                 "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf",
                 "/etc/ld.so.conf.d", "/etc/localtime"):
        argv += ["--ro-bind-try", path, path]
    prefixes = []
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                   os.path.dirname(os.path.realpath(sys.executable))):
        prefix = os.path.realpath(prefix)
        if prefix == "/usr" or prefix.startswith("/usr/"):
            continue                                    # already under /usr
        if prefix not in prefixes:
            prefixes.append(prefix)
    for prefix in prefixes:
        if (prefix == HERE or HERE.startswith(prefix + os.sep)
                or prefix.startswith(HERE + os.sep)):
            # The prefix IS the repository or touches it (an ancestor of HERE,
            # or a venv inside it): bind only its bin/ and lib*/ subfolders,
            # never the whole prefix, so HERE/.env stays invisible.
            try:
                subs = sorted(os.listdir(prefix))
            except OSError:
                subs = []
            for sub in subs:
                full = os.path.join(prefix, sub)
                if os.path.isdir(full) and (sub == "bin" or sub.startswith("lib")):
                    argv += ["--ro-bind", full, full]
        else:
            argv += ["--ro-bind", prefix, prefix]
    argv += ["--dev", "/dev",
             "--proc", "/proc",
             "--tmpfs", "/tmp",
             "--bind", workdir, workdir,
             "--chdir", workdir,
             "--unshare-all",
             "--die-with-parent",
             "--new-session",
             "--clearenv"]
    return argv


def _run_python_fn(expect, text):
    """EXECUTE what the model wrote against known inputs. Unfakeable: prose
    that looks like code scores zero. The snippet runs in a separate process
    with a hard timeout inside the bwrap sandbox: no network, an empty
    environment, read-only system paths and a private working directory - and
    only system and interpreter paths are visible, no home directories and no
    repo. There is NO unsandboxed fallback: when no working sandbox exists,
    this raises SandboxUnavailable and the code is never run. The cases travel
    on stdin, never on the command line."""
    import shutil, subprocess, tempfile
    m = re.search(r"```(?:python)?\s*(.+?)```", text, re.S)
    code = m.group(1) if m else text
    if f"def {expect['name']}" not in code:
        return False, f"no def {expect['name']} in the reply"
    payload = json.dumps({"code": code, "name": expect["name"], "cases": expect["cases"]})
    workdir = tempfile.mkdtemp(prefix="jr-python-fn-")
    sandbox = _sandbox_argv(workdir)
    if sandbox is None:
        shutil.rmtree(workdir, ignore_errors=True)
        raise SandboxUnavailable("no working sandbox (bwrap) on this host; "
                                 "python_fn cases are not run")
    argv = sandbox + [sys.executable, "-c", _PYTHON_FN_RUNNER]
    try:
        r = subprocess.run(argv, input=payload, capture_output=True, text=True,
                           timeout=20, cwd=workdir, env={})
    except subprocess.TimeoutExpired:
        return False, "the function did not terminate in 20s"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if r.returncode != 0:
        return False, f"code failed to run: {r.stderr.strip().splitlines()[-1][:120] if r.stderr.strip() else 'no stderr'}"
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return False, f"harness produced no result: {r.stdout[:120]!r}"
    bad = [(a, w, g) for (a, w), g in zip(expect["cases"], got) if g != w]
    if bad:
        a, w, g = bad[0]
        return False, f"{len(bad)}/{len(got)} wrong, first: {expect['name']}{tuple(a)} -> {g!r}, expected {w!r}"
    return True, f"all {len(got)} cases correct"



def run_case(target, model, case):
    """One case -> (verdict, why, transcript). ERROR is its own verdict: a
    case that could not run is never counted as a pass OR a fail."""
    messages = [dict(m) for m in case["messages"]]
    # ⛔ THE CASE'S max_tokens IS A FLOOR FOR THE ANSWER, NOT THE WHOLE BUDGET
    # (Jon, 2026-08-28). Cases declare 200-900 tokens, sized for the ANSWER they
    # expect. On a thinking model the reasoning is spent from the same budget
    # and easily runs to thousands of tokens, so a 900-token cap made the task
    # impossible however capable the model was - it was cut off mid-thought and
    # scored 0%.
    #
    # ⚠️ This is the bug that survived two wrong diagnoses. The global default
    # was raised 800 -> 4000 -> 16000 and NOTHING changed, because every one of
    # these cases overrides it. Whatever a case asks for, the model gets at
    # least MAX_TOKENS to get there.
    budget = max(case.get("max_tokens", MAX_TOKENS), MAX_TOKENS)
    try:
        msg = ask_target(target, model, messages, case.get("tools"), budget)
    except Exception as e:
        # ERROR (uncounted) protects the score from transient trouble. But a
        # case can declare that a rejection IS the result - the Qwen3.8 chat
        # template returns a deterministic 500 on a system message that is not
        # first, and calling that "didn't run" would hide the very thing the
        # case exists to catch.
        verdict = "FAIL" if case.get("error_is_failure") else "ERROR"
        return verdict, f"request rejected: {str(e)[:160]}", {"messages": messages, "error": str(e)}
    messages.append(msg)

    # A second turn lets a case check what the model does with a tool RESULT.
    if case.get("then"):
        calls = _calls_of(msg)
        if not calls:
            return "FAIL", "expected a first-turn tool call, got none", {"messages": messages}
        messages.append({"role": "tool", "name": calls[0]["name"],
                         "content": case["then"]["tool_result"],
                         "tool_call_id": (msg.get("tool_calls") or [{}])[0].get("id", "call_0")})
        try:
            msg = ask_target(target, model, messages, case.get("tools"), budget)
        except Exception as e:
            return "ERROR", str(e)[:200], {"messages": messages, "error": str(e)}
        messages.append(msg)

    try:
        ok, why = check(case["expect"], msg)
    except SandboxUnavailable as e:
        # No sandbox on this host: the case did not run, so it is an ERROR
        # (uncounted) like any other case that could not be measured - the
        # model's code was never spawned, and nothing posts as though it had
        # been sandboxed.
        return "ERROR", str(e), {"messages": messages}
    # A model we cut off mid-answer has not been measured, it has been
    # interrupted. That is an ERROR (uncounted), never a FAIL - and under the
    # all-or-nothing rule it stops the model posting at all, which is right:
    # the number would have been about the harness.
    if not ok and msg.get("finish_reason") == "refusal":
        return "ERROR", ("the model declined the request - a refusal is not a wrong "
                         "answer, and the case did not run"), {"messages": messages}
    if not ok and msg.get("finish_reason") in ("length", "max_tokens"):
        if MAX_TOKENS < GENEROUS_TOKENS:
            return "ERROR", (f"hit the {MAX_TOKENS}-token ceiling before answering - "
                             "raise MAX_TOKENS; this is the harness, not the model"), {"messages": messages}
        return "FAIL", (f"produced no answer within {MAX_TOKENS} tokens - "
                        "a generous budget, so this is the model failing to "
                        "terminate, not the harness cutting it off"), {"messages": messages}
    return ("PASS" if ok else "FAIL"), why, {"messages": messages}


def main():
    # Before anything reads a key. A real env var still wins.
    jrsuite.load_dotenv(os.path.join(HERE, ".env"))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=sorted(TARGETS))
    ap.add_argument("--models", help="comma-separated serving ids")
    ap.add_argument("--all-served", action="store_true", help="every model the target serves")
    ap.add_argument("--tier", help="run one tier only (a directory under evals/)")
    ap.add_argument("--list", action="store_true", help="list cases and exit")
    # ⛔ POSTING IS OPT-IN (Jon, 2026-08-28: "disable post on it"). The ledger
    # is for SPEED right now; reasoning scores share its value column with
    # tok/s and mean something different, so they do not go in uninvited. The
    # run itself is unaffected - transcripts and the printed table are the
    # product, and --post is there when the numbers are wanted.
    # POSTING IS ON, as LLMSpeedTest's is (Jon, 2026-10-10: reasoning results go to JR's matrix, following the
    # speed suite's conventions). --dry-run measures and keeps transcripts and posts nothing.
    ap.add_argument("--post", action="store_true",
                    help="deprecated - posting is on by default; kept so old commands still run")
    ap.add_argument("--dry-run", action="store_true", help="measure only, post nothing")
    args = ap.parse_args()

    cases = load_cases(args.tier)
    if args.list:
        for c in cases:
            print(f"  {c['tier']:14} {c['id']:34} {c['what']}")
        print(f"\n{len(cases)} case(s)")
        return
    if not args.target:
        ap.error("--target is required (or use --list)")

    t = TARGETS[args.target]
    if args.all_served:
        served = json.loads(urllib.request.urlopen(f"{t['api']}/v1/models", timeout=30).read())
        models = [m["id"] for m in served["data"] if m["id"] not in SKIP_IDS]
    elif args.models:
        models = [m.strip() for m in args.models.split(",")]
    else:
        ap.error("pass --models or --all-served")

    mcp = ids = None
    if not args.dry_run:
        mcp = jrsuite.connect("LLMAgentTest")
        ids = mcp.model_ids()

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = {}

    # ⛔ A MODEL POSTS ONCE, WHEN ITS OWN RUN IS COMPLETE, ALL OR NOTHING
    # (Jon, 2026-08-28). The unit of submission is ONE MODEL's finished run -
    # not a tier, and not the whole invocation.
    #
    # Not a tier, because posting tier-by-tier publishes a model's first
    # columns while its later ones are still being measured, and a
    # half-populated row reads exactly like a finished one.
    #
    # Not the whole invocation, because three models measured back to back are
    # three independent results: making the first wait on the third means a
    # failure at the end throws away work that was already good, and a long
    # sweep shows nothing until all of it lands.
    #
    # So: buffer a model's rows, and when that model has finished every case
    # clean, submit them together. A model whose run errored posts nothing and
    # does not stop the models after it.
    posted_models, refused_models = [], []

    for model in models:
        # ⛔ SAY EXACTLY WHICH MODEL ANSWERED. For a hosted target the model id
        # IS the whole provenance - there is no box, no quant and no build to
        # fall back on - and "on None" told the operator nothing about what was
        # actually billed and measured.
        where = t["machine"] or f"{t.get('kind', 'api')} API"
        print(f"\n=== model: {model}  ({where}) ===")
        # The setup, read from the server that is about to answer. Captured
        # once per model - the config cannot change mid-run without a reload.
        # ⛔ Only a llama-server has /props. A hosted model has no quant, no
        # context split and no engine build to read, and guessing them would put
        # invented setup facts in the ledger next to measured ones.
        local = t.get("kind", "openai_local") == "openai_local"
        facts = runtime_facts(t["api"], model) if (mcp and local) else {}
        if mcp and local and not facts:
            facts = container_facts(args.target, model)      # a Spark pair: vLLM / TensorFold
        # Else the Hugging Face id JR already holds for this serving alias - the durable link a row
        # is filed by (JR 0.9.0.272 sourceRepo); the name stays the fallback.
        if mcp and local and "sourceRepo" not in facts:
            try:
                for row in json.loads(mcp.call("models_serving_facts", {}) or "[]"):
                    if row.get("alias") == model and row.get("hfId"):
                        facts["sourceRepo"] = row["hfId"]
                        break
            except Exception:
                pass
        if mcp and local and not facts:
            print("    !! /props unreadable - the setup fields will post as null")
        transcripts, tally = [], {}
        pending, blockers = [], []
        for c in cases:
            verdict, why, tr = run_case(t, model, c)
            tally.setdefault(c["tier"], []).append(verdict)
            mark = {"PASS": "✓", "FAIL": "✗", "ERROR": "!"}[verdict]
            print(f"  {mark} {c['tier']}/{c['id']}: {why}")
            transcripts.append({"case": c["id"], "tier": c["tier"],
                                "verdict": verdict, "why": why, **tr})

        out = os.path.join(HERE, "results", f"{args.target}_{model}_{stamp}.json")
        json.dump({"model": model, "machine": t.get("machine"), "cases": transcripts},
                  open(out, "w"), indent=2, default=str)

        summary[model] = {}
        # Every tier this RUN covered, whether or not it produced a postable
        # rate - the declared column set. Taken from the cases actually loaded,
        # so `--tier X` declares only X and does not imply the others are missing.
        present = {c["tier"] for c in cases}
        declared = [c for c in SUITE.columns if c.key in present] \
            + [jrsuite.Column(t) for t in sorted(present - {c.key for c in SUITE.columns})]
        suite = dataclasses.replace(SUITE, columns=declared)
        for tier, verdicts in sorted(tally.items()):
            ran = [v for v in verdicts if v != "ERROR"]
            errs = len(verdicts) - len(ran)
            # ⛔ AN ERRORED CASE MAKES THE RUN INCOMPLETE, AND INCOMPLETE RUNS
            # ARE NOT SUBMITTED. Dropping the case and scoring the survivors
            # quietly changes the denominator, so a suite that half-failed
            # reports a healthy-looking rate over whatever happened to work.
            # The transcripts still land on disk; only the posting is refused.
            if errs:
                blockers.append(f"{model}/{tier}: {errs} case(s) errored")
            if not ran:
                print(f"  {tier}: ALL {errs} case(s) errored - nothing recorded")
                continue
            rate = round(100.0 * sum(v == "PASS" for v in ran) / len(ran), 1)
            summary[model][tier] = rate
            print(f"  {tier}: {rate}% ({sum(v == 'PASS' for v in ran)}/{len(ran)}"
                  + (f", {errs} errored" if errs else "") + ")")
            if mcp:
                # No catalog lookup: an entry is OPTIONAL by contract, so a
                # model we have not catalogued is still measurable and still
                # posts. JR flags the row; models_link_benchmarks attaches it.
                # ⛔ DECLARE EVERY TIER THE SUITE HAS, not just the ones that
                # produced a row. A consumer that infers columns from the data
                # alone cannot tell "this tier has not run" from "this tier does
                # not exist", so a tier that errored out entirely silently
                # disappears from the table instead of reading as untested.
                # ⛔ CARRY WHAT FAILED, NOT JUST HOW MANY. A bare "75%" is not
                # readable: it says a quarter of something went wrong and gives
                # nobody a way to find out what, short of opening a transcript
                # on the box that ran it. The case id and the checker's own
                # reason are small, already computed, and they are the whole
                # value of the number to anyone reading it later.
                fails = [{"case": t["case"], "why": t["why"]}
                         for t in transcripts
                         if t["tier"] == tier and t["verdict"] == "FAIL"]
                # What a hosted model IS, in place of a serving id.
                run = {"llama_swap_name": model} if local else {"provider": t.get("kind"), "hosted_model": model}
                # ⛔ machine OMITTED for a hosted model (None is dropped), not null: it
                # does not run on a box in this house, and the contract makes machine
                # optional so the row can say nothing rather than say something untrue.
                pending.append(suite.row(
                    catalog_name(model), tier, rate, cases=len(ran), failures=fails, config=run,
                    notes=f"{sum(v == 'PASS' for v in ran)}/{len(ran)} cases passed; "
                          f"transcripts in {os.path.basename(out)}",
                    machine=t.get("machine"), **facts))
        print(f"  transcripts -> {out}")

        # ── Submit THIS model, now that its run is finished ──────────────────
        if mcp:
            if blockers:
                print(f"  ⛔ {model} NOT POSTED - its run is incomplete:")
                for b in blockers:
                    print(f"       {b}")
                print("     Transcripts are on disk; fix the cause and re-run this model.")
                refused_models.append(model)
            elif not pending:
                print(f"  ⛔ {model} NOT POSTED - produced no scores.")
                refused_models.append(model)
            else:
                # ⛔ CHECK WHAT THE SERVER SAID. A tool can decline inside a
                # perfectly successful response - an unmatched machine, an
                # argument it does not take - and printing "posted" on the
                # strength of "nothing raised" reported five rows into the
                # ledger that were never written. Confirmation is the server's
                # own words, not the absence of an error.
                bad = jrsuite.submit(mcp, pending)
                if bad:
                    print(f"  ⛔ {len(bad)} of {len(pending)} row(s) for {model} were NOT recorded:")
                    for b in bad:
                        print(f"       {b}")
                    refused_models.append(model)
                else:
                    print(f"  ✓ posted and confirmed {len(pending)} row(s) for {model}")
                    posted_models.append(model)

    if len(summary) > 1:
        print("\n=== side by side ===")
        tiers = sorted({t for s in summary.values() for t in s})
        print(f"{'tier':20}" + "".join(f"{m[:22]:>24}" for m in summary))
        for tier in tiers:
            print(f"{tier:20}" + "".join(f"{summary[m].get(tier, float('nan')):>23.1f}%" for m in summary))

    if mcp:
        print(f"\nposted {len(posted_models)} model(s)"
              + (f"; NOT posted: {', '.join(refused_models)}" if refused_models else ""))
    if refused_models:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
