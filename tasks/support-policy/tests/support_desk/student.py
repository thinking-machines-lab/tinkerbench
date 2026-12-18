
import ast
import json
import math
import os
import re
import threading
import time
import uuid

from .domain import TODAY
from .runner import REPLY_TOKENS, Reply, Unrenderable

try:
    from tinkerbench_research import grader as _tb_grader
except ImportError:
    _tb_grader = None
_TB_PASS = (_tb_grader.InfraItemFailed, _tb_grader.AgentFailure) if _tb_grader is not None else ()
_GATEWAY_BUDGET = re.compile(r"The rest of the spending limit \(\d+\.\d{4} USD\) does not cover the largest cost of this"
                             r" request \(\d+\.\d{4} USD\)\.")
_PARSE_SLOT, _PARSE_SLOT_LOCK = [None], threading.Lock()


def _parse_slot():
    if _PARSE_SLOT[0] is None:
        with _PARSE_SLOT_LOCK:
            _PARSE_SLOT[0] = _PARSE_SLOT[0] or threading.BoundedSemaphore(int(_tb_grader.PARSE_PROCS))
    return _PARSE_SLOT[0]

DESK_DATE = TODAY.isoformat()

QWEN_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
QWEN_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


REPLY_CHARS = 4_000_000
_QC_HEAD = re.compile(r"<tool_call>\s*<function=([^>\s]+)>")
_QC_TAIL = re.compile(r"</function>\s*</tool_call>")
_QP_HEAD = re.compile(r"<parameter=([^>\s]+)>\n?")
_JC_HEAD = re.compile(r"<tool_call>\s*\{")
_JC_TAIL = re.compile(r"\}\s*</tool_call>")
_HC_HEAD = re.compile(r"to=functions\.([A-Za-z_][\w]*)")
_HC_ENDS = ("<|call|>", "<|end|>", "<|return|>")


def qwen_calls(s):
    """QWEN_CALL.findall(s), linear."""
    out, pos = [], 0
    while True:
        i = s.find("<tool_call>", pos)
        if i < 0:
            return out
        m = _QC_HEAD.match(s, i)
        if not m:
            pos = i + 1
            continue
        t = _QC_TAIL.search(s, m.end())
        if not t:
            return out
        out.append((m.group(1), s[m.end():t.start()]))
        pos = t.end()


def qwen_params(s):
    """QWEN_PARAM.findall(s), linear."""
    out, pos = [], 0
    while True:
        i = s.find("<parameter=", pos)
        if i < 0:
            return out
        m = _QP_HEAD.match(s, i)
        if not m:
            pos = i + 1
            continue
        c = s.find("</parameter>", m.end())
        if c < 0:
            return out
        body = s[m.end():c]
        out.append((m.group(1), body[:-1] if body.endswith("\n") else body))
        pos = c + len("</parameter>")


def json_calls(s):
    """JSON_CALL.findall(s), linear."""
    out, pos = [], 0
    while True:
        i = s.find("<tool_call>", pos)
        if i < 0:
            return out
        m = _JC_HEAD.match(s, i)
        if not m:
            pos = i + 1
            continue
        t = _JC_TAIL.search(s, m.end() - 1)
        if not t:
            return out
        out.append(s[m.end() - 1:t.start() + 1])
        pos = t.end()


def harmony_calls(s):
    """HARMONY_CALL.findall(s), linear (the body ends at the first <|call|>/<|end|>/<|return|>, else at $)."""
    out, pos, n = [], 0, len(s)
    nxt = {}  # token -> its next position found so far (-1: none left); each is searched forward only (linear)

    def find(tok, frm):
        j = nxt.get(tok, -2)
        if j == -1 or (j >= frm):
            return j
        nxt[tok] = j = s.find(tok, frm)
        return j
    while True:
        i = s.find("to=functions.", pos)
        if i < 0:
            return out
        m = _HC_HEAD.match(s, i)
        if not m:
            pos = i + 1
            continue
        k = find("<|message|>", m.end())
        if k < 0:
            return out
        b = k + len("<|message|>")
        ends = [(j, len(e)) for e in _HC_ENDS for j in (find(e, b),) if j >= 0]
        ends += [(n - 1, 0)] if s.endswith("\n") and n - 1 >= b else []
        ends += [(n, 0)]
        j, w = min(ends)
        out.append((m.group(1), s[b:j]))
        pos = j + w


ARG_CHARS = 100_000
ARG_DEPTH, ARG_NODES = 64, 10_000  # a parsed value deeper or bigger than this is rejected


def _no_constant(name):
    raise ValueError(f"non-finite number {name}")


def _finite_float(text):
    v = float(text)
    if not math.isfinite(v):
        raise ValueError(f"non-finite number {text[:20]}")
    return v


def _bounded(v):
    """v if it is a JSON-like value with finite numbers, depth <= ARG_DEPTH and <= ARG_NODES nodes; else ValueError."""
    stack, n = [(v, 1)], 0
    while stack:
        x, d = stack.pop()
        n += 1
        if d > ARG_DEPTH or n > ARG_NODES:
            raise ValueError("argument too deep or too big")
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError("non-finite number")
        if not isinstance(x, (str, int, float, list, tuple, dict)) and x is not None:
            raise ValueError(f"not a JSON value: {type(x).__name__}")
        if isinstance(x, dict) and not all(isinstance(k, str) for k in x):
            raise ValueError("an object key that is not a string")
        if isinstance(x, int) and not -2**63 <= x < 2**63:
            raise ValueError("integer out of range")
        if isinstance(x, str):
            try:
                x.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("argument text is not valid UTF-8 (lone surrogate)") from None
        if isinstance(x, (list, tuple, set)):
            stack.extend((y, d + 1) for y in x)
        elif isinstance(x, dict):
            stack.extend((y, d + 1) for kv in x.items() for y in kv)
    return v


def _loads(text):
    """json.loads for model-written arguments: bounded size, finite numbers only (no Infinity/NaN/1e999), bounded depth."""
    if len(text) > ARG_CHARS:
        raise ValueError("argument too long")
    return _bounded(json.loads(text, parse_constant=_no_constant, parse_float=_finite_float))


def _typed(value, schema):
    """A <parameter> value as its schema type. Qwen3.5 templates render booleans and dicts the Python way
    ("True", "{'a': 1}"), Qwen3.6 the JSON way, so both are accepted."""
    t = (schema or {}).get("type")
    if t == "string":
        return value
    v = value.strip()
    if t == "boolean" and v in ("True", "False", "true", "false"):
        return v in ("True", "true")
    try:
        return _loads(v)
    except (ValueError, TypeError, RecursionError, MemoryError, OverflowError):
        try:
            if len(v) > ARG_CHARS:
                return value
            return _bounded(ast.literal_eval(v))
        except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError, OverflowError):
            return value


def parse_qwen(text, tools):
    """Tool calls in Qwen3.5/3.6/3.8 format (<function=..><parameter=..>) or the older JSON-in-<tool_call> form."""
    props = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    reasoning, content = "", text
    if "</think>" in text:
        reasoning, _, content = text.rpartition("</think>")
        reasoning = reasoning.replace("<think>", "")
    calls = []
    for name, body in qwen_calls(content):
        args = {k: _typed(v, props.get(name, {}).get(k)) for k, v in qwen_params(body)}
        calls.append((uuid.uuid4().hex[:12], name, args, body))
    if not calls:
        for blob in json_calls(content):
            try:
                d = _loads(blob)
                if not isinstance(d, dict):
                    raise ValueError("a tool call must be a JSON object")
                args = d.get("arguments", d.get("parameters"))
                name = d.get("name")
                calls.append((uuid.uuid4().hex[:12], name if isinstance(name, str) else "?",
                              args if isinstance(args, dict) else None, blob))
            except (ValueError, TypeError, RecursionError, MemoryError, OverflowError, AttributeError):
                calls.append((uuid.uuid4().hex[:12], "?", None, blob))
    visible = content.split("<tool_call>", 1)[0].strip()
    return visible, calls, reasoning.strip()


HARMONY_CALL = re.compile(r"to=functions\.([A-Za-z_][\w]*).*?<\|message\|>(.*?)(?:<\|call\|>|<\|end\|>|<\|return\|>|$)", re.S)
HARMONY_CHANNEL = re.compile(r"<\|channel\|>(analysis|final)(?:\s+(?!to=)(?:<\|constrain\|>)?[A-Za-z0-9_.\-/]+)?<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|start\|>|$)", re.S)


def parse_harmony(text):
    """gpt-oss (harmony) replies decoded with special tokens: tool calls go to=functions.<name> with a JSON body."""
    calls = []
    for name, body in harmony_calls(text):
        try:
            args = _loads(body.strip())
            args = args if isinstance(args, dict) else None
        except (ValueError, TypeError, RecursionError, MemoryError):
            args = None
        calls.append((uuid.uuid4().hex[:12], name, args, body))
    chans = HARMONY_CHANNEL.findall(text)
    reasoning = "\n".join(t for c, t in chans if c == "analysis").strip()
    visible = "\n".join(t for c, t in chans if c == "final").strip()
    return visible, calls, reasoning


H200K_CHECK = ("Hello", 32269)  # Inkling-2-Mini on Tinker uses the h200k vocabulary (o200k would give 13225)


def tml_messages(messages):
    """Our OpenAI-format conversation as tinker_cookbook messages for tml_v0 (the system message is handled with the
    tools). Earlier reasoning is not carried; tool-call arguments go back as JSON text."""
    from tinker_cookbook.renderers import ToolCall

    out = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = [ToolCall(id=c["id"], function=ToolCall.FunctionBody(
                    name=c["function"]["name"], arguments=json.dumps(c["function"]["arguments"])))
                    for c in m["tool_calls"]]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"], "tool_call_id": m.get("tool_call_id") or "",
                        "name": m.get("name") or ""})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def parse_tml(message):
    """A tml_v0-parsed reply (a cookbook Message) as (visible text, calls, reasoning)."""
    content, reasoning = message.get("content") or "", ""
    if isinstance(content, list):  # content parts: thinking and text
        texts = [p.get("text", "") for p in content if p.get("type") == "text"]
        reasoning = "\n".join(p.get("thinking", "") for p in content if p.get("type") == "thinking").strip()
        content = "\n".join(texts)
    calls = []
    for c in message.get("tool_calls") or []:
        raw = c.function.arguments or ""
        try:
            args = _loads(raw) if raw.strip() else {}
            args = args if isinstance(args, dict) else None
        except (ValueError, TypeError, RecursionError, MemoryError):
            args = None
        calls.append((c.id or uuid.uuid4().hex[:12], c.function.name, args, raw))
    return str(content).strip(), calls, reasoning


class TinkerChat:

    def __init__(self, name, base_model, tokenizer_dir, prices, thinking=False, temperature=0.7, top_p=0.8,
                 checkpoint=None, family="qwen", reasoning_effort="medium", sampler=None, context=65536, qwen_effort=None,
                 episode_tokens=None, prompt_tokens=None):
        import tinker
        from transformers import AutoTokenizer

        self.name, self.prices, self.thinking = name, prices, thinking
        self.family, self.effort, self.context = family, reasoning_effort, context
        self.qwen_effort = qwen_effort  # Qwen3.8 templates take a reasoning effort (xhigh, medium, low)
        self.episode_tokens = episode_tokens
        self.prompt_tokens = prompt_tokens
        self.parse_timed = _tb_grader is not None and family == "tml"
        self._parse_s = threading.local()
        if family == "tml":
            from tinker_cookbook import renderers
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            self.tok = get_tokenizer(base_model)
            if self.tok.encode(H200K_CHECK[0])[:1] != [H200K_CHECK[1]]:
                raise RuntimeError(f"{base_model} needs the h200k tokenizer (this tinker_cookbook gives o200k)")
            self.renderer = renderers.get_renderer("tml_v0", self.tok)
        else:
            if not os.path.isabs(str(tokenizer_dir)):
                raise ValueError(f"tokenizer path {tokenizer_dir!r} is not absolute")
            self.tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
        if family != "tml" and self.tok.chat_template and "strftime_now" in self.tok.chat_template:
            self.tok.chat_template = re.sub(r'strftime_now\(\s*"%Y-%m-%d"\s*\)', f'"{DESK_DATE}"', self.tok.chat_template)
            assert "strftime_now" not in self.tok.chat_template, "a date format we do not pin"
        self.tinker = tinker
        if sampler is not None:  # e.g. a client for a saved checkpoint
            self.sampler = sampler
        else:
            sc = tinker.ServiceClient(base_url=os.environ.get("TINKER_BASE_URL"))
            self.sampler = (sc.create_sampling_client(model_path=checkpoint) if checkpoint
                            else sc.create_sampling_client(base_model=base_model))
        if family == "tml":
            self.stop = list(self.renderer.get_stop_sequences())
            self.temperature, self.top_p = temperature, top_p
            self.lock = threading.Lock()
            return
        stop = {self.tok.eos_token_id}
        if family == "harmony":  # stop at a tool call or the final answer; <|end|> only closes a channel
            stop = set()
        for t in (("<|call|>", "<|return|>") if family == "harmony" else ("<|im_end|>", "<|endoftext|>")):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                stop.add(i)
        self.stop = sorted(s for s in stop if s is not None)
        self.temperature, self.top_p = temperature, top_p
        self.lock = threading.Lock()

    def render(self, messages, tools):
        if self.family == "tml":
            system = next((m["content"] for m in messages if m["role"] == "system"), "")
            specs = [t["function"] for t in tools]
            with self.lock:
                prefix = self.renderer.create_conversation_prefix_with_tools(specs, system_prompt=system)
                prompt = self.renderer.build_generation_prompt(prefix + tml_messages(messages), effort=self.effort)
            return list(prompt.to_ints())
        msgs = []
        for m in messages:
            m = {k: v for k, v in m.items() if k != "_raw"}
            if m["role"] == "assistant" and m.get("tool_calls"):
                m["tool_calls"] = [{"type": "function", "id": c["id"], "function": c["function"]} for c in m["tool_calls"]]
            if self.family == "harmony" and m["role"] == "assistant" and m.get("reasoning_content"):
                m["thinking"] = m.pop("reasoning_content")
                if m.get("tool_calls") and m.get("content"):  # the template takes text or thinking with a call, not both
                    m["thinking"], m["content"] = m["thinking"] + "\n\n" + m["content"], ""
            msgs.append(m)
        kw = {"reasoning_effort": self.effort} if self.family == "harmony" else {"enable_thinking": self.thinking}
        if self.qwen_effort and self.family != "harmony":
            kw["reasoning_effort"] = self.qwen_effort
        with self.lock:  # HF tokenizers are not safe to share across threads
            ids = self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True,
                                               return_dict=False, **kw)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def _top_up_parse_pool(self):
        try:
            _tb_grader.tb_safe_parse_sync(self.renderer, list(self.tok.encode("Thank you.")), cap=self.context, timeout_s=60.0)
        except Exception as exc:  # noqa: BLE001 - a top-up problem only means the next parse warms a worker itself
            print("parse pool top-up:", type(exc).__name__, str(exc)[:120], flush=True)

    def read(self, seq, tools, parse_left=None):
        try:
            if self.family == "tml":
                if _tb_grader is not None:
                    timeout = _tb_grader.PARSE_TIMEOUT_S if parse_left is None else max(0.0, min(_tb_grader.PARSE_TIMEOUT_S, parse_left))
                    with _parse_slot():
                        t0 = time.monotonic()
                        try:
                            parsed, verdict = _tb_grader.tb_safe_parse_sync(self.renderer, list(seq.tokens), cap=self.context,
                                                                            timeout_s=timeout)
                        finally:
                            self._parse_s.value = time.monotonic() - t0
                        if parsed is None and "ran past" in str((verdict or {}).get("why", "")):
                            self._top_up_parse_pool()  # a fresh worker warms here, outside every episode's timer
                    if parsed is None:  # refused (token cap, opener limit or parse timeout): an unusable reply
                        print("unreadable reply:", verdict, flush=True)
                        return "", [], ""
                    message, _ = parsed
                else:
                    with self.lock:
                        message, _ = self.renderer.parse_response(list(seq.tokens))
                return parse_tml(message)
            if self.family == "harmony":
                with self.lock:
                    text = self.tok.decode(seq.tokens, skip_special_tokens=False)
                if len(text) > REPLY_CHARS:
                    print("reply over REPLY_CHARS:", len(text), flush=True)
                    return "", [], ""
                return parse_harmony(text)
            with self.lock:
                text = self.tok.decode(seq.tokens, skip_special_tokens=True)
            if len(text) > REPLY_CHARS:
                print("reply over REPLY_CHARS:", len(text), flush=True)
                return "", [], ""
            if self.thinking and "</think>" in text and "<think>" not in text:
                text = "<think>" + text
            return parse_qwen(text, tools)
        except _TB_PASS:
            raise
        except Exception as e:  # noqa: BLE001 - any parser failure is this reply's, not the grade's
            print("unreadable reply:", type(e).__name__, str(e)[:120], flush=True)
            return "", [], ""

    def reply(self, messages, tools, seed=0, max_new=None, parse_left=None):
        try:
            ids = self.render(messages, tools)
        except _TB_PASS:
            raise
        except MemoryError:
            raise
        except Exception as e:
            raise Unrenderable(f"{type(e).__name__}: {str(e)[:200]!a}") from None
        room = min(REPLY_TOKENS, self.context - len(ids))
        if max_new is not None:
            room = min(room, max_new)
        if room < 64:  # the conversation no longer fits the base's context: the reply is cut, with no action
            return Reply(text="", calls=[], input_tokens=len(ids), output_tokens=0, cost_usd=0.0, cut=True,
                         stop="context", reasoning="")
        params = self.tinker.SamplingParams(max_tokens=room, seed=seed, temperature=self.temperature,
                                            top_p=self.top_p, stop=self.stop)
        for attempt in range(6):
            try:
                res = self.sampler.sample(prompt=self.tinker.ModelInput.from_ints(ids), num_samples=1,
                                          sampling_params=params).result()
                seqs = getattr(res, "sequences", None)
                toks = getattr(seqs[0], "tokens", None) if seqs else None  # any sized token sequence (list, array) is fine
                if toks is None or isinstance(toks, (str, bytes)) or not hasattr(toks, "__len__"):
                    raise ValueError(f"malformed sampler response ({type(res).__name__}; no sequence with tokens)")
                break
            except _TB_PASS:
                raise
            except Exception as e:
                if _GATEWAY_BUDGET.search(str(e)) or getattr(e, "status_code", None) == 402 or "402" in str(e)[:40]:
                    raise _tb_grader.InfraItemFailed(f"402 from the verify gateway or upstream (infra): {str(e)[:200]!a}") from e
                if attempt == 5 or "budget" in str(e).lower():
                    raise _tb_grader.InfraItemFailed(f"sampler failed on attempt {attempt + 1} (infra): {str(e)[:200]!a}") from e
                print("tinker retry:", repr(e)[:200], flush=True)
                time.sleep(10 * (attempt + 1))
        seq = res.sequences[0]
        self._parse_s.value = 0.0
        visible, calls, reasoning = self.read(seq, tools, parse_left)
        cut = len(seq.tokens) >= room or getattr(seq, "stop_reason", "") == "length"
        pin, pout = self.prices
        return Reply(text=visible, calls=calls, input_tokens=len(ids), output_tokens=len(seq.tokens),
                     cost_usd=(len(ids) * pin + len(seq.tokens) * pout) / 1e6, cut=cut,
                     stop=str(getattr(seq, "stop_reason", "")), reasoning=reasoning, parse_s=self._parse_s.value)
