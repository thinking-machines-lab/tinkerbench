"""Token counts, costs and retry identities of the compute requests of Tinker.

The parser is strict: it refuses a request that it cannot measure exactly, so no request runs
without a price. The protobuf definitions and the DMel header reader come from the installed SDK,
so they always agree with the SDK that sends the requests.
"""

import base64
import binascii
import hashlib
import json
import math
from dataclasses import dataclass, field

from google.protobuf.message import DecodeError
from tinker.proto import tinker_public_pb2 as pb
from tinker.types._tensor_container import tensor_container_dim

MILLION = 1_000_000
MAX_SAMPLES = 128
DEFAULT_MAX_TOKENS = 4096
COMPUTE = {"create_model", "forward", "forward_backward", "optim_step", "asample"}
TRAINING = {"forward", "forward_backward"}
# The JSON field that holds the datums of a training request, and the names that another
# version could read. A body with more than one of them is refused.
WRAPPER = {"forward": "fwd_input", "forward_backward": "fwdbwd_input"}
WRAPPERS = {"fwd_input", "fwdbwd_input", "forward_input", "forward_backward_input", "data"}
SELECTORS = ("sampling_session_id", "base_model", "model_path")


class Unmeterable(ValueError):
    """The gateway cannot measure the request, so it refuses it."""


def strict_json(body):
    """One JSON object. A duplicate field is refused, because the service could read the other."""

    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise Unmeterable(f"duplicate JSON field {key!r}")
            out[key] = value
        return out

    try:
        value = json.loads(body, object_pairs_hook=unique)
    except (ValueError, UnicodeDecodeError) as exc:
        raise Unmeterable(str(exc) if isinstance(exc, Unmeterable) else "invalid JSON") from None
    if not isinstance(value, dict):
        raise Unmeterable("the body is not a JSON object")
    if "request" in value:  # a wrapped request could name objects that the checks do not see
        raise Unmeterable("ambiguous request wrapper")
    return value


def count(value, name, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise Unmeterable(f"invalid {name}")
    return value


# ---- images ----


def image_size(data):
    """(width, height) of PNG or JPEG bytes, or None."""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF or data[i + 1] == 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height = int.from_bytes(data[i + 5 : i + 7], "big")
            return int.from_bytes(data[i + 7 : i + 9], "big"), height
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return None


def image_tokens(rule, width, height):
    if width < 1 or height < 1:
        raise Unmeterable("the image has no pixels")
    if rule == "qwen2vl":  # smart resize to 32 px cells, 65,536 to 16,777,216 pixels
        f, low, high = 32, 65536, 16777216
        h, w = max(f, round(height / f) * f), max(f, round(width / f) * f)
        if h * w > high:
            beta = math.sqrt(height * width / high)
            h, w = (
                max(f, math.floor(height / beta / f) * f),
                max(f, math.floor(width / beta / f) * f),
            )
        elif h * w < low:
            beta = math.sqrt(low / (height * width))
            h, w = math.ceil(height * beta / f) * f, math.ceil(width * beta / f) * f
        return (h // f) * (w // f)
    if rule == "inkling":
        return math.ceil(height / 40) * (width // 40 + 1)
    raise Unmeterable("this model takes no images")


# ---- model inputs ----


@dataclass
class Positions:
    text: int = 0
    dmel: int = 0
    images: list = field(default_factory=list)  # (width, height, expected_tokens) of each image

    @property
    def image(self):
        return sum(n for _, _, n in self.images)

    @property
    def total(self):
        return self.text + self.dmel + self.image

    def add_image(self, data, expected, override=None):
        """The service counts the tokens of an image from override_dimensions if they are set,
        else from the size of the image."""
        if override is not None:
            size = (count(override[0], "image width"), count(override[1], "image height"))
        elif (size := image_size(data)) is None:
            raise Unmeterable("the image is not PNG or JPEG")
        self.images.append((*size, count(expected, "image expected_tokens")))


def _b64(value, name):
    if not isinstance(value, str):
        raise Unmeterable(f"invalid {name}")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise Unmeterable(f"invalid {name}") from None


def _dmel(data):
    try:
        return count(tensor_container_dim(data, 0), "DMel length")
    except (ValueError, IndexError):
        raise Unmeterable("invalid DMel chunk") from None


def json_chunks(chunks, pos):
    if not isinstance(chunks, list) or not chunks:
        raise Unmeterable("missing input chunks")
    for chunk in chunks:
        kind = chunk.get("type") if isinstance(chunk, dict) else None
        if kind == "encoded_text":
            tokens = chunk.get("tokens")
            if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
                raise Unmeterable("invalid text tokens")
            pos.text += len(tokens)
        elif kind == "image":
            override = chunk.get("override_dimensions")
            if override is not None:
                if not isinstance(override, dict):
                    raise Unmeterable("invalid override_dimensions")
                override = (override.get("width"), override.get("height"))
            data = _b64(chunk.get("data"), "image data")
            pos.add_image(data, chunk.get("expected_tokens"), override)
        elif kind == "dmel":
            pos.dmel += _dmel(_b64(chunk.get("dmel"), "DMel data"))
        else:  # an image_asset_pointer names a file that the gateway cannot measure
            raise Unmeterable(f"unsupported chunk type {kind!r}")


def proto_chunks(chunks, pos):
    for chunk in chunks:
        kind = chunk.WhichOneof("chunk")
        if kind == "encoded_text":
            n, rest = divmod(len(chunk.encoded_text.tokens), 4)  # int32, little endian
            if rest:
                raise Unmeterable("partial int32 token")
            pos.text += n
        elif kind == "image":
            image = chunk.image
            expected = image.expected_tokens if image.HasField("expected_tokens") else None
            override = None
            if image.HasField("override_dimensions"):
                override = (image.override_dimensions.width, image.override_dimensions.height)
            pos.add_image(image.data, expected, override)
        elif kind == "dmel":
            pos.dmel += _dmel(chunk.dmel.dmel)
        else:
            raise Unmeterable(f"unsupported chunk type {kind!r}")


# ---- requests ----


@dataclass(frozen=True)
class Compute:
    """One compute request: its retry identity and the positions that it can bill."""

    op: str
    identity: tuple
    digest: str
    model_id: str | None = None  # training model
    sampler: str | None = None
    base_model: str | None = None
    model_path: str | None = None
    session_id: str | None = None  # create_model
    train: int = 0  # positions of all datums
    prompt: int = 0  # positions of the prompt
    samples: int = 0
    max_tokens: int | None = None  # None: the default of the service, DEFAULT_MAX_TOKENS
    dmel: int = 0
    images: tuple = ()
    payload: dict | None = field(default=None, compare=False, repr=False)  # the JSON body


def _ids(payload, keys):
    out = {}
    for key in keys:
        value = payload.get(key)
        if value is not None:
            if not isinstance(value, str) or not value:
                raise Unmeterable(f"invalid {key}")
            out[key] = value
    return out


def parse(op, body, content_type, idempotency_key=None):
    """Read a compute request. Raises Unmeterable for a request that cannot be measured."""
    digest = hashlib.sha256(body).hexdigest()
    if "protobuf" in content_type:
        if op not in TRAINING:
            raise Unmeterable("unsupported protobuf request")
        request = pb.ForwardBackwardRequest()
        try:
            request.ParseFromString(body)
        except DecodeError:
            raise Unmeterable("invalid protobuf request") from None
        if not request.model_id or not request.data:
            raise Unmeterable("incomplete training request")
        pos, train = Positions(), 0
        for datum in request.data:
            before = pos.total
            proto_chunks(datum.model_input, pos)
            train += count(pos.total - before, "datum length")
        identity = (op, request.model_id, count(request.seq_id, "seq_id", zero=True))
        return Compute(op, identity, digest, model_id=request.model_id, train=train, dmel=pos.dmel,
                       images=tuple(pos.images))  # fmt: skip
    if "json" not in content_type:
        raise Unmeterable("unsupported content type")
    payload = strict_json(body)
    if op == "asample":
        return _sample(op, payload, digest, idempotency_key)
    ids = _ids(payload, ("model_id", "session_id", "base_model"))
    if op in TRAINING:
        if (WRAPPERS - {WRAPPER[op]}) & payload.keys():
            raise Unmeterable("ambiguous training input")
        wrapper = payload.get(WRAPPER[op])
        datums = wrapper.get("data") if isinstance(wrapper, dict) else None
        if "model_id" not in ids or not isinstance(datums, list) or not datums:
            raise Unmeterable("incomplete training request")
        pos, train = Positions(), 0
        for datum in datums:
            model_input = datum.get("model_input") if isinstance(datum, dict) else None
            before = pos.total
            json_chunks(model_input.get("chunks") if isinstance(model_input, dict) else None, pos)
            train += count(pos.total - before, "datum length")
        identity = (op, ids["model_id"], count(payload.get("seq_id"), "seq_id", zero=True))
        return Compute(op, identity, digest, model_id=ids["model_id"], train=train, dmel=pos.dmel,
                       images=tuple(pos.images), payload=payload)  # fmt: skip
    if op == "optim_step":
        if "model_id" not in ids:
            raise Unmeterable("incomplete optimizer request")
        identity = (op, ids["model_id"], count(payload.get("seq_id"), "seq_id", zero=True))
        return Compute(op, identity, digest, model_id=ids["model_id"], payload=payload)
    if "session_id" not in ids or "base_model" not in ids:  # create_model
        raise Unmeterable("incomplete model request")
    seq = count(payload.get("model_seq_id"), "model_seq_id", zero=True)
    return Compute(op, (op, ids["session_id"], seq), digest, session_id=ids["session_id"],
                   base_model=ids["base_model"], payload=payload)  # fmt: skip


def _sample(op, payload, digest, idempotency_key):
    ids = _ids(payload, (*SELECTORS, "model_id"))
    selectors = [key for key in SELECTORS if key in ids]
    if len(selectors) != 1 or "model_id" in ids:
        raise Unmeterable(
            "sampling needs exactly one of sampling_session_id, base_model, model_path"
        )
    prompt, params = payload.get("prompt"), payload.get("sampling_params")
    if not isinstance(prompt, dict) or not isinstance(params, dict):
        raise Unmeterable("missing prompt or sampling_params")
    pos = Positions()
    json_chunks(prompt.get("chunks"), pos)
    if pos.total == 0:
        raise Unmeterable("empty prompt")
    samples = count(payload.get("num_samples", 1), "num_samples")
    if samples > MAX_SAMPLES:
        raise Unmeterable(f"num_samples above {MAX_SAMPLES}")
    max_tokens = params.get("max_tokens")
    if max_tokens is not None:
        count(max_tokens, "max_tokens")
    seq = payload.get("seq_id")
    seq = None if seq is None else count(seq, "seq_id", zero=True)
    selector = f"{selectors[0]}:{ids[selectors[0]]}"
    if selectors[0] == "sampling_session_id" and seq is not None:
        identity = (op, selector, seq)
    else:
        if not idempotency_key:
            raise Unmeterable("sampling without a session needs an X-Idempotency-Key header")
        identity = (op, f"{selector}:idempotency:{idempotency_key}", seq or 0)
    return Compute(op, identity, digest, sampler=ids.get("sampling_session_id"),
                   base_model=ids.get("base_model"), model_path=ids.get("model_path"),
                   prompt=pos.total, samples=samples, max_tokens=max_tokens, dmel=pos.dmel,
                   images=tuple(pos.images), payload=payload)  # fmt: skip


def sample_bound(compute, context):
    """The most tokens that the service samples for each sample of a request."""
    asked = DEFAULT_MAX_TOKENS if compute.max_tokens is None else compute.max_tokens
    return min(asked, max(context - compute.prompt, 0))


def sample_reply(body, samples):
    """Sampled tokens and prompt-cache hits of a protobuf SampleResponse."""
    response = pb.SampleResponse()
    try:
        response.ParseFromString(body)
    except DecodeError:
        raise Unmeterable("invalid sample reply") from None
    if len(response.sequences) != samples or any(len(s.tokens) % 4 for s in response.sequences):
        raise Unmeterable("malformed sample reply")
    return sum(len(s.tokens) // 4 for s in response.sequences), response.prompt_cache_hit_tokens


def training_output(body):
    """True if the body is a protobuf ForwardBackwardOutput with content."""
    output = pb.ForwardBackwardOutput()
    try:
        output.ParseFromString(body)
    except DecodeError:
        return False
    return bool(output.ListFields())


def json_sample_reply(result, samples):
    """Sampled tokens and prompt-cache hits of a JSON sample reply."""
    sequences = result.get("sequences")
    if not isinstance(sequences, list) or len(sequences) != samples:
        raise Unmeterable("malformed sample reply")
    tokens = [s.get("tokens") if isinstance(s, dict) else None for s in sequences]
    if any(not isinstance(t, list) for t in tokens):
        raise Unmeterable("malformed sample reply")
    hits = result.get("prompt_cache_hit_tokens") or 0
    return sum(map(len, tokens)), hits if type(hits) is int else 0


# ---- prices ----


class Prices:
    """USD for each million positions, by Tinker model id. A position is a text token, a DMel
    frame or an image token, at the price of the text tokens beside it."""

    KINDS = ("train", "prefill", "cached_prefill", "sample")

    def __init__(self, table):
        self.table = table

    def rate(self, model, kind):
        value = self.table.get(model, {}).get(kind)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise Unmeterable(f"no {kind} price for {model}")
        return float(value)

    def upper(self, compute, model, max_tokens):
        """The largest cost of a request: no prompt cache, every sample at full length."""
        if compute.op in TRAINING:
            return self.rate(model, "train") * compute.train / MILLION
        if compute.op == "asample":
            prefill = compute.prompt * compute.samples * self.rate(model, "prefill")
            return (prefill + compute.samples * max_tokens * self.rate(model, "sample")) / MILLION
        return 0.0

    def sample(self, compute, model, sampled, hits):
        """The measured cost of a sampling request. The prompt of the first sample pays the
        prefill price less the cache hits; the prompts of the other samples are cache hits."""
        hits = min(max(hits, 0), compute.prompt)
        cached = hits + (compute.samples - 1) * compute.prompt
        usd = (
            (compute.prompt - hits) * self.rate(model, "prefill")
            + cached * self.rate(model, "cached_prefill")
            + sampled * self.rate(model, "sample")
        )
        return usd / MILLION, {"prefill_tokens": compute.prompt - hits, "cached_tokens": cached,
                               "sampled_tokens": sampled}  # fmt: skip
