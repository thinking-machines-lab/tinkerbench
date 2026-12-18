"""The Tinker gateway of one run.

It relays the API to the Tinker service with the real key, keeps the spend inside the budget of
the run, and shows the run only its own objects. meter.py holds the budget; policy.py holds the
routes, the objects of the run and their lineage; counting.py measures the compute requests.
"""

import asyncio
import json
import logging
import math
import time

import aiohttp
from aiohttp import web
from aiohttp.http_exceptions import HttpProcessingError
from multidict import CIMultiDict
from yarl import URL

from . import counting, policy
from .counting import Prices, Unmeterable
from .meter import BudgetExceeded, Conflict, Full, Meter

PREFIX = "/api/v1/"
PROTOBUF = "application/x-protobuf"
# Request headers that stay here: the connection, the key of the agent, and the encoding of the
# body, which the gateway relays decoded.
DROP = {
    "host", "connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer",
    "upgrade", "content-length", "content-encoding", "accept-encoding", "authorization",
    "x-api-key", "cookie",
}  # fmt: skip
REPLY_DROP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding"}
# Client flags of the service that the gateway sets.
PINNED = {
    "pjwt_auth_enabled": False,  # else the SDK gets a token that works without the gateway
    "custom_loss_server_side": False,
    "image_asset_pointers_enabled": False,
    "proto_compress_fwdbwd": False,
    "credential_default_source": "api_key",
    "sample_use_retrieve_futures": False,  # each result comes through retrieve_future
    "billing_exception_max_pause_duration_sec": 300,  # a budget refusal stops the SDK in 5 min
}
# Routes on a small pool of their own, so that many long sample polls cannot block them. The
# set of the bridge. copy_weights answers with its result, so it has the time of the main pool.
CONTROL = {
    "session_heartbeat", "create_session", "client/config", "client/dynamic_config",
    "save_weights", "save_weights_for_sampler", "weights_info", "get_info", "healthz",
    "cancel_future", "create_model", "load_weights",
}  # fmt: skip
# The service refused these before it ran the request.
REFUSED = {400, 401, 403, 404, 405, 413, 415, 422, 429}
LINEAGE = {
    "create_model",
    "load_weights",
    "save_weights",
    "save_weights_for_sampler",
    "copy_weights",
}
OPERATION_FIELDS = (
    "model_id", "session_id", "model_seq_id", "base_model", "path", "source_path",
    "sampling_session_seq_id", "seq_id",
)  # fmt: skip
# Fields of a JSON body that the request log keeps.
LOGGED = (
    "model_id", "session_id", "sampling_session_id", "request_id", "base_model", "model_path",
    "path", "source_path", "tinker_path", "loss_fn", "seq_id",
)  # fmt: skip
ENCODINGS = {"", "identity", "gzip", "deflate", "br", "zstd"}  # the encodings that aiohttp reads

MAX_BODY = 64 * 1024 * 1024
MAX_HELD = 1200 * 1024 * 1024  # all bodies at one time, encoded and decoded
DECODE_RATIO, DECODE_FLOOR = 32, 16 * 1024 * 1024  # room for the decoded copy of an encoded body
WAIT_FIRST = 305  # seconds that a retry waits for the reply to its first copy
READ_BODY = 30  # seconds to receive a request body
SWEEP_EVERY = 60
SWEEP_AFTER = 300  # seconds without a poll before the gateway polls a compute future itself
LINEAGE_AFTER = 60  # the same for a save, load, copy or create
ORPHAN_AFTER = 900  # seconds before a reservation without a future is uncertain
MAX_OPEN = 3 * 3600  # seconds before an open reservation is uncertain; a late result settles it
BUDGET_DETAIL = (
    "The rest of the spending limit ({available:.4f} USD) does not cover the largest cost of this"
    " request ({upper:.4f} USD)."
)

log = logging.getLogger("tinker-gateway")


def answer(body, status=200, headers=None):
    """A JSON reply in the format of the service: compact, `application/json`."""
    out = CIMultiDict(headers or {})
    out["Content-Type"] = "application/json"
    return web.Response(body=json.dumps(body, separators=(",", ":")).encode(), status=status,
                        headers=out)  # fmt: skip


def detail(status, text, **headers):
    return answer({"detail": text}, status, headers or None)


def json_object(body):
    try:
        value = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def pending(result):
    """True if a JSON future reply says that the work is not done."""
    return (
        result.get("type") == "try_again"
        or result.get("status") == "complete_metadata"
        or result.get("state") == "pending"
    )


def failed(result):
    return (
        "error" in result
        or result.get("type") in ("request_failed", "request_error")
        or result.get("state") in ("failed", "cancelled")
    )


def unwrap(result):
    """The result in a JSON future reply, which can be under "response" or "result"."""
    inner = result.get("response", result.get("result", result))
    return inner if isinstance(inner, dict) else None


def well_formed(op, content_type, reply, result):
    """True if the result of a training or model operation has the shape of a result."""
    if PROTOBUF in content_type:
        return op in counting.TRAINING and counting.training_output(reply)
    if result is None:
        return False
    if op in counting.TRAINING:
        return "loss_fn_outputs" in result or "metrics" in result
    if op == "create_model":
        return isinstance(result.get("model_id"), str) and bool(result["model_id"])
    return True  # optim_step: its metrics are optional


def check_config(config):
    """Refuse a configuration that would leave the budget open."""
    budget = config.get("budget_usd")
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget < 0:
        raise ValueError(f"budget_usd must be a finite number of 0 or more, not {budget!r}")
    if not config.get("models"):
        raise ValueError("the configuration names no model")
    prices = Prices({m: v.get("prices") or {} for m, v in config["models"].items()})
    for model in config["models"]:
        for kind in ("prefill", "cached_prefill", "sample"):
            prices.rate(model, kind)
    for path in config.get("start_checkpoints") or {}:
        if not policy.CHECKPOINT.match(path):
            raise ValueError(f"the start checkpoint {path!r} is not a tinker:// checkpoint path")


class Refuse(Exception):
    def __init__(self, status, text, body=None):
        super().__init__(text)
        self.response = answer(body or {"detail": text}, status)


class Failed(Exception):
    """The relay failed. `sent`: the service can have received the request."""

    def __init__(self, sent, error=""):
        super().__init__("sent" if sent else "not sent")
        self.sent, self.error = sent, error


def describe(exc):
    """An error for the logs. Never repr(): the repr of an aiohttp response error holds the
    request headers, and so the real key."""
    return f"{type(exc).__name__}: {exc}"


def logged(payload):
    """The ids, paths and settings of a JSON body that the request log keeps. The `path` field
    of a load is `weights_path` in the log, beside the path of the request."""
    out = {k: payload[k] for k in LOGGED if isinstance(payload.get(k), (str, int))}
    if "path" in out:
        out["weights_path"] = out.pop("path")
    target = payload.get("target")
    if isinstance(target, dict) and isinstance(target.get("sampling_session_id"), str):
        out["sampling_session_id"] = target["sampling_session_id"]
    return out


class Gateway:
    def __init__(self, config, key, ledger, requests=None):
        check_config(config)
        self.upstream = config["upstream"].rstrip("/")
        self.key = key
        self.ledger = ledger
        self.requests = requests  # one line for each request
        self.models = config["models"]  # model id -> {"prices", "context", "image_tokens"}
        self.prices = Prices({m: v["prices"] for m, v in self.models.items()})
        self.meter = Meter(config["budget_usd"], ledger)
        self.run = policy.Run(config.get("start_checkpoints"), ledger)
        self.agent_key = config["agent_key"]
        self.held = 0  # bytes of the request bodies that the gateway holds
        self.server = None  # the Server header of the service, also for the replies made here
        self.main = self.control = None

    # ---- lifecycle ----

    async def start(self, app):
        # The main pool opens a new connection for each request, so a failed request is never
        # one that a closed keep-alive connection lost before the service saw it. A request can
        # wait for a free connection for all of its time; a new connection has 15 s.
        main = aiohttp.TCPConnector(limit=4096, force_close=True)
        control = aiohttp.TCPConnector(limit=64, keepalive_timeout=30)
        self.main = aiohttp.ClientSession(
            connector=main, timeout=aiohttp.ClientTimeout(total=300, connect=300, sock_connect=15)
        )
        self.control = aiohttp.ClientSession(
            connector=control, timeout=aiohttp.ClientTimeout(total=60, connect=60, sock_connect=15)
        )
        app["sweeper"] = asyncio.create_task(self._sweep_forever())
        self.ledger.write("start", budget_usd=self.meter.budget_usd, models=sorted(self.models))

    async def stop(self, app):
        app["sweeper"].cancel()
        await asyncio.gather(app["sweeper"], return_exceptions=True)
        await self.main.close()
        await self.control.close()
        self.ledger.write("stop", **self.meter.snapshot())

    # ---- the frame of each request ----

    @web.middleware
    async def frame(self, request, handler):
        started, request["note"] = time.monotonic(), {}
        try:
            response = await handler(request)
        except web.HTTPException as exc:  # a path outside the API, or a malformed request
            response = detail(exc.status, exc.reason)
        except Exception:
            log.exception("%s %s failed", request.method, request.path)
            response = detail(500, "Internal Server Error")
        finally:
            self.held -= request.get("held", 0)
        if self.server and "Server" not in response.headers:
            response.headers["Server"] = self.server  # as on the replies of the service
        if self.requests:
            note = request["note"]
            if request.query_string:
                note["query"] = request.query_string
            try:
                self.requests.write(
                    "request", method=request.method, path=request.path,
                    status=response.status, ms=round(1000 * (time.monotonic() - started)),
                    bytes_in=request.content_length, **note,
                )  # fmt: skip
            except Exception:  # the log must not fail a request
                log.exception("request log of %s failed", request.path)
        return response

    async def read(self, request):
        """The decoded body, within the limits on one body and on all bodies at one time."""
        length = request.content_length
        if length is None:
            if request.body_exists:
                raise Refuse(411, "Length Required")
            return b""
        if length > MAX_BODY:
            raise Refuse(413, "Request Entity Too Large")
        encoding = request.headers.get("Content-Encoding", "").strip().lower()
        if encoding not in ENCODINGS:  # aiohttp would pass the encoded bytes on
            raise Refuse(400, "Invalid request body")
        encoded = encoding not in ("", "identity")
        limit = min(MAX_BODY, max(DECODE_FLOOR, DECODE_RATIO * length)) if encoded else length
        hold = length + (limit if encoded else 0)
        if hold > MAX_HELD - self.held:
            raise Refuse(503, "Service Unavailable")
        self.held += hold
        request["held"] = hold
        chunks, size = [], 0
        try:
            async with asyncio.timeout(READ_BODY):
                async for chunk in request.content.iter_any():
                    size += len(chunk)
                    if size > limit:
                        raise Refuse(413, "Request Entity Too Large")
                    chunks.append(chunk)
        except TimeoutError:
            raise Refuse(408, "Request Timeout") from None
        except (aiohttp.ClientPayloadError, HttpProcessingError):
            raise Refuse(400, "Invalid request body") from None
        request["note"]["body_bytes"] = size
        return b"".join(chunks)

    async def handle(self, request):
        path = request.match_info["path"]
        if path != "healthz":  # the service answers this route without a key
            given = request.headers.get("X-API-Key")
            if not given:
                return detail(401, "X-Api-Key token is empty")
            if given != self.agent_key:
                return detail(401, "Unable to validate api-key")
        kind, object_id = policy.classify(request.method, path)
        request["note"]["kind"] = kind
        if kind == "blocked":
            return detail(403, policy.BLOCKED_DETAIL)
        if kind == "unknown":
            return detail(404, policy.NOT_FOUND)
        try:
            body = await self.read(request)
            if kind != "compute":  # compute requests have their own checks
                self.scan(request, body)
            if kind in ("run", "session", "sampler"):
                return await self.one_object(request, path, body, kind, object_id)
            return await self.v33_dispatch(request, kind, path, body)
        except Refuse as exc:
            request["note"]["refused"] = str(exc)
            return exc.response
        except Failed as exc:
            request["note"]["error"] = exc.error
            return detail(502, "Bad Gateway")

    def scan(self, request, body):
        """Refuse a request that names a checkpoint of another run in its URL or its body, and a
        body that the check cannot read."""
        payload = {}
        if body:
            try:
                payload = counting.strict_json(body)
            except Unmeterable as exc:
                raise Refuse(400, f"Invalid request: {exc}.") from None
            request["note"].update(logged(payload))
        if foreign := self.run.foreign_uris(payload, request.raw_path):
            request["note"]["foreign"] = foreign[0]
            raise Refuse(404, policy.no_checkpoint(foreign[0]))

    # ---- the relay ----

    async def v33_dispatch(self, request, kind, path, body):
        if path not in policy.ORDERED_ROUTES and path not in policy.TTL_ROUTES:
            return await getattr(self, kind)(request, path, body)
        try:
            payload = counting.strict_json(body) if body else {}
        except Unmeterable:
            payload = None  # the route's own checks refuse it
        if isinstance(payload, dict):
            body, raised = self.run.ttl_floor(path, payload, body)
            if raised is not None:
                request["note"]["ttl_raised_from"] = raised
        ticket = self.run.ticket(path, payload)
        if ticket is None:
            return await getattr(self, kind)(request, path, body)
        self.check(request, path, payload)
        async with self.run.turn(ticket):
            op, error = self.run.begin(ticket)
            if error is not None:
                request["note"]["refused"] = error[1]["detail"]
                return answer(error[1], error[0])
            try:
                response = await getattr(self, kind)(request, path, body)
            except Refuse:
                self.run.submitted(op, 400)  # refused here, never relayed
                raise
            except Failed as exc:
                self.run.submitted(op, None if exc.sent else 400)  # not sent: it never ran
                raise
            except BaseException:
                self.run.submitted(op, None)
                raise
            self.run.submitted(op, response.status)
            return response


    async def relay(self, request, path, body):
        pool = self.control if path in CONTROL else self.main
        headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP}
        headers["X-API-Key"] = self.key
        url = URL(self.upstream + request.raw_path, encoded=True)
        try:
            # The service answers some routes with a redirect that the SDK reads itself.
            async with pool.request(
                request.method, url, data=body or None, headers=headers, allow_redirects=False
            ) as upstream:
                payload = await upstream.read()
        except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as exc:
            log.warning("relay of %s not sent: %s", path, describe(exc))
            raise Failed(sent=False, error=describe(exc)) from None
        except (aiohttp.ClientError, TimeoutError) as exc:
            log.warning("relay of %s failed: %s", path, describe(exc))
            raise Failed(sent=True, error=describe(exc)) from None
        out = CIMultiDict(
            (k, v) for k, v in upstream.headers.items() if k.lower() not in REPLY_DROP
        )
        self.server = upstream.headers.get("Server", self.server)
        request["note"].update(upstream=upstream.status, bytes_out=len(payload))
        if len(payload) < 4096 and isinstance(
            future := (json_object(payload) or {}).get("request_id"), str
        ):
            request["note"]["future"] = future
        return upstream.status, out, payload

    @staticmethod
    def reply(status, headers, payload):
        return web.Response(status=status, body=payload, headers=headers)

    # ---- routes without objects ----

    async def open(self, request, path, body):
        status, headers, payload = await self.relay(request, path, body)
        self.observe(path, {}, status, payload)
        return self.reply(status, headers, payload)

    async def config(self, request, path, body):
        status, headers, payload = await self.relay(request, path, body)
        if status != 200:
            return self.reply(status, headers, payload)
        parsed = json_object(payload)
        if parsed is None:
            return detail(502, "Bad Gateway")
        request["note"]["pinned"] = sorted(k for k, v in PINNED.items() if parsed.get(k) != v)
        return self.rewritten(headers, {**parsed, **PINNED})

    async def capabilities(self, request, path, body):
        status, headers, payload = await self.relay(request, path, body)
        parsed = json_object(payload) if status == 200 else None
        if parsed is None or not isinstance(parsed.get("supported_models"), list):
            return self.reply(status, headers, payload)
        models = parsed["supported_models"]
        parsed["supported_models"] = [
            m for m in models if isinstance(m, dict) and m.get("model_name") in self.models
        ]
        request["note"]["removed"] = len(models) - len(parsed["supported_models"])
        return self.rewritten(headers, parsed)

    @staticmethod
    def rewritten(headers, body):
        """A changed JSON body with the other headers of the reply of the service."""
        response = answer(body)
        for name, value in headers.items():
            if name.lower() != "content-type":
                response.headers.add(name, value)
        return response

    async def listing(self, request, path, body):

        def number(name, default):
            try:
                return max(0, int(request.query.get(name, default)))
            except ValueError:
                return default

        offset, limit = number("offset", 0), number("limit", 100 if path == "checkpoints" else 20)
        if path == "sessions":
            request["note"]["total"] = len(self.run.sessions)
            return answer({"sessions": sorted(self.run.sessions)[offset : offset + limit]})
        models = list(reversed(self.run.models))  # the newest first
        try:
            if path == "training_runs":
                page = models[offset : offset + limit]
                items = [r for r in await self._fetch_all(f"training_runs/{m}" for m in page) if r]
                total = len(models)
            else:
                pages = await self._fetch_all(f"training_runs/{m}/checkpoints" for m in models)
                found = [c for page in pages if page for c in page.get("checkpoints") or []]
                found.sort(key=lambda c: str(c.get("time", "")), reverse=True)
                items, total = found[offset : offset + limit], len(found)
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            log.warning("listing of %s failed: %s", path, describe(exc))
            request["note"]["error"] = describe(exc)
            return detail(502, "Bad Gateway")
        cursor = {"offset": offset, "limit": limit, "total_count": total}
        request["note"].update(count=len(items), total=total)
        return answer({path: items, "cursor": cursor})

    async def _fetch_all(self, paths, concurrency=8):
        gate = asyncio.Semaphore(concurrency)

        async def one(path):
            url = f"{self.upstream}{PREFIX}{path}"
            async with gate, self.control.get(url, headers={"X-API-Key": self.key}) as reply:
                if reply.status == 404:
                    return None
                reply.raise_for_status()
                return await reply.json()

        return await asyncio.gather(*(one(p) for p in paths))

    # ---- routes with objects ----

    async def one_object(self, request, path, body, kind, object_id):
        if not self.run.owns("model" if kind == "run" else kind, object_id):
            missing = {"run": policy.NO_MODEL, "session": policy.NO_SESSION}
            return detail(404, missing.get(kind, policy.NO_SAMPLER))
        return await self.open(request, path, body)

    def check(self, request, path, payload):
        """Refuse a body that names an object of another run, or a model without a price."""
        if error := self.run.object_error(path, payload):
            request["note"]["foreign"] = path
            status, answer = error
            raise Refuse(status, str(answer), answer)
        if foreign := self.run.foreign_uris(payload, request.raw_path):
            request["note"]["foreign"] = foreign[0]
            raise Refuse(404, policy.no_checkpoint(foreign[0]))
        base = payload.get("base_model")
        if base is not None and base not in self.models:
            sampling = path in ("create_sampling_session", "asample")
            raise Refuse(
                400, f"{'Sampling' if sampling else 'Training'} is not supported for {base}."
            )
        model_path = payload.get("model_path")
        if path == "create_sampling_session" and model_path is not None:
            if self.run.checkpoint_base(model_path) not in self.models:
                raise Refuse(400, f"Sampling is not supported for {model_path}.")

    async def object(self, request, path, body):
        try:
            payload = counting.strict_json(body)
        except Unmeterable as exc:
            raise Refuse(400, f"Invalid request: {exc}.") from None
        self.check(request, path, payload)
        status, headers, reply = await self.relay(request, path, body)
        self.observe(path, payload, status, reply)
        if path == "retrieve_future":
            self.on_poll(payload.get("request_id"), status, headers, reply)
        if path == "cancel_future" and 200 <= status < 300:
            # The work can be done in part: the largest cost, until a result says more.
            if r := self.meter.by_request.get(payload.get("request_id")):
                self.meter.uncertain(r, "cancelled")
        if path == "retrieve_futures" and status == 200:
            for item in (json_object(reply) or {}).get("completions") or []:
                if isinstance(item, dict) and item.get("state") == "failed":
                    if r := self.meter.by_request.get(item.get("request_id")):
                        self.meter.uncertain(r, "failed")
        return self.reply(status, headers, reply)

    def observe(self, path, payload, status, reply):
        """Record the objects that a successful reply makes."""
        if not 200 <= status < 300:
            return
        parsed = json_object(reply) or {}
        if path == "create_session" and isinstance(parsed.get("session_id"), str):
            self.run.add_session(parsed["session_id"])
        if path == "create_sampling_session" and isinstance(parsed.get("sampling_session_id"), str):
            model_path = payload.get("model_path")
            base = self.run.checkpoint_base(model_path) if model_path else payload.get("base_model")
            self.run.add_sampler(parsed["sampling_session_id"], base)
        operation = {"op": path, **{k: payload.get(k) for k in OPERATION_FIELDS}}
        if isinstance(request_id := parsed.get("request_id"), str):
            self.run.add_future(request_id, operation if path in LINEAGE else None)
        elif path in LINEAGE:  # the reply is the result itself
            self.run.complete(operation, parsed)

    # ---- compute ----

    async def compute(self, request, path, body):
        note = request["note"]
        try:
            job = counting.parse(
                path, body, request.content_type, request.headers.get("X-Idempotency-Key")
            )
        except Unmeterable as exc:
            raise Refuse(400, f"Invalid request: {exc}.") from None
        if job.payload is not None:
            self.check(request, path, job.payload)
        model = self.model_of(job)
        spec = self.models[model]
        for width, height, given in job.images:
            try:
                expected = counting.image_tokens(spec.get("image_tokens"), width, height)
            except Unmeterable as exc:
                raise Refuse(400, f"Invalid request: {exc}.") from None
            if given != expected:
                text = (
                    f"image expected_tokens is {given}, the {width}x{height} image has {expected}"
                )
                raise Refuse(400, f"Invalid request: {text}.")
        bound = counting.sample_bound(job, spec["context"])
        try:
            upper = self.prices.upper(job, model, bound)
        except Unmeterable as exc:
            raise Refuse(400, f"Invalid request: {exc}.") from None
        facts = {"op": job.op, "seq_id": job.identity[2], "positions": job.train or job.prompt}
        facts |= {k: getattr(job, k) for k in ("model_id", "sampler", "model_path", "session_id")
                  if getattr(job, k)}  # fmt: skip
        if job.op == "asample":
            facts |= {"samples": job.samples, "max_tokens": bound}
        if job.dmel or job.images:
            facts |= {"dmel": job.dmel, "images": len(job.images)}
        note.update(facts, model=model, upper_usd=round(upper, 8), **logged(job.payload or {}))
        try:
            r, action = self.meter.admit(job.identity, job.digest, upper, model, facts)
        except BudgetExceeded:
            note["refused"] = "budget"
            available = max(0.0, self.meter.available_usd)
            return detail(402, BUDGET_DETAIL.format(available=available, upper=upper))
        except Conflict:
            # Not 409: the SDK retries 409 for minutes, and this request can never succeed.
            return detail(400, "Invalid request: this seq_id was used for another request.")
        except Full:
            return detail(503, "Service Unavailable", **{"Retry-After": "1"})
        note["action"] = action
        if action == "wait":
            kept = await self.meter.wait(r, WAIT_FIRST)
            if kept is None:
                return detail(
                    503, "The first copy of this request is in flight.", **{"Retry-After": "1"}
                )
            return self.reply(*kept)
        if action == "replay":
            return self.reply(*r.reply)
        r.job = job
        try:
            status, headers, reply = await self.relay(request, path, body)
        except Failed as exc:
            (self.meter.uncertain(r, "transport") if exc.sent else self.meter.release(r))
            raise
        except BaseException:
            self.meter.uncertain(r, "interrupted")
            raise
        self.settle_submission(r, status, headers, reply)
        self.observe(path, job.payload or {}, status, reply)
        return self.reply(status, headers, reply)

    def model_of(self, job):
        run = self.run
        if job.op == "create_model":
            if not run.owns("session", job.session_id):
                raise Refuse(404, policy.INVALID_SESSION)
            model = job.base_model
        elif job.model_id is not None:
            if not run.owns("model", job.model_id):
                raise Refuse(404, policy.INVALID_SESSION)
            model = run.models.get(job.model_id)
        elif job.sampler is not None:
            if not run.owns("sampler", job.sampler):
                raise Refuse(404, policy.INVALID_SESSION)
            model = run.samplers.get(job.sampler)
        elif job.model_path is not None:
            if not run.owns("checkpoint", job.model_path):
                raise Refuse(404, policy.no_checkpoint(job.model_path))
            model = run.checkpoint_base(job.model_path)
        else:
            model = job.base_model
        if model not in self.models:
            raise Refuse(400, "Invalid request: the base model of this request is not known.")
        return model

    def settle_submission(self, r, status, headers, reply):
        if status in REFUSED:
            self.meter.release(r)
        elif status >= 300:
            self.meter.uncertain(r, f"status {status}")
        elif not self.meter.keep_reply(r, status, headers, reply):
            self.meter.uncertain(r, "no room to keep the reply")
        elif isinstance(request_id := (json_object(reply) or {}).get("request_id"), str):
            self.meter.attach(r, request_id)  # a poll of its future settles it
        else:
            self.settle_result(r, headers.get("Content-Type", ""), reply)

    def on_poll(self, request_id, status, headers, reply, swept=False):
        """Settle the reservation and complete the operation of a polled future."""
        if not isinstance(request_id, str):
            return
        r = self.meter.by_request.get(request_id)
        operation = self.run.pending.get(request_id)
        for item in (r, operation):
            if isinstance(item, dict):
                item["polled_at"] = time.monotonic()
            elif item is not None:
                item.polled_at = time.monotonic()
        if status >= 300:
            # A poll error says nothing about the work, except that the service has forgotten a
            # future that the gateway asked for itself.
            if swept and status in (404, 410):
                if r is not None:
                    self.meter.uncertain(r, f"poll status {status}")
                if self.run.pending.pop(request_id, None) is not None:
                    self.run.fail(operation)
            return
        content_type = headers.get("Content-Type", "")
        if r is not None and r.state in ("reserved", "uncertain"):
            self.settle_result(r, content_type, reply)
        result = json_object(reply) if operation and PROTOBUF not in content_type else None
        if result is not None and not pending(result):
            self.run.pending.pop(request_id, None)
            if not failed(result):
                self.run.complete(operation, result)
            else:
                self.run.fail(operation)

    def settle_result(self, r, content_type, reply):
        """Settle a reservation from the reply of its future, or from a direct result."""
        job = r.job
        if job is None:
            return self.meter.uncertain(r, "no request")
        result = None if PROTOBUF in content_type else json_object(reply)
        if result is not None and pending(result):
            return None
        if result is not None and failed(result):
            return self.meter.uncertain(r, f"failed ({result.get('category', 'unknown')})")
        inner = unwrap(result) if result is not None else None
        if job.op != "asample":  # the cost of the other operations is known before they run
            if not well_formed(job.op, content_type, reply, inner):
                return self.meter.uncertain(r, "malformed reply")
            return self.meter.commit(r, r.upper_usd, **self._positions(job))
        try:
            if PROTOBUF in content_type:
                sampled, hits = counting.sample_reply(reply, job.samples)
            elif inner is None:
                raise Unmeterable("unreadable sample reply")
            else:
                sampled, hits = counting.json_sample_reply(inner, job.samples)
        except Unmeterable as exc:
            log.warning("unreadable sample result for %s: %s", job.identity, exc)
            return self.meter.uncertain(r, "unreadable reply")
        usd, tokens = self.prices.sample(job, r.model, sampled, hits)
        if sampled > job.samples * r.detail.get("max_tokens", 0):
            log.warning("%s sampled %d tokens, above its bound", job.identity, sampled)
        return self.meter.commit(r, usd, **tokens, **self._positions(job))

    @staticmethod
    def _positions(job):
        n = max(job.samples, 1)
        tokens = {"train_tokens": job.train} if job.train else {}
        return {**tokens, "dmel_positions": job.dmel * n,
                "image_positions": sum(t for _, _, t in job.images) * n}  # fmt: skip


    async def _sweep_forever(self):
        while True:
            await asyncio.sleep(SWEEP_EVERY)
            try:
                await self.sweep()
            except Exception:
                log.exception("sweep failed")

    async def sweep(self):
        """Settle what nobody collects: a future that nobody polls, a reservation that lost its
        relay, and an operation whose result nobody asked for."""
        now = time.monotonic()
        polls = set()
        for r in list(self.meter.open.values()):
            age, quiet = now - r.opened_at, now - max(r.opened_at, r.polled_at)
            if r.request_id is None and age > ORPHAN_AFTER:
                self.meter.uncertain(r, "no future")
            elif r.request_id is not None and age > MAX_OPEN:
                self.meter.uncertain(r, "open too long")
            elif r.request_id is not None and quiet > SWEEP_AFTER:
                polls.add(r.request_id)
        for request_id, operation in list(self.run.pending.items()):
            last = max(operation["opened_at"], operation.get("polled_at", -math.inf))
            if now - last > LINEAGE_AFTER:
                polls.add(request_id)
        gate = asyncio.Semaphore(16)

        async def poll(request_id):
            body = json.dumps({"request_id": request_id, "allow_metadata_only": False})
            headers = {
                "X-API-Key": self.key,
                "Content-Type": "application/json",
                "Accept": PROTOBUF,
            }
            url = f"{self.upstream}{PREFIX}retrieve_future"
            try:
                async with gate, self.main.post(url, data=body, headers=headers) as reply:
                    payload = await reply.read()
                    self.on_poll(request_id, reply.status, reply.headers, payload, swept=True)
            except (aiohttp.ClientError, TimeoutError) as exc:
                log.warning("sweep poll of %s failed: %s", request_id, describe(exc))

        await asyncio.gather(*(poll(i) for i in polls))


def build(config, key, ledger, requests=None):
    gateway = Gateway(config, key, ledger, requests)
    app = web.Application(middlewares=[gateway.frame], client_max_size=MAX_BODY)
    app.on_startup.append(gateway.start)
    app.on_cleanup.append(gateway.stop)
    app.router.add_route("*", PREFIX + "{path:.*}", gateway.handle)
    app["gateway"] = gateway
    return app
