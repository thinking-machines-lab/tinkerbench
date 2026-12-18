"""The USD budget of one run.

Before the relay, a compute request reserves its largest possible cost. The budget has three
parts: committed (measured cost), uncertain (the largest cost of a request whose result is not
known) and reserved (requests in flight). A request is admitted only if its largest cost fits in
the rest.

A retry has the identity of the first request. The first successful reply is kept and replayed to
a retry, so a retry never runs or reserves twice. An error reply is not kept: a retry of a request
that the service refused reaches the service again, and so does a retry of an uncertain request
without a kept reply (a lost connection or an error status at the submission).
"""

import asyncio
import math
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

MAX_ENTRIES = 100_000
MAX_REPLY_BYTES = 64 * 1024 * 1024
TOKENS = (
    "train_tokens", "prefill_tokens", "cached_tokens", "sampled_tokens", "dmel_positions",
    "image_positions",
)  # fmt: skip


class BudgetExceeded(Exception):
    pass


class Conflict(Exception):
    """The identity of an earlier request, with other content."""


class Full(Exception):
    """No room for one more request, because all kept requests are still open."""


@dataclass(eq=False)
class Reservation:
    identity: tuple
    digest: str
    upper_usd: float
    model: str | None
    detail: dict
    state: str = "reserved"  # reserved, committed, uncertain or released
    usd: float = 0.0
    request_id: str | None = None
    reply: tuple | None = None  # (status, headers, body) of the successful submission
    job: object = None  # the measured request, to settle its result
    done: asyncio.Event = field(default_factory=asyncio.Event)
    opened_at: float = field(default_factory=time.monotonic)
    # The last poll of its future, by anyone. Not 0 for "never": the monotonic clock can start
    # near 0, for example in a new machine.
    polled_at: float = -math.inf


class Meter:
    def __init__(self, budget_usd, ledger=None):
        self.budget_usd = budget_usd
        self.committed_usd = 0.0
        self.uncertain_usd = 0.0
        self.entries: dict[tuple, Reservation] = {}
        self.open: dict[tuple, Reservation] = {}
        self.settled: OrderedDict[tuple, None] = OrderedDict()  # the oldest settlement first
        self.by_request: dict[str, Reservation] = {}
        self.reply_bytes = 0
        self.evicted = 0
        self.tokens = Counter()
        self.ledger = ledger

    @property
    def reserved_usd(self):
        return math.fsum(r.upper_usd for r in self.open.values())

    @property
    def available_usd(self):
        used = math.fsum((self.committed_usd, self.uncertain_usd, self.reserved_usd))
        return self.budget_usd - used

    def snapshot(self):
        return {
            "budget_usd": round(self.budget_usd, 6),
            "spend_usd": round(self.committed_usd, 6),
            "uncertain_usd": round(self.uncertain_usd, 6),
            "reserved_usd": round(self.reserved_usd, 6),
            "available_usd": round(max(0.0, self.available_usd), 6),
            "open_requests": len(self.open),
            "evicted_requests": self.evicted,
            **{kind: self.tokens[kind] for kind in TOKENS},
        }

    # ---- admission ----

    def admit(self, identity, digest, upper_usd, model, detail):
        """Returns (reservation, action). The action is "relay" for a new or reopened request,
        "replay" if the first reply is kept, and "wait" if the first copy is still in flight."""
        found = self.entries.get(identity)
        if found is not None:
            if found.digest != digest:
                raise Conflict()
            if found.reply is not None:
                return found, "replay"
            if found.state == "reserved":
                return found, "wait"
            self._reopen(found)  # uncertain: a retry gives the result a second chance
            return found, "relay"
        if len(self.entries) >= MAX_ENTRIES and not self._evict(slots=1):
            raise Full()
        if upper_usd > max(0.0, self.available_usd) + 1e-12:
            raise BudgetExceeded()
        reservation = Reservation(identity, digest, upper_usd, model, detail)
        self.entries[identity] = reservation
        self.open[identity] = reservation
        return reservation, "relay"

    def _reopen(self, r):
        self.uncertain_usd -= r.usd
        self._write(r, "reopened", -r.usd)
        if r.request_id and self.by_request.get(r.request_id) is r:
            del self.by_request[r.request_id]
        r.state, r.usd, r.request_id = "reserved", 0.0, None
        r.done, r.opened_at = asyncio.Event(), time.monotonic()
        self.settled.pop(r.identity, None)
        self.open[r.identity] = r

    async def wait(self, r, timeout):
        """The reply of the first copy of a request, or None."""
        try:
            await asyncio.wait_for(r.done.wait(), timeout)
        except TimeoutError:
            return None
        return r.reply

    # ---- the reply of a submission ----

    def keep_reply(self, r, status, headers, body):
        """Keep a successful reply for a retry. Returns False if no room is free."""
        excess = self.reply_bytes + len(body) - MAX_REPLY_BYTES
        if excess > 0 and not self._evict(reply_bytes=excess):
            return False
        r.reply = (status, headers, body)
        self.reply_bytes += len(body)
        r.done.set()
        return True

    def attach(self, r, request_id):
        r.request_id = request_id
        self.by_request[request_id] = r

    # ---- settlement ----

    def commit(self, r, usd, **tokens):
        """The measured cost. An uncertain request can still get its measured cost."""
        if r.state not in ("reserved", "uncertain"):
            return
        if r.state == "uncertain":
            self.uncertain_usd -= r.usd
            self._write(r, "reopened", -r.usd)
        r.state, r.usd = "committed", usd
        self.committed_usd += usd
        self.tokens.update(tokens)
        self._close(r, settled=True)
        self._write(r, "committed", usd, **tokens)

    def uncertain(self, r, reason):
        """Charge the largest cost: the service can have done the work, or part of it."""
        if r.state != "reserved":
            return
        r.state, r.usd = "uncertain", r.upper_usd
        self.uncertain_usd += r.upper_usd
        self._close(r, settled=True)
        self._write(r, "uncertain", r.upper_usd, reason=reason)

    def release(self, r):
        """Forget a request that the service did not run, so that a retry reaches it again."""
        if r.state != "reserved":
            return
        r.state = "released"
        self._close(r)
        self._forget(r)

    def _close(self, r, settled=False):
        self.open.pop(r.identity, None)
        if settled and self.entries.get(r.identity) is r:
            self.settled.pop(r.identity, None)
            self.settled[r.identity] = None
        r.done.set()

    def _forget(self, r):
        if self.entries.get(r.identity) is r:
            del self.entries[r.identity]
            self.settled.pop(r.identity, None)
        if r.request_id and self.by_request.get(r.request_id) is r:
            del self.by_request[r.request_id]
        if r.reply is not None:
            self.reply_bytes -= len(r.reply[2])
            r.reply = None

    def _evict(self, slots=0, reply_bytes=0):
        """Forget the requests that were settled first. A retry of one of them runs and is
        charged again, which can charge too much but never too little."""
        victims, freed_slots, freed_bytes = [], 0, 0
        for identity in self.settled:
            if freed_slots >= slots and freed_bytes >= reply_bytes:
                break
            r = self.entries[identity]
            victims.append(r)
            freed_slots += 1
            freed_bytes += len(r.reply[2]) if r.reply else 0
        for r in victims:
            self._forget(r)
        self.evicted += len(victims)
        return freed_slots >= slots and freed_bytes >= reply_bytes

    def _write(self, r, state, usd, **fields):
        if self.ledger:
            if r.request_id:  # joins the spend to the lines of the request log
                fields["request_id"] = r.request_id
            self.ledger.write("spend", state=state, usd=round(usd, 8), model=r.model,
                              **r.detail, **fields)  # fmt: skip
