"""v6.0 controller for one finite lane. No environment imports."""

from dataclasses import dataclass, field

from l1 import Config, DRAW_BITS, In, Out, RAMP, decode, require
from l2a import Wealth, monitor, threshold
from l2b import Graph, Law, Row, bit, orientation
from l3 import Plan, Shadow, plan, search


@dataclass(frozen=True)
class Pending:
    out: Out
    plan: Plan
    message: int
    prediction: int
    selected: bool


@dataclass
class Controller:
    """Released records and live graphs only. No read of the recovery prefix."""

    cfg: Config
    live: Graph = field(default_factory=Graph)
    active: bool = False
    watch: Wealth = field(default_factory=Wealth)
    shadow: Shadow | None = None
    dormant: tuple[Law, ...] = ()
    ramp: int = 0
    history: list = field(default_factory=list)
    age: int = 0
    settled: int = 0

    def prepare(self):
        block = self.age // self.cfg.epoch
        quiet = block % (self.cfg.probe_blocks + 1) == self.cfg.probe_blocks
        return plan(self.live.forecast(), self.shadow, self.ramp, self.active, quiet)

    def remember(self):
        if not self.cfg.recall:
            return
        other = tuple(law for law in self.dormant if law != self.live.law)
        self.dormant = (self.live.law, *other[:1])

    def settle(self, pending, word):
        """Consume the precommitted branch, then update local state and search."""
        cfg = self.cfg
        old = pending.plan
        tick = pending.out.trial
        require(tick == self.settled + 1, "settlement order")
        u = pending.out.action
        y = bit(word)
        report = dict(
            tick=tick,
            mode=old.mode,
            action=u,
            message=pending.message,
            hit=int(pending.message == y),
            missing=int(y is None),
            active=int(old.active),
            selected=int(pending.selected),
            forecast=pending.prediction,
            events=[],
            work=0,
        )
        events = report["events"]
        shift = ""
        if old.active:
            # During handoff, watch the incumbent on the same issued command.
            hit = None if y is None else (u ^ orientation(old.incumbent)) == y
            shift = monitor(
                self.watch,
                hit,
                cfg.word_bits,
                threshold(1 + (tick - 1) // cfg.epoch, cfg.geometric_risk),
            )
        if self.shadow and not self.ramp:
            require(
                old.candidate is not None and old.mode in ("PROBE", "ACT"),
                "unauthorized shadow observation",
            )
            self.shadow.audit.observe(
                cfg.word_bits, u, old.incumbent[u], old.candidate[u], orientation(old.candidate), y
            )
        if word is None and (old.active or self.ramp):
            shift = "missing"
        self.settled = tick
        if shift:
            # Only the old law survives the binding change. No transfer of authority.
            if self.active:
                self.remember()
            self.live, self.active = Graph(), False
            self.shadow, self.ramp = None, 0
            self.age = 0
            self.history.clear()
            events.append("withdraw:" + shift)

        self.history.append(Row(word, u, pending.out.mask, pending.prediction))
        limit = 2 * cfg.epoch + cfg.delay + 1
        if len(self.history) > limit:
            self.history.pop(0)
        self.live.observe(word)
        self.age += 1
        if self.shadow:
            self.shadow.graph.observe(word)
            if self.ramp:
                if self.ramp == RAMP:
                    # Expose a single writer and release its predecessor atomically.
                    if self.active:
                        self.remember()
                    self.live, self.active = self.shadow.graph, True
                    self.shadow, self.ramp = None, 0
                    # Keep the epoch's wealth. A change of writer earns no new risk.
                    events.append("active")
                else:
                    self.ramp += 1
            elif self.shadow.audit.n == cfg.epoch:
                test = self.shadow.audit
                failed = test.verdict(cfg.epoch)
                report.update(
                    net_ticks=test.net,
                    prediction_wealth=test.prediction.lo,
                    threshold=test.threshold,
                )
                if failed:
                    events.append("reject:" + ",".join(failed))
                    self.shadow = None
                else:
                    self.ramp = 1
                    events.append("handoff")
        if tick % cfg.epoch == 0:
            # Each block has its own risk allocation. Never top up a live test.
            self.watch = Wealth()
            block = tick // cfg.epoch
            if self.shadow is None and tick + cfg.epoch + RAMP <= cfg.steps:
                offer, work = search(cfg, self.history, self.live.law, self.dormant)
                report["work"] = work
                if offer:
                    self.shadow = Shadow.start(offer, self.history, block + 1, cfg.geometric_risk)
                    events.append("rebind" if offer.reuse else "shadow")
        report["nodes"] = self.live.size
        report["edges"] = self.live.law.spec.taps
        return report


@dataclass
class Lane:
    """Physical state = fixed configuration, private tape, raw prefix, live state.

    The tape is supplied by the caller. The deterministic fixtures are replay aids.
    Every branch has a preallocated logical slot. Python object sizes are separate.
    """

    cfg: Config
    tape: int = field(repr=False)
    model: Controller = field(init=False)
    pending: Pending | None = field(init=False, default=None)
    _prefix: int = field(init=False, repr=False, default=0)
    _clock: int = field(init=False, default=0)

    def __post_init__(self):
        require(
            type(self.tape) is int and 0 <= self.tape < 1 << (DRAW_BITS * self.cfg.steps),
            "invalid tape width",
        )
        self.model = Controller(self.cfg)
        self._issue(0)

    @property
    def out(self):
        return self.pending.out if self.pending else None

    def _issue(self, mask):
        sealed = self.model.prepare()
        require(
            isinstance(sealed, Plan) and all(0 < n < 16 for pair in sealed.options() for n in pair),
            "invalid forecast",
        )
        # Handoff probabilities are exact multiples of 1/4. Both laws are already frozen.
        draw = (self.tape >> (DRAW_BITS * self._clock)) & 7
        message = draw & 1
        selected = (draw >> 1) < sealed.fraction
        pair = sealed.candidate if selected else sealed.incumbent
        direction = orientation(pair) if sealed.active or selected else 0
        action = 0 if sealed.mode == "SLEEP" else message ^ direction
        out = Out(self._clock + 1, mask, action)
        self.pending = Pending(out, sealed, message, pair[action], selected)

    def tick(self, reply):
        """One raw input, one settlement, at most one new output."""
        require(self.pending is not None, "lane closed")
        word = decode(self.cfg, self.pending.out, reply)
        # Validation precedes all writes. Clean action and dump returns are implicit.
        self._prefix |= reply.raw << (self._clock * self.cfg.width)
        report = self.model.settle(self.pending, word)
        self._clock += 1
        self.pending = None
        if self._clock < self.cfg.steps:
            self._issue(word if word is not None else 0)
        return report

    def inverse(self):
        """Recover the preceding lane and incoming packet by deterministic replay."""
        require(self._clock > 0, "no preceding step")
        previous = Lane(self.cfg, self.tape)
        mask = (1 << self.cfg.width) - 1
        for t in range(self._clock):
            packet = In(t + 1, (self._prefix >> (self.cfg.width * t)) & mask)
            if t + 1 < self._clock:
                previous.tick(packet)
        return previous, packet
