"""
Contract between the simulator and KV transfer policies.

The simulator owns all resources (shared network link, CPU buffer, PCIe copy
engine, GPU pages, decode slots) and enforces capacity. A policy decides when
to start the CPU->GPU copy for the next queued request and never mutates
simulator state.

PCIe copy decision:
    simulator builds a ControllerState -> policy.decide(state) -> Decision
        StartCopy : simulator reserves GPU pages and starts the copy
                    (it may still refuse if capacity checks fail).
        RecheckAt : simulator calls decide() again at that time, or earlier
                    if one of the WakeReason events happens first.

Units everywhere: seconds, bytes, pages (page size is a config value).

The simulator also writes an event log (one row per EventType occurrence)
with columns EVENT_LOG_COLUMNS. Metrics are computed from that log only.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class WakeReason(Enum):
    """Why the simulator is calling the policy."""
    KV_ARRIVED = "kv_arrived"            # network transfer into CPU finished
    COPY_DONE = "copy_done"              # PCIe copy finished, engine is free
    PAGES_FREED = "pages_freed"          # a decode request completed
    DECODE_STEP_END = "decode_step_end"  # a decode iteration finished
    TIMER = "timer"                      # a RecheckAt time was reached


class KVLocation(Enum):
    """Where the next request's KV currently lives."""
    PREFILL_GPU = "prefill_gpu"  # direct push: not yet sent, no CPU staging
    CPU = "cpu"                  # staged policies: arriving in or held in CPU


@dataclass(frozen=True)
class ActiveRequest:
    """A request currently decoding on the decode GPU."""
    request_id: int
    generated_tokens: int
    pages_held: int
    # Ground truth from the trace. Only filled in for oracle runs;
    # None for every non-oracle policy so they cannot cheat.
    true_remaining_tokens: int | None = None


# ---------------------------------------------------------------------------
# PCIe copy decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QueuedRequest:
    """The next request waiting for a copy into GPU memory (FIFO head)."""
    request_id: int
    prompt_tokens: int
    kv_bytes: int              # total KV size for the prompt
    kv_bytes_in_cpu: int       # how much has landed in the CPU buffer so far
    pages_needed: int          # GPU pages the prompt KV will occupy
    est_copy_time: float       # estimated duration of the copy StartCopy
                               # would start: PCIe for staged, network for push
    kv_location: KVLocation = KVLocation.CPU

    def __post_init__(self):
        if not 0 <= self.kv_bytes_in_cpu <= self.kv_bytes:
            raise ValueError("kv_bytes_in_cpu must be in [0, kv_bytes]")

    @property
    def kv_ready(self) -> bool:
        return self.kv_bytes_in_cpu == self.kv_bytes


@dataclass(frozen=True)
class ControllerState:
    """Snapshot for the PCIe copy decision."""
    now: float
    reason: WakeReason
    next_request: QueuedRequest | None
    active: tuple[ActiveRequest, ...]
    free_slots: int            # open decode batch slots
    free_pages: int            # GPU pages not occupied and not held as headroom
    headroom_pages: int        # pages reserved so active requests can grow
    pcie_busy: bool
    # Absolute time the current decode iteration ends (None if GPU is idle).
    # Lets a forecaster account for a partially finished step.
    next_step_end: float | None
    # Simulator's decode step-time model: batch size -> seconds per iteration.
    step_time: Callable[[int], float]


@dataclass(frozen=True)
class StartCopy:
    """
    Staged policies: start the CPU->GPU PCIe copy.
    Direct push: start the network transfer into the GPU pages.
    """
    request_id: int


@dataclass(frozen=True)
class RecheckAt:
    time: float                # absolute simulation time, must be > now


Decision = StartCopy | RecheckAt


class CopyPolicy(ABC):
    """Base class for all KV transfer policies."""

    name: str = "base"

    @abstractmethod
    def decide(self, state: ControllerState) -> Decision:
        """PCIe decision. Called whenever the FIFO head may be copyable."""

    def reserve_at_prefill_start(self, pages_needed: int, free_pages: int) -> bool:
        """
        Hook for direct push only: return True to reserve destination GPU
        pages when prefill starts (KV then bypasses the CPU buffer).
        CPU-staged policies leave this as False.
        """
        return False


# ---------------------------------------------------------------------------
# Event log
# ---------------------------------------------------------------------------

class EventType(Enum):
    """Event names written to the simulator's event log."""
    ARRIVE = "arrive"
    PREFILL_START = "prefill_start"
    PREFILL_END = "prefill_end"
    NET_START = "net_start"
    NET_END = "net_end"
    PCIE_START = "pcie_start"
    PCIE_END = "pcie_end"
    DECODE_ADMIT = "decode_admit"
    FIRST_DECODE_TOKEN = "first_decode_token"
    COMPLETE = "complete"
    COPY_DEFERRED = "copy_deferred"      # decide() ran but no copy started
    PAGES_ALLOC = "pages_alloc"
    PAGES_FREE = "pages_free"


class DeferReason(Enum):
    """Why a copy did not start; logged in the 'detail' column of COPY_DEFERRED."""
    KV_NOT_READY = "kv_not_ready"
    NO_PAGES = "no_pages"
    NO_SLOT = "no_slot"
    PCIE_BUSY = "pcie_busy"
    POLICY_WAIT = "policy_wait"          # resources ok, policy chose RecheckAt


# t: sim time (s); bytes/pages: amount moved or allocated by this event
# (0 if not applicable); detail: DeferReason value for COPY_DEFERRED, else "";
# policy: policy name for the run.
EVENT_LOG_COLUMNS = ("t", "request_id", "event", "bytes", "pages", "detail", "policy")
