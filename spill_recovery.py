"""External-sort spill state machine and crash recovery planner.

This module is a *planner only*: it never executes queries, never reads or
writes real run files, and never performs merges.  It consumes an observed
snapshot (run metadata, file observations, manifest contents, crash point)
and computes a deterministic recovery plan: which runs are safe to merge,
which key ranges must be recomputed, where duplicate-row risk exists, and
which files should be cleaned up.

Python 3.8.2 compatible.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Spill run state machine
# ---------------------------------------------------------------------------

class RunState(Enum):
    """Lifecycle states of a single spill run."""
    SPILLING = "spilling"            # run is being written
    SPILLED = "spilled"              # files fully written, manifest not committed
    COMMITTED = "committed"          # recorded in the manifest (durable)
    MERGING = "merging"              # run is an input of an in-flight merge
    MERGED = "merged"                # run was consumed by a committed merge
    ORPHANED = "orphaned"            # files exist but manifest never committed
    CORRUPT = "corrupt"              # validation failed (missing / truncated)
    EMPTY = "empty"                  # committed run containing zero rows


# Legal transitions: state -> set of reachable states.
_TRANSITIONS = {
    RunState.SPILLING: {RunState.SPILLED, RunState.ORPHANED, RunState.CORRUPT},
    RunState.SPILLED: {RunState.COMMITTED, RunState.ORPHANED, RunState.CORRUPT},
    RunState.COMMITTED: {RunState.MERGING, RunState.EMPTY, RunState.CORRUPT},
    RunState.MERGING: {RunState.MERGED, RunState.COMMITTED},  # commit or rollback
    RunState.MERGED: set(),
    RunState.ORPHANED: set(),
    RunState.CORRUPT: set(),
    RunState.EMPTY: set(),
}


class IllegalTransitionError(ValueError):
    """Raised when the state machine is driven through an illegal transition."""


class SpillStateMachine:
    """Tracks the lifecycle of one spill run.

    The machine is intentionally small and strict: recovery decisions depend
    on transitions being explicit so that an unexpected state is a bug, not
    silent data corruption.
    """

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.state = RunState.SPILLING
        self.history = [RunState.SPILLING]  # type: List[RunState]

    def transition(self, target: RunState) -> RunState:
        if target not in _TRANSITIONS[self.state]:
            raise IllegalTransitionError(
                "run %s: illegal transition %s -> %s"
                % (self.run_id, self.state.value, target.value)
            )
        self.state = target
        self.history.append(target)
        return self.state

    def can(self, target: RunState) -> bool:
        return target in _TRANSITIONS[self.state]


# ---------------------------------------------------------------------------
# Observed inputs
# ---------------------------------------------------------------------------

class CrashPoint(Enum):
    """Where the merge-phase node crashed."""
    NONE = "none"
    DURING_SPILL = "during_spill"
    AFTER_SPILL_BEFORE_MANIFEST = "after_spill_before_manifest"
    DURING_MERGE = "during_merge"
    AFTER_MERGE_BEFORE_MANIFEST = "after_merge_before_manifest"


@dataclass
class RunFile:
    """One file belonging to a spill run, as observed during recovery.

    ``expected_bytes`` comes from the writer's bookkeeping metadata;
    ``observed_bytes`` is what is actually on disk after the crash.  A file
    whose observed size is smaller than expected has a truncated tail.
    """
    path: str
    first_key: Any
    last_key: Any
    row_count: int
    expected_bytes: int
    observed_bytes: Optional[int]  # None means the file is missing entirely

    @property
    def missing(self) -> bool:
        return self.observed_bytes is None

    @property
    def tail_corrupt(self) -> bool:
        return (self.observed_bytes is not None
                and self.observed_bytes < self.expected_bytes)


@dataclass
class SpillRun:
    """A spill run: a sorted run of rows for one (query, attempt)."""
    run_id: str
    query_id: str
    attempt: int
    sort_key: Tuple[str, ...]
    files: List[RunFile] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return sum(f.row_count for f in self.files)

    @property
    def is_empty(self) -> bool:
        return self.row_count == 0

    @property
    def key_range(self) -> Optional[Tuple[Any, Any]]:
        if not self.files:
            return None
        lo = min(f.first_key for f in self.files)
        hi = max(f.last_key for f in self.files)
        return (lo, hi)

    def validate(self) -> List[str]:
        """Return a list of corruption reasons (empty list means healthy)."""
        problems = []
        for f in self.files:
            if f.missing:
                problems.append("missing file: %s" % f.path)
            elif f.tail_corrupt:
                problems.append(
                    "truncated tail: %s (%s/%s bytes)"
                    % (f.path, f.observed_bytes, f.expected_bytes)
                )
        return problems


@dataclass
class Manifest:
    """The durable manifest as recovered (possibly empty if lost)."""
    query_id: str
    committed_attempt: Optional[int] = None
    committed_run_ids: List[str] = field(default_factory=list)
    # merge output run_id -> input run_ids, for merges committed durably
    merge_outputs: Dict[str, List[str]] = field(default_factory=dict)
    # merge output run_id -> input run_ids, for merges started but never
    # committed (recorded in a write-ahead merge journal)
    pending_merges: Dict[str, List[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Recovery plan outputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KeyRange:
    """Inclusive key range that must be recomputed.

    Boundary handling is conservative: subtraction may retain a boundary
    key that is already covered (never the reverse), and the executor is
    expected to dedupe boundary rows against committed runs.
    """
    start: Any
    end: Any

    def overlaps(self, other: "KeyRange") -> bool:
        return self.start <= other.end and other.start <= self.end

    def merge(self, other: "KeyRange") -> "KeyRange":
        return KeyRange(min(self.start, other.start), max(self.end, other.end))


@dataclass(frozen=True)
class DuplicateRisk:
    """A situation where rows could be merged twice."""
    kind: str
    run_ids: Tuple[str, ...]
    detail: str
    mitigation: str


@dataclass(frozen=True)
class CleanupAction:
    """A deterministic cleanup step; execution is left to the caller."""
    action: str  # e.g. "delete_file"
    path: str
    reason: str


@dataclass
class RecoveryPlan:
    query_id: str
    mergeable_runs: List[str] = field(default_factory=list)
    recompute_ranges: List[KeyRange] = field(default_factory=list)
    duplicate_risks: List[DuplicateRisk] = field(default_factory=list)
    cleanup_actions: List[CleanupAction] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Recovery planner
# ---------------------------------------------------------------------------

class RecoveryPlanner:
    """Computes a recovery plan from an observed post-crash snapshot.

    The planner is conservative by design:

    * Only manifest-committed runs are mergeable.  Uncommitted run files are
      never adopted, because their row content may overlap a future recompute
      of the same key range (the classic "merged twice" bug).
    * Any corruption (missing file, truncated tail) invalidates the whole
      run; its key range is scheduled for recompute.
    * Empty runs are dropped from the merge set without recompute.
    * Runs already consumed by a committed merge are obsolete; keeping them
      in the merge set would double-count their rows.
    * An orphan run's key range is recomputed only when no healthy committed
      run already covers it; recomputing a covered range would itself
      duplicate rows.
    """

    def plan(self,
             query_id: str,
             runs: Sequence[SpillRun],
             manifest: Manifest,
             crash_point: CrashPoint) -> RecoveryPlan:
        plan = RecoveryPlan(query_id=query_id)
        committed_ids = set(manifest.committed_run_ids)

        # Runs consumed by a committed merge: their rows live in the output.
        merged_inputs = set()  # type: set
        for inputs in manifest.merge_outputs.values():
            merged_inputs.update(inputs)
        pending_outputs = set(manifest.pending_merges)

        recompute = []  # type: List[KeyRange]
        orphan_ranges = []  # type: List[KeyRange]
        healthy_ranges = []  # type: List[KeyRange]

        for run in runs:
            if run.query_id != query_id:
                continue

            if run.run_id in pending_outputs:
                # Partial output of an interrupted merge: never valid input.
                plan.cleanup_actions.extend(self._delete_run_files(
                    run, "partial output of interrupted merge"))
                plan.duplicate_risks.append(DuplicateRisk(
                    kind="interrupted_merge_output",
                    run_ids=(run.run_id,),
                    detail=("merge output %s was never committed; its rows "
                            "are still represented by the merge inputs"
                            % run.run_id),
                    mitigation="delete partial output; merge inputs only"))
                continue

            if run.run_id in merged_inputs:
                # Rows already live in a committed merge output.
                plan.cleanup_actions.extend(self._delete_run_files(
                    run, "consumed by committed merge"))
                if run.run_id in committed_ids:
                    plan.duplicate_risks.append(DuplicateRisk(
                        kind="merged_input_still_committed",
                        run_ids=(run.run_id,),
                        detail=("run %s is committed but its rows are already "
                                "inside a committed merge output"
                                % run.run_id),
                        mitigation="exclude from merge set; delete files"))
                continue

            if run.run_id not in committed_ids:
                # Uncommitted files: possible leftover of a failed attempt.
                plan.cleanup_actions.extend(self._delete_run_files(
                    run, "uncommitted run (attempt %d); manifest never "
                         "recorded it" % run.attempt))
                plan.duplicate_risks.append(DuplicateRisk(
                    kind="uncommitted_attempt_files",
                    run_ids=(run.run_id,),
                    detail=("run %s (attempt %d) exists on disk but is not in "
                            "the manifest; its key range will be recomputed "
                     "and merging these files too would duplicate rows"
                             % (run.run_id, run.attempt)),
                    mitigation="delete orphan files before recomputing"))
                if run.key_range is not None and not run.is_empty:
                    # Defer: only recompute if no healthy run covers this.
                    orphan_ranges.append(KeyRange(*run.key_range))
                continue

            # Committed run: validate files.
            problems = run.validate()
            if problems:
                plan.cleanup_actions.extend(self._delete_run_files(
                    run, "corrupt committed run: %s" % "; ".join(problems)))
                plan.notes.append(
                    "run %s corrupt (%s); scheduling recompute"
                    % (run.run_id, "; ".join(problems)))
                if run.key_range is not None:
                    recompute.append(KeyRange(*run.key_range))
                continue

            if run.is_empty:
                plan.cleanup_actions.extend(self._delete_run_files(
                    run, "empty run carries no rows"))
                plan.notes.append(
                    "run %s is empty; excluded from merge, no recompute"
                    % run.run_id)
                continue

            plan.mergeable_runs.append(run.run_id)
            if run.key_range is not None:
                healthy_ranges.append(KeyRange(*run.key_range))

        # Orphan ranges not covered by any healthy committed run must be
        # recomputed; covered ranges are already represented in the merge set.
        covered = self._coalesce(healthy_ranges)
        for r in orphan_ranges:
            recompute.extend(self._subtract(r, covered))

        # Interrupted merge: inputs stay mergeable, note the rollback.
        for output_id, inputs in manifest.pending_merges.items():
            still_mergeable = [i for i in inputs if i in plan.mergeable_runs]
            plan.notes.append(
                "merge into %s was interrupted; rolled back, inputs %s remain "
                "mergeable" % (output_id, sorted(still_mergeable)))

        plan.mergeable_runs.sort()
        plan.recompute_ranges = self._coalesce(recompute)
        plan.cleanup_actions.sort(key=lambda c: (c.path, c.action))
        return plan

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _delete_run_files(run: SpillRun, reason: str) -> List[CleanupAction]:
        return [CleanupAction(action="delete_file", path=f.path,
                              reason=reason)
                for f in run.files if not f.missing]

    @staticmethod
    def _coalesce(ranges: Sequence[KeyRange]) -> List[KeyRange]:
        ordered = sorted(ranges, key=lambda r: (r.start, r.end))
        merged = []  # type: List[KeyRange]
        for r in ordered:
            if merged and merged[-1].overlaps(r):
                merged[-1] = merged[-1].merge(r)
            else:
                merged.append(r)
        return merged

    @staticmethod
    def _subtract(target: KeyRange,
                  cover: Sequence[KeyRange]) -> List[KeyRange]:
        """Return the parts of ``target`` not covered by ``cover``."""
        pieces = [target]
        for c in cover:
            next_pieces = []  # type: List[KeyRange]
            for p in pieces:
                if not p.overlaps(c):
                    next_pieces.append(p)
                    continue
                if p.start < c.start:
                    next_pieces.append(
                        KeyRange(p.start, min(p.end, c.start)))
                if p.end > c.end:
                    next_pieces.append(
                        KeyRange(max(p.start, c.end), p.end))
            pieces = next_pieces
        return pieces


def reconstruct_state(run: SpillRun, manifest: Manifest) -> RunState:
    """Drive a SpillStateMachine to the state implied by the snapshot.

    Useful for auditing and for tests that assert the planner's implicit
    classification matches the explicit state machine.
    """
    sm = SpillStateMachine(run.run_id)
    sm.transition(RunState.SPILLED)
    if run.run_id not in set(manifest.committed_run_ids):
        sm.transition(RunState.ORPHANED)
        return sm.state
    sm.transition(RunState.COMMITTED)
    if run.validate():
        sm.transition(RunState.CORRUPT)
        return sm.state
    if run.is_empty:
        sm.transition(RunState.EMPTY)
        return sm.state
    for inputs in manifest.merge_outputs.values():
        if run.run_id in inputs:
            sm.transition(RunState.MERGING)
            sm.transition(RunState.MERGED)
            return sm.state
    return sm.state
