"""Unit tests for the spill state machine and recovery planner.

All scenarios are pure metadata simulations: no real queries, files, or
merges are executed.
"""

import unittest

from spill_recovery import (
    CleanupAction,
    CrashPoint,
    IllegalTransitionError,
    KeyRange,
    Manifest,
    RecoveryPlanner,
    RunFile,
    RunState,
    SpillRun,
    SpillStateMachine,
    reconstruct_state,
)

QUERY = "q1"
SORT_KEY = ("k",)


def make_file(path, lo, hi, rows=100, expected=1000, observed=1000):
    return RunFile(path=path, first_key=lo, last_key=hi, row_count=rows,
                   expected_bytes=expected, observed_bytes=observed)


def make_run(run_id, attempt=1, files=None, query=QUERY):
    return SpillRun(run_id=run_id, query_id=query, attempt=attempt,
                    sort_key=SORT_KEY, files=files or [])


class StateMachineTest(unittest.TestCase):
    def test_happy_path_to_merged(self):
        sm = SpillStateMachine("r1")
        sm.transition(RunState.SPILLED)
        sm.transition(RunState.COMMITTED)
        sm.transition(RunState.MERGING)
        sm.transition(RunState.MERGED)
        self.assertEqual(sm.state, RunState.MERGED)
        self.assertEqual(len(sm.history), 5)

    def test_merge_crash_rolls_back_to_committed(self):
        sm = SpillStateMachine("r1")
        sm.transition(RunState.SPILLED)
        sm.transition(RunState.COMMITTED)
        sm.transition(RunState.MERGING)
        sm.transition(RunState.COMMITTED)  # rollback after interrupted merge
        self.assertEqual(sm.state, RunState.COMMITTED)

    def test_orphan_on_crash_before_manifest(self):
        sm = SpillStateMachine("r1")
        sm.transition(RunState.SPILLED)
        sm.transition(RunState.ORPHANED)
        self.assertEqual(sm.state, RunState.ORPHANED)

    def test_illegal_transition_rejected(self):
        sm = SpillStateMachine("r1")
        with self.assertRaises(IllegalTransitionError):
            sm.transition(RunState.MERGED)  # cannot jump from SPILLING
        sm.transition(RunState.SPILLED)
        with self.assertRaises(IllegalTransitionError):
            sm.transition(RunState.MERGING)  # must commit first

    def test_terminal_states_are_stuck(self):
        sm = SpillStateMachine("r1")
        sm.transition(RunState.ORPHANED)
        with self.assertRaises(IllegalTransitionError):
            sm.transition(RunState.COMMITTED)


class ManifestLostTest(unittest.TestCase):
    """Runs spilled and files exist, but the manifest was never committed."""

    def test_all_runs_recomputed_and_orphans_cleaned(self):
        runs = [
            make_run("r1", files=[make_file("/spill/r1.f0", 0, 49)]),
            make_run("r2", files=[make_file("/spill/r2.f0", 50, 99)]),
        ]
        manifest = Manifest(query_id=QUERY)  # lost: nothing committed
        plan = RecoveryPlanner().plan(
            QUERY, runs, manifest,
            CrashPoint.AFTER_SPILL_BEFORE_MANIFEST)

        self.assertEqual(plan.mergeable_runs, [])
        # Adjacent inclusive ranges are not coalesced (keys are generic and
        # adjacency is not defined for arbitrary types).
        self.assertEqual(plan.recompute_ranges,
                         [KeyRange(0, 49), KeyRange(50, 99)])
        self.assertEqual(
            {c.path for c in plan.cleanup_actions},
            {"/spill/r1.f0", "/spill/r2.f0"})
        self.assertEqual(
            {r.kind for r in plan.duplicate_risks},
            {"uncommitted_attempt_files"})

    def test_reconstruct_state_marks_orphaned(self):
        run = make_run("r1", files=[make_file("/spill/r1.f0", 0, 49)])
        manifest = Manifest(query_id=QUERY)
        self.assertEqual(reconstruct_state(run, manifest), RunState.ORPHANED)


class PartialFilesTest(unittest.TestCase):
    """Committed runs where some files are missing or tail-truncated."""

    def test_truncated_tail_invalidates_whole_run(self):
        good = make_run("r1", files=[make_file("/spill/r1.f0", 0, 49)])
        bad = make_run("r2", files=[
            make_file("/spill/r2.f0", 50, 74),
            make_file("/spill/r2.f1", 75, 99, expected=1000, observed=640),
        ])
        manifest = Manifest(query_id=QUERY, committed_attempt=1,
                            committed_run_ids=["r1", "r2"])
        plan = RecoveryPlanner().plan(
            QUERY, [good, bad], manifest, CrashPoint.DURING_SPILL)

        self.assertEqual(plan.mergeable_runs, ["r1"])
        self.assertEqual(plan.recompute_ranges, [KeyRange(50, 99)])
        # Only the corrupt run's surviving files are cleaned up.
        self.assertEqual({c.path for c in plan.cleanup_actions},
                         {"/spill/r2.f0", "/spill/r2.f1"})
        self.assertEqual(plan.duplicate_risks, [])

    def test_missing_file_invalidates_run(self):
        run = make_run("r1", files=[
            make_file("/spill/r1.f0", 0, 49),
            make_file("/spill/r1.f1", 50, 99, observed=None),
        ])
        manifest = Manifest(query_id=QUERY, committed_attempt=1,
                            committed_run_ids=["r1"])
        plan = RecoveryPlanner().plan(
            QUERY, [run], manifest, CrashPoint.DURING_SPILL)

        self.assertEqual(plan.mergeable_runs, [])
        self.assertEqual(plan.recompute_ranges, [KeyRange(0, 99)])
        # Missing file cannot be deleted; only the surviving one is listed.
        self.assertEqual([c.path for c in plan.cleanup_actions],
                         ["/spill/r1.f0"])
        self.assertEqual(reconstruct_state(run, manifest), RunState.CORRUPT)


class DuplicateAttemptTest(unittest.TestCase):
    """A failed attempt left files behind; a later attempt committed."""

    def test_failed_attempt_files_are_duplicate_risk(self):
        old = make_run("r1-attempt1", attempt=1,
                       files=[make_file("/spill/a1.f0", 0, 99)])
        new = make_run("r1-attempt2", attempt=2,
                       files=[make_file("/spill/a2.f0", 0, 99)])
        manifest = Manifest(query_id=QUERY, committed_attempt=2,
                            committed_run_ids=["r1-attempt2"])
        plan = RecoveryPlanner().plan(
            QUERY, [old, new], manifest,
            CrashPoint.AFTER_SPILL_BEFORE_MANIFEST)

        self.assertEqual(plan.mergeable_runs, ["r1-attempt2"])
        # The orphan attempt's range is fully covered by the healthy
        # committed run, so recomputing it would duplicate rows: skip it.
        self.assertEqual(plan.recompute_ranges, [])
        risk = [r for r in plan.duplicate_risks
                if r.kind == "uncommitted_attempt_files"]
        self.assertEqual(len(risk), 1)
        self.assertEqual(risk[0].run_ids, ("r1-attempt1",))
        self.assertEqual([c.path for c in plan.cleanup_actions],
                         ["/spill/a1.f0"])

    def test_uncovered_orphan_range_is_recomputed(self):
        orphan = make_run("r1-attempt1", attempt=1,
                          files=[make_file("/spill/a1.f0", 0, 99)])
        committed = make_run("r2-attempt2", attempt=2,
                             files=[make_file("/spill/a2.f0", 0, 49)])
        manifest = Manifest(query_id=QUERY, committed_attempt=2,
                            committed_run_ids=["r2-attempt2"])
        plan = RecoveryPlanner().plan(
            QUERY, [orphan, committed], manifest,
            CrashPoint.AFTER_SPILL_BEFORE_MANIFEST)

        self.assertEqual(plan.mergeable_runs, ["r2-attempt2"])
        # Only the uncovered tail of the orphan range is recomputed.
        self.assertEqual(plan.recompute_ranges, [KeyRange(49, 99)])


class DuplicateMergeTest(unittest.TestCase):
    """Merge-phase crashes: interrupted merge and committed merge outputs."""

    def test_interrupted_merge_rolls_back_to_inputs(self):
        r1 = make_run("r1", files=[make_file("/spill/r1.f0", 0, 49)])
        r2 = make_run("r2", files=[make_file("/spill/r2.f0", 50, 99)])
        partial = make_run("m1", files=[make_file("/spill/m1.f0", 0, 99,
                                                  rows=80, expected=2000,
                                                  observed=800)])
        manifest = Manifest(
            query_id=QUERY, committed_attempt=1,
            committed_run_ids=["r1", "r2"],
            pending_merges={"m1": ["r1", "r2"]})
        plan = RecoveryPlanner().plan(
            QUERY, [r1, r2, partial], manifest, CrashPoint.DURING_MERGE)

        # Inputs remain mergeable; partial output is deleted, never merged.
        self.assertEqual(plan.mergeable_runs, ["r1", "r2"])
        self.assertEqual(plan.recompute_ranges, [])
        self.assertEqual([c.path for c in plan.cleanup_actions],
                         ["/spill/m1.f0"])
        self.assertEqual({r.kind for r in plan.duplicate_risks},
                         {"interrupted_merge_output"})
        self.assertTrue(any("rolled back" in n for n in plan.notes))

    def test_committed_merge_output_makes_inputs_obsolete(self):
        r1 = make_run("r1", files=[make_file("/spill/r1.f0", 0, 49)])
        r2 = make_run("r2", files=[make_file("/spill/r2.f0", 50, 99)])
        out = make_run("m1", files=[make_file("/spill/m1.f0", 0, 99,
                                              rows=200, expected=2000,
                                              observed=2000)])
        # Crash after merge commit, before input cleanup; r1/r2 are still
        # listed as committed in the manifest (stale entries).
        manifest = Manifest(
            query_id=QUERY, committed_attempt=1,
            committed_run_ids=["r1", "r2", "m1"],
            merge_outputs={"m1": ["r1", "r2"]})
        plan = RecoveryPlanner().plan(
            QUERY, [r1, r2, out], manifest,
            CrashPoint.AFTER_MERGE_BEFORE_MANIFEST)

        # Only the merge output is mergeable; feeding r1/r2 as well would
        # merge their rows twice.
        self.assertEqual(plan.mergeable_runs, ["m1"])
        self.assertEqual(plan.recompute_ranges, [])
        self.assertEqual({c.path for c in plan.cleanup_actions},
                         {"/spill/r1.f0", "/spill/r2.f0"})
        self.assertEqual(
            {r.kind for r in plan.duplicate_risks},
            {"merged_input_still_committed"})
        self.assertEqual(reconstruct_state(r1, manifest), RunState.MERGED)


class EmptyRunTest(unittest.TestCase):
    def test_empty_run_excluded_without_recompute(self):
        empty = make_run("r0", files=[make_file("/spill/r0.f0", 0, 0,
                                                rows=0, expected=0,
                                                observed=0)])
        full = make_run("r1", files=[make_file("/spill/r1.f0", 1, 99)])
        manifest = Manifest(query_id=QUERY, committed_attempt=1,
                            committed_run_ids=["r0", "r1"])
        plan = RecoveryPlanner().plan(
            QUERY, [empty, full], manifest, CrashPoint.NONE)

        self.assertEqual(plan.mergeable_runs, ["r1"])
        self.assertEqual(plan.recompute_ranges, [])
        self.assertEqual([c.path for c in plan.cleanup_actions],
                         ["/spill/r0.f0"])
        self.assertEqual(reconstruct_state(empty, manifest), RunState.EMPTY)

    def test_uncommitted_empty_run_needs_no_recompute(self):
        empty = make_run("r0", files=[make_file("/spill/r0.f0", 0, 0,
                                                rows=0, expected=0,
                                                observed=0)])
        manifest = Manifest(query_id=QUERY)
        plan = RecoveryPlanner().plan(
            QUERY, [empty], manifest, CrashPoint.DURING_SPILL)
        self.assertEqual(plan.recompute_ranges, [])
        self.assertEqual([c.path for c in plan.cleanup_actions],
                         ["/spill/r0.f0"])


class RecomputeRangeCoalesceTest(unittest.TestCase):
    def test_overlapping_ranges_are_merged(self):
        runs = [
            make_run("r1", files=[make_file("/spill/r1.f0", 0, 60,
                                            observed=None)]),
            make_run("r2", files=[make_file("/spill/r2.f0", 40, 99,
                                            observed=None)]),
        ]
        manifest = Manifest(query_id=QUERY, committed_attempt=1,
                            committed_run_ids=["r1", "r2"])
        plan = RecoveryPlanner().plan(
            QUERY, runs, manifest, CrashPoint.DURING_SPILL)
        self.assertEqual(plan.recompute_ranges, [KeyRange(0, 99)])

    def test_disjoint_ranges_stay_separate(self):
        runs = [
            make_run("r1", files=[make_file("/spill/r1.f0", 0, 10,
                                            observed=None)]),
            make_run("r2", files=[make_file("/spill/r2.f0", 50, 60,
                                            observed=None)]),
        ]
        manifest = Manifest(query_id=QUERY, committed_attempt=1,
                            committed_run_ids=["r1", "r2"])
        plan = RecoveryPlanner().plan(
            QUERY, runs, manifest, CrashPoint.DURING_SPILL)
        self.assertEqual(plan.recompute_ranges,
                         [KeyRange(0, 10), KeyRange(50, 60)])


class ForeignQueryTest(unittest.TestCase):
    def test_runs_of_other_queries_are_ignored(self):
        other = make_run("rx", query="q2",
                         files=[make_file("/spill/rx.f0", 0, 9)])
        manifest = Manifest(query_id=QUERY)
        plan = RecoveryPlanner().plan(
            QUERY, [other], manifest, CrashPoint.NONE)
        self.assertEqual(plan.mergeable_runs, [])
        self.assertEqual(plan.cleanup_actions, [])
        self.assertEqual(plan.duplicate_risks, [])


if __name__ == "__main__":
    unittest.main()
