"""VM runner: job plan, saving, aggregation and LaTeX output, without training."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from federated.runtime import report_run_tag
from vm.jobs import build_jobs
from vm.settings import build_settings

COHORTS = {
    "r8_client_ids": [f"192.168.1.{i}" for i in (193, 30, 31, 32, 39, 36, 34, 180)],
    "kappa_levels": [
        {"index": 0, "kappa": 0.5113, "n_collapsed": 0, "collapsed_client_ids": [], "profiles": {}},
        {"index": 1, "kappa": 0.5634, "n_collapsed": 1, "collapsed_client_ids": ["192.168.1.193"], "profiles": {}},
        {"index": 2, "kappa": 1.0, "n_collapsed": 2, "collapsed_client_ids": ["192.168.1.193", "192.168.1.30"], "profiles": {}},
    ],
    "rb5_client_ids": [f"192.168.1.{i}" for i in (180, 193, 30, 31, 32)],
    "rb5_fogs": [
        {"fog_id": 0, "client_ids": ["192.168.1.180", "192.168.1.30", "192.168.1.32"]},
        {"fog_id": 1, "client_ids": ["192.168.1.193", "192.168.1.31"]},
    ],
}


class TestPlan(unittest.TestCase):
    def test_revision_plan_has_one_job_per_cell_and_seed(self) -> None:
        settings = build_settings("rev", "revision", {})
        with tempfile.TemporaryDirectory() as tmp:
            jobs = build_jobs(settings, Path(tmp) / "rev", COHORTS)
        by_group = {}
        for job in jobs:
            by_group[job.group] = by_group.get(job.group, 0) + 1
        self.assertEqual(
            by_group,
            {"central_nb": 15, "run_all": 30, "kappa": 30, "fedprox": 20, "fog": 5, "supervised": 30},
        )
        self.assertEqual(len({job.id for job in jobs}), len(jobs))

    def test_tags_never_contain_each_other(self) -> None:
        # Outputs are found by tag, so no tag may be a delimited part of another.
        settings = build_settings("rev", "revision", {})
        with tempfile.TemporaryDirectory() as tmp:
            jobs = build_jobs(settings, Path(tmp) / "rev", COHORTS)
        tags = [job.tag for job in jobs]
        for a in tags:
            for b in tags:
                if a != b:
                    self.assertNotIn(f"_{a}_", f"_{b}_")

    def test_commands_carry_budget_and_seed(self) -> None:
        settings = build_settings("t", "smoke", {"seeds": [3], "rounds": 2})
        with tempfile.TemporaryDirectory() as tmp:
            jobs = {job.id: job for job in build_jobs(settings, Path(tmp) / "t", COHORTS)}
        pa = jobs["ra-pa-s03"].argv
        self.assertIn("--seed", pa)
        self.assertEqual(pa[pa.index("--seed") + 1], "3")
        self.assertEqual(pa[pa.index("--rounds") + 1], "2")
        self.assertIn("--log-round-counts", pa)
        kappa = jobs["kap-l2-m23-s03"].argv
        self.assertEqual(kappa[kappa.index("--levels") + 1], "2")
        self.assertEqual(kappa[kappa.index("--arms") + 1], "cluster_and_within_fog_augmentation")

    def test_bad_campaign_name_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            build_settings("has space", "smoke", {})

    def test_report_run_tag(self) -> None:
        with mock.patch.dict(os.environ, {"FL_REPORT_TAG": "rev-kap-l0 plain/s00"}):
            self.assertEqual(report_run_tag(), "_rev-kap-l0-plain-s00")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FL_REPORT_TAG", None)
            self.assertEqual(report_run_tag(), "")


class TestSaveLocation(unittest.TestCase):
    def test_auto_prefers_the_vm_desktop_then_onedrive_bureau(self) -> None:
        from vm import sysinfo

        with tempfile.TemporaryDirectory() as tmp:
            vm_root = Path(tmp) / "vm-bureau"
            onedrive = Path(tmp) / "OneDrive - Cesi"
            (onedrive / "Bureau").mkdir(parents=True)
            with mock.patch.dict(os.environ, {"OneDriveCommercial": str(onedrive)}):
                with mock.patch.object(sysinfo, "VM_SAVE_ROOT", vm_root):
                    self.assertEqual(sysinfo.resolve_save_dir("auto"), onedrive / "Bureau" / sysinfo.SAVE_SUBDIR)
                    vm_root.mkdir()
                    self.assertEqual(sysinfo.resolve_save_dir("auto"), vm_root / sysinfo.SAVE_SUBDIR)
        self.assertIsNone(sysinfo.resolve_save_dir("none"))
        self.assertEqual(sysinfo.resolve_save_dir("/data/out"), Path("/data/out"))


class TestSaver(unittest.TestCase):
    def test_mirror_skips_transient_files_and_never_deletes(self) -> None:
        from vm.saver import mirror, restore

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            (src / "state").mkdir(parents=True)
            (src / "raw").mkdir()
            (src / "tex").mkdir()
            (src / "state" / "a.json").write_text("{}", encoding="utf-8")
            (src / ".lock").write_text("pid", encoding="utf-8")
            (src / "STOP").write_text("", encoding="utf-8")
            (src / "raw" / "x.json").write_text("{}", encoding="utf-8")
            (src / "tex" / "preview.aux").write_text("", encoding="utf-8")
            (src / "tex" / "tab.tex").write_text("x", encoding="utf-8")
            dst.mkdir()
            (dst / "old.txt").write_text("keep", encoding="utf-8")
            result = mirror(src, dst)
            self.assertEqual(result, {"copied": 2, "failed": 0})
            self.assertTrue((dst / "old.txt").exists())
            for skipped in (".lock", "STOP", "raw/x.json", "tex/preview.aux"):
                self.assertFalse((dst / skipped).exists(), skipped)
            self.assertEqual(mirror(src, dst)["copied"], 0)
            local = Path(tmp) / "local"
            self.assertEqual(restore(dst, local), 3)


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _summary(tp, tn, fp, fn):
    from vm.collect import metrics_from_counts

    out = metrics_from_counts(tp, tn, fp, fn)
    out.update({"macro_test_f1": 0.5, "weighted_test_f1": 0.6, "macro_test_accuracy": 0.7, "weighted_test_accuracy": 0.8})
    return out


class TestCollectAndLatex(unittest.TestCase):
    def test_partial_campaign_produces_includable_files(self) -> None:
        from vm.collect import collect
        from vm.latex import write_all

        settings = build_settings("t", "smoke", {"seeds": [0, 1]})
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "t"
            jobs = [job.to_dict() for job in build_jobs(settings, cdir, COHORTS)]
            _write(cdir / "campaign.json", {"settings": settings.to_dict(), "cohorts": COHORTS})
            states = {}
            for job in jobs:
                out = cdir / "outputs" / job["id"]
                if job["id"].startswith("ra-pa-"):
                    seed = job["seed"]
                    _write(
                        out / f"fedavg_drl_dqn_1_{job['tag']}_realistic_balanced_c8_mf300_seed{seed}.json",
                        {
                            "summary": _summary(10, 0 + seed, 5, 1),
                            "per_client": [{"client_id": "192.168.1.180", "tp": 0, "fn": 0, "tn": seed, "fp": 5}],
                            "selected_client_profiles": {"192.168.1.180": {"profile": "benign_only"}},
                            "true_negative_curve": [{"round_idx": 1, "tp": 9, "tn": seed, "fp": 5, "fn": 1}],
                        },
                    )
                    states[job["id"]] = {"status": "done"}
                elif job["id"].startswith("kap-l0-plain-"):
                    _write(
                        out / f"revision_kappa_schedule_{job['tag']}.json",
                        {"training": {"rows": [{"arm": "plain_fedavg", "level": 0, "seed": job["seed"], "kappa": 0.5113, "specificity": 0.0, "report_path": "x/training_loop_a.json"}]}},
                    )
                    _write(
                        out / "training_loop_a.json",
                        {
                            "final_global_test_summary": _summary(20, 0, 7, 2),
                            "round_logs": [
                                {"round_idx": 1, "pooled_test_counts": {"tp": 5, "tn": 1, "fp": 4, "fn": 0, "n_decisions": 10},
                                 "state_dependence_summary": {"single_class_mean": 0.0, "mixed_mean": 0.2}},
                                {"round_idx": 2, "pooled_test_counts": {"tp": 5, "tn": 0, "fp": 5, "fn": 0, "n_decisions": 10},
                                 "state_dependence_summary": {"single_class_mean": 0.0, "mixed_mean": 0.1}},
                            ],
                        },
                    )
                    states[job["id"]] = {"status": "done"}
            results = collect(cdir, jobs, states)
            self.assertEqual(results["progress"]["done"], 4)
            pa_spec = results["run_all"]["fedavg_drl"]["metrics"]["micro_test_specificity"]
            self.assertEqual(pa_spec["n"], 2)
            self.assertAlmostEqual(pa_spec["mean"], (0 / 5 + 1 / 6) / 2)
            self.assertEqual(len(results["kappa"]["r8_round_specificity"]), 2)
            written = {p.name for p in write_all(cdir, results)}
            for name in ("tab_fed_drl_rb5.tex", "tab_kappa_sweep.tex", "fig_roundwise_r8.tex", "results_macros.tex"):
                self.assertIn(name, written)
            macros = (cdir / "tex" / "results_macros.tex").read_text(encoding="utf-8")
            self.assertIn("RS@rb5.pa.spec.pm", macros)
            table = (cdir / "tex" / "tab_fed_drl_rb5.tex").read_text(encoding="utf-8")
            self.assertIn("\\begin{tabular}", table)
            self.assertIn("\\pm", table)


if __name__ == "__main__":
    unittest.main()
