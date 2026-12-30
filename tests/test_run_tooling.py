"""The run tooling in data_campaign/scripts/run: spec lines, markers, claims, dispatcher, size gate, prune, fetch."""
import os
import shutil
import subprocess
import sys
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[1] / "data_campaign" / "scripts" / "run"
sys.path.insert(0, str(RUN))
import fetch_tools  # noqa: E402
import prune  # noqa: E402
import prune_watch  # noqa: E402
import runlib  # noqa: E402
import sizes  # noqa: E402
import valq  # noqa: E402


@pytest.fixture
def R(tmp_path, monkeypatch):
    review = tmp_path / "review"
    review.mkdir()
    monkeypatch.setenv("CNSP_REVIEW", str(review))
    monkeypatch.delenv("CNSP_TMP_USED_GB", raising=False)
    return review


def entry(line, review):
    return runlib.parse_spec_line(line, review)


# --- spec lines ---------------------------------------------------------------------------------------------------

def test_spec_defaults_and_comments(R):
    assert entry("# x|y", R) is None and entry("   ", R) is None
    e = entry("a2024||--reference average --n-jobs 2", R)
    assert e.download == R / "a2024/run2/download" and e.std == R / "a2024/run2/standardised"
    assert e.fetch == "" and not e.ns_types
    (job,) = e.jobs(R)
    assert job.out == R / "a2024/run2/validation" and job.args == ("--reference", "average", "--n-jobs", "2")


def test_spec_placeholders_and_options(R):
    e = entry("b|x|--picks eeg|{here}/fetch_woody.sh {dataset} 123 -- {download}|std={review}/b/s; validate_only=1", R)
    assert e.fetch == f"{runlib.HERE}/fetch_woody.sh b 123 -- {R}/b/run2/download"
    assert e.std == R / "b/s" and e.validate_only
    e = entry("c||x||std_args=--layout continuous --adaptor-opt sfreq=1000", R)  # '=' inside the value is kept
    assert e.std_args == "--layout continuous --adaptor-opt sfreq=1000"


def test_spec_montages_one_job_each(R):
    e = entry("holtze2021||--reference average|x|ns_types=eeg,around-ear-eeg; args.around-ear-eeg=--tiers low", R)
    scalp, ear = e.jobs(R)
    assert scalp.out.name == "validation" and scalp.args[-2:] == ("--ns-type", "eeg")
    assert ear.out.name == "validation_around-ear-eeg"
    assert ear.args == ("--reference", "average", "--ns-type", "around-ear-eeg", "--tiers", "low")


@pytest.mark.parametrize("line", ["a|x|y|z|w|extra", "bad name||", "a||||ns_types=eeg; args.ear=--x", "a||||colour=red",
                                  "a||||ns_types"])
def test_spec_errors(R, line):
    with pytest.raises(ValueError):
        entry(line, R)


def test_shared_download_group(R):
    es = [entry(f"{d}|{R}/shared/dl|", R) for d in ("n", "r", "av")] + [entry("other||", R), entry("v|x||x|validate_only=1", R)]
    groups = runlib.groups_by_download(es)
    assert [e.dataset for e in groups[R / "shared/dl"]] == ["n", "r", "av"]
    assert all(e.dataset != "v" for g in groups.values() for e in g)


# --- markers and states -------------------------------------------------------------------------------------------

def test_output_directory_is_not_a_completion_marker(R, monkeypatch):
    import dl_export

    row = {"source": "stdq", "dataset": "a"}
    monkeypatch.setattr(dl_export, "REVIEW", R)
    monkeypatch.setattr(dl_export, "RUN", runlib.RUN)
    (job,) = entry("a||", R).jobs(R)
    job.std.mkdir(parents=True)
    # On a case-sensitive test disk, simulate the directory also resolving via the old spelling.
    (job.run / "STANDARDISED").mkdir(exist_ok=True)
    assert runlib.job_state(job) == "waiting" and not dl_export.std_ready(row)
    (job.run / "STANDARDISED.ok").touch()
    assert runlib.job_state(job) == "ready" and dl_export.std_ready(row)


def test_legacy_completion_file_is_still_recognised(R):
    (job,) = entry("a||", R).jobs(R)
    job.run.mkdir(parents=True)
    (job.run / "STANDARDISED").touch()
    assert runlib.job_state(job) == "ready"


def test_dataset_and_job_state(R):
    (job,) = entry("a||", R).jobs(R)
    run = job.run
    assert runlib.dataset_state(run) == "pending" and runlib.job_state(job) == "waiting"
    run.mkdir(parents=True)
    (run / "STANDARDISED.ok").touch()
    assert runlib.job_state(job) == "ready"
    (run / "FAILED_fetch.txt").write_text("x")
    assert runlib.dataset_state(run) == "failed_fetch" and runlib.job_state(job) == "blocked"
    (run / "FAILED_fetch.txt").unlink()
    job.out.mkdir()
    (job.out / "FAILED_validate.txt").write_text("x")
    assert runlib.job_state(job) == "failed" and runlib.job_state(job, retry_failed=True) == "ready"
    (job.out / "validation.json").write_text("{}")
    assert runlib.job_state(job) == "done"


def test_dep_state_shared_fetch(R):
    es = [entry(f"n|{R}/dl|x|fetchcmd", R), entry(f"r|{R}/dl|x", R), entry("z||", R)]
    assert runlib.dep_state(es, es[0], R) == "ready" and runlib.dep_state(es, es[2], R) == "ready"
    assert runlib.dep_state(es, es[1], R) == "wait"
    run = runlib.run_dir(R, "n")
    run.mkdir(parents=True)
    (run / "FETCHED").touch()
    assert runlib.dep_state(es, es[1], R) == "ready"
    (run / "FETCHED").unlink()
    (run / "FAILED_fetch.txt").write_text("boom")
    assert runlib.dep_state(es, es[1], R) == "failed"


# --- claims -------------------------------------------------------------------------------------------------------

def test_claim_live_stale_release(tmp_path):
    c = tmp_path / "x" / "CLAIMED"
    assert runlib.claim(c)  # this process
    assert not runlib.claim(c) and runlib.claim_holder(c)["pid"] == os.getpid()
    runlib.release(c)
    assert runlib.claim_holder(c) is None
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    assert runlib.claim(c, pid=dead.pid)  # claimed for a process that is gone ...
    assert runlib.claim_holder(c) is None and runlib.claim(c)  # ... is stale and can be taken over
    assert not runlib.claim(c)


def test_linux_claim_and_memory_units(tmp_path, monkeypatch):
    # Preserve start ticks in existing Linux claims, including a process name containing ')'.
    proc = tmp_path / "proc"
    (proc / "42").mkdir(parents=True)
    (proc / "42/stat").write_text("42 (x)y) R " + "0 " * 18 + "9876 0\n")
    (proc / "meminfo").write_text("MemTotal:  8388608 kB\nMemAvailable:  3145728 kB\n")
    monkeypatch.setattr(runlib, "sys", Namespace(platform="linux"))
    monkeypatch.setattr(runlib, "Path", lambda name: tmp_path / name.lstrip("/"))
    assert runlib.pid_start(42) == "9876"
    assert runlib.pid_start(43) is None
    assert runlib.mem_available_gb() == 3


def test_claim_checks_start_time_after_pid_reuse(tmp_path, monkeypatch):
    path = tmp_path / "CLAIMED"
    monkeypatch.setattr(runlib, "pid_start", lambda pid: "first")
    assert runlib.claim(path)
    monkeypatch.setattr(runlib, "pid_start", lambda pid: "second")
    assert runlib.claim(path)
    assert runlib.claim_holder(path)["start"] == "second"


def test_claim_other_host_counts_as_live(tmp_path):
    c = tmp_path / "CLAIMED"
    c.write_text('{"pid": 1, "start": "1", "host": "some-other-host"}')
    assert runlib.claim_holder(c) and not runlib.claim(c)


def test_claim_retarget(tmp_path):
    c = tmp_path / "CLAIMED"
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert runlib.claim(c)
        runlib.retarget(c, sleeper.pid)
        assert runlib.claim_holder(c)["pid"] == sleeper.pid
    finally:
        sleeper.kill()
        sleeper.wait()
    assert runlib.claim_holder(c) is None


# --- dispatcher ---------------------------------------------------------------------------------------------------

class FakeProc:
    def __init__(self, rc=0):
        self.returncode, self.polls = rc, 0

    def poll(self):
        self.polls += 1
        return self.returncode if self.polls > 1 else None


def test_dispatch_takes_whichever_is_ready(R):
    """First in spec order is still fetching, second's fetch failed, third is ready: the third starts, no deadlock."""
    jobs = [j for line in ("a||", "b||", "c||") for j in entry(line, R).jobs(R)]
    for d in "abc":
        runlib.run_dir(R, d).mkdir(parents=True)
    (runlib.run_dir(R, "b") / "FAILED_fetch.txt").write_text("x")
    (runlib.run_dir(R, "c") / "STANDARDISED.ok").touch()
    started, naps = [], []

    def launcher(job):
        started.append(job.dataset)
        job.out.mkdir(parents=True, exist_ok=True)
        (job.out / "validation.json").write_text("{}")
        (job.out / "run2.log").write_text("")
        return FakeProc()

    def sleep(_):
        naps.append(1)
        if len(naps) == 3:  # 'a' becomes standardised while the dispatcher runs
            (runlib.run_dir(R, "a") / "STANDARDISED.ok").touch()

    args = Namespace(max_val=4, min_gb=0, settle=0, poll=0, retry_failed=False)
    valq.dispatch(jobs, [], args, sleep=sleep, launcher=launcher, load=lambda: (0, 99))
    assert started == ["c", "a"]


def test_dispatch_respects_slots_and_failure_marker(R):
    jobs = [j for line in ("a||", "b||") for j in entry(line, R).jobs(R)]
    for d in "ab":
        run = runlib.run_dir(R, d)
        run.mkdir(parents=True)
        (run / "STANDARDISED.ok").touch()
    loads = iter([(4, 99), (4, 99), (0, 1), (0, 99), (0, 99), (0, 99), (0, 99)])  # full slots, no memory, then free
    started = []

    def launcher(job):
        started.append(job.dataset)
        job.out.mkdir(parents=True, exist_ok=True)
        (job.out / "run2.log").write_text("boom\n")
        return FakeProc(rc=1 if job.dataset == "a" else 0)  # a fails without validation.json

    args = Namespace(max_val=4, min_gb=12, settle=0, poll=0, retry_failed=False)
    valq.dispatch(jobs, [], args, sleep=lambda _: None, launcher=launcher, load=lambda: next(loads))
    assert started == ["a", "b"]
    assert "boom" in (R / "a/run2/validation/FAILED_validate.txt").read_text()


def test_dispatch_claimed_elsewhere_is_skipped(R):
    (job,) = entry("a||", R).jobs(R)
    job.out.mkdir(parents=True)
    runlib.claim(job.out / "CLAIMED")  # held by this (live) process, e.g. another dispatcher
    assert valq.next_ready([job])[2] == [(job, "claimed")]


# --- size gate ----------------------------------------------------------------------------------------------------

def test_sizes_sum_override_and_gate(R):
    run = runlib.run_dir(R, "a")
    run.mkdir(parents=True)
    (run / "big.bin").write_bytes(b"0" * (3 * 1024 * 1024))
    assert sizes.record(R, "a") == pytest.approx(3 / 1024, abs=0.003)
    (R / "GATE_BASELINE_GB").write_text("100\n")
    gb, src = sizes.used_gb(R)
    assert 100 <= gb < 100.1 and "baseline" in src
    (R / "GATE_OVERRIDE_GB").write_text("5\n")
    assert sizes.used_gb(R)[0] == 5
    assert sizes.main(["gate", "--limit", "10"]) == 0 and sizes.main(["gate", "--limit", "1"]) == 1


def test_size_measurement_failure_keeps_previous_record(R, monkeypatch):
    run = runlib.run_dir(R, "a")
    run.mkdir(parents=True)
    sizes.size_file(run).write_text("5.00 0\n")

    def fail(cmd):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "check_output", fail)
    with pytest.raises(subprocess.CalledProcessError):
        sizes.record(R, "a")
    assert sizes.used_gb(R)[0] == 5


def test_sizes_env_override_wins(R, monkeypatch):
    (R / "GATE_OVERRIDE_GB").write_text("5")
    monkeypatch.setenv("CNSP_TMP_USED_GB", "7000")
    assert sizes.used_gb(R) == (7000.0, "override")


# --- prune --------------------------------------------------------------------------------------------------------

def make_raw(root, subjects=6, archives=("data.zip",)):
    root.mkdir(parents=True)
    for a in archives:
        (root / a).write_bytes(b"zip")
    for i in range(1, subjects + 1):
        (root / f"sub-{i:02d}").mkdir()
        (root / f"sub-{i:02d}" / "eeg.bin").write_bytes(b"x" * 100)
    (root / "stimuli").mkdir()
    (root / "stimuli" / "a.wav").write_bytes(b"w")


def test_prune_generic_keeps_three_and_metadata(R):
    raw = R / "d/run2/download"
    make_raw(raw)
    victims, keep = prune.plan(raw)
    assert keep == ["sub-01", "sub-02", "sub-03"]
    assert {v.name for v in victims} == {"data.zip", "sub-04", "sub-05", "sub-06"}
    prune.prune(raw, go=True, review=R, out=lambda _: None)
    assert sorted(p.name for p in raw.iterdir()) == ["stimuli", "sub-01", "sub-02", "sub-03"]


def test_prune_rule_and_missing_keep(R):
    raw = R / "d/run2/download"
    make_raw(raw)
    assert [v.name for v in prune.plan(raw, (".", r"^sub-\d+$", ["sub-02"]))[0]][1:] == \
        ["sub-01", "sub-03", "sub-04", "sub-05", "sub-06"]
    with pytest.raises(FileNotFoundError):
        prune.plan(raw, (".", r"^sub-\d+$", ["sub-99"]))


def test_prune_refuses_outside_review(R, tmp_path):
    raw = tmp_path / "user_copy"
    make_raw(raw)
    with pytest.raises(SystemExit, match="not under"):
        prune.prune(raw, go=True, review=R, out=lambda _: None)
    assert (raw / "sub-06").exists()


def test_prune_watch_shared_download_waits_for_all(R):
    dl = R / "n/run2/download"
    make_raw(dl, archives=())
    es = [entry(f"{d}|{dl}|--picks eeg", R) for d in ("n", "r", "av")]
    groups = runlib.groups_by_download(es)
    args = Namespace(min_gb=0, dry_run=False)
    said = []
    for d in ("n", "r", "av"):
        runlib.run_dir(R, d).mkdir(parents=True, exist_ok=True)
        (runlib.run_dir(R, d) / "STANDARDISED.ok").touch()

    def validate(d):
        out = runlib.run_dir(R, d) / "validation"
        out.mkdir(exist_ok=True)
        (out / "validation.json").write_text("{}")

    validate("n")
    validate("r")
    assert prune_watch.sweep(groups, R, args, set(), said.append) == 1 and (dl / "sub-06").exists()  # av missing
    validate("av")
    assert prune_watch.sweep(groups, R, args, set(), said.append) == 0
    assert not (dl / "sub-06").exists() and (dl / "sub-01").exists()
    assert all((runlib.run_dir(R, d) / "PRUNED").exists() for d in ("n", "r", "av"))


def test_prune_watch_keeps_raw_when_a_member_failed(R):
    dl = R / "n/run2/download"
    make_raw(dl, archives=())
    es = [entry(f"{d}|{dl}|x", R) for d in ("n", "r")]
    (R / "n/run2/validation").mkdir()
    for d in ("n", "r"):
        runlib.run_dir(R, d).mkdir(parents=True, exist_ok=True)
    (runlib.run_dir(R, "n") / "STANDARDISED.ok").touch()
    (R / "n/run2/validation/validation.json").write_text("{}")
    (runlib.run_dir(R, "r") / "FAILED_standardise.txt").write_text("x")
    said = []
    assert prune_watch.sweep(runlib.groups_by_download(es), R, Namespace(min_gb=0, dry_run=False), set(), said.append) == 0
    assert (dl / "sub-06").exists() and "not pruned" in said[0]


def test_prune_watch_counts_marker_only_members(R):
    dl = R / "n/run2/download"
    make_raw(dl, archives=())
    es = [entry(f"n|{dl}|x", R)]
    (R / "n/run2/validation").mkdir()
    (R / "n/run2/validation/validation.json").write_text("{}")
    (runlib.run_dir(R, "n") / "STANDARDISED.ok").touch()
    (R / "other/run2").mkdir(parents=True)
    (R / "other/run2/DOWNLOAD_DIR").write_text(str(dl))  # not in the given specs, same download, not validated
    assert prune_watch.group_state(R, dl, es) == "waiting"


# --- fetch --------------------------------------------------------------------------------------------------------

def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)


def test_extract_dir_per_zip_skip_and_marker(tmp_path):
    make_zip(tmp_path / "a.zip", {"x/1.txt": "1", "__MACOSX/x/._1.txt": "m", "._2": "m"})
    make_zip(tmp_path / "skip.zip", {"s.txt": "s"})
    fetch_tools.extract_dir(tmp_path, skip={"skip.zip"}, per_zip=True)
    assert (tmp_path / "a/x/1.txt").read_text() == "1"
    assert not (tmp_path / "a/__MACOSX").exists() and not (tmp_path / "a/._2").exists()
    assert not (tmp_path / "skip").exists() and (tmp_path / "a.zip").exists()  # archives kept
    assert fetch_tools.extract_dir(tmp_path, skip={"skip.zip"}, per_zip=True) == []  # marker: nothing redone


def test_extract_dir_recursive_nested(tmp_path):
    make_zip(tmp_path / "inner.zip", {"d.txt": "deep"})
    make_zip(tmp_path / "outer.zip", {"inner.zip": (tmp_path / "inner.zip").read_bytes()})
    (tmp_path / "inner.zip").unlink()
    fetch_tools.extract_dir(tmp_path, recursive=True)
    assert (tmp_path / "d.txt").read_text() == "deep"


def test_usercopy_never_writes_into_the_user_folder(tmp_path):
    src, out = tmp_path / "user", tmp_path / "tmp" / "dl"
    src.mkdir()
    make_zip(src / "p1.zip", {"deep/dir/s1.set": "1", "deep/dir/._s1.set": "m"})
    (src / "notes.txt").write_text("hello")
    before = sorted(p.name for p in src.rglob("*"))
    fetch_tools.usercopy(src, out, flatten=True)
    assert sorted(p.name for p in src.rglob("*")) == before  # unchanged: nothing extracted next to the archives
    assert (out / "s1.set").read_text() == "1" and (out / "notes.txt").read_text() == "hello"
    assert not (out / "._s1.set").exists()
    fetch_tools.usercopy(src, out, flatten=True)  # resumable
    with pytest.raises(SystemExit, match="inside the user copy"):
        fetch_tools.usercopy(src, src / "sub", flatten=False)


# --- shell queue, on a fake tree (stubs: no data, no downloads) ---------------------------------------------------

@pytest.fixture
def fake(R, tmp_path):
    repo = tmp_path / "repo"
    pkg = repo / "nt_datasets" / "standardise"
    pkg.mkdir(parents=True)
    (repo / "nt_datasets/__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "format_dataset.py").write_text(
        "import sys, pathlib\nd, src, out = sys.argv[1:4]\nif 'crash' in d: sys.exit(3)\n"
        "pathlib.Path(out).mkdir(parents=True, exist_ok=True)\n(pathlib.Path(out) / 'ok').write_text(d)\n"
        "(pathlib.Path(out) / 'args').write_text(repr(sys.argv[4:]))\n")
    counts = tmp_path / "counts.sh"
    counts.write_text('#!/bin/bash\nif [[ $1 == short* ]]; then echo "$1: -> SHORTFALL"; else echo "$1: -> OK"; fi\n')
    counts.chmod(0o755)
    env = dict(os.environ, CNSP_REPO=str(repo), CNSP_REVIEW=str(R), CNSP_PY=sys.executable,
               CNSP_CHECK_COUNTS=str(counts), LIMIT_GB="100")
    return env


def run_stdq(spec_text, env, tmp_path, name="spec.txt"):
    spec = tmp_path / name
    spec.write_text(spec_text)
    return subprocess.run(["bash", str(RUN / "stdq.sh"), str(spec)], env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_stdq_legacy_file_skips_completed_run(fake, R, tmp_path):
    run = runlib.run_dir(R, "old")
    run.mkdir(parents=True)
    (run / "STANDARDISED").touch()
    res = run_stdq("old||x\n", fake, tmp_path)
    assert res.returncode == 0 and "old already standardised" in res.stdout
    assert not (run / "DOWNLOAD_DIR").exists()


def test_stdq_claim_error_stops_queue(fake, R, tmp_path):
    run = runlib.run_dir(R, "broken")
    (run / "CLAIMED").mkdir(parents=True)  # a directory cannot be replaced as a stale claim
    res = run_stdq("broken||x\nnext||x\n", fake, tmp_path)
    assert res.returncode != 0 and "claim failed" in res.stderr
    assert not (R / "next").exists()


@pytest.mark.parametrize("fetch", ["", "true"])
def test_stdq_measurement_error_stops_queue_and_releases_claim(fake, R, tmp_path, fetch):
    du = tmp_path / "du"
    du.write_text("#!/bin/sh\nexit 1\n")
    du.chmod(0o755)
    env = dict(fake, PATH=f"{tmp_path}:{fake['PATH']}")
    res = run_stdq(f"first||x|{fetch}\nnext||x\n", env, tmp_path)
    assert res.returncode != 0 and "size measurement failed" in res.stderr
    assert not (runlib.run_dir(R, "first") / "CLAIMED").exists()
    assert not (R / "next").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_stdq_markers_and_shared_download(fake, R, tmp_path):
    spec = (f"good||x|echo fetched >> {R}/fetch_seen\n"
            "crash||x\n"
            "short||x\n"
            f"badfetch||x|echo nope; exit 1\n"
            f"sharedb|{R}/badfetch/run2/download|x\n"
            "# commented||x\n")
    res = run_stdq(spec, fake, tmp_path)
    assert res.returncode == 0, res.stderr
    run = lambda d: R / d / "run2"  # noqa: E731
    assert (run("good") / "STANDARDISED.ok").is_file() and (run("good") / "FETCHED").exists()
    assert "fetched" in (R / "fetch_seen").read_text() and (run("good") / "standardised/ok").exists()
    assert (run("crash") / "FAILED_standardise.txt").exists() and not (run("crash") / "STANDARDISED.ok").is_file()
    assert "SHORTFALL" in (run("short") / "FAILED_standardise.txt").read_text()
    assert "nope" in (run("badfetch") / "FAILED_fetch.txt").read_text()  # terminal fetch marker with the log tail
    assert (run("sharedb") / "FAILED_fetch.txt").exists()  # inherits the shared download's failure
    assert not (R / "commented").exists()
    assert not list(R.glob("*/run2/CLAIMED"))  # every claim released
    assert (run("good") / "DOWNLOAD_DIR").read_text().strip() == str(run("good") / "download")
    # rerun: finished datasets are skipped, the failed ones retried (their markers cleared first)
    res2 = run_stdq(spec, fake, tmp_path)
    assert "good already standardised" in res2.stdout and (R / "fetch_seen").read_text().count("fetched") == 1


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_stdq_passes_std_args(fake, R, tmp_path):
    res = run_stdq("plain||x\ncont||x||std_args=--layout continuous\n", fake, tmp_path)
    assert res.returncode == 0, res.stderr
    assert (R / "plain/run2/standardised/args").read_text() == "[]"
    assert (R / "cont/run2/standardised/args").read_text() == "['--layout', 'continuous']"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_stdq_skips_claimed_dataset(fake, R, tmp_path):
    runlib.claim(R / "busy/run2/CLAIMED")  # another live queue (this test process)
    res = run_stdq("busy||x\nfree||x\n", fake, tmp_path)
    assert "busy claimed by another queue" in res.stdout
    assert not (R / "busy/run2/STANDARDISED.ok").is_file() and (R / "free/run2/STANDARDISED.ok").is_file()


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_stdq_stop_file(fake, R, tmp_path):
    (R / "STOP_QUEUES").touch()
    res = run_stdq("a||x\n", fake, tmp_path)
    assert "STOP_QUEUES present" in res.stdout and not (R / "a/run2/STANDARDISED.ok").is_file()


@pytest.fixture
def fake_validator(fake, tmp_path):
    pkg = tmp_path / "vrepo" / "nt_datasets" / "validate"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(
        "import sys, json\nargs = sys.argv[1:]\nout = args[args.index('--json') + 1]\n"
        "if args[0] == 'crash': sys.exit(5)\njson.dump({'argv': args}, open(out, 'w'))\n")
    return dict(fake, CNSP_VALIDATOR_REPO=str(tmp_path / "vrepo"))


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_valq_end_to_end_montages_and_failures(fake_validator, R, tmp_path):
    spec = tmp_path / "spec.txt"
    spec.write_text("late||--n-jobs 1\nholtze||--reference average|x|ns_types=eeg,around-ear-eeg\n"
                    "nofetch||--x\ncrash||--x\n")
    for d in ("holtze", "crash"):
        (R / d / "run2").mkdir(parents=True)
        (R / d / "run2/STANDARDISED.ok").touch()
    (R / "nofetch/run2").mkdir(parents=True)
    (R / "nofetch/run2/FAILED_fetch.txt").write_text("x")  # blocks nothing
    (R / "late/run2").mkdir(parents=True)
    (R / "late/run2/STANDARDISED.ok").touch()  # ready last in time, first in the spec: all start anyway
    res = subprocess.run([sys.executable, "-I", str(RUN / "valq.py"), str(spec), "--poll", "1", "--settle", "0",
                          "--min-gb", "0"], env=fake_validator, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr
    import json
    scalp = json.loads((R / "holtze/run2/validation/validation.json").read_text())["argv"]
    ear = json.loads((R / "holtze/run2/validation_around-ear-eeg/validation.json").read_text())["argv"]
    assert scalp[-2:] == ["--ns-type", "eeg"] and ear[-2:] == ["--ns-type", "around-ear-eeg"]
    assert (R / "late/run2/validation/validation.json").exists()
    assert (R / "crash/run2/validation/FAILED_validate.txt").exists()
    assert not (R / "nofetch/run2/validation").exists() and "dispatcher done" in res.stdout
    assert not list(R.glob("*/run2/validation*/CLAIMED"))


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_fetch_woody_with_stub_rsync(fake, R, tmp_path):
    """rsync stubbed to copy a local 'record'; md5 checked; archives extracted per zip, skip list honoured."""
    rec = tmp_path / "woody" / "ds" / "123"
    rec.mkdir(parents=True)
    make_zip(rec / "one.zip", {"f.txt": "1"})
    make_zip(rec / "skipme.zip", {"g.txt": "2"})
    subprocess.run("md5sum *.zip > MD5SUMS", shell=True, cwd=rec, check=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "rsync").write_text('#!/bin/bash\nsrc=${@: -2:1}; dst=${@: -1}; cp -r "${src#*:}"/. "$dst"/\n')
    (bin_ / "rsync").chmod(0o755)
    env = dict(fake, CNSP_REPO=str(RUN.parents[2]), PATH=f"{bin_}:{os.environ['PATH']}", CNSP_WOODY_HOST="h", CNSP_WOODY_ROOT=str(tmp_path / "woody"),
               PER_ZIP="1")
    res = subprocess.run(["bash", str(RUN / "fetch_woody.sh"), "ds", "123", "skipme.zip"], env=env,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    out = R / "ds/run2/download"
    assert (out / "one/f.txt").read_text() == "1" and not (out / "skipme").exists()
    (rec / "MD5SUMS").write_text("0" * 32 + "  one.zip\n")  # corrupt checksum list: the fetch fails
    bad = subprocess.run(["bash", str(RUN / "fetch_woody.sh"), "ds2", "123"], env=dict(env, CNSP_WOODY_ROOT=str(tmp_path / "woody2")),
                         capture_output=True, text=True, timeout=60)
    assert bad.returncode != 0


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash")
def test_stdq_run_folder_from_env(fake, R, tmp_path):
    (R / "old/run2").mkdir(parents=True)
    (R / "old/run2/STANDARDISED.ok").touch()  # an earlier run's marker does not skip the new run folder
    res = run_stdq("old||x\n", dict(fake, CNSP_RUN="dlexp"), tmp_path)
    assert res.returncode == 0, res.stderr
    assert (R / "old/dlexp/STANDARDISED.ok").is_file() and (R / "old/dlexp/standardised/ok").exists()
    assert (R / "old/dlexp/DOWNLOAD_DIR").read_text().strip() == str(R / "old/dlexp/download")


def test_dl_export_queue_error_is_terminal(tmp_path, monkeypatch):
    import dl_export

    monkeypatch.setattr(dl_export, "REVIEW", tmp_path)
    monkeypatch.setattr(dl_export, "mem_available_gb", lambda: 100)
    row = {"dataset": "example", "source": "stdq"}
    driver = dl_export.Driver([row], tmp_path, poll=0)
    log = tmp_path / "stdq.log"
    log.write_text("size measurement failed\n")
    driver.jobs["std0"] = ("example", Namespace(poll=lambda: 1), log)
    assert not driver.tick()
    assert driver.stage(row) == "FAILED_stdq"
    assert (tmp_path / "example/FAILED_stdq.txt").read_text() == log.read_text()
    assert not driver.tick()


def test_dl_export_driver_marker(tmp_path):
    import dl_export

    lock = tmp_path / "DRIVER.pid"
    assert dl_export.live_driver(lock) is None
    for text in ("", "invalid", "-1", "0"):
        lock.write_text(text)
        assert dl_export.live_driver(lock) is None
    lock.write_text(str(os.getpid()))
    assert dl_export.live_driver(lock) == os.getpid()


def test_dl_export_plan(tmp_path):
    import dl_export
    plan = tmp_path / "plan.txt"
    plan.write_text("# comment\nreused|/some/std|||||0|1\nnew|stdq|/user/copy||{here}/f.sh {download}||12|2\n")
    rows = dl_export.parse_plan(plan)
    assert [r["dataset"] for r in rows] == ["reused", "new"] and rows[0]["n_jobs"] == 1
    assert rows[1]["spec"] == "/user/copy||{here}/f.sh {download}|" and rows[1]["est_gb"] == 12
    assert dl_export.std_dir(rows[1]).parts[-2:] == (dl_export.RUN, "standardised")
    plan.write_text("bad|stdq|x\n")
    with pytest.raises(ValueError):
        dl_export.parse_plan(plan)
    assert dl_export.status_grade("brennan2018")["alignment_grade"] == "good"
