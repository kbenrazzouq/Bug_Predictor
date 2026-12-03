import subprocess

from utils import git_miner


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def test_build_dataset_labels_files_with_fix_commits(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    f = tmp_path / "mod.py"
    f.write_text("def a():\n    return 1\n")
    _git(tmp_path, "add", "."); _git(tmp_path, "commit", "-qm", "Add module")
    for i in range(2):
        f.write_text(f"def a():\n    return {i + 2}\n")
        _git(tmp_path, "commit", "-qam", f"Fix bug number {i}")
    df = git_miner.build_dataset(tmp_path, min_fix_commits=2)
    assert len(df) == 1 and df.loc[0, "n_fix_commits"] == 2 and df.loc[0, "defects"] == 1
