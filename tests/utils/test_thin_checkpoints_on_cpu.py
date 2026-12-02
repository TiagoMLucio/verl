# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import pytest

from verl.utils.fs import thin_checkpoints, write_atomic


def _steps(root):
    return sorted(int(p.name.split("_")[-1]) for p in root.iterdir() if p.name.startswith("global_step_"))


def _save(root, step):
    (root / f"global_step_{step}" / "actor").mkdir(parents=True)


def test_saving_every_step_leaves_every_fifth_step_and_the_latest(tmp_path):
    for step in range(1, 13):
        _save(tmp_path, step)
        thin_checkpoints(str(tmp_path), step, 5)
    assert _steps(tmp_path) == [5, 10, 12]


def test_a_crash_resumes_from_the_step_before_it(tmp_path):
    for step in range(1, 19):
        _save(tmp_path, step)
        thin_checkpoints(str(tmp_path), step, 5)
    assert _steps(tmp_path) == [5, 10, 15, 18]
    _save(tmp_path, 19)
    _save(tmp_path, 20)
    assert thin_checkpoints(str(tmp_path), 20, 5) == ["global_step_18", "global_step_19"]
    assert _steps(tmp_path) == [5, 10, 15, 20]


def test_other_files_and_a_missing_folder_are_left_alone(tmp_path):
    for step in (3, 4):
        _save(tmp_path, step)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("4")
    (tmp_path / "global_step_x").mkdir()
    thin_checkpoints(str(tmp_path), 4, 5)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["global_step_4", "global_step_x", "latest_checkpointed_iteration.txt"]
    assert thin_checkpoints(str(tmp_path / "missing"), 4, 5) == []


def test_the_tracker_holds_the_old_step_or_the_new_one(tmp_path, monkeypatch):
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    write_atomic(str(tracker), "4")
    write_atomic(str(tracker), "5")
    assert tracker.read_text() == "5" and sorted(p.name for p in tmp_path.iterdir()) == [tracker.name]

    def killed(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        write_atomic(str(tracker), "6")
    assert int(tracker.read_text()) == 5


@pytest.mark.parametrize("every", [0, -5, 2.5, True, "5"])
def test_a_bad_interval_is_refused(tmp_path, every):
    with pytest.raises(ValueError, match="keep_ckpt_every"):
        thin_checkpoints(str(tmp_path), 4, every)
