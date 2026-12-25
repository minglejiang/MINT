"""The availability curriculum and its application to a sample."""
import hashlib

import numpy as np
import pytest

from mint import curriculum

GOLDEN = "520f0115feb113c7aea0b4ac8a244934db3578002bfca274d291b0a27ca825db"
TASKS = ("task-a", "task-b", "task-c")
SCHEDULE = curriculum.ScopeCompleteSchedule(salt="mint")


def _table(schedule):
    rows = []
    for task in TASKS:
        for episode in range(40):
            length = 60 + (episode * 7) % 50
            scope = curriculum.scope_for_episode(task, episode, schedule)
            pattern = "".join(
                "".join("1" if curriculum.fault_mode(task, episode, frame, length, camera, schedule) == "clean" else "0"
                        for camera in curriculum.CAMERAS)
                for frame in range(length)
            )
            rows.append(f"{task}|{episode}|{length}|{scope}|{pattern}")
    return rows


def test_the_availability_tables_are_pinned_to_a_digest():
    rows = _table(SCHEDULE)
    assert hashlib.sha256("\n".join(rows).encode()).hexdigest() == GOLDEN
    scopes = [row.split("|")[3] for row in rows]
    assert {s: scopes.count(s) for s in curriculum.SCOPES} == {"clean": 77, "wrist": 17, "third_person": 18, "both": 8}


def test_availability_is_the_complement_of_a_missing_group():
    for task in TASKS:
        for episode in range(40):
            for frame in range(80):
                present = curriculum.availability(task, episode, frame, 80, SCHEDULE)
                for camera in curriculum.CAMERAS:
                    mode = curriculum.fault_mode(task, episode, frame, 80, camera, SCHEDULE)
                    assert mode in ("clean", "missing")
                    assert present[camera] == (mode == "clean")


def test_a_sustained_fault_starts_inside_the_onset_interval_and_lasts_to_the_end():
    schedule = curriculum.ScopeCompleteSchedule(salt="mint", scope_rates=(0.4, 0.2, 0.2, 0.2))
    seen = False
    for task in TASKS:
        for episode in range(60):
            scope = curriculum.scope_for_episode(task, episode, schedule)
            if scope == "clean" or curriculum.h01(task, episode, "regime", schedule.salt) >= schedule.p_sustained:
                continue
            seen = True
            for camera in (c for c in curriculum.CAMERAS if curriculum.scope_contains(scope, c)):
                modes = [curriculum.fault_mode(task, episode, frame, 90, camera, schedule) for frame in range(90)]
                onset = modes.index("missing")
                assert 0.3 * 90 - 1 <= onset <= 0.7 * 90
                assert set(modes[:onset]) == {"clean"} and set(modes[onset:]) == {"missing"}
    assert seen


def test_a_missing_group_zeroes_every_view_of_the_group_and_clears_its_flags():
    images = {"left": np.full((2, 2, 3), 9, np.uint8), "right": np.full((2, 2, 3), 9, np.uint8),
              "wrist": np.full((2, 2, 3), 9, np.uint8)}
    groups = {"left": "third_person", "right": "third_person", "wrist": "wrist"}
    out, flags = curriculum.apply_availability(images, groups, {"third_person": False, "wrist": True})
    assert flags == {"left": False, "right": False, "wrist": True}
    assert not out["left"].any() and not out["right"].any() and (out["wrist"] == 9).all()
    with pytest.raises(ValueError, match="view_groups"):
        curriculum.apply_availability(images, {"left": "third_person"}, {"third_person": True, "wrist": True})


def test_an_index_type_with_another_text_gives_the_assignment_of_its_integer():
    class Index(int):
        def __str__(self):
            return f"index({int(self)})"

    for episode in range(40):
        assert (curriculum.scope_for_episode("task-a", Index(episode), SCHEDULE)
                == curriculum.scope_for_episode("task-a", episode, SCHEDULE))
        for frame in (0, 45, 89):
            assert (curriculum.availability("task-a", Index(episode), Index(frame), 90, SCHEDULE)
                    == curriculum.availability("task-a", episode, frame, 90, SCHEDULE))
