"""告警：告警类别连续出现 N 帧才告警；冷却时间内不重复；中断就重新计数。纯逻辑，不需要 Qt。"""

from odp_desktop.alarms import AlarmTracker
from odplatform.models.prediction import Detection

HEAD = [Detection("head", 0.9, 0, 0, 10, 10)]
TWO_HEADS = [*HEAD, Detection("head", 0.8, 20, 0, 30, 10)]
HELMET = [Detection("helmet", 0.9, 0, 0, 10, 10)]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_alarm_after_n_consecutive_frames():
    """连续 3 帧有 head：第 3 帧告警，告警里是人数；只有 2 帧不告警。"""
    tracker = AlarmTracker("head", frames=3, cooldown_s=10, clock=Clock())
    assert [tracker.update(i, HEAD) for i in range(2)] == [None, None] and not tracker.active
    event = tracker.update(2, TWO_HEADS)
    assert event is not None and (event.index, event.count) == (2, 2) and tracker.active


def test_a_gap_resets_the_count():
    """中间有一帧没有 head：重新计数。"""
    tracker = AlarmTracker("head", frames=3, clock=Clock())
    for i, dets in enumerate([HEAD, HEAD, HELMET, HEAD, HEAD]):
        assert tracker.update(i, dets) is None
    assert tracker.update(5, HEAD) is not None


def test_cooldown_prevents_repeats():
    """告警之后 10 秒内持续有 head：不重复告警；过了冷却时间再告警一次。"""
    clock = Clock()
    tracker = AlarmTracker("head", frames=1, cooldown_s=10, clock=clock)
    assert tracker.update(0, HEAD) is not None
    clock.now = 5
    assert tracker.update(1, HEAD) is None and tracker.active
    clock.now = 10.5
    assert tracker.update(2, HEAD) is not None
