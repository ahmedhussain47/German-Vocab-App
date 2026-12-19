import itertools
from datetime import datetime, timedelta

from tests.conftest import BERLIN
from vocab_agent.scheduler import SingleInstanceLock, compute_next_slot


def slot(config, now, last=None, counts=None, immediate=False):
    counts = counts or {}
    return compute_next_slot(
        now, config, lambda d: counts.get(d, 0), last, allow_immediate=immediate
    )


def B(*a):
    return datetime(*a, tzinfo=BERLIN)


def test_immediate_first_send_inside_window(config):
    now = B(2026, 3, 10, 10, 13)
    assert slot(config, now, immediate=True) == now


def test_without_immediate_aligns_to_grid(config):
    assert slot(config, B(2026, 3, 10, 10, 13)) == B(2026, 3, 10, 10, 30)
    cfg = config.model_copy(update={"send_first_immediately": False})
    assert slot(cfg, B(2026, 3, 10, 10, 13), immediate=True) == B(2026, 3, 10, 10, 30)


def test_slightly_late_job_still_on_slot(config):
    now = B(2026, 3, 10, 8, 0, 1)
    assert slot(config, now) <= now


def test_interval_after_last_delivery(config):
    last = B(2026, 3, 10, 9, 0)
    assert slot(config, B(2026, 3, 10, 9, 0, 1), last) == B(2026, 3, 10, 9, 30)
    assert slot(config, B(2026, 3, 10, 9, 10), last, immediate=True) == B(2026, 3, 10, 9, 30)


def test_before_window_waits_for_start(config):
    assert slot(config, B(2026, 3, 10, 6, 0), immediate=True) == B(2026, 3, 10, 8, 0)


def test_after_window_moves_to_next_day(config):
    assert slot(config, B(2026, 3, 10, 18, 0), immediate=True) == B(2026, 3, 11, 8, 0)
    # 17:20 delivery -> 17:50 would be past 17:30 end -> tomorrow 08:00
    last = B(2026, 3, 10, 17, 20)
    assert slot(config, B(2026, 3, 10, 17, 21), last) == B(2026, 3, 11, 8, 0)


def test_end_time_inclusive(config):
    last = B(2026, 3, 10, 17, 0)
    assert slot(config, B(2026, 3, 10, 17, 1), last) == B(2026, 3, 10, 17, 30)


def test_daily_limit_skips_to_next_day(config):
    now = B(2026, 3, 10, 12, 0)
    counts = {now.date(): 20}
    assert slot(config, now, counts=counts, immediate=True) == B(2026, 3, 11, 8, 0)


def test_no_burst_after_downtime(config):
    """Down from 10:00 to 15:07: one immediate send, then +30 min, never a catch-up burst."""
    last = B(2026, 3, 10, 10, 0)
    now = B(2026, 3, 10, 15, 7)
    first = slot(config, now, last, immediate=True)
    assert first == now
    assert slot(config, first + timedelta(seconds=1), first) == first + timedelta(minutes=30)


def test_full_day_has_twenty_slots_08_to_1730(config):
    times, counts, last = [], {}, None
    now = B(2026, 3, 10, 7, 0)
    while True:
        s = slot(config, now, last, counts)
        if s.date() != now.date():
            break
        times.append(s)
        counts[s.date()] = counts.get(s.date(), 0) + 1
        last, now = s, s
    assert len(times) == 20
    assert times[0] == B(2026, 3, 10, 8, 0)
    assert times[-1] == B(2026, 3, 10, 17, 30)
    assert all(b - a == timedelta(minutes=30) for a, b in itertools.pairwise(times))


def test_dst_spring_forward(config):
    # Night of Mar 29 2026, clocks jump 02:00 -> 03:00. Next day starts at 08:00 local (CEST).
    s = slot(config, B(2026, 3, 28, 18, 0), immediate=True)
    assert s == B(2026, 3, 29, 8, 0)
    assert s.utcoffset() == timedelta(hours=2)


def test_dst_fall_back(config):
    s = slot(config, B(2026, 10, 24, 18, 0), immediate=True)
    assert s == B(2026, 10, 25, 8, 0)
    assert s.utcoffset() == timedelta(hours=1)
    # 30-minute spacing is in real elapsed time across the change.
    last = B(2026, 10, 25, 9, 0)
    assert slot(config, last + timedelta(seconds=1), last) - last == timedelta(minutes=30)


def test_custom_window(config):
    cfg = config.model_copy(update={"daily_start_time": "06:30", "daily_end_time": "07:00"})
    assert slot(cfg, B(2026, 3, 10, 5, 0)) == B(2026, 3, 10, 6, 30)


def test_single_instance_lock(tmp_path):
    a = SingleInstanceLock(tmp_path / "x.lock")
    b = SingleInstanceLock(tmp_path / "x.lock")
    assert a.acquire()
    assert not b.acquire()
    assert b.is_held_elsewhere()
    a.release()
    assert b.acquire()
    b.release()
