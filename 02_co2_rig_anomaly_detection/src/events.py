"""Alarm grouping and event-level evaluation."""

import numpy as np


def alarm_runs(alarm):
    """Maximal runs of consecutive alarmed samples as (start, end)."""
    runs, i, n = [], 0, len(alarm)
    while i < n:
        if alarm[i]:
            j = i
            while j + 1 < n and alarm[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def group_events(alarm, persistence=10, gap_tolerance=2):
    """Alarm events, built with two rules:

    1. Persistence: raw alarm runs shorter than `persistence` rows are
       discarded — they are operator-irrelevant blips.
    2. Gap tolerance: surviving runs separated by <= gap_tolerance quiet
       rows are merged. Fragments of one physical event should count as
       one event — the second low-air fault produced runs 10863-10875 and
       10877-11446+ split by a single quiet row, each long enough to stand
       on its own.

    Rule ORDER matters and was chosen against the team's expected results:
    merging before the persistence filter would let clusters of
    sub-persistence flicker pass as events (e.g. the seed-0 autoencoder
    produces runs of 1, 1 and 8 alarmed rows around test row 620 whose
    merged span is 12 rows), producing false extra events that no
    teammate's implementation reported. Persistence-first discards that
    flicker and still merges the genuine low-air fragments.

    Event spans are (start, end) inclusive and may contain the tolerated
    quiet rows.
    """
    merged = []
    for s, e in alarm_runs(alarm):
        if e - s + 1 < persistence:
            continue
        if merged and s - merged[-1][1] - 1 <= gap_tolerance:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def overlaps(event, start, end):
    return event[0] <= end and event[1] >= start


def label_events(events, windows):
    """Attach the overlapped window name (or 'extra event') to each event."""
    out = []
    for ev in events:
        names = [name for name, s, e in windows if overlaps(ev, s, e)]
        out.append((ev, names[0] if names else "extra event"))
    return out


def evaluate(alarm, events, windows, weak):
    """Event recall over known windows, extra events, alarm burden.

    Burden = % of alarmed samples among rows with weak_anomaly_label == 0.
    """
    per_window = []
    for name, s, e in windows:
        per_window.append({
            "name": name, "start": s, "end": e,
            "detected": any(overlaps(ev, s, e) for ev in events),
            "coverage": 100.0 * alarm[s:e + 1].mean(),
        })
    extra = [ev for ev in events
             if not any(overlaps(ev, s, e) for _, s, e in windows)]
    burden = 100.0 * alarm[np.asarray(weak) == 0].mean()
    return per_window, extra, burden


def contribution_shares(sq_err, events):
    """Per-event mean squared error per sensor over the event rows,
    normalised to % shares."""
    shares = []
    for s, e in events:
        c = sq_err[s:e + 1].mean(axis=0)
        shares.append(100.0 * c / c.sum())
    return shares
