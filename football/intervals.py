"""时间区间运算；单位为原片秒，区间按左闭右开处理。"""
from __future__ import annotations


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1] + 1e-7:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def subtract(start, end, occupied):
    cursor = start
    result = []
    for a, b in union(occupied):
        if b <= cursor:
            continue
        if a >= end:
            break
        if a > cursor:
            result.append((cursor, min(a, end)))
        cursor = max(cursor, b)
        if cursor >= end:
            break
    if cursor < end:
        result.append((cursor, end))
    return result


def coverage(intervals, duration):
    merged = union((max(0, a), min(duration, b)) for a, b in intervals)
    covered = sum(b - a for a, b in merged)
    return {"covered_seconds": covered, "ratio": covered / duration if duration else 0,
            "gaps": subtract(0, duration, merged)}


def around(start, end, anchor, limit):
    """限制时长时保留关键时刻，而非始终围绕整个窗口的中点。"""
    if end - start <= limit:
        return start, end
    anchor = min(end, max(start, anchor))
    a = max(start, min(anchor - limit * .65, end - limit))
    return a, a + limit
