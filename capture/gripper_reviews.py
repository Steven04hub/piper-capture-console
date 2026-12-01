"""Operator choices tied to unchanged source feedback, independent of retiming."""
import json
import numpy as np


def path_for(plan):
    return plan.source.parent/'replay_plans'/f'gripper-review-{plan.source_hash}.json'


def save_review(plan, mode, events):
    path = path_for(plan)
    path.parent.mkdir(exist_ok=True)
    source_times = np.interp([e[0] for e in events],plan.t,plan.source_t[plan.indices]) if events is not None else []
    value = dict(source_hash=plan.source_hash,mode=mode,
                 events=([(float(t),kind,width) for t,(_,kind,width) in zip(source_times,events)]
                         if events is not None else None))
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf8')
    temporary.replace(path)


def load_review(plan):
    path = path_for(plan)
    if not path.exists():
        return 'width', None
    try:
        value = json.loads(path.read_text(encoding='utf8'))
        if not isinstance(value, dict) or value.get('source_hash') != plan.source_hash:
            return 'width', None
        mode = value.get('mode')
        raw_events = value.get('events')
        if mode not in ('width', 'grasp'):
            return 'width', None
        if raw_events is None:
            return ('width', None) if mode == 'grasp' else (mode, None)
        if not isinstance(raw_events, list):
            return 'width', None
        events = []
        for entry in raw_events:
            t, kind, width = entry
            t, width = float(t), float(width)
            if (not np.isfinite([t, width]).all() or kind not in ('close', 'open', 'narrow')
                    or not 0 <= width <= .07):
                return 'width', None
            mapped_t = float(np.interp(t, plan.source_t[plan.indices], plan.t))
            if events and mapped_t < events[-1][0]:
                return 'width', None
            events.append((mapped_t, kind, width))
        return mode, events
    except (OSError, ValueError, TypeError, KeyError):
        return 'width', None
