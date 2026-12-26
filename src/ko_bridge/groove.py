"""Clock-aligned micro-timing, MPC/SP-1200 swing, Houston Chop & Screw stutters, and fader slew compensation.

Why this module exists:
1. **96 ticks to a beat, and the device plays every one of them.** The helpers below that snap to `CLOCK_TICKS = 4` were written on the
   assumption that the device has to guess anything between two pulses of the 24-PPQN MIDI clock. Measured 2026-12-25 at 90 and 170 BPM:
   a hat written 0 to 15 ticks after a kick came out that far after it, within 2.5 ms. The snapping helpers stay for the scripts that use
   them; `expand` does not snap.

2. **Group Fader Latch Slew (~100 ms)**:
   The EP-133's internal group fader slews over ~60-150 ms (`docs/spike-results.md`). Step-jumps placed *on*
   a beat miss the attack of that beat, and 1/16th LFO wobbles flatten out. `compensate_fader_slew` pre-leads
   step jumps by `0.5` steps (`12` ticks) and thins unplayable sub-step LFO spam.
"""
from __future__ import annotations

import random
from typing import Any, Literal

from epsysex.tar import member_payloads

from .project import (BAR_TICKS, GridBars, Lane, LanePoint, NoteEvent, PAD_LABELS, PadLabel, PatternSpec, ProjectSpec, STEP_TICKS, decode_pattern, note_number,
                      pad_note, pad_roots)

CLOCK_TICKS = 4  # 1 external 24-PPQN MIDI clock pulse = 4 internal 96-PPQN ticks


def snap_tick_to_clock(tick: int, max_ticks: int | None = None) -> int:
    """Snap a 96-PPQN tick to the nearest 4-tick (24-PPQN MIDI clock) boundary."""
    snapped = int(round(tick / CLOCK_TICKS)) * CLOCK_TICKS
    if max_ticks is not None:
        snapped = min(snapped, max_ticks - CLOCK_TICKS)
    return max(0, snapped)


def snap_step_to_clock(step: float) -> float:
    """Snap a 16th-step float to the nearest 1/6th step (4-tick MIDI clock) boundary."""
    return snap_tick_to_clock(int(round(step * STEP_TICKS))) / STEP_TICKS


def align_events_to_clock(events: list[NoteEvent], bars: int = 4) -> list[NoteEvent]:
    """Return a copy of `events` with all timestamps snapped to 4-tick MIDI clock boundaries."""
    max_ticks = bars * BAR_TICKS
    out: list[NoteEvent] = []
    for ev in events:
        t = snap_tick_to_clock(ev.tick_value(), max_ticks=max_ticks)
        out.append(ev.model_copy(update={"tick": t, "step": None}))
    return out


def swing_offset_ticks(swing: float = 0.58, snap_clock: bool = True) -> int:
    """Convert a swing ratio in [0.50, 0.75] (e.g. 0.58 = 58% MPC swing, 0.667 = triplet swing) to 96-PPQN ticks."""
    clamped = max(0.50, min(0.75, float(swing)))
    raw = int(round((clamped - 0.50) * 2.0 * STEP_TICKS))
    return snap_tick_to_clock(raw) if snap_clock else raw


def apply_mpc_swing(
    events: list[NoteEvent],
    swing: float = 0.58,
    bars: int = 4,
    snap_clock: bool = True,
    offbeat_velocity_scale: float = 0.92,
) -> list[NoteEvent]:
    """Apply classic MPC / SP-1200 16th-note swing to odd 16th steps (`step % 2 == 1`).

    With `snap_clock=True`:
    - `swing=0.58` -> `+4` ticks (1 MIDI clock pulse = 58.3% swing)
    - `swing=0.66` -> `+8` ticks (2 MIDI clock pulses = 66.7% triplet swing)
    """
    offset = swing_offset_ticks(swing, snap_clock=snap_clock)
    max_ticks = bars * BAR_TICKS
    out: list[NoteEvent] = []
    for ev in events:
        t = ev.tick_value()
        step_idx = t // STEP_TICKS
        rem = t % STEP_TICKS
        vel = ev.velocity
        if rem == 0 and (step_idx % 2 == 1):
            t = min(max_ticks - CLOCK_TICKS, t + offset)
            vel = max(1, min(127, int(round(vel * offbeat_velocity_scale))))
        elif snap_clock:
            t = snap_tick_to_clock(t, max_ticks=max_ticks)
        out.append(ev.model_copy(update={"tick": t, "step": None, "velocity": vel}))
    return out


def apply_lazy_pocket(
    events: list[NoteEvent],
    snare_pads: tuple[PadLabel, ...] = ("0", "2"),
    hat_pads: tuple[PadLabel, ...] = ("1", "3"),
    snare_delay_ticks: int = 4,
    hat_delay_ticks: int = 0,
    bars: int = 4,
) -> list[NoteEvent]:
    """Push backbeat snares (`step % 8 == 4`) or hats slightly behind the grid on exact MIDI clock boundaries."""
    max_ticks = bars * BAR_TICKS
    s_delay = snap_tick_to_clock(snare_delay_ticks)
    h_delay = snap_tick_to_clock(hat_delay_ticks)
    out: list[NoteEvent] = []
    for ev in events:
        t = ev.tick_value()
        if ev.pad in snare_pads and (t // STEP_TICKS) % 8 == 4:
            t = min(max_ticks - CLOCK_TICKS, t + s_delay)
        elif ev.pad in hat_pads and h_delay > 0:
            t = min(max_ticks - CLOCK_TICKS, t + h_delay)
        out.append(ev.model_copy(update={"tick": t, "step": None}))
    return out


def make_screw_double_up(
    pad: PadLabel,
    step: float,
    velocity: int = 110,
    style: Literal["double_up", "triplet_roll", "chop_echo"] = "double_up",
    semitones: int | None = None,
    concert: str | None = None,
    duration_steps: float = 2.0,
) -> list[NoteEvent]:
    """Generate an authentic Houston DJ Screw stutter / double-up figure around `step`.

    Styles:
    - `"double_up"`: Classic crossfader pre-hit 1/32nd (`0.5` step = `12` ticks = 3 MIDI clocks) before `step`
      at 78% velocity, followed by the full accent hit at `step`.
    - `"triplet_roll"`: Three clock-aligned hits at `step - 2/3`, `step - 1/3`, and `step` (`-16`, `-8`, `0` ticks)
      with rising velocity (`68%`, `84%`, `100%`).
    - `"chop_echo"`: Main hit at `step` followed by a pitched-down ghost echo at `step + 1.0`.
    """
    center_tick = snap_tick_to_clock(int(round(step * STEP_TICKS)))
    main_dur = max(8, int(round(duration_steps * STEP_TICKS)))
    out: list[NoteEvent] = []

    if style == "double_up":
        pre_tick = max(0, center_tick - 12)  # 12 ticks = 0.5 step = 3 MIDI clocks
        if pre_tick < center_tick:
            out.append(
                NoteEvent(
                    pad=pad,
                    tick=pre_tick,
                    velocity=max(40, int(round(velocity * 0.78))),
                    semitones=semitones,
                    concert=concert,
                    duration=10,
                )
            )
        out.append(
            NoteEvent(
                pad=pad,
                tick=center_tick,
                velocity=velocity,
                semitones=semitones,
                concert=concert,
                duration=main_dur,
            )
        )

    elif style == "triplet_roll":
        for dt, scale in ((-16, 0.68), (-8, 0.84), (0, 1.0)):
            t = max(0, center_tick + dt)
            out.append(
                NoteEvent(
                    pad=pad,
                    tick=t,
                    velocity=max(35, int(round(velocity * scale))),
                    semitones=semitones,
                    concert=concert,
                    duration=6 if dt < 0 else main_dur,
                )
            )

    else:  # "chop_echo"
        out.append(
            NoteEvent(
                pad=pad,
                tick=center_tick,
                velocity=velocity,
                semitones=semitones,
                concert=concert,
                duration=min(20, main_dur),
            )
        )
        echo_semitones = (semitones - 2) if semitones is not None else -2
        out.append(
            NoteEvent(
                pad=pad,
                tick=center_tick + STEP_TICKS,
                velocity=max(40, int(round(velocity * 0.72))),
                semitones=echo_semitones if concert is None else None,
                concert=concert,
                duration=main_dur,
            )
        )
    return out


def compensate_fader_slew(
    points: list[LanePoint],
    bars: int = 4,
    lead_steps: float = 0.5,
    min_step_gap: float = 1.0,
    bpm: float | None = None,
    lead_ms: float = 120.0,
) -> list[LanePoint]:
    """Compensate for the EP-133's group-fader slew and remove unplayable LFO spam.

    Measured (docs/spike-results.md): a fader change is not complete within ~60 ms and is complete within ~200 ms, so
    the lead is a time, not a step count: 0.5 step is 110 ms at 68 BPM but only 43 ms at 174 BPM. With `bpm` given
    the lead is `lead_ms` converted to ticks (snapped to the 4-tick clock grid); without it `lead_steps` is used.

    1. Thins points closer than `min_step_gap` steps (since the hardware fader cannot track 1/16th LFOs).
    2. Pre-leads large step jumps (`|dv| >= 0.15` after `tick > 0`) by the lead so the fader reaches its target value
       *before* the beat transient fires.
    """
    if not points:
        return []
    max_ticks = bars * BAR_TICKS
    if bpm:
        lead_ticks = snap_tick_to_clock(int(round(lead_ms / 1000.0 * float(bpm) / 60.0 * 4 * STEP_TICKS)))
    else:
        lead_ticks = snap_tick_to_clock(int(round(lead_steps * STEP_TICKS)))
    lead_ticks = max(CLOCK_TICKS, lead_ticks)
    min_gap_ticks = max(CLOCK_TICKS, int(round(min_step_gap * STEP_TICKS)))

    ordered = sorted(points, key=lambda p: p.tick_value())
    thinned: list[tuple[int, float]] = []
    for pt in ordered:
        t = min(max_ticks - 1, max(0, pt.tick_value()))
        v = max(0.0, min(1.0, float(pt.value)))
        if thinned and (t - thinned[-1][0]) < min_gap_ticks:
            # Drop unplayable sub-step LFO points that fall inside the hardware fader slew window
            continue
        thinned.append((t, v))

    compensated: list[LanePoint] = []
    for idx, (t, v) in enumerate(thinned):
        if idx > 0 and t > lead_ticks:
            prev_t, prev_v = thinned[idx - 1]
            if abs(v - prev_v) >= 0.15 and (t - prev_t) >= lead_ticks * 2:
                t = max(prev_t + CLOCK_TICKS, t - lead_ticks)
        compensated.append(LanePoint(tick=t, value=round(v, 4)))
    return compensated


# ----------------------------------------------------------------------------- grid, feel, rolls and copies, rewritten as plain events

GRID_VELOCITIES = {"X": 120, "x": 100, "o": 70, "g": 40, **{str(d): 14 * d for d in range(1, 10)}}
GRID_SPLITS = {"r": 2, "t": 3}      # hits inside one step
GRID_SPLIT_VELOCITY = 90
GRID_RESTS = ".-"
GRID_CHARACTERS = "X accent, x hit, o soft, g ghost, 1 to 9 a velocity, r two hits in the step, t three, . or - a rest; spaces and | are ignored"


def _swung(tick: int, swing: float | None) -> int:
    """Where a hit goes: the second 16th of an 8th lands at `swing` percent of it, everything else stays."""
    eighth = 2 * STEP_TICKS
    return tick if swing is None or tick % eighth != STEP_TICKS else tick - STEP_TICKS + round(eighth * swing / 100)


def _grid_bars(grid: GridBars, bars: int, where: str) -> dict[int, str]:
    """The bars a pad's grid writes, by number from 1."""
    if isinstance(grid, str):
        return dict.fromkeys(range(1, bars + 1), grid)
    if isinstance(grid, list):
        if not grid:
            raise ValueError(f"{where}: the list of bars is empty; give one string for each bar, or leave the pad out")
        if len(grid) > bars:
            raise ValueError(f"{where}: the list has {len(grid)} bars and the pattern {bars}; give the pattern `bars`: {len(grid)}, or fewer strings")
        return {n: grid[(n - 1) % len(grid)] for n in range(1, bars + 1)}
    for n in grid:
        if not 1 <= n <= bars:
            raise ValueError(f"{where}: bar {n} is outside the pattern, which has bars 1 to {bars}")
    return grid


def _grid_bar(text: str, swing: float | None, where: str) -> list[tuple[int, int]]:
    """Tick (from the bar's start) and velocity of every hit in one bar of a grid."""
    steps = text.replace(" ", "").replace("|", "")
    for char in steps:
        if char not in GRID_VELOCITIES and char not in GRID_SPLITS and char not in GRID_RESTS:
            raise ValueError(f"{where}: {char!r} is not a grid character; use {GRID_CHARACTERS}")
    if not steps:
        return []
    if BAR_TICKS % len(steps):
        raise ValueError(f"{where}: {len(steps)} characters do not divide a bar into equal steps; 16 characters are sixteenths, 12 or 24 triplets")
    size, out = BAR_TICKS // len(steps), []
    for i, char in enumerate(steps):
        at = _swung(i * size, swing)
        if char in GRID_VELOCITIES:
            out.append((at, GRID_VELOCITIES[char]))
        elif char in GRID_SPLITS:
            room = _swung((i + 1) * size, swing) - at
            room = room if room > 0 else size           # steps finer than a 16th: a wide swing can reach the next one
            out += [(at + round(k * room / GRID_SPLITS[char]), GRID_SPLIT_VELOCITY) for k in range(GRID_SPLITS[char])]
    return out


def _plain(event: NoteEvent, **changed: Any) -> NoteEvent:
    """The event as one hit at a tick. It is not validated again: a hit the device recorded may be held longer than a spec may ask for."""
    return NoteEvent.model_construct(**{"pad": event.pad, "tick": event.tick, "note": event.note, "semitones": event.semitones, "concert": event.concert,
                                        "velocity": event.velocity, "duration": event.duration, **changed})


def _event_hits(event: NoteEvent, swing: float | None) -> list[NoteEvent]:
    """The hit of an event, or the hits of a roll."""
    at = event.tick_value() if event.tick is not None else _swung(event.tick_value(), swing)
    if event.roll is None:
        return [_plain(event, tick=at)]
    ticks = [at + round(i * event.span * STEP_TICKS / event.roll) for i in range(event.roll)]
    rise = (event.velocity if event.velocity_to is None else event.velocity_to) - event.velocity
    gaps = [b - a for a, b in zip(ticks, ticks[1:])] + [event.duration]
    return [_plain(event, tick=tick, velocity=event.velocity + round(i * rise / (event.roll - 1)), duration=max(1, min(event.duration, gap)))
            for i, (tick, gap) in enumerate(zip(ticks, gaps))]


def _is_plain(pat: PatternSpec) -> bool:
    return not (pat.grid or pat.shift or pat.humanize or pat.swing is not None or pat.copy_of is not None or any(ev.roll is not None for ev in pat.events))


def _held_pattern(pid: str, payload: bytes) -> PatternSpec:
    """A pattern of an archive, as a spec."""
    held = decode_pattern(payload, exact=True)
    events = [NoteEvent.model_construct(**{k: ev[k] for k in ("pad", "tick", "note", "velocity", "duration")}) for ev in held["events"]]
    lanes = [Lane(parameter=name, points=[LanePoint(tick=p["tick"], value=p["value"]) for p in points]) for name, points in held["lanes"].items()]
    return PatternSpec(group=pid[0], number=int(pid[1:]), bars=max(1, held["bars"]), events=events, lanes=lanes)


def _tiled(ticks: list[int], every: int, length: int) -> list[tuple[int, int]]:
    """(index, tick) of these places repeated every `every` ticks up to `length`; what lies beyond either end is cut."""
    return [(i, tick + start) for start in range(0, length, every) for i, tick in enumerate(ticks) if tick < every and tick + start < length]


def _expanded(pat: PatternSpec, source: PatternSpec | None, roots: dict[tuple[str, str], int]) -> tuple[PatternSpec, dict[str, Any]]:
    """One pattern as plain events and lanes, and its report. `source` is the plain pattern it copies."""
    bars = source.bars if source and "bars" not in pat.model_fields_set else pat.bars
    length = bars * BAR_TICKS

    def root(group: str, pad: str) -> int:
        return roots.get((group, pad), pad_note(group, pad))

    def pitch(hit: NoteEvent) -> Any:
        """Equal for two hits of a pad that sound the same."""
        if hit.concert is not None:
            return "concert", note_number(hit.concert)
        return hit.note if hit.note is not None else root(pat.group, hit.pad) + (hit.semitones or 0)

    grid: list[NoteEvent] = []
    written: dict[str, set[int]] = {}
    for pad in sorted(pat.grid, key=PAD_LABELS.index):
        where = f"pattern {pat.id}, grid of pad {pad}"
        texts = _grid_bars(pat.grid[pad], bars, where)
        written[pad] = set(texts)
        grid += [NoteEvent(pad=pad, tick=(n - 1) * BAR_TICKS + tick, velocity=velocity)
                 for n in sorted(texts) for tick, velocity in _grid_bar(texts[n], pat.swing, f"{where}, bar {n}")]
    if pat.humanize:
        chance = random.Random(pat.id)
        ordered = sorted(grid, key=lambda hit: (PAD_LABELS.index(hit.pad), hit.tick))
        grid = [_plain(hit, velocity=max(1, min(127, hit.velocity + chance.randint(-pat.humanize, pat.humanize)))) for hit in ordered]
    events = [hit for ev in pat.events for hit in _event_hits(ev, pat.swing)]

    held = 0

    def shifted(hit: NoteEvent) -> NoteEvent:
        """A shift stops at the pattern's first tick and four ticks before its end, where the Mac's last clock pulse of a play comes: a hit
        in the three ticks after that is lost when the pattern plays once (measured 2026-12-25), and so was a hit carried round from the
        start. A hit written in those last ticks or beyond the end is left where it is."""
        nonlocal held
        ticks = pat.shift.get(hit.pad, 0)
        last = length - CLOCK_TICKS
        if not ticks or hit.tick >= length or (ticks > 0 and hit.tick >= last):
            held += bool(ticks) and last <= hit.tick < length
            return hit
        tick = max(0, min(last, hit.tick + ticks))
        held += tick != hit.tick + ticks
        return _plain(hit, tick=tick)

    copied, lanes, replaced = [], list(pat.lanes), 0
    if source:
        for i, tick in _tiled([ev.tick_value() for ev in source.events], source.bars * BAR_TICKS, length):
            ev = source.events[i]
            if tick // BAR_TICKS + 1 in written.get(ev.pad, ()):
                replaced += 1
                continue
            # a raw note counts from the root of its pad, and the same pad of another group has another root
            moved = {"note": ev.note - root(source.group, ev.pad) + root(pat.group, ev.pad)} if ev.note is not None and source.group != pat.group else {}
            copied.append(_plain(ev, tick=tick, **moved))
        named = {lane.parameter for lane in pat.lanes}
        for lane in source.lanes:
            places = _tiled([p.tick_value() for p in lane.points], source.bars * BAR_TICKS, length)
            if lane.parameter not in named and places:
                lanes.append(Lane(parameter=lane.parameter, points=[LanePoint(tick=tick, value=lane.points[i].value) for i, tick in places]))

    kept: dict[Any, tuple[str, NoteEvent]] = {}
    for origin, hits in (("copied", copied), ("grid", map(shifted, grid)), ("events", map(shifted, events))):
        for hit in hits:
            place = hit.pad, hit.tick, pitch(hit)
            if place not in kept or hit.velocity > kept[place][1].velocity:
                kept[place] = origin, hit
    count = {origin: sum(o == origin for o, _hit in kept.values()) for origin in ("copied", "grid", "events")}
    moved_pads = {hit.pad for hit in (*grid, *events)}
    shift = {pad: ticks for pad, ticks in pat.shift.items() if ticks and pad in moved_pads}
    report = {"pattern": pat.id, "hits": len(kept), **({"from_grid": count["grid"]} if pat.grid else {}), **({"from_events": count["events"]} if pat.events else {}),
              **({"copied_from": source.id, "copied": count["copied"]} if source else {}), **({"replaced": replaced} if source and pat.grid else {}),
              **({"swing_ticks": _swung(STEP_TICKS, pat.swing) - STEP_TICKS} if pat.swing is not None else {}),
              **({"shift": shift} if shift else {}), **({"held_at_edge": held} if held else {}), **({"humanize": pat.humanize} if pat.humanize and grid else {})}
    return PatternSpec(group=pat.group, number=pat.number, bars=bars, events=[hit for _origin, hit in kept.values()], lanes=lanes), report


def expand(spec: ProjectSpec, base: bytes) -> tuple[ProjectSpec, list[dict[str, Any]]]:
    """Patterns that use grid, swing, shift, humanize, copy_of or a roll, rewritten as plain patterns of events and lanes, and one report
    entry for each of them. Patterns that use none of these are returned as they are."""
    if all(map(_is_plain, spec.patterns)):
        return spec, []
    written, files, roots = {p.id: p for p in spec.patterns}, member_payloads(base), pad_roots(spec, base)
    done: dict[str, tuple[PatternSpec, dict[str, Any]]] = {}

    def source_of(pat: PatternSpec, copying: tuple[str, ...]) -> PatternSpec | None:
        if pat.copy_of is None:
            return None
        pid = pat.copy_of.upper() if isinstance(pat.copy_of, str) else f"{pat.group}{pat.copy_of:02d}"
        if pid in written and pid != pat.id:
            return plain(written[pid], copying)
        payload = files.get(f"patterns/{pid.lower()}", b"")
        if len(payload) < 4:
            raise ValueError(f"pattern {pat.id} is a copy_of {pid}, but the project does not hold {pid} and the spec does not write it"
                             f"{' (a copy_of its own number starts from what the slot holds)' if pid == pat.id else ''}; describe_project lists the patterns there are")
        return _held_pattern(pid, payload)

    def plain(pat: PatternSpec, copying: tuple[str, ...] = ()) -> PatternSpec:
        if _is_plain(pat):
            return pat
        if pat.id in copying:
            raise ValueError(f"copy_of goes round in a circle: {' -> '.join((*copying[copying.index(pat.id):], pat.id))}; one of these patterns must not copy another "
                             "of them (a pattern that names its own number starts from what the slot holds)")
        if pat.id not in done:
            done[pat.id] = _expanded(pat, source_of(pat, (*copying, pat.id)), roots)
        return done[pat.id][0]

    patterns = [plain(pat) for pat in spec.patterns]
    return spec.model_copy(update={"patterns": patterns}), [done[pat.id][1] for pat in spec.patterns if not _is_plain(pat)]
