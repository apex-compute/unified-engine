#!/usr/bin/env python3
"""lerobot-record that saves each episode in the background during the reset.

Used by ~/so101/record.sh on the Pi:
  SELF_RESET=timed  normal timed reset (--dataset.reset_time_s, e.g. RESET_S=5), but the episode
                    saves WHILE you reset instead of after it. n skips the rest of the wait.
  SELF_RESET=1      self-paced reset: no timer, n ends the reset, then "3, 2, 1".
  anything else     stock lerobot-record; this file is not used at all.

Lives on the Pi at ~/so101/record_selfreset.py (this repo keeps the master copy in pi_so101/).
Stock lerobot is NOT modified: this file swaps three names inside lerobot.scripts.lerobot_record
at runtime (record_loop, init_keyboard_listener, and the dataset's save_episode/finalize) and then
runs lerobot-record's own main() with the same arguments.

SELF_RESET=timed, between episodes:
  * n during capture   -> the episode starts saving in the background and the timed reset begins.
  * when the timer runs out (or n during reset): save finished -> next capture starts at once,
    like stock; still saving -> the arm stays live until it is saved, then capture starts.
  * r during that reset is ignored (episode already being written); r during capture works as
    before. q, and the last episode of a run, behave as below.

SELF_RESET=1, between episodes:
  * n during capture   -> the episode starts saving in the background right away and the reset
                          phase begins. Reset has NO time limit: reset the scene by hand, then n.
                          (The follower still mirrors the leader, as in stock lerobot.)
  * n during reset     -> save already finished: "3, 2, 1", then the next capture starts.
                          still saving: waits until it is saved, then starts at once.
  * r during the reset after a saved episode is ignored (that episode is already being written;
    remove it later with delete_episodes.sh). r during capture discards the episode as before,
    and the reset after a discard also waits for n + "3, 2, 1".
  * q stops as before (waits for a running save to finish first). The last episode of a run has
    no reset and is saved exactly like stock lerobot does.
"""
import os
import threading
try: import live_view  # policy camera view on :8090 (VIEW=0 turns it off)
except Exception as _e: print("live_view off:", _e)

import lerobot.scripts.lerobot_record as rec
from lerobot.utils.keyboard_input import apply_recording_control, create_key_listener

_stock_record_loop = rec.record_loop
TIMED = os.environ.get("SELF_RESET") == "timed"   # keep the stock reset timer
FOREVER_S = 10**9                     # SELF_RESET=1: reset has no time limit; n ends it
MODE = {"r_blocked": False}           # True during the reset after a background save started
SAVE = {"ds": None, "stock_save": None, "thread": None, "error": None, "pending": False}


def say(msg):
    print(f"[self-reset] {msg}", flush=True)


# ---------- keys: identical to stock init_keyboard_listener, plus one guard on r ----------
def init_keyboard_listener():
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}

    def on_key(name):
        key = name.lower()
        if key in ("right", "n"):
            apply_recording_control("right", events)
        elif key in ("left", "r"):
            if MODE["r_blocked"]:
                say("r ignored - this episode is already saved/saving (n = start next episode)")
                return
            apply_recording_control("left", events)
        elif key in ("esc", "q"):
            apply_recording_control("esc", events)

    listener = create_key_listener(
        on_key, controls_help="n=next, r=re-record (capture only), q=quit"
    )
    return listener, events


# ---------- background save ----------
def _save_worker(idx):
    try:
        SAVE["stock_save"]()
        say(f"saved episode {idx}")
    except BaseException as e:  # re-raised in the main thread by _wait_save()
        SAVE["error"] = e


def _wait_save():
    """Block until a background save is done; re-raise its error in the main thread."""
    t = SAVE["thread"]
    if t is not None:
        t.join()
        SAVE["thread"] = None
    if SAVE["error"] is not None:
        err, SAVE["error"] = SAVE["error"], None
        raise err


def _saving():
    t = SAVE["thread"]
    return t is not None and t.is_alive()


def _hook_dataset(ds):
    """Route the main loop's save_episode()/finalize() through the background save (once)."""
    if SAVE["ds"] is ds:
        return
    SAVE["ds"] = ds
    SAVE["stock_save"] = ds.save_episode
    stock_finalize = ds.finalize

    def save_episode(*a, **kw):
        if SAVE["pending"]:           # already saved (or saving) in the background
            SAVE["pending"] = False
            _wait_save()
            return None
        return SAVE["stock_save"](*a, **kw)   # e.g. the last episode of a run: stock behaviour

    def finalize(*a, **kw):
        try:
            _wait_save()              # never finalize while an episode is still being written
        except BaseException as e:
            say(f"!! background save failed: {e!r}")
        return stock_finalize(*a, **kw)

    ds.save_episode = save_episode
    ds.finalize = finalize


# ---------- the two phases ----------
def _countdown(kw, events):
    for i in (3, 2, 1):
        if events["stop_recording"]:
            return
        say(f"starting in {i}")
        _stock_record_loop(**dict(kw, control_time_s=1))
        events["exit_early"] = False  # an extra n during the countdown just skips ahead


def record_loop(*args, **kw):
    if args:  # stock record() always passes keywords; anything else -> untouched stock path
        return _stock_record_loop(*args, **kw)
    events = kw["events"]

    if kw.get("dataset") is not None:          # ---- capture phase
        _hook_dataset(kw["dataset"])
        _wait_save()                           # normally already finished during the reset
        MODE["r_blocked"] = False
        return _stock_record_loop(**kw)

    # ---- reset phase (stock calls this without a dataset)
    discarded = events["rerecord_episode"]
    if not discarded and SAVE["ds"] is not None:
        idx = SAVE["ds"].num_episodes
        SAVE["pending"] = True
        MODE["r_blocked"] = True
        SAVE["thread"] = threading.Thread(target=_save_worker, args=(idx,), name="bg-save", daemon=False)
        SAVE["thread"].start()
        if TIMED:
            say(f"saving episode {idx} in the background during the {kw['control_time_s']:g}s reset")
        else:
            say(f"saving episode {idx} in the background - reset the scene, press n when ready")
    elif not TIMED:
        say("episode discarded - reset the scene, press n when ready")

    # timed: the stock reset timer (n skips it); SELF_RESET=1: no limit, n ends it
    reset_kw = kw if TIMED else dict(kw, control_time_s=FOREVER_S)
    _stock_record_loop(**reset_kw)
    if events["stop_recording"]:
        return None

    if _saving():
        say("still saving - keep going, recording starts as soon as it is saved")
        while _saving() and not events["stop_recording"]:
            _stock_record_loop(**dict(kw, control_time_s=0.25))
            events["exit_early"] = False
        _wait_save()
        if not events["stop_recording"]:
            say("saved - starting now")
    else:
        _wait_save()
        if not TIMED:
            _countdown(kw, events)
    return None


rec.record_loop = record_loop
rec.init_keyboard_listener = init_keyboard_listener

if __name__ == "__main__":
    import sys

    sys.exit(rec.main())
