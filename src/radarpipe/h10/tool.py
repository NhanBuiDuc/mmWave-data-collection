"""`radarpipe h10 ...`: the Polar H10 belt without a recording window. Heart rate only.

    radarpipe h10 check [--seconds 10] [--address AA:BB:..]     connect and say what arrives and on which clock; writes nothing
    radarpipe h10 record --out <folder> [--seconds 60]          the belt alone: <folder>/h10 with raw.csv, hr.csv, sync.json
    radarpipe h10 sync <recording> [<recording> ...]            build h10/hr.csv and h10/sync.json again from h10/raw.csv
                                                                and frame_clock.csv (after a program was killed, or with newer code)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import threading
import time

from radarpipe.h10 import sync
from radarpipe.h10.link import LinkOptions
from radarpipe.h10.service import CHECK_S, POST_ROLL_S, H10Service

WAIT_S = 60.0                # how long `check` and `record` wait for the first Heart Rate packet


def add_arguments(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="action", required=True)
    for name, text in (("check", "connect and say what arrives; writes nothing"), ("record", "the belt alone into <folder>/h10")):
        c = sub.add_parser(name, help=text)
        c.add_argument("--seconds", type=float, default=CHECK_S if name == "check" else 60.0)
        c.add_argument("--address", help="Bluetooth address of the belt (default: the one that worked last, else a scan)")
        c.add_argument("--pair", action="store_true", help="pair (bond) when connecting")
        if name == "record":
            c.add_argument("--out", type=Path, required=True, help="folder to write into (its h10/ subfolder)")
    s = sub.add_parser("sync", help="build hr.csv and sync.json of recordings again")
    s.add_argument("recordings", type=Path, nargs="+", help="recording folders that hold h10/raw.csv")


def run(args) -> int:
    if args.action == "sync":
        code = 0
        for folder in args.recordings:
            if not (folder / sync.H10_DIR / sync.RAW_FILE).exists():
                print(f"{folder}: no {sync.H10_DIR}/{sync.RAW_FILE}")
                code = 1
                continue
            print(f"{folder}: {sync.describe(sync.build(folder))}")
        return code
    service = H10Service(LinkOptions(address=args.address, pair=args.pair), log=print)
    service.start()
    try:
        end, said = time.monotonic() + WAIT_S, ""
        while time.monotonic() < end and not service.ready()[0]:
            if service.ready()[1] != said:
                said = service.ready()[1]
                print(f"  waiting: {said}")
            time.sleep(1.0)
        print(service.text())
        if args.action == "check":
            if service.ready()[0]:
                time.sleep(args.seconds)
            check = service.check(args.seconds)
            print("\n".join(sync.check_lines(check, window=False)))
            return 0 if check["packets"] else 1
        done = threading.Event()
        result: dict = {}
        info = service.attach(args.out)                  # also without packets: whatever comes is kept
        print(f"recording {args.seconds:g} s into {args.out / info['folder']} ...")
        time.sleep(args.seconds)
        service.detach(args.out, done=lambda r: (result.update(r), done.set()))
        done.wait(POST_ROLL_S + 60.0)
        print(f"{args.out / info['sync']}")
        return 0 if (result.get("recording_span") or {}).get("h10_packets") else 1
    finally:
        service.stop()
