"""Polar H10 belt beside a radar recording: the belt's HEART RATE on the radar's time axis. No ECG, no acceleration.

    constants.py, protocol.py   copied from H10Polar (UUIDs; bytes <-> heart rate, contact, RR intervals)
    link.py       Bluetooth: find the belt, listen to its Heart Rate packets, reconnect (adapted from H10Polar)
    service.py    the link in a background thread of a recording program; check; attach / detach a recording folder
    sync.py       the packets + the radar's frame clock -> h10/hr.csv and h10/sync.json
    tool.py       `radarpipe h10 check | record | sync`

Both devices are stamped on arrival with one PC clock (radarpipe.timebase). Whatever the belt sends is kept whenever it
comes; what it did not send is listed. Every value of the belt is named h10_..., apart from anything the radar measures.
"""
