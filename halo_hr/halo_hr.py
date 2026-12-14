"""Halo HR: kết nối một dây Polar (H10 / H9 / Verity Sense...) qua Bluetooth và hiện nhịp tim.

Chỉ có 2 nút: "Kết nối Polar" và "Hủy". Kết nối được thì báo thành công và hiện Heart Rate.
Mỗi gói nhịp tim được ghi luôn vào data/hr_<ngày>_<giờ>.csv (thời gian, HR, tiếp xúc điện cực, RR).

Chạy:  python halo_hr.py      (cần: pip install bleak ; tkinter có sẵn trong Python Windows)
File này đứng một mình, không phụ thuộc radarpipe.
"""
from __future__ import annotations

import asyncio
import csv
import json
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

HR_SERVICE_UUID = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT_UUID = "00002a37-0000-1000-8000-00805f9b34fb"
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
CACHE = HERE / "last_polar.json"          # địa chỉ dây Polar kết nối được lần trước: lần sau tìm nhanh hơn
SCAN_TIMEOUT = 8.0
STALE_TIMEOUT = 10.0                      # đã kết nối mà 10 s không có gói nào: kết nối lại


def parse_hr(data: bytes):
    """Gói Heart Rate Measurement (chuẩn BLE 0x2A37) -> (hr_bpm, contact, [rr_ms...])."""
    flags, i = data[0], 1
    if flags & 0x01:
        hr, i = int.from_bytes(data[i:i + 2], "little"), i + 2
    else:
        hr, i = data[i], i + 1
    contact = ("yes" if flags & 0x02 else "no") if flags & 0x04 else "n/a"
    if flags & 0x08:
        i += 2
    rr = []
    if flags & 0x10:
        while i + 2 <= len(data):
            rr.append(round(int.from_bytes(data[i:i + 2], "little") * 1000.0 / 1024.0, 1))
            i += 2
    return hr, contact, rr


# ---------------------------------------------------------------------- Bluetooth (chạy trong luồng riêng)
class PolarWorker:
    """Một vòng asyncio trong luồng nền. Gửi sự kiện cho giao diện qua `events` (queue)."""

    def __init__(self, events: queue.Queue):
        self.events = events
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.task = None

    def post(self, kind, value=None):
        self.events.put((kind, value))

    def start(self):
        self.task = asyncio.run_coroutine_threadsafe(self._run(), self.loop)

    def cancel(self):
        if self.task is not None:
            self.loop.call_soon_threadsafe(self._cancel_all)

    def _cancel_all(self):
        for t in asyncio.all_tasks(self.loop):
            t.cancel()

    @staticmethod
    def _cached():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8")).get("address")
        except (OSError, ValueError):
            return None

    async def _find(self):
        from bleak import BleakScanner
        known = self._cached()
        if known:
            dev = await BleakScanner.find_device_by_address(known, timeout=5.0)
            if dev is not None:
                return dev
        found = await BleakScanner.discover(timeout=SCAN_TIMEOUT, return_adv=True)
        best = None
        for dev, adv in found.values():
            name = dev.name or adv.local_name or ""
            if "mobile" in name.lower():                       # 'Polar mobile...' là app điện thoại, không phải dây
                continue
            has_hr = HR_SERVICE_UUID in [u.lower() for u in (adv.service_uuids or [])]
            if "polar" in name.lower() or has_hr:
                score = (2 if "polar" in name.lower() else 0) + (1 if has_hr else 0), adv.rssi or -999
                if best is None or score > best[0]:
                    best = (score, dev)
        return best[1] if best else None

    async def _run(self):
        from bleak import BleakClient
        csv_file = None
        try:
            DATA_DIR.mkdir(exist_ok=True)
            path = DATA_DIR / f"hr_{datetime.now():%Y%m%d_%H%M%S}.csv"
            csv_file = open(path, "w", newline="", encoding="utf-8")
            writer = csv.writer(csv_file)
            writer.writerow(["time_iso", "unix_s", "hr_bpm", "contact", "rr_ms"])
            self.post("file", str(path))
            first_time = True
            while True:
                self.post("status", ("Đang tìm dây Polar…", "busy"))
                try:
                    dev = await self._find()
                except Exception as exc:
                    msg = str(exc)
                    if "bluetooth" in msg.lower() or "not available" in msg.lower() or "powered" in msg.lower():
                        msg = "Bluetooth đang tắt: bật Bluetooth trong Windows Settings"
                    self.post("status", (f"Lỗi: {msg}", "error"))
                    await asyncio.sleep(3)
                    continue
                if dev is None:
                    self.post("status", ("Không thấy dây Polar — đeo dây, làm ướt điện cực. Đang tìm lại…", "error"))
                    await asyncio.sleep(2)
                    continue

                name = dev.name or dev.address
                self.post("status", (f"Đang kết nối {name}…", "busy"))
                dropped = asyncio.Event()
                last = [time.monotonic()]

                def on_hr(_sender, data, writer=writer):
                    t = time.time()
                    last[0] = time.monotonic()
                    try:
                        hr, contact, rr = parse_hr(bytes(data))
                    except Exception:
                        return
                    writer.writerow([datetime.fromtimestamp(t).isoformat(timespec="milliseconds"), f"{t:.3f}",
                                     hr, contact, " ".join(str(v) for v in rr)])
                    csv_file.flush()
                    self.post("hr", (hr, contact))

                client = BleakClient(dev, disconnected_callback=lambda _c: dropped.set(), timeout=20.0)
                try:
                    await client.connect()
                    await client.start_notify(HR_MEASUREMENT_UUID, on_hr)
                    try:
                        CACHE.write_text(json.dumps({"address": dev.address, "name": dev.name}), encoding="utf-8")
                    except OSError:
                        pass
                    self.post("status", (f"Kết nối thành công: {name}", "ok"))
                    if first_time:
                        self.post("success", name)
                        first_time = False
                    last[0] = time.monotonic()
                    while not dropped.is_set():
                        await asyncio.sleep(0.25)
                        if time.monotonic() - last[0] > STALE_TIMEOUT:
                            break
                    self.post("status", ("Mất kết nối — đang kết nối lại…", "error"))
                    self.post("hr", None)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.post("status", (f"Kết nối lỗi ({type(exc).__name__}) — thử lại…", "error"))
                    await asyncio.sleep(2)
                finally:
                    try:
                        if client.is_connected:
                            await client.disconnect()
                    except Exception:
                        pass
        except asyncio.CancelledError:
            pass
        finally:
            if csv_file is not None:
                csv_file.close()
            self.post("stopped", None)


# ---------------------------------------------------------------------- Giao diện
COLORS = {"idle": "#555555", "busy": "#b26a00", "ok": "#1a7f37", "error": "#c62828"}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Halo HR — Polar")
        root.geometry("460x380")
        root.minsize(380, 320)
        root.configure(bg="white")

        self.events: queue.Queue = queue.Queue()
        self.worker = PolarWorker(self.events)
        self.running = False

        self.status = tk.Label(root, text="Chưa kết nối", font=("Segoe UI", 12), bg="white",
                               fg=COLORS["idle"], wraplength=420)
        self.status.pack(pady=(18, 4))

        self.hr = tk.Label(root, text="--", font=("Segoe UI", 72, "bold"), bg="white", fg="#c62828")
        self.hr.pack()
        tk.Label(root, text="Heart Rate (bpm)", font=("Segoe UI", 11), bg="white", fg="#555").pack()
        self.contact = tk.Label(root, text="", font=("Segoe UI", 10), bg="white", fg="#555")
        self.contact.pack(pady=(2, 10))

        row = tk.Frame(root, bg="white")
        row.pack(pady=6)
        self.btn_connect = tk.Button(row, text="Kết nối Polar", width=14, font=("Segoe UI", 12, "bold"),
                                     bg="#1565c0", fg="white", activebackground="#0d47a1", command=self.connect)
        self.btn_connect.pack(side="left", padx=8)
        self.btn_cancel = tk.Button(row, text="Hủy", width=10, font=("Segoe UI", 12), state="disabled",
                                    command=self.cancel)
        self.btn_cancel.pack(side="left", padx=8)

        self.file = tk.Label(root, text="", font=("Segoe UI", 8), bg="white", fg="#888", wraplength=440)
        self.file.pack(side="bottom", pady=6)

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def set_status(self, text, tone):
        self.status.config(text=text, fg=COLORS[tone])

    def connect(self):
        if self.running:
            return
        self.running = True
        self.btn_connect.config(state="disabled")
        self.btn_cancel.config(state="normal")
        self.worker.start()

    def cancel(self):
        if self.running:
            self.set_status("Đang hủy…", "busy")
            self.worker.cancel()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status":
                    self.set_status(*value)
                elif kind == "success":
                    self.set_status(f"Kết nối thành công: {value}", "ok")
                elif kind == "hr":
                    if value is None:
                        self.hr.config(text="--")
                        self.contact.config(text="")
                    else:
                        hr, contact = value
                        self.hr.config(text=str(hr))
                        self.contact.config(text={"yes": "Điện cực: tiếp xúc tốt", "no": "Điện cực: KHÔNG tiếp xúc"}
                                            .get(contact, ""))
                elif kind == "file":
                    self.file.config(text=f"Lưu: {value}")
                elif kind == "stopped":
                    self.running = False
                    self.btn_connect.config(state="normal")
                    self.btn_cancel.config(state="disabled")
                    self.hr.config(text="--")
                    self.contact.config(text="")
                    self.set_status("Đã hủy kết nối", "idle")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def close(self):
        if self.running:
            self.worker.cancel()
            self.root.after(800, self.root.destroy)        # để kịp ngắt Bluetooth và đóng file
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
