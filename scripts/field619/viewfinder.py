#!/usr/bin/python3 -IB
"""Local D435i framing aid. No snapshots, files, web session or motion calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import socket
from time import monotonic


ROOT = Path.home() / "robot/grasp"
SERVICE = "311b3badaa573d67650669e5f70e237849b36b05edaf5f190d06bbb838201e29"


def read_jpeg():
    """Request only the current color JPEG from the existing local camera owner."""
    path = ROOT / ".camera.sock"
    if path.resolve() != path or not path.is_socket():
        raise ValueError("socket unavailable")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(.35)
        client.connect(str(path))
        client.sendall(b"jpeg\n")
        with client.makefile("rb") as stream:
            row = json.loads(stream.readline(2048))
            if not isinstance(row, dict) or row.get("online") is not True:
                raise ValueError("offline")
            length, stamp, number = row["jpg"], row["stamp"], row["number"]
            if (type(length) is not int or not 0 < length < 4_000_000 or row.get("png") != 0
                    or type(number) is not int or number <= 0 or type(stamp) not in (float, int)
                    or not math.isfinite(stamp) or not 0 <= monotonic() - stamp <= .5):
                raise ValueError("stale or invalid")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("incomplete")
    from PIL import Image
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        if image.size != (640, 480):
            raise ValueError("unexpected image profile")
        return number, stamp, image.convert("RGB")


def display():
    import tkinter as tk
    from PIL import ImageTk

    win = tk.Tk()
    win.title("619  ·  D435i 实时取景  |  只读")
    win.configure(bg="#10161d")
    win.resizable(False, False)
    w, h = (960, 720) if win.winfo_screenheight() >= 870 and win.winfo_screenwidth() >= 1024 else (640, 480)
    status = tk.Label(win, bg="#10161d", fg="#ffc76c", text="正在等待相机", font=("Sans", 13))
    status.pack(pady=8)
    canvas = tk.Canvas(win, width=w, height=h, highlightthickness=0, bg="#18222c")
    canvas.pack()
    photo = canvas.create_image(0, 0, anchor="nw")
    guide = canvas.create_rectangle(w*.05, h*.05, w*.95, h*.95, outline="#57e5cf", dash=(6, 6), state="hidden")
    waiting = canvas.create_text(w/2, h/2, fill="#ffffff", justify="center", font=("Sans", 16),
                                 text="等待 D435i 实时画面\n连接恢复后自动显示")
    tk.Label(win, text="虚线内建议留全物体和落区   ·   空格切换参考框   ·   Esc 退出   ·   不保存画面",
             bg="#10161d", fg="#d3dee6", font=("Sans", 11)).pack(pady=8)
    pool = ThreadPoolExecutor(max_workers=1)
    active = None
    shown = None
    guides = True
    timer = None

    def toggle(event):
        nonlocal guides
        guides = not guides
        canvas.itemconfigure(guide, state="normal" if guides and shown else "hidden")

    def tick():
        nonlocal active, shown, timer
        delay = 25
        if active is None:
            active = pool.submit(read_jpeg)
        if active.done():
            try:
                number, stamp, image = active.result()
                if 0 <= monotonic() - stamp <= .5 and (not shown or number > shown[0] and stamp > shown[1]):
                    frame = ImageTk.PhotoImage(image.resize((w, h)) if w != 640 else image, master=win)
                    canvas.itemconfigure(photo, image=frame)
                    shown = number, stamp, frame
                    canvas.itemconfigure(waiting, state="hidden")
                    canvas.itemconfigure(guide, state="normal" if guides else "hidden")
                delay = 85
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                delay = 250
            active = None
        if shown and not 0 <= monotonic() - shown[1] <= .5:
            canvas.itemconfigure(photo, image="")
            canvas.itemconfigure(guide, state="hidden")
            canvas.itemconfigure(waiting, state="normal")
            shown = None
        if shown:
            status.configure(fg="#57e5cf", text=f"实时  ·  640 × 480  ·  帧 {shown[0]}  ·  {int((monotonic()-shown[1])*1000)} ms")
        else:
            status.configure(fg="#ffc76c", text="离线或画面已过期  ·  自动重连中")
        timer = win.after(delay, tick)

    win.bind("<Escape>", lambda event: win.quit())
    win.bind("<space>", toggle)
    win.protocol("WM_DELETE_WINDOW", win.quit)
    try:
        timer = win.after(0, tick)
        win.mainloop()
    finally:
        win.after_cancel(timer)
        pool.shutdown(wait=False, cancel_futures=True)
        win.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="No GUI, socket or images")
    args = parser.parse_args()
    import tkinter
    from PIL import Image, ImageTk, _imagingtk
    source = ROOT / "camera/service.py"
    if source.resolve() != source or sha256(source.read_bytes()).hexdigest() != SERVICE:
        raise SystemExit("相机服务代码变化，请复核")
    if args.check:
        print("imports_ok", tkinter.Tcl().eval("info patchlevel"), "no image requested")
        return
    display()


if __name__ == "__main__":
    main()
