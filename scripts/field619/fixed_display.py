"""One display per process. Only images, display instructions and UI events cross the pipes.

This file runs by absolute path in isolated Python. It does not import the host,
camera, controller or a worker pool. All Tcl objects live on its main thread.
"""
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
import os
import sys
from time import monotonic, time_ns


def _emit(**event):
    print(json.dumps(event, allow_nan=False, separators=(",", ":")), flush=True)


def _image(stream):
    header = stream.read(4)
    size = int.from_bytes(header, "big")
    if len(header) != 4 or not 0 < size <= 16_777_216:
        raise ValueError("invalid_viewer_frame")
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("truncated_viewer_frame")
    return raw


def _confirm(window, config, scope):
    """No default button, keyboard shortcut or approval on a queued release."""
    import tkinter as tk

    stage = config["stage"]
    tk.Label(window, text=stage, font=("TkDefaultFont", 16, "bold"), wraplength=600).pack(pady=8)
    tk.Label(window, text=config["ref"], wraplength=600, fg="#334559").pack()
    tk.Label(window, text=config["notice"], justify="left", wraplength=590).pack(padx=20, pady=15)
    tk.Button(window, text="取消本步  Esc", command=window.quit).pack(side="left", padx=16, pady=12)
    normal = "按住 0.6 秒确认本步"
    pad = tk.Label(window, text=normal, bg="#184567", fg="white", width=28, height=3, cursor="hand2")
    pad.pack(side="right", padx=16, pady=12)
    result = down = timer = None
    delay = config["hold_ms"]

    def active(event):
        target = window.focus_displayof()
        return (not event.send_event and pad.winfo_viewable() and target is not None
                and target.winfo_toplevel() is window
                and 0 <= event.x < pad.winfo_width() and 0 <= event.y < pad.winfo_height())

    def reset(event=None):
        nonlocal down, timer
        if timer is not None:
            window.after_cancel(timer)
        down = timer = None
        pad.configure(text=normal, bg="#184567")

    def press(event):
        nonlocal down, timer
        reset()
        if active(event):
            down = monotonic()
            pad.configure(text="继续按住…")
            timer = window.after(delay, lambda: pad.configure(text="松开确认本步", bg="#116340"))

    def release(event):
        nonlocal result
        up = monotonic()
        if down is not None and (up - down) * 1000 >= delay and active(event):
            result = dict(event="confirmed", scope=scope, down=down, up=up)
            window.quit()
        reset()

    pad.bind("<ButtonPress-1>", press)
    pad.bind("<ButtonRelease-1>", release)
    pad.bind("<Leave>", reset)
    window.bind("<FocusOut>", reset)
    window.mainloop()
    return result or dict(event="cancelled")


def _review(window, stream, config):
    import tkinter as tk
    from PIL import Image, ImageOps, ImageTk

    raw = _image(stream)
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as source:
        if config["sample"]:
            source = ImageOps.exif_transpose(source)
            source.thumbnail((960, 640))
        elif source.size != (640, 480):
            raise ValueError("unexpected_view_size")
        photo = ImageTk.PhotoImage(source, master=window)
    tk.Label(window, image=photo).pack()
    tk.Label(window, text=config["notice"], wraplength=635).pack()
    accepted = []

    def choose(value):
        accepted.append(value)
        window.quit()

    for value, label in config["options"]:
        tk.Button(window, text=label, command=lambda v=value: choose(v)).pack(side="left")
    if config["cancel"]:
        tk.Button(window, text="不确定或取消", command=window.quit).pack(side="right")
    window.mainloop()
    if len(accepted) != 1:
        return dict(event="cancelled")
    return dict(event="review", image=sha256(raw).hexdigest(), choice=accepted[0])


def _select(window, stream, config):
    import tkinter as tk
    from PIL import Image, ImageTk

    window.resizable(False, False)
    status = tk.Label(window, text="正在显示首帧，尚未开始计时", bg="#163b58", fg="white", pady=5)
    status.pack(fill="x")
    canvas = tk.Canvas(window, width=640, height=480, borderwidth=0, highlightthickness=0)
    canvas.pack()
    tk.Label(window, text=config["notice"], wraplength=635).pack()
    layer = canvas.create_image(0, 0, anchor="nw")
    guide = canvas.create_rectangle(0, 0, 0, 0, outline="#1cffc0", width=2)
    assisted = config.get("assisted", False)
    suggestion = None
    if assisted:
        dot = canvas.create_oval(0, 0, 0, 0, fill="#ff7300", outline="white", width=2, state="hidden")
        pad = tk.Label(window, text="暂无可确认的建议", bg="#555555", fg="white", height=2)
        pad.pack(fill="x")
    display = result = anchor = box = None
    deadline = timer = last_label = None
    tip = "核对当前绿框和橙点，仅通过下方按钮确认" if assisted else "按住右键拖框，松开后左击框内选点"
    sequence = 0

    def tick():
        nonlocal timer, last_label
        remaining = deadline - monotonic()
        if remaining <= 0:
            window.quit()
            return
        label = f"剩余 {ceil(remaining)} 秒   |   {tip}   |   Esc 取消选点"
        if label != last_label:
            status.configure(text=label, bg="#992e22" if remaining <= 5 else "#163b58")
            last_label = label
        timer = window.after(max(1, min(100, ceil(remaining * 1000))), tick)

    def frame(*_):
        nonlocal display, sequence, deadline, suggestion
        ack = {}
        if assisted:
            overlay = _image(stream)
            ack["overlay"] = sha256(overlay).hexdigest()
            suggestion = json.loads(overlay)
            if suggestion["decision"] == "candidate":
                x, y = suggestion["x"], suggestion["y"]
                canvas.coords(guide, *suggestion["bbox_xyxy"])
                canvas.coords(dot, x-5, y-5, x+5, y+5)
                canvas.itemconfigure(guide, state="normal")
                canvas.itemconfigure(dot, state="normal")
                pad.configure(text="确认并提交当前 Agent 建议点", bg="#184567", cursor="hand2")
            else:
                suggestion = None
                canvas.itemconfigure(guide, state="hidden")
                canvas.itemconfigure(dot, state="hidden")
                pad.configure(text="暂无可确认的建议，等待新画面或按 Esc 取消", bg="#555555", cursor="")
        raw = _image(stream)
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            if image.size != (640, 480):
                raise ValueError("unexpected_view_size")
            photo = ImageTk.PhotoImage(image, master=window)
        canvas.itemconfigure(layer, image=photo)
        canvas.update_idletasks()
        display = photo  # keep the rendered frame alive until its replacement
        sequence += 1
        shown = monotonic()
        if deadline is None:
            if not canvas.winfo_viewable():
                raise ValueError("first_frame_hidden")
            deadline = shown + config["seconds"]
            _emit(event="ready", started_s=shown)
            tick()
        _emit(event="shown", number=sequence, image=sha256(raw).hexdigest(), displayed_s=shown, **ack)

    def start(event):
        nonlocal anchor, box, tip
        if display is None:
            return
        tip = "拖框中，松开右键完成框选"
        anchor, box = (event.x, event.y), None
        canvas.coords(guide, *anchor, *anchor)

    def resize(event, *, finish=False):
        nonlocal anchor, box, tip
        if anchor is not None:
            x, y = anchor
            box = [min(x, event.x), min(y, event.y), max(x, event.x), max(y, event.y)]
            canvas.coords(guide, *box)
            if finish:
                anchor = None
                if not (0 <= box[0] < box[2] < 640 and 0 <= box[1] < box[3] < 480):
                    box = None
                    canvas.coords(guide, 0, 0, 0, 0)
                    tip = "框选无效，请在图内重新右键拖框"
                else:
                    tip = "框选完成，左击框内提交，右键可重画"

    def choose(event):
        nonlocal result, tip
        if deadline is None:
            return
        when, ns = monotonic(), time_ns()
        if when >= deadline:
            window.quit()
        elif not box or anchor is not None:
            tip = "还没有完成框选，请先右键拖框"
        elif result is None:
            # The host still rejects an out-of-box selection as terminal.
            result = dict(event="pick", number=sequence, x=event.x, y=event.y, bbox_xyxy=list(box),
                          clicked_s=when, clicked_ns=ns)
            window.quit()

    def confirm_proposal(event):
        nonlocal result
        if (deadline is None or suggestion is None or result is not None
                or event.send_event or not pad.winfo_viewable() or not canvas.winfo_viewable()):
            return
        when, ns = monotonic(), time_ns()
        if when < deadline:
            result = dict(event="confirm_proposal", number=sequence, x=suggestion["x"], y=suggestion["y"],
                          bbox_xyxy=suggestion["bbox_xyxy"], clicked_s=when, clicked_ns=ns)
        window.quit()

    if assisted:
        # One press selects this displayed proposal. A release must never
        # confirm a later proposal when the image refreshed during the press.
        pad.bind("<ButtonPress-1>", confirm_proposal)
    else:
        canvas.bind("<ButtonPress-3>", start)
        canvas.bind("<B3-Motion>", resize)
        canvas.bind("<ButtonRelease-3>", lambda event: resize(event, finish=True))
        canvas.bind("<ButtonPress-1>", choose)
    # Map before servicing a readable pipe. Under a window manager this can
    # require more than an idle redraw. Startup is bounded by the host.
    window.wait_visibility(canvas)
    # Linux Tk dispatches readable pipe events on this same thread. The host
    # sends exactly one frame after each acknowledgment, never a backlog.
    window.tk.createfilehandler(stream, tk.READABLE, frame)
    try:
        _emit(event="opening")
        window.mainloop()
        if timer is not None:
            window.after_cancel(timer)
    finally:
        window.tk.deletefilehandler(stream)
    return result or dict(event="preview_timeout" if deadline is not None and monotonic() >= deadline else "cancelled")


def main():
    import tkinter as tk
    stream = sys.stdin.buffer
    line = stream.readline(8192)
    config = json.loads(line)
    window = tk.Tk()
    errors = []

    def fail(kind, error, trace):
        errors.append(kind.__name__)
        window.quit()

    try:
        parent = os.getppid()

        def watch_owner():
            if os.getppid() != parent:
                window.quit()
            else:
                window.after(300, watch_owner)

        window.title(config["title"])
        window.protocol("WM_DELETE_WINDOW", window.quit)
        window.bind("<Escape>", lambda event: window.quit())
        window.report_callback_exception = fail
        watch_owner()
        if config["mode"] == "confirm":
            result = _confirm(window, config, sha256(line).hexdigest())
        else:
            result = {"review": _review, "select": _select}[config["mode"]](window, stream, config)
    finally:
        window.destroy()
        del window.report_callback_exception
    if errors:
        raise ValueError("viewer_callback_failed")
    _emit(**result)


if __name__ == "__main__":
    main()
