import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

# 設定目錄 (可在程式內用「選擇目錄」按鈕更改)
VIDEO_DIR = r"D:\Users\BH's laptop\Documents\專題"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v", ".webm"}
FRAME_N = 75
THUMB = (260, 150)
COLORS = {"keep": "blue", "delete": "red"}


def read_frame(path, index):
    """讀取指定 index 的 frame,回傳 PIL Image 或 None。"""
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(index, 0))
        ok, frame = cap.read()
        if not ok:
            return None
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img.thumbnail(THUMB)
        return img
    finally:
        cap.release()


def get_frames(path):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    first_idx = min(FRAME_N - 1, max(total - 1, 0))
    last_idx = max(total - FRAME_N, 0)
    mid_idx = total // 2
    return (
        total,
        read_frame(path, first_idx),
        read_frame(path, mid_idx),
        read_frame(path, last_idx),
    )


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("影片檢視 / 刪除工具")
        self.geometry("1200x760")
        self.video_dir = VIDEO_DIR
        self.delete_set = []  # 待刪除路徑 (保持順序)
        self.state_of = {}  # path -> "keep" / "delete"
        self.rows = {}
        self.photos = []
        self.groups = []  # [(顯示名稱, [影片路徑])]
        self.gidx = 0
        self.gen = 0
        self.pending = []

        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=6)
        self.dir_label = ttk.Label(top, text=self.video_dir)
        self.dir_label.pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="選擇目錄", command=self.choose_dir).pack(side="right")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=8, pady=4)

        leftbox = ttk.Frame(paned)
        nav = ttk.Frame(leftbox)
        nav.pack(side="bottom", fill="x", pady=4)
        self.prev_btn = ttk.Button(nav, text="◀", width=4, command=lambda: self.go(-1))
        self.prev_btn.pack(side="left")
        self.next_btn = ttk.Button(nav, text="▶", width=4, command=lambda: self.go(1))
        self.next_btn.pack(side="right")
        self.nav_label = ttk.Label(nav, anchor="center")
        self.nav_label.pack(side="left", fill="x", expand=True)

        left = ttk.Frame(leftbox)
        left.pack(side="top", fill="both", expand=True)
        self.canvas = tk.Canvas(left, highlightthickness=0)
        sb = ttk.Scrollbar(left, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind_all(
            "<MouseWheel>",
            lambda e: self.canvas.yview_scroll(int(-e.delta / 120), "units"),
        )
        paned.add(leftbox, weight=4)

        right = ttk.LabelFrame(paned, text="刪除列表")
        self.listbox = tk.Listbox(right, selectmode="extended")
        self.listbox.pack(fill="both", expand=True, padx=6, pady=6)
        btns = ttk.Frame(right)
        btns.pack(fill="x", padx=6, pady=6)
        ttk.Button(btns, text="移出列表(保留)", command=self.restore_selected).pack(
            side="left"
        )
        ttk.Button(btns, text="刪除列表內所有影片", command=self.delete_all).pack(
            side="right"
        )
        paned.add(right, weight=1)

        self.bind("<Left>", lambda e: self.go(-1))
        self.bind("<Right>", lambda e: self.go(1))
        self.load_videos()

    def choose_dir(self):
        d = filedialog.askdirectory(initialdir=self.video_dir)
        if d:
            self.video_dir = d
            self.delete_set.clear()
            self.state_of.clear()
            self.refresh_list()
            self.load_videos()

    def load_videos(self):
        self.dir_label.config(text=self.video_dir)
        self.groups = []
        try:
            for root, dirs, files in os.walk(self.video_dir):
                dirs.sort()
                vids = sorted(
                    os.path.join(root, n)
                    for n in files
                    if os.path.splitext(n)[1].lower() in VIDEO_EXTS
                )
                if vids:
                    rel = os.path.relpath(root, self.video_dir)
                    self.groups.append(("(根目錄)" if rel == "." else rel, vids))
        except OSError as e:
            messagebox.showerror("錯誤", str(e))
        self.gidx = 0
        self.show_group()

    def go(self, step):
        n = self.gidx + step
        if 0 <= n < len(self.groups):
            self.gidx = n
            self.show_group()

    def show_group(self):
        self.gen += 1
        for w in self.inner.winfo_children():
            w.destroy()
        self.rows.clear()
        self.photos.clear()
        self.canvas.yview_moveto(0)
        if not self.groups:
            ttk.Label(self.inner, text="此目錄沒有影片").pack(padx=10, pady=10)
            self.nav_label.config(text="")
            self.prev_btn.state(["disabled"])
            self.next_btn.state(["disabled"])
            self.pending = []
            return
        name, vids = self.groups[self.gidx]
        self.nav_label.config(
            text=f"{name}  ({self.gidx + 1}/{len(self.groups)},{len(vids)} 部影片)"
        )
        self.prev_btn.state(["!disabled" if self.gidx > 0 else "disabled"])
        self.next_btn.state(
            ["!disabled" if self.gidx < len(self.groups) - 1 else "disabled"]
        )
        self.pending = list(vids)
        self.after(10, self.add_next, self.gen)

    def add_next(self, gen):
        # 逐支載入避免視窗凍結;切換子目錄後舊的載入作廢
        if gen != self.gen or not self.pending:
            return
        self.add_row(self.pending.pop(0))
        self.after(1, self.add_next, gen)

    def add_row(self, path):
        row = tk.Frame(
            self.inner,
            highlightthickness=4,
            highlightbackground=COLORS[self.state_of.get(path, "keep")],
        )
        row.pack(fill="x", padx=4, pady=4)
        total, first, mid, last = get_frames(path)
        ttk.Label(row, text=f"{os.path.basename(path)}  (共 {total} frames)").grid(
            row=0, column=0, columnspan=3, sticky="w", padx=4, pady=2
        )
        for col, (img, cap) in enumerate(
            [(first, f"第 {FRAME_N} frame"), (mid, "正中間 frame"), (last, f"倒數第 {FRAME_N} frame")]
        ):
            if img is None:
                lbl = ttk.Label(row, text="無法讀取", width=40)
            else:
                ph = ImageTk.PhotoImage(img)
                self.photos.append(ph)
                lbl = ttk.Label(row, image=ph)
            lbl.grid(row=1, column=col, padx=4)
            ttk.Label(row, text=cap).grid(row=2, column=col)
        self.bind_click(row, path)
        self.rows[path] = row

    def bind_click(self, widget, path):
        # 點擊影片區任何位置 = 切換刪除/保留
        widget.bind("<Button-1>", lambda e, p=path: self.toggle(p))
        for child in widget.winfo_children():
            self.bind_click(child, path)

    def toggle(self, path):
        if self.state_of.get(path) == "delete":
            self.keep(path)
        else:
            self.mark_delete(path)

    def paint(self, path):
        row = self.rows.get(path)
        if row is not None:
            row.configure(highlightbackground=COLORS[self.state_of.get(path, "keep")])

    def mark_delete(self, path):
        self.state_of[path] = "delete"
        if path not in self.delete_set:
            self.delete_set.append(path)
            self.refresh_list()
        self.paint(path)

    def keep(self, path):
        self.state_of[path] = "keep"
        if path in self.delete_set:
            self.delete_set.remove(path)
            self.refresh_list()
        self.paint(path)

    def refresh_list(self):
        self.listbox.delete(0, "end")
        for p in self.delete_set:
            self.listbox.insert("end", os.path.relpath(p, self.video_dir))

    def restore_selected(self):
        for i in reversed(self.listbox.curselection()):
            self.keep(self.delete_set[i])

    def delete_all(self):
        if not self.delete_set:
            return
        if not messagebox.askyesno(
            "確認", f"確定要永久刪除 {len(self.delete_set)} 個影片嗎?此動作無法復原。"
        ):
            return
        failed = []
        for p in list(self.delete_set):
            try:
                os.remove(p)
            except OSError as e:
                failed.append(f"{os.path.relpath(p, self.video_dir)}: {e}")
                continue
            self.delete_set.remove(p)
            self.state_of.pop(p, None)
            row = self.rows.pop(p, None)
            if row is not None:
                row.destroy()
            self.pending = [q for q in self.pending if q != p]
            self.groups = [
                (n, [v for v in vs if v != p]) for n, vs in self.groups
            ]
        self.groups = [(n, vs) for n, vs in self.groups if vs]
        self.gidx = min(self.gidx, max(len(self.groups) - 1, 0))
        self.refresh_list()
        self.show_group()
        if failed:
            messagebox.showerror("部分刪除失敗", "\n".join(failed))


if __name__ == "__main__":
    App().mainloop()