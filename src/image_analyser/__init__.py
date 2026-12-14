import math
import sys
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np

IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else "puzzle.jpg"
VIEW_W = 1380
VIEW_H = 810
KERNEL_SIZE = 5
DEFAULT_THRESH = 28
MIN_AREA = 12
EDGE_MARGIN = 6
HEADER_H = 28
GAP = 10
PAN_STEP_PX = 90


def bgr_to_photoimage(bgr: np.ndarray) -> tk.PhotoImage:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode frame for Tkinter display.")
    return tk.PhotoImage(data=buf.tobytes())


def auto_detect_panels(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect equal-sized grid panels by sweeping thresholds and clustering matching rectangles."""
    h_img, w_img = img.shape[:2]
    total_area = h_img * w_img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    best_cluster: list[tuple[int, int, int, int]] = []

    for thresh in range(200, 253, 3):
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rects = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect = w / max(h, 1)
            if 0.03 * total_area <= area <= 0.45 * total_area and 0.55 <= aspect <= 2.2:
                rects.append((x, y, w, h))

        if len(rects) < 2:
            continue

        for ref in rects:
            _, _, rw, rh = ref
            cluster = [
                r for r in rects
                if abs(r[2] - rw) <= 0.10 * rw and abs(r[3] - rh) <= 0.10 * rh
            ]
            if len(cluster) > len(best_cluster) or (
                len(cluster) == len(best_cluster)
                and len(cluster) > 0
                and sum(r[2] * r[3] for r in cluster) > sum(r[2] * r[3] for r in best_cluster)
            ):
                best_cluster = cluster

    if len(best_cluster) < 2:
        return []

    med_h = int(np.median([b[3] for b in best_cluster]))
    best_cluster.sort(key=lambda b: (b[1] // max(med_h // 2, 1), b[0]))
    return best_cluster


def make_gaussian_kernel(size: int) -> np.ndarray:
    g1d = cv2.getGaussianKernel(size, 0)
    return g1d @ g1d.T


def align_to_reference(ref: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Sub-pixel align target crop to ref crop via FFT phase correlation."""
    ref_gray = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    tgt_gray = cv2.GaussianBlur(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    (dx, dy), _ = cv2.phaseCorrelate(np.float32(ref_gray), np.float32(tgt_gray))
    h, w = ref.shape[:2]

    best_aligned = target
    best_err = float(np.mean(cv2.absdiff(ref_gray, tgt_gray)))

    for sx, sy in [(dx, dy), (-dx, -dy)]:
        M = np.float32([[1, 0, sx], [0, 1, sy]])
        cand_gray = cv2.warpAffine(tgt_gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        err = float(np.mean(cv2.absdiff(ref_gray, cand_gray)))
        if err < best_err:
            best_err = err
            best_aligned = cv2.warpAffine(target, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return best_aligned


class DisparityBoardApp:
    def __init__(self, root: tk.Tk, img: np.ndarray):
        self.root = root
        self.img = img
        self.orig_h, self.orig_w = img.shape[:2]

        self.zoom = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 12.0
        self.pan_x = 0.0
        self.pan_y = 0.0

        self.panning = False
        self.pan_anchor_canvas = (0, 0)
        self.pan_anchor_pos = (0.0, 0.0)
        self.rclick_start = (0, 0)
        self.rclick_dragged = False

        self.mode = "select"
        self.rois: list[tuple[int, int, int, int]] = []
        self.drawing = False
        self.draw_start = (0, 0)   # Full-image coords
        self.draw_curr = (0, 0)    # Full-image coords
        self.mouse_full = (-1, -1)

        self.panels: list[dict] = []  # {"orig_idx": int, "img": ndarray, "notes": list[dict]}
        self.global_diff: np.ndarray | None = None
        self.change_boxes: list[tuple[int, int, int, int]] = []
        self.threshold = DEFAULT_THRESH
        self.show_highlights = True
        self.selected_slot = 0

        self.full_board_bgr: np.ndarray | None = None
        self.tile_w = 0
        self.tile_h = 0
        self.grid_cols = 3
        self.slot_rects: list[tuple[int, int, int, int]] = []

        self.drag_panel_from: int | None = None
        self.drag_note: tuple[int, dict, float, float] | None = None
        self.active_entry: tk.Entry | None = None
        self.photo: tk.PhotoImage | None = None

        self.root.title("Multi-Image Disparity & Timeline Board (Zoomable)")
        self.root.configure(bg="#1e1e1e")

        self.toolbar = tk.Frame(self.root, bg="#252526", pady=6, padx=8)
        self.toolbar.pack(fill=tk.X)

        self.status_var = tk.StringVar()
        self.status_lbl = tk.Label(
            self.toolbar, textvariable=self.status_var, fg="#ffffff",
            bg="#252526", font=("Segoe UI", 9, "bold")
        )
        self.status_lbl.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_frame = tk.Frame(self.toolbar, bg="#252526")
        self.btn_frame.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(
            self.root, width=VIEW_W, height=VIEW_H,
            bg="#141414", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack()

        self.canvas.bind("<ButtonPress-1>", self.on_left_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_left_up)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)

        self.canvas.bind("<ButtonPress-2>", self.on_pan_start)
        self.canvas.bind("<B2-Motion>", self.on_pan_move)
        self.canvas.bind("<ButtonRelease-2>", self.on_pan_end)

        self.canvas.bind("<ButtonPress-3>", self.on_right_down)
        self.canvas.bind("<B3-Motion>", self.on_right_move)
        self.canvas.bind("<ButtonRelease-3>", self.on_right_up)

        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.zoom_at(e.x, e.y, 1.25))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_at(e.x, e.y, 1 / 1.25))

        self.root.bind("<KeyPress>", self.on_key)

        self.enter_select_mode()
        self.root.lift()
        self.root.focus_force()

    def set_buttons(self, specs: list[tuple[str, callable, str]]):
        for w in self.btn_frame.winfo_children():
            w.destroy()
        for text, cmd, bg in specs:
            tk.Button(
                self.btn_frame, text=text, command=cmd, bg=bg, fg="#ffffff",
                activebackground="#444444", activeforeground="#ffffff",
                relief=tk.FLAT, padx=7, pady=3, font=("Segoe UI", 8, "bold"),
                takefocus=0
            ).pack(side=tk.LEFT, padx=2)

    def active_source_size(self) -> tuple[int, int]:
        if self.mode == "board" and self.full_board_bgr is not None:
            h, w = self.full_board_bgr.shape[:2]
            return w, h
        return self.orig_w, self.orig_h

    def canvas_to_full(self, cx: float, cy: float) -> tuple[float, float]:
        return self.pan_x + cx / self.zoom, self.pan_y + cy / self.zoom

    def full_to_canvas(self, fx: float, fy: float) -> tuple[float, float]:
        return (fx - self.pan_x) * self.zoom, (fy - self.pan_y) * self.zoom

    def clamp_pan(self):
        src_w, src_h = self.active_source_size()
        vis_w = VIEW_W / self.zoom
        vis_h = VIEW_H / self.zoom

        if vis_w >= src_w:
            self.pan_x = -(vis_w - src_w) / 2.0
        else:
            margin_x = vis_w * 0.15
            self.pan_x = float(np.clip(self.pan_x, -margin_x, src_w - vis_w + margin_x))

        if vis_h >= src_h:
            self.pan_y = -(vis_h - src_h) / 2.0
        else:
            margin_y = vis_h * 0.15
            self.pan_y = float(np.clip(self.pan_y, -margin_y, src_h - vis_h + margin_y))

    def pan_by(self, dx_canvas: float, dy_canvas: float):
        self.close_note_editor()
        self.pan_x += dx_canvas / self.zoom
        self.pan_y += dy_canvas / self.zoom
        self.clamp_pan()
        self.render()

    def reset_view(self, mode: str = "fit"):
        self.close_note_editor()
        src_w, src_h = self.active_source_size()
        fit_z = min(VIEW_W / max(src_w, 1), VIEW_H / max(src_h, 1))
        self.min_zoom = min(fit_z * 0.75, 0.2)
        self.zoom = fit_z if mode == "fit" else 1.0
        self.pan_x = (src_w - VIEW_W / self.zoom) / 2.0
        self.pan_y = (src_h - VIEW_H / self.zoom) / 2.0
        self.clamp_pan()
        self.render()

    def zoom_at(self, cx: float, cy: float, factor: float):
        self.close_note_editor()
        fx, fy = self.canvas_to_full(cx, cy)
        new_zoom = float(np.clip(self.zoom * factor, self.min_zoom, self.max_zoom))
        if abs(new_zoom - self.zoom) < 1e-6:
            return
        self.zoom = new_zoom
        self.pan_x = fx - cx / self.zoom
        self.pan_y = fy - cy / self.zoom
        self.clamp_pan()
        self.render()

    def on_wheel(self, event):
        factor = 1.25 if event.delta > 0 else (1 / 1.25)
        self.zoom_at(event.x, event.y, factor)

    def render_viewport(self, src_bgr: np.ndarray) -> np.ndarray:
        """Crop visible region from full-res image and scale to viewport with crisp pixel zoom."""
        src_h, src_w = src_bgr.shape[:2]
        view = np.full((VIEW_H, VIEW_W, 3), 20, dtype=np.uint8)

        fx1, fy1 = self.canvas_to_full(0, 0)
        fx2, fy2 = self.canvas_to_full(VIEW_W, VIEW_H)

        sx1 = max(0, int(math.floor(fx1)))
        sy1 = max(0, int(math.floor(fy1)))
        sx2 = min(src_w, int(math.ceil(fx2)))
        sy2 = min(src_h, int(math.ceil(fy2)))

        if sx2 <= sx1 or sy2 <= sy1:
            return view

        crop = src_bgr[sy1:sy2, sx1:sx2]
        dx1, dy1 = self.full_to_canvas(sx1, sy1)
        dx2, dy2 = self.full_to_canvas(sx2, sy2)

        ix1 = int(round(dx1))
        iy1 = int(round(dy1))
        dest_w = max(1, int(round(dx2)) - ix1)
        dest_h = max(1, int(round(dy2)) - iy1)

        interp = cv2.INTER_NEAREST if self.zoom >= 1.35 else cv2.INTER_AREA
        resized = cv2.resize(crop, (dest_w, dest_h), interpolation=interp)

        vx1 = max(0, ix1)
        vy1 = max(0, iy1)
        vx2 = min(VIEW_W, ix1 + dest_w)
        vy2 = min(VIEW_H, iy1 + dest_h)

        if vx2 > vx1 and vy2 > vy1:
            rx1 = vx1 - ix1
            ry1 = vy1 - iy1
            view[vy1:vy2, vx1:vx2] = resized[ry1 : ry1 + (vy2 - vy1), rx1 : rx1 + (vx2 - vx1)]

        return view

    def render(self):
        if self.mode == "select":
            self.render_select()
        else:
            self.render_board()

    def enter_select_mode(self):
        self.close_note_editor()
        self.mode = "select"
        self.canvas.config(cursor="crosshair")
        self.set_buttons([
            ("Zoom -", lambda: self.zoom_at(VIEW_W / 2, VIEW_H / 2, 1 / 1.3), "#383838"),
            ("Fit (0)", lambda: self.reset_view("fit"), "#383838"),
            ("100% (1)", lambda: self.reset_view("100"), "#383838"),
            ("Zoom +", lambda: self.zoom_at(VIEW_W / 2, VIEW_H / 2, 1.3), "#383838"),
            ("Auto-Detect (A)", self.auto_detect, "#0e639c"),
            ("Undo (Z)", self.undo_roi, "#444444"),
            ("Clear (C)", self.clear_rois, "#444444"),
            ("Build Board (Enter)", self.build_board, "#2e7d32"),
        ])
        self.reset_view("fit")

    def undo_roi(self):
        if self.mode == "select" and self.rois:
            self.rois.pop()
            self.render_select()

    def clear_rois(self):
        if self.mode == "select":
            self.rois.clear()
            self.render_select()

    def auto_detect(self):
        if self.mode != "select":
            return
        detected = auto_detect_panels(self.img)
        if detected:
            self.rois = detected
            self.render_select()
        else:
            messagebox.showinfo("Auto-Detect", "Could not auto-detect grid panels. Drag boxes manually.")

    def render_select(self):
        view_bgr = self.render_viewport(self.img)
        self.photo = bgr_to_photoimage(view_bgr)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)

        mx, my = self.mouse_full
        if 0 <= mx <= self.orig_w and 0 <= my <= self.orig_h:
            cmx, cmy = self.full_to_canvas(mx, my)
            self.canvas.create_line(cmx, 0, cmx, VIEW_H, fill="#aaaaaa", dash=(3, 3))
            self.canvas.create_line(0, cmy, VIEW_W, cmy, fill="#aaaaaa", dash=(3, 3))

        for idx, (rx, ry, rw, rh) in enumerate(self.rois, start=1):
            cx1, cy1 = self.full_to_canvas(rx, ry)
            cx2, cy2 = self.full_to_canvas(rx + rw, ry + rh)
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline="#00e676", width=2)
            self.canvas.create_rectangle(cx1, cy1, cx1 + 40, cy1 + 22, fill="#00e676", outline="")
            self.canvas.create_text(
                cx1 + 20, cy1 + 11, text=f"#{idx}", fill="#000000", font=("Segoe UI", 9, "bold")
            )

        if self.drawing:
            cx1, cy1 = self.full_to_canvas(*self.draw_start)
            cx2, cy2 = self.full_to_canvas(*self.draw_curr)
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline="#ffa726", width=2)

        self.status_var.set(
            f"Zoom: {int(round(self.zoom * 100))}%  |  Selected: {len(self.rois)}  |  "
            "Scroll: Zoom • Shift+Arrows / Right-drag: Pan • Drag: Box • A: Auto-detect"
        )

    def build_board(self):
        if len(self.rois) < 2:
            messagebox.showwarning("Need 2+ Panels", "Select at least 2 panels first.")
            return

        _, _, w0, h0 = self.rois[0]
        aligned_crops = []
        for idx, (x, y, w, h) in enumerate(self.rois):
            crop = self.img[y : y + h, x : x + w]
            if (w, h) != (w0, h0):
                crop = cv2.resize(crop, (w0, h0), interpolation=cv2.INTER_AREA)
            if idx > 0:
                crop = align_to_reference(aligned_crops[0], crop)
            aligned_crops.append(crop)

        self.panels = [
            {"orig_idx": i + 1, "img": crop, "notes": []}
            for i, crop in enumerate(aligned_crops)
        ]
        self.selected_slot = 0
        self.recompute_global_changes()
        self.rebuild_full_board()

        self.mode = "board"
        self.canvas.config(cursor="arrow")
        self.set_buttons([
            ("Zoom -", lambda: self.zoom_at(VIEW_W / 2, VIEW_H / 2, 1 / 1.3), "#383838"),
            ("Fit (0)", lambda: self.reset_view("fit"), "#383838"),
            ("100% (1)", lambda: self.reset_view("100"), "#383838"),
            ("Zoom +", lambda: self.zoom_at(VIEW_W / 2, VIEW_H / 2, 1.3), "#383838"),
            ("Move ←", lambda: self.move_selected(-1), "#444444"),
            ("Move →", lambda: self.move_selected(1), "#444444"),
            ("Boxes (H)", self.toggle_highlights, "#0e639c"),
            ("Thresh -", lambda: self.adjust_thresh(-4), "#444444"),
            ("Thresh +", lambda: self.adjust_thresh(4), "#444444"),
            ("Save PNG (S)", self.save_board_png, "#2e7d32"),
            ("Re-select (B)", self.enter_select_mode, "#6a4c93"),
        ])
        self.reset_view("fit")

    def recompute_global_changes(self):
        """Convolve all N panels and find every region that differs across any pair in the stack."""
        kernel = make_gaussian_kernel(KERNEL_SIZE)
        conv_stack = np.stack(
            [cv2.filter2D(p["img"], -1, kernel).astype(np.int16) for p in self.panels],
            axis=0,
        )
        stack_range = np.max(conv_stack, axis=0) - np.min(conv_stack, axis=0)
        diff = np.max(stack_range, axis=2).astype(np.uint8)

        diff[:EDGE_MARGIN, :] = 0
        diff[-EDGE_MARGIN:, :] = 0
        diff[:, :EDGE_MARGIN] = 0
        diff[:, -EDGE_MARGIN:] = 0
        self.global_diff = diff

        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        h, w = diff.shape
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_AREA:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 4
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
            boxes.append((x1, y1, x2, y2))

        boxes.sort(key=lambda b: (b[1] // 30, b[0]))
        self.change_boxes = boxes

    def decorate_panel(self, bgr: np.ndarray, draw_boxes: bool = True) -> np.ndarray:
        out = bgr.copy()
        if draw_boxes and self.change_boxes:
            for idx, (x1, y1, x2, y2) in enumerate(self.change_boxes, start=1):
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 230, 0), 2)
                tag = f"C{idx}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(th + 4, y1)
                cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty), (0, 230, 0), -1)
                cv2.putText(
                    out, tag, (x1 + 3, ty - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
                )
        return out

    def rebuild_full_board(self):
        """Render the full-resolution 1:1 native board image so zooming reveals sharp details."""
        n = len(self.panels)
        tw, th = self.panels[0]["img"].shape[1], self.panels[0]["img"].shape[0]
        self.tile_w, self.tile_h = tw, th

        grid_rows = 2 if n >= 3 else 1
        self.grid_cols = math.ceil(n / grid_rows)
        total_cols = 1 + self.grid_cols

        bw = GAP + total_cols * (tw + GAP)
        bh = GAP + grid_rows * (HEADER_H + th + GAP)

        board = np.full((bh, bw, 3), 26, dtype=np.uint8)

        master_tile = self.decorate_panel(self.panels[0]["img"], draw_boxes=True)
        mx1, my1 = GAP, GAP
        cv2.rectangle(board, (mx1, my1), (mx1 + tw, my1 + HEADER_H), (14, 99, 156), -1)
        cv2.putText(
            board, f"ALL CHANGES ({len(self.change_boxes)} zones)", (mx1 + 8, my1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        board[my1 + HEADER_H : my1 + HEADER_H + th, mx1 : mx1 + tw] = master_tile

        if grid_rows >= 2 and self.global_diff is not None:
            hm_tile = cv2.applyColorMap(
                cv2.normalize(self.global_diff, None, 0, 255, cv2.NORM_MINMAX),
                cv2.COLORMAP_INFERNO,
            )
            hx1, hy1 = GAP, GAP + (HEADER_H + th + GAP)
            cv2.rectangle(board, (hx1, hy1), (hx1 + tw, hy1 + HEADER_H), (68, 68, 68), -1)
            cv2.putText(
                board, "COMBINED HEATMAP", (hx1 + 8, hy1 + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
            )
            board[hy1 + HEADER_H : hy1 + HEADER_H + th, hx1 : hx1 + tw] = hm_tile

        self.slot_rects = []
        for slot_idx, pdata in enumerate(self.panels):
            r = slot_idx // self.grid_cols
            c = 1 + (slot_idx % self.grid_cols)
            x1 = GAP + c * (tw + GAP)
            y1 = GAP + r * (HEADER_H + th + GAP)
            x2 = x1 + tw
            y2 = y1 + HEADER_H + th
            self.slot_rects.append((x1, y1, x2, y2))

            is_sel = (slot_idx == self.selected_slot)
            hdr_color = (46, 125, 50) if is_sel else (55, 55, 58)
            cv2.rectangle(board, (x1, y1), (x2, y1 + HEADER_H), hdr_color, -1)

            title = f"#{slot_idx + 1}  [Orig #{pdata['orig_idx']}]"
            cv2.putText(
                board, title, (x1 + 8, y1 + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA
            )
            cv2.putText(
                board, "drag header", (x2 - 86, y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA
            )

            tile = self.decorate_panel(pdata["img"], draw_boxes=self.show_highlights)
            board[y1 + HEADER_H : y2, x1 : x2] = tile

            if is_sel:
                cv2.rectangle(board, (x1, y1), (x2 - 1, y2 - 1), (76, 175, 80), 2)

        self.full_board_bgr = board

    def render_board(self):
        if self.full_board_bgr is None:
            return
        view_bgr = self.render_viewport(self.full_board_bgr)
        self.photo = bgr_to_photoimage(view_bgr)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)

        font_sz = int(np.clip(round(9 * math.sqrt(self.zoom)), 8, 16))
        for slot_idx, pdata in enumerate(self.panels):
            x1, y1, _, _ = self.slot_rects[slot_idx]
            img_y1 = y1 + HEADER_H
            for n_idx, note in enumerate(pdata["notes"]):
                full_nx = x1 + note["rx"] * self.tile_w
                full_ny = img_y1 + note["ry"] * self.tile_h
                cnx, cny = self.full_to_canvas(full_nx, full_ny)
                if not (-120 <= cnx <= VIEW_W + 120 and -60 <= cny <= VIEW_H + 60):
                    continue
                tag = f"note_{slot_idx}_{n_idx}"
                txt_id = self.canvas.create_text(
                    cnx, cny, text=note["text"], fill="#fff59d",
                    font=("Segoe UI", font_sz, "bold"), anchor=tk.CENTER, tags=("note", tag)
                )
                bbox = self.canvas.bbox(txt_id)
                if bbox:
                    pad = 4
                    bg_id = self.canvas.create_rectangle(
                        bbox[0] - pad, bbox[1] - 2, bbox[2] + pad, bbox[3] + 2,
                        fill="#111111", outline="#fbc02d", width=1, tags=("note", tag)
                    )
                    self.canvas.tag_lower(bg_id, txt_id)

        order_str = " → ".join(f"Orig#{p['orig_idx']}" for p in self.panels)
        self.status_var.set(
            f"Zoom: {int(round(self.zoom * 100))}%  |  Order: [{order_str}]  |  "
            "Scroll: Zoom • Shift+Arrows: Pan • Click: Note • Drag header: Reorder"
        )

    def move_selected(self, delta: int):
        if self.mode != "board" or not self.panels:
            return
        self.close_note_editor()
        new_idx = (self.selected_slot + delta) % len(self.panels)
        panel = self.panels.pop(self.selected_slot)
        self.panels.insert(new_idx, panel)
        self.selected_slot = new_idx
        self.rebuild_full_board()
        self.render_board()

    def toggle_highlights(self):
        if self.mode == "board":
            self.show_highlights = not self.show_highlights
            self.rebuild_full_board()
            self.render_board()

    def adjust_thresh(self, delta: int):
        if self.mode == "board":
            self.threshold = int(np.clip(self.threshold + delta, 4, 200))
            self.recompute_global_changes()
            self.rebuild_full_board()
            self.render_board()

    def save_board_png(self):
        if self.mode != "board" or self.full_board_bgr is None:
            return
        self.close_note_editor()
        export_img = self.full_board_bgr.copy()
        tw, th = self.tile_w, self.tile_h

        for slot_idx, pdata in enumerate(self.panels):
            x1, y1, _, _ = self.slot_rects[slot_idx]
            img_y1 = y1 + HEADER_H
            for note in pdata["notes"]:
                cx = int(round(x1 + note["rx"] * tw))
                cy = int(round(img_y1 + note["ry"] * th))
                text = note["text"]
                (w_txt, h_txt), baseline = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                )
                bx1 = max(x1 + 2, cx - w_txt // 2 - 6)
                by1 = max(img_y1 + 2, cy - h_txt // 2 - 4)
                bx2 = min(x1 + tw - 2, bx1 + w_txt + 12)
                by2 = min(img_y1 + th - 2, by1 + h_txt + baseline + 6)
                cv2.rectangle(export_img, (bx1, by1), (bx2, by2), (18, 18, 18), -1)
                cv2.rectangle(export_img, (bx1, by1), (bx2, by2), (45, 192, 251), 1)
                cv2.putText(
                    export_img, text, (bx1 + 6, by2 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (157, 245, 255), 2, cv2.LINE_AA
                )

        out_name = "combined_timeline_notes.png"
        cv2.imwrite(out_name, export_img)
        self.status_var.set(f"Saved full-resolution board to {out_name}")

    def hit_test_note(self, cx: int, cy: int) -> tuple[int, dict] | None:
        items = self.canvas.find_overlapping(cx - 2, cy - 2, cx + 2, cy + 2)
        for item in reversed(items):
            for t in self.canvas.gettags(item):
                if t.startswith("note_"):
                    _, s_str, n_str = t.split("_")
                    s_idx, n_idx = int(s_str), int(n_str)
                    if 0 <= s_idx < len(self.panels) and 0 <= n_idx < len(self.panels[s_idx]["notes"]):
                        return s_idx, self.panels[s_idx]["notes"][n_idx]
        return None

    def hit_test_slot(self, fx: float, fy: float) -> tuple[int, bool] | None:
        for idx, (x1, y1, x2, y2) in enumerate(self.slot_rects):
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                return idx, (fy <= y1 + HEADER_H)
        return None

    def close_note_editor(self):
        if self.active_entry is not None:
            self.active_entry.destroy()
            self.active_entry = None

    def open_note_editor(self, slot_idx: int, rx: float, ry: float, existing_note: dict | None = None):
        self.close_note_editor()
        x1, y1, _, _ = self.slot_rects[slot_idx]
        full_x = x1 + rx * self.tile_w
        full_y = y1 + HEADER_H + ry * self.tile_h
        cx, cy = self.full_to_canvas(full_x, full_y)

        entry = tk.Entry(
            self.canvas, bg="#111111", fg="#fff59d", insertbackground="#ffffff",
            font=("Segoe UI", 9, "bold"), relief=tk.SOLID, bd=1, width=22
        )
        if existing_note is not None:
            entry.insert(0, existing_note["text"])
            entry.select_range(0, tk.END)

        win_id = self.canvas.create_window(cx, cy, window=entry, anchor=tk.CENTER)
        self.active_entry = entry
        entry.focus_set()

        def commit(event=None):
            text = entry.get().strip()
            self.close_note_editor()
            if existing_note is not None:
                if text:
                    existing_note["text"] = text
                else:
                    self.panels[slot_idx]["notes"].remove(existing_note)
            elif text:
                self.panels[slot_idx]["notes"].append({"rx": rx, "ry": ry, "text": text})
            self.render_board()

        def cancel(event=None):
            self.close_note_editor()
            self.canvas.delete(win_id)
            self.render_board()

        entry.bind("<Return>", commit)
        entry.bind("<KP_Enter>", commit)
        entry.bind("<Escape>", cancel)

    def on_pan_start(self, event):
        self.close_note_editor()
        self.panning = True
        self.pan_anchor_canvas = (event.x, event.y)
        self.pan_anchor_pos = (self.pan_x, self.pan_y)
        self.canvas.config(cursor="fleur")

    def on_pan_move(self, event):
        if not self.panning:
            return
        dx = (event.x - self.pan_anchor_canvas[0]) / self.zoom
        dy = (event.y - self.pan_anchor_canvas[1]) / self.zoom
        self.pan_x = self.pan_anchor_pos[0] - dx
        self.pan_y = self.pan_anchor_pos[1] - dy
        self.clamp_pan()
        self.render()

    def on_pan_end(self, event):
        if self.panning:
            self.panning = False
            self.canvas.config(cursor="crosshair" if self.mode == "select" else "arrow")

    def on_right_down(self, event):
        self.rclick_start = (event.x, event.y)
        self.rclick_dragged = False
        self.on_pan_start(event)

    def on_right_move(self, event):
        if math.hypot(event.x - self.rclick_start[0], event.y - self.rclick_start[1]) > 4:
            self.rclick_dragged = True
        self.on_pan_move(event)

    def on_right_up(self, event):
        self.on_pan_end(event)
        if not self.rclick_dragged:
            if self.mode == "select":
                self.undo_roi()
            elif self.mode == "board":
                note_hit = self.hit_test_note(event.x, event.y)
                if note_hit is not None:
                    s_idx, note = note_hit
                    self.panels[s_idx]["notes"].remove(note)
                    self.render_board()

    def on_left_down(self, event):
        if event.state & 0x0001:
            self.on_pan_start(event)
            return

        if self.mode == "select":
            fx, fy = self.canvas_to_full(event.x, event.y)
            fx = float(np.clip(fx, 0, self.orig_w))
            fy = float(np.clip(fy, 0, self.orig_h))
            self.drawing = True
            self.draw_start = (fx, fy)
            self.draw_curr = (fx, fy)
            self.render_select()
            return

        if self.mode == "board":
            if self.active_entry is not None:
                self.close_note_editor()
                self.render_board()
                return

            note_hit = self.hit_test_note(event.x, event.y)
            if note_hit is not None:
                s_idx, note = note_hit
                self.selected_slot = s_idx
                x1, y1, _, _ = self.slot_rects[s_idx]
                full_nx = x1 + note["rx"] * self.tile_w
                full_ny = y1 + HEADER_H + note["ry"] * self.tile_h
                cnx, cny = self.full_to_canvas(full_nx, full_ny)
                self.drag_note = (s_idx, note, event.x - cnx, event.y - cny)
                return

            fx, fy = self.canvas_to_full(event.x, event.y)
            slot_hit = self.hit_test_slot(fx, fy)
            if slot_hit is not None:
                s_idx, is_hdr = slot_hit
                self.selected_slot = s_idx
                self.rebuild_full_board()
                if is_hdr:
                    self.drag_panel_from = s_idx
                    self.canvas.config(cursor="fleur")
                    self.render_board()
                else:
                    x1, y1, _, _ = self.slot_rects[s_idx]
                    rx = float(np.clip((fx - x1) / max(self.tile_w, 1), 0.04, 0.96))
                    ry = float(np.clip((fy - (y1 + HEADER_H)) / max(self.tile_h, 1), 0.05, 0.95))
                    self.render_board()
                    self.open_note_editor(s_idx, rx, ry)

    def on_mouse_move(self, event):
        if self.panning:
            self.on_pan_move(event)
            return

        if self.mode == "select":
            fx, fy = self.canvas_to_full(event.x, event.y)
            fx = float(np.clip(fx, 0, self.orig_w))
            fy = float(np.clip(fy, 0, self.orig_h))
            self.mouse_full = (fx, fy)
            if self.drawing:
                self.draw_curr = (fx, fy)
            self.render_select()
            return

        if self.mode == "board" and self.drag_note is not None:
            s_idx, note, off_x, off_y = self.drag_note
            x1, y1, _, _ = self.slot_rects[s_idx]
            fx, fy = self.canvas_to_full(event.x - off_x, event.y - off_y)
            rx = float(np.clip((fx - x1) / max(self.tile_w, 1), 0.04, 0.96))
            ry = float(np.clip((fy - (y1 + HEADER_H)) / max(self.tile_h, 1), 0.05, 0.95))
            note["rx"], note["ry"] = rx, ry
            self.render_board()

    def on_left_up(self, event):
        if self.panning:
            self.on_pan_end(event)
            return

        if self.mode == "select" and self.drawing:
            self.drawing = False
            fx, fy = self.canvas_to_full(event.x, event.y)
            fx = float(np.clip(fx, 0, self.orig_w))
            fy = float(np.clip(fy, 0, self.orig_h))
            x1, y1 = int(round(min(self.draw_start[0], fx))), int(round(min(self.draw_start[1], fy)))
            x2, y2 = int(round(max(self.draw_start[0], fx))), int(round(max(self.draw_start[1], fy)))
            rw, rh = x2 - x1, y2 - y1
            if rw >= 15 and rh >= 15:
                self.rois.append((x1, y1, rw, rh))
            self.render_select()
            return

        if self.mode == "board":
            if self.drag_note is not None:
                self.drag_note = None
                self.render_board()

            if self.drag_panel_from is not None:
                src = self.drag_panel_from
                self.drag_panel_from = None
                self.canvas.config(cursor="arrow")
                fx, fy = self.canvas_to_full(event.x, event.y)
                drop_hit = self.hit_test_slot(fx, fy)
                if drop_hit is not None:
                    dst, _ = drop_hit
                    if dst != src:
                        panel = self.panels.pop(src)
                        self.panels.insert(dst, panel)
                        self.selected_slot = dst
                        self.rebuild_full_board()
                self.render_board()

    def on_double_click(self, event):
        if self.mode == "board":
            note_hit = self.hit_test_note(event.x, event.y)
            if note_hit is not None:
                s_idx, note = note_hit
                self.open_note_editor(s_idx, note["rx"], note["ry"], existing_note=note)

    def on_key(self, event):
        if self.active_entry is not None:
            return
        key = event.keysym.lower()
        shift_held = bool(event.state & 0x0001)

        if shift_held and key in ("left", "right", "up", "down", "kp_left", "kp_right", "kp_up", "kp_down"):
            if key in ("left", "kp_left"):
                self.pan_by(-PAN_STEP_PX, 0)
            elif key in ("right", "kp_right"):
                self.pan_by(PAN_STEP_PX, 0)
            elif key in ("up", "kp_up"):
                self.pan_by(0, -PAN_STEP_PX)
            elif key in ("down", "kp_down"):
                self.pan_by(0, PAN_STEP_PX)
            return

        if key == "escape":
            self.root.destroy()
        elif key in ("plus", "equal", "kp_add"):
            self.zoom_at(VIEW_W / 2, VIEW_H / 2, 1.3)
        elif key in ("minus", "underscore", "kp_subtract"):
            self.zoom_at(VIEW_W / 2, VIEW_H / 2, 1 / 1.3)
        elif key in ("0", "kp_0"):
            self.reset_view("fit")
        elif key in ("1", "kp_1"):
            self.reset_view("100")
        elif self.mode == "select":
            if key == "a":
                self.auto_detect()
            elif key in ("z", "backspace"):
                self.undo_roi()
            elif key == "c":
                self.clear_rois()
            elif key in ("return", "kp_enter", "space"):
                self.build_board()
        elif self.mode == "board":
            if key in ("left", "bracketleft"):
                self.move_selected(-1)
            elif key in ("right", "bracketright"):
                self.move_selected(1)
            elif key == "h":
                self.toggle_highlights()
            elif key == "s":
                self.save_board_png()
            elif key == "b":
                self.enter_select_mode()


def main():
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print(f"Could not load image: {IMAGE_PATH}")
        sys.exit(1)

    root = tk.Tk()
    DisparityBoardApp(root, img)
    root.mainloop()


if __name__ == "__main__":
    main()
