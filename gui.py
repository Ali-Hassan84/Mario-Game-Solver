import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from src.level import COLORS, GRID_COLUMNS, GRID_ROWS, TILE_SIZE, load_level, new_grid, save_level


PROJECT_DIR = Path(__file__).resolve().parent
LEVEL_FILES = (("Custom levels", "*.json"), ("All files", "*.*"))


def buttons(parent, *items):
    for label, callback in items:
        ttk.Button(parent, text=label, command=callback).pack(side="left", padx=3)


def field(parent, label, variable, choices=None, browse=None):
    row = parent.grid_size()[1]
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
    if choices:
        widget = ttk.Combobox(parent, textvariable=variable, values=choices, width=12)
    else:
        widget = ttk.Entry(parent, textvariable=variable, width=12)
    widget.grid(row=row, column=1, sticky="ew" if browse else "w", pady=3)
    if browse:
        parent.columnconfigure(1, weight=1)
        ttk.Button(parent, text="Browse", command=browse).grid(row=row, column=2, padx=6)


def log_box(parent, height):
    log = tk.Text(parent, height=height)
    log.pack(fill="both", expand=True, padx=12, pady=(0, 12))
    return log


def format_duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


class MarioSolverGUI:
    def __init__(self, root):
        self.root = root
        root.title("Mario PPO Solver")
        root.geometry("940x720")
        root.protocol("WM_DELETE_WINDOW", self._close)
        self.process = None
        self.autosave_timer = None
        self.level_dirty = False

        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)
        existing = ttk.Frame(notebook)
        editor = ttk.Frame(notebook)
        notebook.add(existing, text="Existing Levels")
        notebook.add(editor, text="Custom Level Editor")
        self._build_existing_tab(existing)
        self._build_editor_tab(editor)

    def _build_existing_tab(self, tab):
        settings = ttk.LabelFrame(tab, text="Run settings", padding=12)
        settings.pack(fill="x", padx=12, pady=12)
        self.world = tk.StringVar(value="1")
        self.stage = tk.StringVar(value="1")
        self.action_type = tk.StringVar(value="simple")
        self.mode = tk.StringVar(value="test")
        self.lr = tk.StringVar(value="1e-4")
        self.saved_path = tk.StringVar(value=PROJECT_DIR / "trained_models")
        self.output_path = tk.StringVar(value=PROJECT_DIR / "output")

        field(settings, "World", self.world, list(range(1, 9)))
        field(settings, "Stage", self.stage, list(range(1, 5)))
        field(settings, "Action type", self.action_type, ("simple", "right", "complex"))
        field(settings, "Mode", self.mode, ("test", "train"))
        field(settings, "Learning rate", self.lr)
        field(settings, "Models folder", self.saved_path, browse=lambda: self._browse(self.saved_path))
        field(settings, "Output folder", self.output_path, browse=lambda: self._browse(self.output_path))

        row = ttk.Frame(settings)
        row.grid(row=7, columnspan=3, pady=(12, 0))
        buttons(row, ("Start", self._start_existing), ("Stop", self._stop_process))
        self.existing_status = tk.StringVar(value="Ready")
        ttk.Label(settings, textvariable=self.existing_status).grid(row=8, columnspan=3, pady=(8, 0))
        self.existing_log = log_box(tab, 18)

    def _build_editor_tab(self, tab):
        top = ttk.Frame(tab)
        top.pack(fill="x", padx=12, pady=8)
        self.current_tile = tk.StringVar(value="ground")
        palette = ttk.LabelFrame(top, text="Tile palette", padding=6)
        palette.pack(side="left")
        for tile in COLORS:
            option = ttk.Radiobutton(palette, text=tile, variable=self.current_tile, value=tile)
            option.pack(side="left", padx=3)

        files = ttk.Frame(top)
        files.pack(side="right")
        buttons(files, ("New", self._new_level), ("Load", self._load_level), ("Save", self._save_level))
        self.autosave_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(files, text="Autosave", variable=self.autosave_enabled,
                        command=self._schedule_autosave).pack(side="left", padx=6)

        self.canvas = tk.Canvas(tab, width=GRID_COLUMNS * TILE_SIZE,
                                height=GRID_ROWS * TILE_SIZE, bg="#202020")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._paint_tile)
        self.canvas.bind("<B1-Motion>", self._paint_tile)

        settings = ttk.LabelFrame(tab, text="Custom level", padding=8)
        settings.pack(fill="x", padx=12, pady=8)
        self.level_path = tk.StringVar(value=PROJECT_DIR / "default.json")
        self.custom_model_path = tk.StringVar(value=PROJECT_DIR / "custom_models/ppo_custom")
        self.custom_base_model_path = tk.StringVar(value=PROJECT_DIR / "trained_models/ppo_super_mario_bros_1_1")
        self.custom_output_path = tk.StringVar(value=PROJECT_DIR / "output/custom_level.mp4")
        field(settings, "Level", self.level_path, browse=self._load_level)
        field(settings, "Model", self.custom_model_path, browse=lambda: self._browse(self.custom_model_path))
        field(settings, "Base model", self.custom_base_model_path,
              browse=lambda: self._browse(self.custom_base_model_path))
        field(settings, "Output", self.custom_output_path, browse=lambda: self._browse(self.custom_output_path))

        controls = ttk.Frame(settings)
        controls.grid(row=4, columnspan=3, pady=6)
        self.custom_control = tk.StringVar(value="agent")
        self.custom_train_steps = tk.StringVar(value="100000")
        ttk.Label(controls, text="Control").pack(side="left", padx=6)
        ttk.Combobox(controls, textvariable=self.custom_control, values=("agent", "manual", "right"),
                     state="readonly", width=12).pack(side="left")
        ttk.Label(controls, text="Training steps").pack(side="left", padx=6)
        ttk.Entry(controls, textvariable=self.custom_train_steps, width=10).pack(side="left")

        row = ttk.Frame(settings)
        row.grid(row=5, columnspan=3)
        buttons(row, ("Run Agent", self._run_custom_agent), ("Train Custom", self._train_custom),
                ("Stop", self._stop_process))
        self.editor_status = tk.StringVar(value="Ready")
        ttk.Label(settings, textvariable=self.editor_status).grid(row=6, columnspan=3, pady=4)
        self.training_progress = tk.IntVar()
        self.training_progress_label = tk.StringVar(value="No training in progress")
        progress = ttk.Frame(settings)
        progress.grid(row=7, columnspan=3, sticky="ew")
        ttk.Progressbar(progress, variable=self.training_progress).pack(side="left", fill="x", expand=True)
        ttk.Label(progress, textvariable=self.training_progress_label).pack(side="left", padx=8)
        self.editor_log = log_box(tab, 8)

        self.tiles = new_grid()
        if Path(self.level_path.get()).is_file():
            self._load_level_from_path(self.level_path.get())
        else:
            self.level_dirty = True
            self._draw_grid()

    def _browse(self, variable):
        path = Path(variable.get())
        if variable in (self.saved_path, self.output_path):
            selected = filedialog.askdirectory(initialdir=path)
        elif variable == self.custom_output_path:
            selected = filedialog.asksaveasfilename(initialdir=path.parent, defaultextension=".mp4",
                                                    filetypes=(("MP4 video", "*.mp4"),))
        else:
            selected = filedialog.askopenfilename(initialdir=path.parent)
        if selected:
            variable.set(selected)

    def _new_level(self):
        self.tiles = new_grid()
        self._draw_grid()
        self.level_dirty = True
        self.editor_status.set("New level created")
        self._schedule_autosave()

    def _paint_tile(self, event):
        col, row = event.x // TILE_SIZE, event.y // TILE_SIZE
        if 0 <= col < GRID_COLUMNS and 0 <= row < GRID_ROWS:
            self.tiles[row][col] = self.current_tile.get()
            self._draw_grid()
            self.level_dirty = True
            self._schedule_autosave()

    def _draw_grid(self):
        self.canvas.delete("all")
        for row, tiles in enumerate(self.tiles):
            for col, tile in enumerate(tiles):
                x, y = col * TILE_SIZE, row * TILE_SIZE
                self.canvas.create_rectangle(x, y, x + TILE_SIZE, y + TILE_SIZE,
                                             fill=COLORS[tile], outline="#505050")
                if tile == "start":
                    self.canvas.create_text(x + 8, y + 8, text="S", fill="white")
                if tile == "goal":
                    self.canvas.create_text(x + 8, y + 8, text="G", fill="black")

    def _load_level(self):
        path = filedialog.askopenfilename(initialdir=Path(self.level_path.get()).parent,
                                          filetypes=LEVEL_FILES)
        if path:
            self._load_level_from_path(path)

    def _load_level_from_path(self, path):
        try:
            self.tiles = load_level(path)["tiles"]
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not load level", str(error))
            return
        self.level_path.set(path)
        self.level_dirty = False
        self._draw_grid()
        self.editor_status.set(f"Loaded {path}")

    def _save_level(self):
        current = Path(self.level_path.get())
        path = filedialog.asksaveasfilename(initialdir=current.parent, initialfile=current.name,
                                           defaultextension=".json", filetypes=LEVEL_FILES)
        if path:
            self._write_level(path)

    def _write_level(self, path, autosave=False):
        try:
            save_level(path, self.tiles)
        except (OSError, ValueError) as error:
            self.editor_status.set(f"Save failed: {error}")
            if not autosave:
                messagebox.showerror("Could not save level", str(error))
            return False
        self.level_path.set(path)
        self.level_dirty = False
        self.editor_status.set(f"Autosaved {path}" if autosave else f"Saved {path}")
        return True

    def _schedule_autosave(self):
        if self.autosave_timer:
            self.root.after_cancel(self.autosave_timer)
            self.autosave_timer = None
        if self.autosave_enabled.get() and self.level_dirty:
            self.autosave_timer = self.root.after(350, self._perform_autosave)

    def _perform_autosave(self):
        self.autosave_timer = None
        if self.level_dirty and self.autosave_enabled.get():
            self._write_level(self.level_path.get(), autosave=True)

    def _prepare_level_for_run(self):
        path = self.level_path.get()
        if self.level_dirty:
            if not self.autosave_enabled.get():
                messagebox.showerror("Unsaved changes", "Enable Autosave or click Save before running.")
                return None
            if not self._write_level(path):
                return None
        if not Path(path).is_file():
            messagebox.showerror("Level not found", "Save or select a custom level first.")
            return None
        return path

    def _busy(self):
        if self.process is None:
            return False
        messagebox.showwarning("Process running", "Stop the current process before starting another.")
        return True

    def _start_existing(self):
        if self._busy():
            return
        args = ["--world", self.world.get(), "--stage", self.stage.get(),
                "--action_type", self.action_type.get(), "--saved_path", self.saved_path.get()]
        if self.mode.get() == "test":
            script = "test.py"
            args.extend(["--output_path", self.output_path.get()])
        else:
            script = "train.py"
            args.extend(["--lr", self.lr.get()])
        self._launch(script, args, self.existing_log, self.existing_status)

    def _run_custom_agent(self):
        if self._busy():
            return
        level = self._prepare_level_for_run()
        if level:
            args = ["--level", level, "--model", self.custom_model_path.get(),
                    "--output", self.custom_output_path.get(), "--control", self.custom_control.get()]
            self._launch("custom_test.py", args, self.editor_log, self.editor_status)

    def _train_custom(self):
        if self._busy():
            return
        level = self._prepare_level_for_run()
        if not level:
            return
        try:
            steps = int(self.custom_train_steps.get())
            if steps <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid training steps", "Enter a positive integer.")
            return
        args = ["--level", level, "--model", self.custom_model_path.get(),
                "--base-model", self.custom_base_model_path.get(), "--num-steps", str(steps)]
        self._launch("custom_train.py", args, self.editor_log, self.editor_status)

    def _launch(self, script, args, log, status):
        log.delete("1.0", "end")
        try:
            process = subprocess.Popen(
                [sys.executable, "-u", script, *args], cwd=PROJECT_DIR,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
        except OSError as error:
            status.set("Failed to start")
            messagebox.showerror("Could not start process", str(error))
            return

        self.process = process
        status.set("Running")
        training = script == "custom_train.py"
        if training:
            self.training_start_time = time.monotonic()
            self.training_progress.set(0)
            self.training_progress_label.set("0% | estimating time")

        def read_output():
            for line in process.stdout:
                self.root.after(0, self._show_line, log, line, training)
            self.root.after(0, self._process_finished, process.wait(), status, training)

        threading.Thread(target=read_output, daemon=True).start()

    def _show_line(self, log, line, training):
        log.insert("end", line)
        log.see("end")
        if training:
            match = re.search(r"PROGRESS:\s*(\d+)/(\d+)", line)
            if match:
                self._update_training_progress(int(match[1]), int(match[2]))

    def _update_training_progress(self, current, total):
        if current <= 0 or total <= 0:
            return
        percent = min(100, current * 100 // total)
        elapsed = time.monotonic() - self.training_start_time
        remaining = elapsed * (total - current) / current
        self.training_progress.set(percent)
        self.training_progress_label.set(
            f"{percent}% | elapsed {format_duration(elapsed)} | ETA {format_duration(remaining)}"
        )

    def _process_finished(self, code, status, training):
        self.process = None
        status.set(f"Finished with exit code {code}")
        if training:
            if code == 0:
                elapsed = format_duration(time.monotonic() - self.training_start_time)
                self.training_progress.set(100)
                self.training_progress_label.set(f"100% | elapsed {elapsed} | complete")
            else:
                self.training_progress_label.set(f"Training stopped | exit code {code}")

    def _stop_process(self):
        if self.process:
            self.process.terminate()

    def _close(self):
        if self.autosave_timer:
            self.root.after_cancel(self.autosave_timer)
        self._stop_process()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    MarioSolverGUI(root)
    root.mainloop()
