import json
import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from src.custom_level import COLORS, load_level


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
GRID_COLUMNS = 32
GRID_ROWS = 15
CELL_SIZE = 16
TILE_NAMES = ("empty", "ground", "brick", "question", "pipe", "start", "goal")


class MarioSolverGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Mario PPO Solver")
        self.root.geometry("940x720")
        self.process = None
        self.process_thread = None
        self.autosave_timer = None
        self.level_dirty = False
        self.training_start_time = None

        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self.existing_tab = ttk.Frame(notebook)
        self.editor_tab = ttk.Frame(notebook)
        notebook.add(self.existing_tab, text="Existing Levels")
        notebook.add(self.editor_tab, text="Custom Level Editor")

        self._build_existing_tab()
        self._build_editor_tab()

        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build_existing_tab(self):
        frame = ttk.LabelFrame(self.existing_tab, text="Run settings", padding=12)
        frame.pack(fill="x", padx=12, pady=12)

        self.world = tk.IntVar(value=1)
        self.stage = tk.IntVar(value=1)
        self.action_type = tk.StringVar(value="simple")
        self.mode = tk.StringVar(value="test")
        self.lr = tk.StringVar(value="1e-4")
        self.saved_path = tk.StringVar(value=os.path.join(PROJECT_DIR, "trained_models"))
        self.output_path = tk.StringVar(value=os.path.join(PROJECT_DIR, "output"))

        self._add_labeled(frame, "World", ttk.Combobox(frame, textvariable=self.world, values=list(range(1, 9)), width=8))
        self._add_labeled(frame, "Stage", ttk.Combobox(frame, textvariable=self.stage, values=list(range(1, 5)), width=8))
        self._add_labeled(frame, "Action type", ttk.Combobox(
            frame, textvariable=self.action_type, values=("simple", "right", "complex"), width=12))
        self._add_labeled(frame, "Mode", ttk.Combobox(frame, textvariable=self.mode, values=("test", "train"), width=10))
        self._add_labeled(frame, "Learning rate", ttk.Entry(frame, textvariable=self.lr, width=12))

        path_frame = ttk.Frame(frame)
        path_frame.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        ttk.Label(path_frame, text="Models folder").pack(side="left")
        ttk.Entry(path_frame, textvariable=self.saved_path).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(path_frame, text="Browse", command=lambda: self._browse_directory(self.saved_path)).pack(side="left")

        output_frame = ttk.Frame(frame)
        output_frame.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Label(output_frame, text="Output folder").pack(side="left")
        ttk.Entry(output_frame, textvariable=self.output_path).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(output_frame, text="Browse", command=lambda: self._browse_directory(self.output_path)).pack(side="left")

        button_frame = ttk.Frame(frame)
        button_frame.grid(row=6, column=0, columnspan=4, pady=(12, 0))
        ttk.Button(button_frame, text="Start", command=self._start_existing).pack(side="left", padx=4)
        ttk.Button(button_frame, text="Stop", command=self._stop_process).pack(side="left", padx=4)

        self.existing_status = tk.StringVar(value="Ready")
        ttk.Label(frame, textvariable=self.existing_status).grid(row=7, column=0, columnspan=4, pady=(8, 0))

        self.existing_log = tk.Text(self.existing_tab, height=18)
        self.existing_log.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def _build_editor_tab(self):
        controls = ttk.Frame(self.editor_tab)
        controls.pack(fill="x", padx=12, pady=8)

        self.current_tile = tk.StringVar(value="ground")
        palette = ttk.LabelFrame(controls, text="Tile palette", padding=6)
        palette.pack(side="left", fill="y")
        for tile in TILE_NAMES:
            ttk.Radiobutton(
                palette,
                text=tile,
                variable=self.current_tile,
                value=tile,
            ).pack(side="left", padx=3)

        action_frame = ttk.Frame(controls)
        action_frame.pack(side="right")
        ttk.Button(action_frame, text="New", command=self._new_level).pack(side="left", padx=2)
        ttk.Button(action_frame, text="Load", command=self._load_level).pack(side="left", padx=2)
        ttk.Button(action_frame, text="Save", command=self._save_level).pack(side="left", padx=2)
        self.autosave_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            action_frame,
            text="Autosave",
            variable=self.autosave_enabled,
            command=self._autosave_toggled,
        ).pack(side="left", padx=(12, 2))

        canvas_frame = ttk.Frame(self.editor_tab)
        canvas_frame.pack(fill="both", expand=True, padx=12)
        self.canvas = tk.Canvas(
            canvas_frame,
            width=GRID_COLUMNS * CELL_SIZE,
            height=GRID_ROWS * CELL_SIZE,
            bg="#202020",
        )
        self.canvas.pack(side="top")
        self.canvas.bind("<Button-1>", self._paint_tile)
        self.canvas.bind("<B1-Motion>", self._paint_tile)

        run_frame = ttk.LabelFrame(self.editor_tab, text="Test trained PPO model", padding=8)
        run_frame.pack(fill="x", padx=12, pady=8)

        self.level_path = tk.StringVar(value=os.path.join(PROJECT_DIR, "default.json"))
        self.custom_model_path = tk.StringVar(value=os.path.join(PROJECT_DIR, "custom_models", "ppo_custom"))
        self.custom_base_model_path = tk.StringVar(
            value=os.path.join(PROJECT_DIR, "trained_models", "ppo_super_mario_bros_1_1"))
        self.custom_output_path = tk.StringVar(value=os.path.join(PROJECT_DIR, "output", "custom_level.mp4"))
        self.custom_control = tk.StringVar(value="agent")
        self.custom_train_steps = tk.StringVar(value="100000")

        self._path_row(run_frame, "Level", self.level_path, self._browse_level)
        self._path_row(run_frame, "Model", self.custom_model_path, self._browse_model)
        self._path_row(run_frame, "Base model", self.custom_base_model_path, self._browse_base_model)
        self._path_row(run_frame, "Output", self.custom_output_path, self._browse_output)

        control_row = ttk.Frame(run_frame)
        control_row.grid(row=4, column=0, columnspan=3, pady=(8, 0))
        ttk.Label(control_row, text="Control").pack(side="left", padx=(0, 8))
        ttk.Combobox(
            control_row,
            textvariable=self.custom_control,
            values=("agent", "manual", "right"),
            state="readonly",
            width=12,
        ).pack(side="left")
        ttk.Label(control_row, text="Training steps").pack(side="left", padx=(12, 6))
        ttk.Entry(control_row, textvariable=self.custom_train_steps, width=10).pack(side="left")

        button_row = ttk.Frame(run_frame)
        button_row.grid(row=5, column=0, columnspan=3, pady=(8, 0))
        ttk.Button(button_row, text="Run Agent", command=self._run_custom_agent).pack(side="left", padx=4)
        ttk.Button(button_row, text="Train Custom", command=self._train_custom).pack(side="left", padx=4)
        ttk.Button(button_row, text="Stop", command=self._stop_process).pack(side="left", padx=4)

        self.editor_status = tk.StringVar(value="Ready")
        ttk.Label(run_frame, textvariable=self.editor_status).grid(row=6, column=0, columnspan=3, pady=(8, 0))

        self.training_progress = tk.IntVar(value=0)
        self.training_progress_label = tk.StringVar(value="No training in progress")
        progress_frame = ttk.Frame(run_frame)
        progress_frame.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.training_progress_bar = ttk.Progressbar(
            progress_frame,
            variable=self.training_progress,
            maximum=100,
            length=300,
        )
        self.training_progress_bar.pack(side="left", fill="x", expand=True)
        ttk.Label(progress_frame, textvariable=self.training_progress_label).pack(
            side="left",
            padx=(10, 0),
        )

        self.editor_log = tk.Text(self.editor_tab, height=8)
        self.editor_log.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.tiles = [["empty" for _ in range(GRID_COLUMNS)] for _ in range(GRID_ROWS)]
        self._new_level(schedule_autosave=False)

    def _add_labeled(self, parent, label, widget):
        row = parent.grid_size()[1]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        widget.grid(row=row, column=1, sticky="w", pady=4)

    def _path_row(self, parent, label, variable, browse_command):
        row = parent.grid_size()[1]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(parent, text="Browse", command=browse_command).grid(row=row, column=2, padx=(6, 0), pady=3)
        parent.columnconfigure(1, weight=1)

    def _browse_directory(self, variable):
        path = filedialog.askdirectory(initialdir=variable.get())
        if path:
            variable.set(path)

    def _browse_level(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.dirname(self.level_path.get()),
            filetypes=(("Custom levels", "*.json"), ("All files", "*.*")),
        )
        if path:
            self._load_level_from_path(path)

    def _browse_model(self):
        path = filedialog.askopenfilename(initialdir=os.path.dirname(self.custom_model_path.get()))
        if path:
            self.custom_model_path.set(path)

    def _browse_base_model(self):
        path = filedialog.askopenfilename(initialdir=os.path.dirname(self.custom_base_model_path.get()))
        if path:
            self.custom_base_model_path.set(path)

    def _browse_output(self):
        path = filedialog.asksaveasfilename(
            initialdir=os.path.dirname(self.custom_output_path.get()),
            defaultextension=".mp4",
            filetypes=(("MP4 video", "*.mp4"),),
        )
        if path:
            self.custom_output_path.set(path)

    def _new_level(self, schedule_autosave=True):
        self.tiles = [["empty" for _ in range(GRID_COLUMNS)] for _ in range(GRID_ROWS)]
        for column in range(GRID_COLUMNS):
            self.tiles[-1][column] = "ground"
        self.tiles[-2][1] = "start"
        self.tiles[-2][-2] = "goal"
        self._draw_grid()
        self.level_dirty = True
        self.editor_status.set("New level created")
        if schedule_autosave:
            self._schedule_autosave()

    def _paint_tile(self, event):
        column = event.x // CELL_SIZE
        row = event.y // CELL_SIZE
        if 0 <= column < GRID_COLUMNS and 0 <= row < GRID_ROWS:
            self.tiles[row][column] = self.current_tile.get()
            self._draw_grid()
            self.level_dirty = True
            self._schedule_autosave()

    def _draw_grid(self):
        self.canvas.delete("all")
        for row in range(GRID_ROWS):
            for column in range(GRID_COLUMNS):
                tile = self.tiles[row][column]
                color = "#{:02x}{:02x}{:02x}".format(*COLORS[tile])
                x1 = column * CELL_SIZE
                y1 = row * CELL_SIZE
                self.canvas.create_rectangle(
                    x1,
                    y1,
                    x1 + CELL_SIZE,
                    y1 + CELL_SIZE,
                    fill=color,
                    outline="#505050",
                )
                if tile == "start":
                    self.canvas.create_text(x1 + 8, y1 + 8, text="S", fill="white")
                elif tile == "goal":
                    self.canvas.create_text(x1 + 8, y1 + 8, text="G", fill="black")

    def _save_level(self):
        path = filedialog.asksaveasfilename(
            initialdir=os.path.dirname(self.level_path.get()),
            initialfile=os.path.basename(self.level_path.get()),
            defaultextension=".json",
            filetypes=(("Custom levels", "*.json"),),
        )
        if not path:
            return
        try:
            self._write_level(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save level", str(error))

    def _write_level(self, path):
        if not path:
            raise ValueError("Choose a level file path")
        if len(self.tiles) != GRID_ROWS or any(len(row) != GRID_COLUMNS for row in self.tiles):
            raise ValueError("Level must be 32 columns by 15 rows")
        level = {
            "version": 1,
            "name": os.path.splitext(os.path.basename(path))[0],
            "tiles": self.tiles,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as level_file:
            json.dump(level, level_file, indent=2)
        self.level_path.set(path)
        self.level_dirty = False
        self.editor_status.set("Saved {}".format(path))

    def _load_level(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.dirname(self.level_path.get()),
            filetypes=(("Custom levels", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        self._load_level_from_path(path)

    def _load_level_from_path(self, path):
        try:
            level = load_level(path)
            if len(level["tiles"]) != GRID_ROWS or len(level["tiles"][0]) != GRID_COLUMNS:
                raise ValueError("Editor levels must be 32 columns by 15 rows")
            self.tiles = level["tiles"]
            self.level_path.set(path)
            self.level_dirty = False
            self._draw_grid()
            self.editor_status.set("Loaded {}".format(path))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            messagebox.showerror("Could not load level", str(error))

    def _autosave_toggled(self):
        if self.autosave_enabled.get():
            self._schedule_autosave()
        elif self.autosave_timer is not None:
            self.root.after_cancel(self.autosave_timer)
            self.autosave_timer = None

    def _schedule_autosave(self):
        if not self.autosave_enabled.get() or not self.level_dirty:
            return
        if self.autosave_timer is not None:
            self.root.after_cancel(self.autosave_timer)
        self.autosave_timer = self.root.after(350, self._perform_autosave)

    def _perform_autosave(self):
        self.autosave_timer = None
        if not self.autosave_enabled.get() or not self.level_dirty:
            return
        try:
            self._write_level(self.level_path.get())
            self.editor_status.set("Autosaved {}".format(self.level_path.get()))
        except (OSError, ValueError) as error:
            self.editor_status.set("Autosave failed: {}".format(error))

    def _prepare_level_for_run(self):
        level_path = self.level_path.get()
        if self.autosave_enabled.get():
            try:
                self._write_level(level_path)
            except (OSError, ValueError) as error:
                messagebox.showerror("Could not autosave level", str(error))
                return None
        elif self.level_dirty:
            messagebox.showerror(
                "Unsaved level changes",
                "Enable Autosave or click Save before running this level.",
            )
            return None
        elif not os.path.isfile(level_path):
            messagebox.showerror("Level not found", "Save or select a custom level first.")
            return None
        return level_path

    def _start_existing(self):
        if self.process is not None:
            messagebox.showwarning("Process running", "Stop the current process before starting another.")
            return
        script = "test.py" if self.mode.get() == "test" else "train.py"
        command = [
            sys.executable,
            os.path.join(PROJECT_DIR, script),
            "--world",
            str(self.world.get()),
            "--stage",
            str(self.stage.get()),
            "--action_type",
            self.action_type.get(),
            "--saved_path",
            self.saved_path.get(),
        ]
        if script == "test.py":
            os.makedirs(self.output_path.get(), exist_ok=True)
            command.extend(["--output_path", self.output_path.get()])
        else:
            command.extend(["--lr", self.lr.get()])
        self._launch(command, self.existing_log, self.existing_status)

    def _run_custom_agent(self):
        if self.process is not None:
            messagebox.showwarning("Process running", "Stop the current process before starting another.")
            return
        level_path = self._prepare_level_for_run()
        if level_path is None:
            return
        command = [
            sys.executable,
            os.path.join(PROJECT_DIR, "custom_test.py"),
            "--level",
            level_path,
            "--model",
            self.custom_model_path.get(),
            "--output",
            self.custom_output_path.get(),
            "--control",
            self.custom_control.get(),
        ]
        self._launch(command, self.editor_log, self.editor_status)

    def _train_custom(self):
        if self.process is not None:
            messagebox.showwarning("Process running", "Stop the current process before starting another.")
            return
        level_path = self._prepare_level_for_run()
        if level_path is None:
            return
        try:
            num_steps = int(self.custom_train_steps.get())
            if num_steps <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid training steps", "Enter a positive integer.")
            return
        self._reset_training_progress(num_steps)
        command = [
            sys.executable,
            os.path.join(PROJECT_DIR, "custom_train.py"),
            "--level",
            level_path,
            "--model",
            self.custom_model_path.get(),
            "--base-model",
            self.custom_base_model_path.get(),
            "--num-steps",
            str(num_steps),
        ]
        self._launch(
            command,
            self.editor_log,
            self.editor_status,
            progress_target=num_steps,
        )

    def _launch(self, command, log_widget, status_variable, progress_target=None):
        log_widget.delete("1.0", "end")
        status_variable.set("Starting...")
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.process = process
        except OSError as error:
            status_variable.set("Failed to start")
            messagebox.showerror("Could not start process", str(error))
            return

        def read_output():
            assert process.stdout is not None
            for line in process.stdout:
                self.root.after(0, log_widget.insert, "end", line)
                self.root.after(0, log_widget.see, "end")
                if progress_target is not None:
                    progress = self._parse_training_progress(line)
                    if progress is not None:
                        current, total = progress
                        self.root.after(
                            0,
                            self._update_training_progress,
                            current,
                            total,
                        )
            return_code = process.wait()
            self.root.after(
                0,
                self._process_finished,
                return_code,
                status_variable,
                progress_target,
            )

        self.process_thread = threading.Thread(target=read_output, daemon=True)
        self.process_thread.start()

    def _process_finished(self, return_code, status_variable, progress_target=None):
        self.process = None
        self.process_thread = None
        status_variable.set("Finished with exit code {}".format(return_code))
        if progress_target is not None:
            if return_code == 0:
                self._update_training_progress(progress_target, progress_target)
                elapsed = time.monotonic() - (
                    self.training_start_time or time.monotonic()
                )
                self.training_progress_label.set(
                    "100% | elapsed {} | complete".format(
                        self._format_duration(elapsed)
                    )
                )
            else:
                self.training_progress_label.set(
                    "Training stopped | exit code {}".format(return_code)
                )

    @staticmethod
    def _parse_training_progress(line):
        match = re.search(r"PROGRESS:\s*(\d+)/(\d+)", line)
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2))

    @staticmethod
    def _format_duration(seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return "{}:{:02d}:{:02d}".format(hours, minutes, seconds)
        return "{}:{:02d}".format(minutes, seconds)

    def _reset_training_progress(self, target):
        self.training_start_time = time.monotonic()
        self.training_progress.set(0)
        self.training_progress_label.set(
            "0% | elapsed 0:00 | ETA --"
        )

    def _update_training_progress(self, current, total):
        if total <= 0:
            return
        percentage = min(100, max(0, current * 100 / total))
        self.training_progress.set(int(percentage))
        elapsed = time.monotonic() - (self.training_start_time or time.monotonic())
        eta = "--"
        if current > 0:
            eta = self._format_duration(
                elapsed * (total - current) / current
            )
        self.training_progress_label.set(
            "{}% | elapsed {} | ETA {}".format(
                int(percentage),
                self._format_duration(elapsed),
                eta,
            )
        )

    def _stop_process(self):
        if self.process is None:
            return
        self.process.terminate()

    def _close(self):
        if self.autosave_timer is not None:
            self.root.after_cancel(self.autosave_timer)
        self._stop_process()
        self.root.destroy()


def main():
    root = tk.Tk()
    MarioSolverGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
