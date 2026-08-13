from __future__ import annotations

"""Graphical launcher for the ELECTRO automation and machine-learning workflow.

Keep this file in the same directory as the existing ELECTRO workflow scripts.
The GUI runs those scripts as interactive child processes, preserving their
existing prompts, safety checks, COM behavior, and output locations.
"""

import json
import os
import queue
import re
import csv
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "ELECTRO_Data_Collected"
STATE_FILE = DATA_DIR / "application_state.json"

AUTOMATION_SCRIPT = "automation_application.py"


def resolve_ml_script() -> str:
    """Resolve the engine paired with this GUI without launching a stale copy."""
    unversioned = APP_DIR / "electro_assistive_predictive_model.py"
    versioned = sorted(
        (
            path for path in APP_DIR.glob("electro_assistive_predictive_model*.py")
            if path.name != unversioned.name
        ),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    # A versioned GUI is normally an attached/downloaded pair. Prefer its
    # versioned engine so an older unversioned copy cannot be run silently.
    if Path(__file__).name != "main.py" and versioned:
        return versioned[0].name
    if unversioned.is_file():
        return unversioned.name
    if versioned:
        return versioned[0].name
    return unversioned.name


ML_SCRIPT = resolve_ml_script()

FOLD_TYPE_OPTIONS = {
    "Balanced parent-family holdout (recommended)": "balanced",
    "Validate 700 family; train on non-700": "holdout-700",
    "Validate non-700 families; train on 700": "holdout-non-700",
}

FEATURE_IMPORTANCE_OPTIONS = {
    "Machine learning": "machine-learning",
    "Customized feature importance": "customized-feature-importance",
}

DESIGN_COLUMN_CANDIDATES = (
    "design",
    "design_id",
    "design_name",
    "sample",
    "sample_id",
    "record_id",
    "name",
    "parent_design_id",
)

AUTOMATION_ACTIONS = [
    ("1", "New design"),
    ("2", "Select design"),
    ("3", "SolidWorks geometry"),
    ("4", "ELECTRO geometry"),
    ("5", "PDF / creepage"),
    ("6", "Edit design inputs"),
    ("7", "Setup / solve / extract"),
    ("8", "Process export"),
    ("9", "Rebuild vectors"),
    ("10", "Review design"),
    ("11", "Dataset summary"),
    ("12", "Manage records"),
    ("13", "Stabilize ELECTRO"),
]

UTILITY_SCRIPTS = [
    ("ELECTRO automation", "electro_automation.py"),
    ("Segment geometry", "electro_geometry.py"),
    ("SolidWorks geometry", "solidworks_geometry.py"),
    ("PDF extraction", "pdf.py"),
    ("Tier 1 processing", "tier1.py"),
    ("FFT analysis", "fft_analysis.py"),
    ("Wavelet analysis", "wavelet_analysis.py"),
]

ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def existing_path(value: str) -> Path | None:
    """Return a normalized existing path from an entry, or None when blank."""
    text = value.strip().strip('"')
    if not text:
        return None
    path = Path(text).expanduser()
    return path if path.exists() else None


class WorkflowGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ELECTRO Automation & Machine Learning")
        # Size the initial window to the available display instead of assuming a
        # desktop monitor.  The smaller minimum height keeps the console input
        # row accessible on laptop displays.
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        window_width = max(900, min(1240, screen_width - 80))
        window_height = max(560, min(820, screen_height - 120))
        self.geometry(f"{window_width}x{window_height}")
        self.minsize(900, 560)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.process: subprocess.Popen[str] | None = None
        self.process_thread: threading.Thread | None = None
        self.output_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.pending_automation_choice: str | None = None
        self.prompt_tail = ""
        self.running_script: Path | None = None
        self.console_collapsed = False
        self.console_previous_sash: int | None = None

        self.status_var = tk.StringVar(value="Ready")
        self.command_var = tk.StringVar(value="No workflow is running")
        self.active_design_var = tk.StringVar(value="Active design: none")
        self.interpreter_var = tk.StringVar(value=sys.executable)

        self._configure_style()
        self._build_ui()
        self._refresh_active_design()
        self.after(50, self._drain_output_queue)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        available = style.theme_names()
        if "vista" in available:
            style.theme_use("vista")
        elif "clam" in available:
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 11, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 8))
        style.configure("Action.TButton", padding=(8, 6))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(
            header,
            text="ELECTRO Automation & Machine Learning",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "One interface for design data collection, ELECTRO simulation, "
                "DSP feature extraction, model training, prediction, and redesign assistance."
            ),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        ttk.Label(header, textvariable=self.active_design_var).pack(anchor="e")

        # A vertical paned window lets the user drag the divider to give either
        # the controls or the interactive console more room.  The console has
        # a compact header that remains available even when its body is hidden.
        self.workspace_pane = tk.PanedWindow(
            outer,
            orient=tk.VERTICAL,
            borderwidth=0,
            relief=tk.FLAT,
            sashwidth=8,
            sashrelief=tk.RAISED,
            opaqueresize=True,
        )
        self.workspace_pane.pack(fill="both", expand=True)

        notebook = ttk.Notebook(self.workspace_pane)

        workflow_tab = ttk.Frame(notebook, padding=10)
        ml_tab = ttk.Frame(notebook, padding=10)
        utilities_tab = ttk.Frame(notebook, padding=10)
        settings_tab = ttk.Frame(notebook, padding=10)
        notebook.add(workflow_tab, text="Automation Workflow")
        notebook.add(ml_tab, text="Machine Learning")
        notebook.add(utilities_tab, text="Utilities")
        notebook.add(settings_tab, text="Settings")

        self._build_workflow_tab(workflow_tab)
        self._build_ml_tab(ml_tab)
        self._build_utilities_tab(utilities_tab)
        self._build_settings_tab(settings_tab)

        console_container = ttk.Frame(self.workspace_pane)
        self._build_console(console_container)

        self.workspace_pane.add(notebook, minsize=260, stretch="always")
        # Keep only the compact console header as the lower pane's hard minimum.
        # This allows substantially more room for the Machine Learning tab on
        # short laptop displays while retaining an obvious way to restore the
        # console.
        self.workspace_pane.add(console_container, minsize=36, stretch="always")
        self.after_idle(self._set_initial_pane_position)

    def _set_initial_pane_position(self) -> None:
        """Give the controls and console useful initial space on any display."""
        self.update_idletasks()
        pane_height = self.workspace_pane.winfo_height()
        if pane_height > 1:
            # Start with roughly 68% for controls and 32% for the console.  The
            # divider remains draggable and the console can also be collapsed.
            self.workspace_pane.sash_place(0, 0, int(pane_height * 0.68))

    def _build_workflow_tab(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent)
        top.pack(fill="x", pady=(0, 8))
        ttk.Button(
            top,
            text="Open complete automation workflow",
            style="Primary.TButton",
            command=lambda: self.start_python_script(AUTOMATION_SCRIPT),
        ).pack(side="left")
        ttk.Label(
            top,
            text="Recommended: opens the authoritative 13-option workflow.",
        ).pack(side="left", padx=12)

        actions = ttk.LabelFrame(
            parent,
            text="Start at a workflow action",
            style="Section.TLabelframe",
            padding=10,
        )
        actions.pack(fill="both", expand=True)
        for column in range(4):
            actions.columnconfigure(column, weight=1)
        for index, (choice, label) in enumerate(AUTOMATION_ACTIONS):
            button = ttk.Button(
                actions,
                text=f"{choice}. {label}",
                style="Action.TButton",
                command=lambda value=choice: self.start_automation_action(value),
            )
            button.grid(
                row=index // 4,
                column=index % 4,
                sticky="ew",
                padx=5,
                pady=5,
            )

        ttk.Label(
            parent,
            text=(
                "After an action begins, answer its prompts in the console input below. "
                "The process remains open at the workflow menu so you can continue to the next action."
            ),
            wraplength=1050,
        ).pack(anchor="w", pady=(8, 0))

    def _build_ml_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)

        self.ml_data_var = tk.StringVar()
        self.ml_bundle_var = tk.StringVar()
        self.ml_output_var = tk.StringVar(value=str(APP_DIR / "electro_results"))
        self.ml_config_var = tk.StringVar()
        self.ml_active_design_var = tk.StringVar()
        self.ml_design_rows: dict[str, int] = {}
        self.ml_field_var = tk.StringVar(value="e-only")
        self.ml_fold_type_var = tk.StringVar(
            value="Balanced parent-family holdout (recommended)"
        )
        self.ml_feature_importance_var = tk.StringVar(value="Machine learning")
        self.ml_perspective_var = tk.StringVar(value="3")
        self.ml_row_var = tk.StringVar(value="0")
        self.ml_candidates_var = tk.StringVar(value="5000")
        # The engine now evaluates a deterministic engineering grid.  This is a
        # maximum evaluation budget rather than a request for random samples.
        self.ml_results_var = tk.StringVar(value="3")

        row = 0
        row = self._path_row(
            parent, row, "Input vector", self.ml_data_var,
            self._choose_ml_data_file,
        )
        row = self._path_row(
            parent, row, "Model bundle", self.ml_bundle_var,
            lambda: self._choose_file(
                self.ml_bundle_var,
                [("Joblib model", "*.joblib"), ("All files", "*.*")],
            ),
        )
        row = self._path_row(
            parent, row, "Output location", self.ml_output_var,
            lambda: self._choose_directory(self.ml_output_var),
        )
        row = self._path_row(
            parent, row, "Optional config", self.ml_config_var,
            lambda: self._choose_file(
                self.ml_config_var,
                [("JSON config", "*.json"), ("All files", "*.*")],
            ),
        )

        ttk.Label(parent, text="Active design").grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4
        )
        self.ml_active_design_combo = ttk.Combobox(
            parent,
            textvariable=self.ml_active_design_var,
            values=(),
            state="readonly",
        )
        self.ml_active_design_combo.grid(row=row, column=1, sticky="ew", pady=4)
        self.ml_active_design_combo.bind(
            "<<ComboboxSelected>>", self._on_ml_design_selected
        )
        ttk.Button(
            parent,
            text="Load designs",
            command=self._refresh_ml_designs,
        ).grid(row=row, column=2, padx=(8, 0), pady=4)
        row += 1

        options = ttk.LabelFrame(
            parent,
            text="Model options",
            style="Section.TLabelframe",
            padding=10,
        )
        options.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 6))
        for column in range(10):
            options.columnconfigure(column, weight=1 if column % 2 else 0)

        ttk.Label(options, text="Field data").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=self.ml_field_var,
            values=("e-only", "e-and-q"),
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="w", padx=(6, 18))
        ttk.Label(options, text="Perspective").grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            options,
            textvariable=self.ml_perspective_var,
            values=("1", "2", "3"),
            state="readonly",
            width=5,
        ).grid(row=0, column=3, sticky="w", padx=(6, 18))
        ttk.Label(options, text="Selected row").grid(row=0, column=4, sticky="w")
        ttk.Entry(
            options,
            textvariable=self.ml_row_var,
            width=8,
            state="readonly",
        ).grid(
            row=0, column=5, sticky="w", padx=(6, 18)
        )
        ttk.Label(options, text="Candidate budget").grid(row=0, column=6, sticky="w")
        ttk.Entry(options, textvariable=self.ml_candidates_var, width=9).grid(
            row=0, column=7, sticky="w", padx=(6, 18)
        )
        ttk.Label(options, text="Recommendation results").grid(row=0, column=8, sticky="w")
        ttk.Entry(
            options, textvariable=self.ml_results_var, width=7,
            state="readonly",
        ).grid(
            row=0, column=9, sticky="w", padx=(6, 0)
        )
        ttk.Label(options, text="Training fold type").grid(
            row=1, column=0, sticky="w", pady=(10, 0)
        )
        ttk.Combobox(
            options,
            textvariable=self.ml_fold_type_var,
            values=tuple(FOLD_TYPE_OPTIONS),
            state="readonly",
            width=44,
        ).grid(
            row=1,
            column=1,
            columnspan=5,
            sticky="w",
            padx=(6, 18),
            pady=(10, 0),
        )
        ttk.Label(
            options,
            text="Used during model training only.",
        ).grid(
            row=1,
            column=6,
            columnspan=4,
            sticky="w",
            pady=(10, 0),
        )
        ttk.Label(options, text="Feature importance").grid(
            row=2, column=0, sticky="w", pady=(10, 0)
        )
        ttk.Combobox(
            options,
            textvariable=self.ml_feature_importance_var,
            values=tuple(FEATURE_IMPORTANCE_OPTIONS),
            state="readonly",
            width=32,
        ).grid(
            row=2,
            column=1,
            columnspan=3,
            sticky="w",
            padx=(6, 18),
            pady=(10, 0),
        )
        ttk.Label(
            options,
            text=(
                "Customized mode uses the feature weights in the selected JSON config."
            ),
        ).grid(
            row=2,
            column=4,
            columnspan=6,
            sticky="w",
            pady=(10, 0),
        )

        buttons = ttk.LabelFrame(
            parent,
            text="Machine-learning actions",
            style="Section.TLabelframe",
            padding=10,
        )
        buttons.grid(row=row + 1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        for column in range(5):
            buttons.columnconfigure(column, weight=1)
        actions = [
            ("Train models", self.run_ml_train),
            ("Predict pass/fail", self.run_ml_predict),
            ("Physics-guided redesign", self.run_ml_recommend),
            ("Interactive design screening", self.run_ml_assist),
            ("Create template", self.run_ml_template),
        ]
        for column, (label, callback) in enumerate(actions):
            ttk.Button(
                buttons,
                text=label,
                style="Action.TButton",
                command=callback,
            ).grid(row=0, column=column, sticky="ew", padx=5, pady=3)

        ttk.Label(
            parent,
            text=(
                "Perspective: 1 = internal priority, 2 = surface priority, "
                "3 = loose/equal weighting. Balanced parent-family holdout is the "
                "primary fold type for real engineering assistance because it evaluates "
                "generalization without mixing related designs across training and validation. "
                "Redesign ranking combines learned predictions with soft, nonlinear-aware "
                "directional guidance. It diagnoses radial clearance first, evaluates "
                "manufacturable geometry steps and limited two-control shield changes, "
                "applies localized-stress and feasibility gates, and reports separate "
                "direction, magnitude, outcome, and domain-support confidence. "
                "Every option still requires ELECTRO validation. "
                "Active design selects the input-vector row used for pass/fail "
                "prediction and redesign. "
                "Training creates a timestamped run folder."
            ),
            wraplength=1050,
        ).grid(row=row + 2, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _build_utilities_tab(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(
            parent,
            text="Standalone companion scripts",
            style="Section.TLabelframe",
            padding=12,
        )
        frame.pack(fill="both", expand=True)
        for column in range(3):
            frame.columnconfigure(column, weight=1)
        for index, (label, script) in enumerate(UTILITY_SCRIPTS):
            ttk.Button(
                frame,
                text=label,
                style="Action.TButton",
                command=lambda value=script: self.start_python_script(value),
            ).grid(
                row=index // 3,
                column=index % 3,
                sticky="ew",
                padx=6,
                pady=6,
            )
        ttk.Label(
            frame,
            text=(
                "Use these when you need an individual component outside the centralized "
                "automation workflow. Outputs are written using each script's existing behavior."
            ),
            wraplength=950,
        ).grid(row=3, column=0, columnspan=3, sticky="w", padx=6, pady=(12, 0))

    def _build_settings_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)
        ttk.Label(parent, text="Python interpreter").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=6
        )
        ttk.Entry(parent, textvariable=self.interpreter_var).grid(
            row=0, column=1, sticky="ew", pady=6
        )
        ttk.Button(
            parent,
            text="Browse",
            command=lambda: self._choose_file(
                self.interpreter_var,
                [("Python executable", "python.exe"), ("All files", "*.*")],
            ),
        ).grid(row=0, column=2, padx=(8, 0), pady=6)
        ttk.Button(
            parent,
            text="Validate workflow files",
            style="Action.TButton",
            command=self.validate_workflow_files,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(12, 4))
        ttk.Label(
            parent,
            text=(
                "The selected interpreter is used for every child script. On Windows, "
                "use the interpreter where pywin32, NumPy, pandas, SciPy, PyWavelets, "
                "scikit-learn, and the remaining project dependencies are installed."
            ),
            wraplength=950,
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _build_console(self, parent: ttk.Frame) -> None:
        console_header = ttk.Frame(parent)
        console_header.pack(fill="x", pady=(0, 3))
        ttk.Label(
            console_header,
            text="Interactive workflow console",
            style="Section.TLabelframe.Label",
        ).pack(side="left")
        ttk.Label(
            console_header,
            textvariable=self.status_var,
        ).pack(side="left", padx=(12, 0))
        self.console_toggle_button = ttk.Button(
            console_header,
            text="Collapse console",
            command=self.toggle_console,
        )
        self.console_toggle_button.pack(side="right")

        self.console_body = ttk.Frame(parent)
        self.console_body.pack(fill="both", expand=True)

        console_frame = ttk.LabelFrame(
            self.console_body,
            text="Workflow output and responses",
            style="Section.TLabelframe",
            padding=8,
        )
        console_frame.pack(fill="both", expand=True)

        toolbar = ttk.Frame(console_frame)
        toolbar.pack(fill="x", pady=(0, 6))
        ttk.Label(toolbar, textvariable=self.command_var).pack(side="left")
        ttk.Button(toolbar, text="Clear", command=self.clear_console).pack(
            side="right", padx=(5, 0)
        )
        self.stop_button = ttk.Button(
            toolbar,
            text="Stop workflow",
            command=self.stop_process,
            state="disabled",
        )
        self.stop_button.pack(side="right")

        self.console = ScrolledText(
            console_frame,
            height=8,
            wrap="word",
            font=("Consolas", 9),
            background="#111827",
            foreground="#e5e7eb",
            insertbackground="white",
        )
        self.console.pack(fill="both", expand=True)
        self.console.configure(state="disabled")

        input_row = ttk.Frame(console_frame)
        input_row.pack(fill="x", pady=(6, 0))
        ttk.Label(input_row, text="Response").pack(side="left", padx=(0, 6))
        self.console_input = ttk.Entry(input_row)
        self.console_input.pack(side="left", fill="x", expand=True)
        self.console_input.bind("<Return>", lambda _event: self.send_console_input())
        ttk.Button(
            input_row,
            text="Send",
            command=self.send_console_input,
        ).pack(side="left", padx=(6, 0))

        status = ttk.Frame(self.console_body)
        status.pack(fill="x", pady=(4, 0))
        ttk.Label(
            status,
            text="Drag the divider above to resize, or collapse the console for more workspace",
        ).pack(side="right")

    def toggle_console(self) -> None:
        """Collapse the console body or restore its previous vertical size."""
        self.update_idletasks()
        pane_height = self.workspace_pane.winfo_height()
        if pane_height <= 1:
            return

        if self.console_collapsed:
            self.console_body.pack(fill="both", expand=True)
            self.console_collapsed = False
            self.console_toggle_button.configure(text="Collapse console")
            self.update_idletasks()

            # Restore the user's last divider position when possible.  If it is
            # unavailable, provide a compact but usable console region.
            restore_position = self.console_previous_sash
            if restore_position is None:
                restore_position = int(pane_height * 0.68)
            restore_position = max(260, min(restore_position, pane_height - 150))
            self.workspace_pane.sash_place(0, 0, restore_position)
            self.console_input.focus_set()
        else:
            try:
                self.console_previous_sash = int(self.workspace_pane.sash_coord(0)[1])
            except (tk.TclError, IndexError):
                self.console_previous_sash = int(pane_height * 0.68)

            self.console_body.pack_forget()
            self.console_collapsed = True
            self.console_toggle_button.configure(text="Expand console")
            self.update_idletasks()
            # Leave only the compact header visible at the bottom.
            self.workspace_pane.sash_place(0, 0, pane_height - 36)

    def _path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        browse_command,
    ) -> int:
        ttk.Label(parent, text=label).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(parent, textvariable=variable).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        ttk.Button(parent, text="Browse", command=browse_command).grid(
            row=row, column=2, padx=(8, 0), pady=4
        )
        return row + 1

    def _choose_file(
        self,
        variable: tk.StringVar,
        filetypes: list[tuple[str, str]],
    ) -> None:
        selected = filedialog.askopenfilename(
            parent=self,
            initialdir=str(APP_DIR),
            filetypes=filetypes,
        )
        if selected:
            variable.set(selected)

    def _choose_ml_data_file(self) -> None:
        """Choose an ML input vector and immediately populate its designs."""
        self._choose_file(
            self.ml_data_var,
            [("Data files", "*.csv *.xlsx *.xls"), ("All files", "*.*")],
        )
        if self.ml_data_var.get().strip():
            self._refresh_ml_designs()

    @staticmethod
    def _design_column(columns: list[str]) -> str | None:
        """Return the most useful human-readable design identifier column."""
        normalized = {str(column).strip().lower(): str(column) for column in columns}
        for candidate in DESIGN_COLUMN_CANDIDATES:
            if candidate in normalized:
                return normalized[candidate]
        return None

    def _read_ml_design_values(self, path: Path) -> tuple[list[str], str | None]:
        """Read design labels without imposing a new dependency on CSV workflows."""
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = [str(column) for column in (reader.fieldnames or [])]
                design_column = self._design_column(columns)
                if design_column is None:
                    return ["" for _row in reader], None
                return [str(row.get(design_column, "")).strip() for row in reader], design_column

        if path.suffix.lower() in {".xlsx", ".xls"}:
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError(
                    "Loading designs from Excel requires pandas. Select a CSV input "
                    "vector or install the ML workflow dependencies."
                ) from exc
            frame = pd.read_excel(path)
            columns = [str(column) for column in frame.columns]
            design_column = self._design_column(columns)
            if design_column is None:
                return ["" for _index in range(len(frame))], None
            return frame[design_column].fillna("").astype(str).str.strip().tolist(), design_column

        raise ValueError("The input vector must be a CSV, XLSX, or XLS file.")

    def _refresh_ml_designs(self) -> None:
        """Populate the active-design selector and preserve a valid selection."""
        try:
            data_text = self._require_entry_path(self.ml_data_var, "an input vector")
            path = Path(data_text)
            design_values, design_column = self._read_ml_design_values(path)
            if not design_values:
                raise ValueError("The selected input vector contains no data rows.")

            labels: list[str] = []
            mapping: dict[str, int] = {}
            for row_index, design_value in enumerate(design_values):
                design = design_value or "Unnamed design"
                label = f"{design}  [row {row_index}]"
                labels.append(label)
                mapping[label] = row_index

            previous_row = None
            try:
                previous_row = int(self.ml_row_var.get())
            except ValueError:
                pass

            self.ml_design_rows = mapping
            self.ml_active_design_combo.configure(values=labels)
            selected = next(
                (label for label, index in mapping.items() if index == previous_row),
                labels[0],
            )
            self.ml_active_design_var.set(selected)
            self.ml_row_var.set(str(mapping[selected]))

            if design_column is None:
                messagebox.showwarning(
                    "Design column not found",
                    "No recognized design-name column was found. The selector is using "
                    "row labels only. Rename the identifier column to 'design' or "
                    "'design_id' for human-readable choices.",
                    parent=self,
                )
        except Exception as exc:
            self.ml_design_rows.clear()
            self.ml_active_design_combo.configure(values=())
            self.ml_active_design_var.set("")
            messagebox.showerror("Cannot load active designs", str(exc), parent=self)

    def _on_ml_design_selected(self, _event=None) -> None:
        """Synchronize the selected design with the engine's zero-based row index."""
        label = self.ml_active_design_var.get()
        row_index = self.ml_design_rows.get(label)
        if row_index is not None:
            self.ml_row_var.set(str(row_index))

    def _choose_directory(self, variable: tk.StringVar) -> None:
        initial = variable.get().strip() or str(APP_DIR)
        selected = filedialog.askdirectory(parent=self, initialdir=initial)
        if selected:
            variable.set(selected)

    def _interpreter(self) -> str:
        value = self.interpreter_var.get().strip().strip('"')
        if not value:
            raise ValueError("Select a Python interpreter in Settings.")
        return value

    def _script_path(self, script_name: str) -> Path:
        path = APP_DIR / script_name
        if not path.is_file():
            raise FileNotFoundError(
                f"Required companion script is missing:\n{path}\n\n"
                "Keep main.py in the repository's Application folder."
            )
        return path

    def _validate_nonnegative_int(self, value: str, label: str) -> str:
        try:
            number = int(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be a whole number.") from exc
        if number < 0:
            raise ValueError(f"{label} cannot be negative.")
        return str(number)

    def _require_entry_path(
        self,
        variable: tk.StringVar,
        label: str,
        *,
        must_exist: bool = True,
    ) -> str:
        text = variable.get().strip().strip('"')
        if not text:
            raise ValueError(f"Select {label}.")
        path = Path(text).expanduser()
        if must_exist and not path.exists():
            raise FileNotFoundError(f"{label.capitalize()} does not exist:\n{path}")
        return str(path)

    def _output_directory(self) -> Path:
        path = Path(
            self._require_entry_path(
                self.ml_output_var,
                "an output directory",
                must_exist=False,
            )
        )
        path.mkdir(parents=True, exist_ok=True)
        if not path.is_dir():
            raise NotADirectoryError(f"Output location is not a directory:\n{path}")
        return path

    def validate_workflow_files(self) -> None:
        required = [AUTOMATION_SCRIPT, ML_SCRIPT] + [
            script for _label, script in UTILITY_SCRIPTS
        ]
        missing = [str(APP_DIR / name) for name in required if not (APP_DIR / name).is_file()]
        interpreter = self.interpreter_var.get().strip().strip('"')
        if interpreter and not Path(interpreter).exists() and os.path.sep in interpreter:
            missing.append(f"Python interpreter: {interpreter}")
        if missing:
            messagebox.showerror(
                "Missing workflow files",
                "The following required items were not found:\n\n" + "\n".join(missing),
                parent=self,
            )
            return
        messagebox.showinfo(
            "Workflow validated",
            "All companion scripts are present.",
            parent=self,
        )

    def start_automation_action(self, choice: str) -> None:
        if self._process_is_running():
            messagebox.showinfo(
                "Workflow already running",
                "Finish or stop the current workflow before starting another action.",
                parent=self,
            )
            self.console_input.focus_set()
            return
        self.pending_automation_choice = choice
        self.start_python_script(AUTOMATION_SCRIPT)

    def start_python_script(
        self,
        script_name: str,
        arguments: list[str] | None = None,
    ) -> None:
        try:
            script = self._script_path(script_name)
            command = [self._interpreter(), "-u", str(script)]
            if arguments:
                command.extend(arguments)
            self.start_process(command, script)
        except Exception as exc:
            self.pending_automation_choice = None
            messagebox.showerror("Unable to start workflow", str(exc), parent=self)

    def start_process(self, command: list[str], script: Path) -> None:
        if self._process_is_running():
            messagebox.showinfo(
                "Workflow already running",
                "Finish or stop the current workflow before starting another.",
                parent=self,
            )
            return

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        self._append_console("\n> " + subprocess.list2cmdline(command) + "\n\n")
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(APP_DIR),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=0,
                creationflags=creationflags,
            )
        except Exception:
            self.process = None
            raise

        self.running_script = script
        self.prompt_tail = ""
        self.status_var.set("Running")
        self.command_var.set(f"Running: {script.name}")
        self.stop_button.configure(state="normal")
        self.console_input.focus_set()

        self.process_thread = threading.Thread(
            target=self._read_process_output,
            args=(self.process,),
            daemon=True,
        )
        self.process_thread.start()

    def _read_process_output(self, process: subprocess.Popen[str]) -> None:
        try:
            assert process.stdout is not None
            while True:
                character = process.stdout.read(1)
                if character == "":
                    break
                self.output_queue.put(("text", character))
        except Exception as exc:
            self.output_queue.put(("text", f"\nConsole reader error: {exc}\n"))
        finally:
            return_code = process.wait()
            self.output_queue.put(("finished", return_code))

    def _drain_output_queue(self) -> None:
        text_parts: list[str] = []
        finished_code: int | None = None
        try:
            while True:
                kind, payload = self.output_queue.get_nowait()
                if kind == "text":
                    text_parts.append(str(payload))
                elif kind == "finished":
                    finished_code = int(payload)
        except queue.Empty:
            pass

        if text_parts:
            combined = "".join(text_parts)
            self._append_console(combined)
            self.prompt_tail = (self.prompt_tail + combined)[-500:]
            if (
                self.pending_automation_choice is not None
                and "Choose an option:" in self.prompt_tail
            ):
                choice = self.pending_automation_choice
                self.pending_automation_choice = None
                self.prompt_tail = ""
                self._write_to_process(choice + "\n", show_input=True)

        if finished_code is not None:
            self._finish_process(finished_code)

        self.after(50, self._drain_output_queue)

    def _process_is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _write_to_process(self, text: str, *, show_input: bool) -> None:
        if not self._process_is_running() or self.process is None or self.process.stdin is None:
            raise RuntimeError("No workflow is waiting for input.")
        self.process.stdin.write(text)
        self.process.stdin.flush()
        if show_input:
            self._append_console(text)

    def send_console_input(self) -> None:
        response = self.console_input.get()
        try:
            self._write_to_process(response + "\n", show_input=True)
        except Exception as exc:
            messagebox.showerror("Input was not sent", str(exc), parent=self)
            return
        self.console_input.delete(0, "end")

    def stop_process(self, *, confirm: bool = True) -> None:
        if not self._process_is_running() or self.process is None:
            return
        if confirm and not messagebox.askyesno(
            "Stop workflow",
            "Stop the currently running workflow?\n\nUnsaved work inside that operation may be lost.",
            parent=self,
        ):
            return
        self.pending_automation_choice = None
        self.process.terminate()
        self.status_var.set("Stopping workflow...")

    def _finish_process(self, return_code: int) -> None:
        self._append_console(f"\n\n[Workflow finished with exit code {return_code}]\n")
        self.status_var.set("Ready" if return_code == 0 else f"Finished with error ({return_code})")
        self.command_var.set("No workflow is running")
        self.stop_button.configure(state="disabled")
        self.pending_automation_choice = None
        self.running_script = None
        self.process = None
        self._refresh_active_design()

    def _append_console(self, text: str) -> None:
        clean = ANSI_ESCAPE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
        self.console.configure(state="normal")
        self.console.insert("end", clean)
        self.console.see("end")
        self.console.configure(state="disabled")

    def clear_console(self) -> None:
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")

    def _refresh_active_design(self) -> None:
        active = None
        try:
            if STATE_FILE.is_file():
                state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                active = state.get("active_design_id")
        except (OSError, ValueError, TypeError):
            active = None
        self.active_design_var.set(f"Active design: {active or 'none'}")

    def _run_ml(self, arguments: list[str]) -> None:
        self.start_python_script(ML_SCRIPT, arguments)

    def run_ml_train(self) -> None:
        try:
            data = self._require_entry_path(self.ml_data_var, "an input vector")
            output = self._output_directory()
            fold_type_label = self.ml_fold_type_var.get()
            try:
                fold_type = FOLD_TYPE_OPTIONS[fold_type_label]
            except KeyError as exc:
                raise ValueError("Select a valid training fold type.") from exc
            feature_importance_label = self.ml_feature_importance_var.get()
            try:
                feature_importance_mode = FEATURE_IMPORTANCE_OPTIONS[
                    feature_importance_label
                ]
            except KeyError as exc:
                raise ValueError(
                    "Select a valid feature-importance mode."
                ) from exc
            args = [
                "train",
                "--data", data,
                "--field-data", self.ml_field_var.get(),
                "--fold-type", fold_type,
                "--feature-importance-mode", feature_importance_mode,
                "--output-dir", str(output),
            ]
            config = self.ml_config_var.get().strip().strip('"')
            if config:
                if not Path(config).exists():
                    raise FileNotFoundError(f"Config does not exist:\n{config}")
                args.extend(["--config", config])
            self._run_ml(args)
        except Exception as exc:
            messagebox.showerror("Cannot train models", str(exc), parent=self)

    def run_ml_predict(self) -> None:
        try:
            bundle = self._require_entry_path(self.ml_bundle_var, "a model bundle")
            data = self._require_entry_path(self.ml_data_var, "an input vector")
            selected_design = self.ml_active_design_var.get().strip()
            if not selected_design or selected_design not in self.ml_design_rows:
                raise ValueError(
                    "Select an active design. Use 'Load designs' after choosing "
                    "the input vector."
                )
            self._on_ml_design_selected()
            row_index = self._validate_nonnegative_int(
                self.ml_row_var.get(), "Row index"
            )
            design_label = selected_design.rsplit("  [row ", 1)[0]
            output_directory = self._output_directory()
            output = output_directory / "electro_predictions.csv"
            args = [
                "predict",
                "--bundle", bundle,
                "--data", data,
                "--row-index", row_index,
                "--design-label", design_label,
                "--perspective", self.ml_perspective_var.get(),
                "--output", str(output),
            ]
            self._run_ml(args)
        except Exception as exc:
            messagebox.showerror("Cannot run prediction", str(exc), parent=self)

    def run_ml_recommend(self) -> None:
        try:
            bundle = self._require_entry_path(self.ml_bundle_var, "a model bundle")
            data = self._require_entry_path(self.ml_data_var, "an input vector")
            row_index = self._validate_nonnegative_int(self.ml_row_var.get(), "Row index")
            candidates = self._validate_nonnegative_int(
                self.ml_candidates_var.get(), "Candidates"
            )
            results = self._validate_nonnegative_int(self.ml_results_var.get(), "Results")
            output_directory = self._output_directory()
            output = output_directory / "electro_recommendations.csv"
            args = [
                "recommend",
                "--bundle", bundle,
                "--data", data,
                "--row-index", row_index,
                "--candidates", candidates,
                "--results", results,
                "--perspective", self.ml_perspective_var.get(),
                "--output", str(output),
            ]
            self._run_ml(args)
        except Exception as exc:
            messagebox.showerror("Cannot generate recommendations", str(exc), parent=self)

    def run_ml_assist(self) -> None:
        try:
            bundle = self._require_entry_path(self.ml_bundle_var, "a model bundle")
            data = self._require_entry_path(self.ml_data_var, "an input vector")
            candidates = self._validate_nonnegative_int(
                self.ml_candidates_var.get(), "Candidates"
            )
            results = self._validate_nonnegative_int(self.ml_results_var.get(), "Results")
            output = self._output_directory()
            args = [
                "assist",
                "--bundle", bundle,
                "--data", data,
                "--candidates", candidates,
                "--results", results,
                "--output-dir", str(output),
            ]
            self._run_ml(args)
        except Exception as exc:
            messagebox.showerror("Cannot start design assistance", str(exc), parent=self)

    def run_ml_template(self) -> None:
        try:
            output = self._output_directory()
            self._run_ml(["template", "--directory", str(output)])
        except Exception as exc:
            messagebox.showerror("Cannot create template", str(exc), parent=self)

    def on_close(self) -> None:
        if self._process_is_running():
            if not messagebox.askyesno(
                "Exit application",
                "A workflow is still running. Stop it and close the application?",
                parent=self,
            ):
                return
            self.stop_process(confirm=False)
        self.destroy()


def main() -> int:
    missing = [
        name
        for name in (AUTOMATION_SCRIPT, ML_SCRIPT)
        if not (APP_DIR / name).is_file()
    ]
    if missing:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Incomplete ELECTRO application folder",
            "Place main.py beside the workflow scripts.\n\nMissing:\n"
            + "\n".join(missing),
            parent=root,
        )
        root.destroy()
        return 1
    app = WorkflowGUI()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())