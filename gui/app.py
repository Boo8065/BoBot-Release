import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


ATTACK_PROFILES = {
    "E-Dragon": [
        ("Electro Dragons", "8"),
        ("Balloons", "20"),
        ("Rage Spells", "5"),
        ("Freeze Spells", "1"),
        ("Clan Castle", "1 Rage + 1 Freeze"),
        ("Siege Machine", "Stone Slammer or Sky Wagon"),
        ("Heroes", "All six supported heroes"),
    ],
    "Dragon": [],
    "Hydra": [],
}


class BoBotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("BoBot - Home Village")
        self.root.geometry("720x480")
        self.root.minsize(720, 480)
        self.root.configure(bg="#e9edf2")

        self.log_entries = []
        self.selected_attack = tk.StringVar(value="E-Dragon")

        self._setup_style()
        self._build_interface()
        self._refresh_attack_table()

        self.add_log("BoBot GUI initialized.")
        self.add_log("Bot engine is not connected yet.")

    def _setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "TNotebook",
            background="#e9edf2",
            borderwidth=0
        )
        style.configure(
            "TNotebook.Tab",
            padding=(12, 7),
            font=("Segoe UI", 9, "bold")
        )
        style.configure(
            "Treeview",
            rowheight=23,
            font=("Segoe UI", 9)
        )
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 9, "bold")
        )
        style.configure(
            "Header.TLabel",
            font=("Segoe UI", 15, "bold"),
            foreground="#17365d"
        )

    def _build_interface(self):
        header = tk.Frame(self.root, bg="#17365d", height=48)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="BoBot",
            bg="#17365d",
            fg="white",
            font=("Segoe UI", 16, "bold")
        ).pack(side="left", padx=14)

        tk.Label(
            header,
            text="HOME VILLAGE",
            bg="#17365d",
            fg="#cbd9e8",
            font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=8)

        self.status_label = tk.Label(
            header,
            text="● READY",
            bg="#17365d",
            fg="#7ee0a1",
            font=("Segoe UI", 9, "bold")
        )
        self.status_label.pack(side="right", padx=14)

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=7, pady=7)

        self.home_tab = ttk.Frame(self.tabs)
        self.attack_tab = ttk.Frame(self.tabs)
        self.scouting_tab = ttk.Frame(self.tabs)
        self.logs_tab = ttk.Frame(self.tabs)
        self.settings_tab = ttk.Frame(self.tabs)

        self.tabs.add(self.home_tab, text="Home")
        self.tabs.add(self.attack_tab, text="Attack Plan")
        self.tabs.add(self.scouting_tab, text="Scouting")
        self.tabs.add(self.logs_tab, text="Logs")
        self.tabs.add(self.settings_tab, text="Settings")

        self._build_home()
        self._build_attack()
        self._build_scouting()
        self._build_logs()
        self._build_settings()

    def _build_home(self):
        frame = self.home_tab
        ttk.Label(
            frame,
            text="Bot Control",
            style="Header.TLabel"
        ).pack(anchor="w", padx=14, pady=(14, 8))

        self.home_attack_label = ttk.Label(
            frame,
            text="Selected strategy: E-Dragon"
        )
        self.home_attack_label.pack(anchor="w", padx=16, pady=5)

        self.home_state_label = ttk.Label(
            frame,
            text="Status: Ready to start"
        )
        self.home_state_label.pack(anchor="w", padx=16, pady=5)

        self.device_label = ttk.Label(
            frame,
            text="Device: Not checked"
        )
        self.device_label.pack(anchor="w", padx=16, pady=5)

        controls = ttk.Frame(frame)
        controls.pack(pady=22)

        ttk.Button(
            controls,
            text="Start BoBot",
            command=self._start_placeholder
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="Pause",
            state="disabled"
        ).pack(side="left", padx=5)

        ttk.Button(
            controls,
            text="Stop",
            state="disabled"
        ).pack(side="left", padx=5)

        ttk.Label(
            frame,
            text="Bot execution will be connected after GUI testing.",
            foreground="#777777"
        ).pack(pady=8)

    def _build_attack(self):
        frame = self.attack_tab

        ttk.Label(
            frame,
            text="Attack Strategy",
            style="Header.TLabel"
        ).pack(anchor="w", padx=12, pady=(10, 5))

        selector = ttk.Frame(frame)
        selector.pack(fill="x", padx=12)

        ttk.Label(
            selector,
            text="Select attack:"
        ).pack(side="left", padx=(0, 8))

        combo = ttk.Combobox(
            selector,
            textvariable=self.selected_attack,
            values=["E-Dragon", "Dragon", "Hydra"],
            state="readonly",
            width=20
        )
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", self._attack_changed)

        ttk.Label(
            frame,
            text="Configured army composition",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", padx=12, pady=(12, 5))

        self.attack_table = ttk.Treeview(
            frame,
            columns=("unit", "quantity"),
            show="headings",
            height=8
        )
        self.attack_table.heading("unit", text="Unit")
        self.attack_table.heading("quantity", text="Maximum quantity")
        self.attack_table.column("unit", width=260, anchor="w")
        self.attack_table.column("quantity", width=300, anchor="w")
        self.attack_table.pack(fill="x", padx=12)

        self.profile_note = ttk.Label(
            frame,
            text="Deployment targets only; not an inventory validation rule.",
            foreground="#666666"
        )
        self.profile_note.pack(anchor="w", padx=12, pady=8)

    def _attack_changed(self, event=None):
        self._refresh_attack_table()
        self.home_attack_label.configure(
            text=f"Selected strategy: {self.selected_attack.get()}"
        )
        self.add_log(
            f"Attack strategy selected: {self.selected_attack.get()}"
        )

    def _refresh_attack_table(self):
        for item in self.attack_table.get_children():
            self.attack_table.delete(item)

        strategy = self.selected_attack.get()
        composition = ATTACK_PROFILES.get(strategy, [])

        if not composition:
            self.attack_table.insert(
                "",
                "end",
                values=("Composition", "Configuration not yet defined")
            )
            return

        for unit, quantity in composition:
            self.attack_table.insert(
                "",
                "end",
                values=(unit, quantity)
            )

    def _build_scouting(self):
        frame = self.scouting_tab

        ttk.Label(
            frame,
            text="Scouting Configuration",
            style="Header.TLabel"
        ).pack(anchor="w", padx=12, pady=(12, 10))

        fields = [
            ("Minimum Gold", "650000"),
            ("Minimum Elixir", "650000"),
            ("Minimum Dark Elixir", "0"),
            ("Maximum villages", "20"),
        ]

        self.scout_entries = {}

        for label, default in fields:
            row = ttk.Frame(frame)
            row.pack(anchor="w", padx=16, pady=5)

            ttk.Label(row, text=label, width=23).pack(side="left")
            entry = ttk.Entry(row, width=16)
            entry.insert(0, default)
            entry.pack(side="left")
            self.scout_entries[label] = entry

        ttk.Label(
            frame,
            text="These settings are not yet connected to the scouting engine.",
            foreground="#777777"
        ).pack(anchor="w", padx=16, pady=12)

    def _build_logs(self):
        frame = self.logs_tab

        toolbar = ttk.Frame(frame)
        toolbar.pack(fill="x", padx=8, pady=8)

        ttk.Label(
            toolbar,
            text="Bot Activity Log",
            style="Header.TLabel"
        ).pack(side="left")

        ttk.Button(
            toolbar,
            text="Clear Log",
            command=self.clear_log
        ).pack(side="right", padx=3)

        ttk.Button(
            toolbar,
            text="Save Log",
            command=self.save_log
        ).pack(side="right", padx=3)

        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.log_text = tk.Text(
            body,
            wrap="word",
            font=("Consolas", 9),
            bg="#17212e",
            fg="#dce6f1",
            insertbackground="white",
            state="disabled"
        )
        scrollbar = ttk.Scrollbar(
            body,
            orient="vertical",
            command=self.log_text.yview
        )
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _build_settings(self):
        frame = self.settings_tab

        ttk.Label(
            frame,
            text="Application Settings",
            style="Header.TLabel"
        ).pack(anchor="w", padx=12, pady=(12, 10))

        ttk.Label(
            frame,
            text=f"Project directory: {PROJECT}"
        ).pack(anchor="w", padx=16, pady=5)

        ttk.Label(
            frame,
            text="ADB device: emulator-5554"
        ).pack(anchor="w", padx=16, pady=5)

        ttk.Label(
            frame,
            text="Window size: 720 × 480"
        ).pack(anchor="w", padx=16, pady=5)

    def add_log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"{timestamp} | {message}"
        self.log_entries.append(entry)

        if hasattr(self, "log_text"):
            self.log_text.configure(state="normal")
            self.log_text.insert("end", entry + "\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

    def clear_log(self):
        if not messagebox.askyesno(
            "Clear Log",
            "Clear the displayed session log?"
        ):
            return

        self.log_entries.clear()
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def save_log(self):
        if not self.log_entries:
            messagebox.showinfo("Save Log", "There are no log entries to save.")
            return

        filename = filedialog.asksaveasfilename(
            initialdir=str(LOG_DIR),
            initialfile=f"bobot_session_{datetime.now():%Y%m%d_%H%M%S}.txt",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )

        if not filename:
            return

        Path(filename).write_text(
            "\n".join(self.log_entries) + "\n",
            encoding="utf-8"
        )
        messagebox.showinfo("Save Log", "Session log saved successfully.")

    def _start_placeholder(self):
        messagebox.showinfo(
            "BoBot",
            "The GUI is ready for testing. Bot execution is not connected yet."
        )


def launch_gui():
    root = tk.Tk()
    BoBotGUI(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
