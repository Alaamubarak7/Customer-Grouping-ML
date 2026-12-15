"""Small Tkinter interface for the Customer Grouping course project."""

from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES = ["Recency", "Frequency", "Monetary"]
SEGMENT_NAMES = {
    "higher": "Recent, frequent, higher-spend shoppers",
    "other": "Occasional, lower-spend, less-recent shoppers",
}
COLORS = {
    "navy": "#10243A",
    "ink": "#172B3D",
    "muted": "#5B6B7B",
    "teal": "#0E9F9A",
    "purple": "#7256B8",
    "pale": "#F4F7FA",
    "white": "#FFFFFF",
}


@lru_cache(maxsize=1)
def load_segmenter():
    """Load processed RFM data, fit the scaler for new inputs, and fit K-Means (K=2)."""
    rfm_path = PROCESSED_DIR / "customer_rfm.csv"
    scaled_path = PROCESSED_DIR / "customer_rfm_scaled.csv"
    if not rfm_path.is_file() or not scaled_path.is_file():
        raise FileNotFoundError(
            "Processed RFM files are missing. Run notebooks 01 through 04 first."
        )

    rfm = pd.read_csv(rfm_path, index_col="CustomerID")
    scaled = pd.read_csv(scaled_path, index_col="CustomerID")

    # Fit StandardScaler on log1p(rfm) so new user inputs get the same scaling as training data.
    scaler = StandardScaler()
    scaler.fit(np.log1p(rfm[FEATURES]))

    model = KMeans(n_clusters=2, random_state=42, n_init=10)
    model.fit(scaled[FEATURES])

    labelled = rfm[FEATURES].copy()
    labelled["Cluster"] = model.labels_
    profiles = labelled.groupby("Cluster")[FEATURES].median()

    # Identify segments by median Monetary rather than assuming cluster 0/1 order.
    higher_spend_cluster = int(profiles["Monetary"].idxmax())
    other_cluster = 1 - higher_spend_cluster

    names = {
        higher_spend_cluster: SEGMENT_NAMES["higher"],
        other_cluster: SEGMENT_NAMES["other"],
    }
    return scaler, model, names, profiles


def predict_segment(recency: int, frequency: int, monetary: float):
    scaler, model, names, profiles = load_segmenter()
    values = pd.DataFrame([[recency, frequency, monetary]], columns=FEATURES)
    prepared = scaler.transform(np.log1p(values))
    cluster_id = int(model.predict(prepared)[0])
    return names[cluster_id], profiles.loc[cluster_id]


def main():
    root = tk.Tk()
    root.title("Customer Grouping | RFM Segment Demo")
    root.geometry("680x590")
    root.minsize(620, 540)
    root.configure(bg=COLORS["pale"])

    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure("TFrame", background=COLORS["pale"])
    style.configure("TLabel", background=COLORS["pale"], foreground=COLORS["ink"], font=("Arial", 11))
    style.configure("Title.TLabel", background=COLORS["navy"], foreground=COLORS["white"], font=("Arial", 20, "bold"))
    style.configure("Sub.TLabel", background=COLORS["navy"], foreground="#D8E3ED", font=("Arial", 10))
    style.configure("TEntry", padding=8, font=("Arial", 12))
    style.configure("TButton", padding=(16, 10), font=("Arial", 11, "bold"))
    style.map("TButton", background=[("active", COLORS["teal"])])

    banner = tk.Frame(root, bg=COLORS["navy"], padx=28, pady=22)
    banner.pack(fill="x")
    ttk.Label(banner, text="Customer Grouping", style="Title.TLabel").pack(anchor="w")
    ttk.Label(
        banner,
        text="Enter purchase behavior to view the K-Means customer segment",
        style="Sub.TLabel",
    ).pack(anchor="w", pady=(6, 0))

    content = ttk.Frame(root, padding=(34, 24, 34, 18))
    content.pack(fill="both", expand=True)
    ttk.Label(
        content,
        text="Use customer-level RFM values from the same period and currency as the project data.",
        wraplength=590,
    ).pack(anchor="w", pady=(0, 18))

    fields = [
        ("Recency", "Days since the last purchase", "30"),
        ("Frequency", "Number of distinct invoices", "4"),
        ("Monetary", "Total spending in GBP", "1000"),
    ]
    entries = {}
    for field, hint, default in fields:
        row = ttk.Frame(content)
        row.pack(fill="x", pady=7)
        label_col = ttk.Frame(row)
        label_col.pack(side="left", fill="x", expand=True)
        ttk.Label(label_col, text=field, font=("Arial", 12, "bold")).pack(anchor="w")
        ttk.Label(label_col, text=hint, foreground=COLORS["muted"]).pack(anchor="w", pady=(2, 0))
        entry = ttk.Entry(row, width=18, justify="right")
        entry.insert(0, default)
        entry.pack(side="right", padx=(16, 0), ipady=3)
        entries[field] = entry

    result_box = tk.Frame(content, bg=COLORS["white"], highlightbackground="#D8E1E8", highlightthickness=1, padx=18, pady=16)
    result_box.pack(fill="x", pady=(20, 14))
    result_title = tk.Label(result_box, text="Your segment will appear here", bg=COLORS["white"], fg=COLORS["navy"], font=("Arial", 14, "bold"), wraplength=540, justify="left")
    result_title.pack(anchor="w")
    profile_text = tk.Label(result_box, text="", bg=COLORS["white"], fg=COLORS["muted"], font=("Arial", 10), justify="left")
    profile_text.pack(anchor="w", pady=(8, 0))

    def on_predict():
        try:
            recency = int(entries["Recency"].get())
            frequency = int(entries["Frequency"].get())
            monetary = float(entries["Monetary"].get())
            if recency < 0:
                raise ValueError("Recency must be zero or greater.")
            if frequency < 1:
                raise ValueError("Frequency must be at least one invoice.")
            if monetary <= 0:
                raise ValueError("Monetary must be greater than zero.")
            name, profile = predict_segment(recency, frequency, monetary)
        except FileNotFoundError as error:
            messagebox.showerror("Project data is missing", str(error))
            return
        except ValueError as error:
            messagebox.showerror("Check the RFM values", str(error))
            return

        frequency_display = f"{profile['Frequency']:.0f}"
        invoice_label = "invoice" if frequency_display == "1" else "invoices"
        result_title.configure(text=name, fg=COLORS["teal"] if "higher-spend" in name else COLORS["purple"])
        profile_text.configure(
            text=(
                "Typical customer in this group (median): "
                f"{profile['Recency']:.0f} days since purchase, "
                f"{frequency_display} {invoice_label}, "
                f"£{profile['Monetary']:,.2f} spent."
            )
        )

    ttk.Button(content, text="Show customer segment", command=on_predict).pack(anchor="w", pady=(0, 10))
    ttk.Label(
        content,
        text="This demo summarizes past purchases. It does not predict churn or provide a model confidence score.",
        foreground=COLORS["muted"],
        wraplength=590,
    ).pack(anchor="w", pady=(4, 0))

    root.mainloop()


if __name__ == "__main__":
    main()
