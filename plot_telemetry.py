import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from telemetry import TelemetryLogger

"""
usage: python3 plot_telemetry.py <parquet file> <attribute name> --out <output png name>
"""


def main():
    parser = argparse.ArgumentParser(
        description="Plot a telemetry column from a log file."
    )
    parser.add_argument(
        "file", type=Path, help="Path to .parquet or .csv telemetry file."
    )
    parser.add_argument(
        "attribute", type=str, help="Column name to plot (e.g., pos_error, pitch, z)."
    )
    parser.add_argument(
        "--episode", type=int, default=0, help="Episode index to plot (default: 0)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (default: <attribute>.png).",
    )
    args = parser.parse_args()

    df = (
        pd.read_csv(args.file)
        if args.file.suffix == ".csv"
        else pd.read_parquet(args.file)
    )

    if args.attribute not in df.columns:
        raise ValueError(
            f"'{args.attribute}' not found. Available columns: {list(df.columns)}"
        )

    if "episode" in df.columns:
        df = df[df["episode"] == args.episode]

    x_col = "sim_time" if "sim_time" in df.columns else df.index

    plt.figure(figsize=(8, 4))
    plt.plot(df[x_col] if isinstance(x_col, str) else x_col, df[args.attribute])
    plt.xlabel("sim_time (s)" if x_col == "sim_time" else "step")
    unit = TelemetryLogger.UNITS.get(args.attribute, "")
    ylabel = f"{args.attribute} ({unit})" if unit else args.attribute
    plt.ylabel(ylabel)
    plt.title(args.attribute)
    plt.grid(True, alpha=0.3)

    out_path = args.out or Path(f"{args.attribute}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
