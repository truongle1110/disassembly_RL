import argparse
import datetime
import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


# Prefer an interactive backend so the plot window opens with zoom/pan controls when run locally.
if os.environ.get("MPLBACKEND") is None:
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass


MODEL_SPECS = [
    ("Double DQN", "double_dqn"),
    ("D3QN", "dueling_ddqn"),
    ("PPO", "ppo"),
    ("GCN + D3QN", "gnn_dueling_ddqn"),
    ("Temporal-GNN + D3QN", "temporal_gnn_dueling_ddqn"),
    ("VI", "vi"),
]


def _load_pt(path: Path):
    if not path.exists():
        return None
    data = torch.load(path, weights_only=False)
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy().tolist()
    if isinstance(data, (list, tuple)):
        return np.asarray(data, dtype=float)
    return data


def _load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _load_model_data(input_dir: Path, model_key: str):
    step = _load_pt(input_dir / f"{model_key}_step.pt")
    train_mean = _load_pt(input_dir / f"{model_key}_cost_rate_train_mean.pt")
    train_std = _load_pt(input_dir / f"{model_key}_cost_rate_train_std.pt")
    eval_mean = _load_pt(input_dir / f"{model_key}_cost_rate_eval_mean.pt")
    eval_std = _load_pt(input_dir / f"{model_key}_cost_rate_eval_std.pt")
    summary = _load_json(input_dir / f"{model_key}_summary.json")

    return {
        "step": step,
        "train_mean": train_mean,
        "train_std": train_std,
        "eval_mean": eval_mean,
        "eval_std": eval_std,
        "summary": summary,
    }


def _training_time_to_seconds(value):
    if isinstance(value, datetime.timedelta):
        return float(value.total_seconds())
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _load_training_times_seconds(repo_root: Path, model_key: str):
    seed_root = repo_root / "data" / model_key
    if not seed_root.exists():
        return []

    times = []
    for path in sorted(seed_root.glob("seed_*/training_time.pt")):
        raw = torch.load(path, weights_only=False)
        sec = _training_time_to_seconds(raw)
        if sec is not None:
            times.append(sec)

    return times


def _safe_last(arr):
    if arr is None or len(arr) == 0:
        return None
    return float(arr[-1])


def _safe_min(arr):
    if arr is None or len(arr) == 0:
        return None
    return float(np.min(arr))


def _safe_mean_last(arr, k=10):
    if arr is None or len(arr) == 0:
        return None
    window = arr[-k:] if len(arr) >= k else arr
    return float(np.mean(window))


def _compute_metrics(name: str, model_data: dict, training_times_sec=None):
    summary = model_data.get("summary") or {}
    eval_mean = model_data.get("eval_mean")
    eval_std = model_data.get("eval_std")

    training_times_sec = training_times_sec or []
    training_time_mean_hours = (
        float(np.mean(training_times_sec) / 3600.0) if len(training_times_sec) > 0 else None
    )
    training_time_std_hours = (
        float(np.std(training_times_sec) / 3600.0) if len(training_times_sec) > 0 else None
    )

    return {
        "name": name,
        "final_eval_mean": _safe_last(eval_mean),
        "final_eval_std": _safe_last(eval_std),
        "best_eval_mean": _safe_min(eval_mean),
        "mean_last_10_eval": _safe_mean_last(eval_mean, k=10),
        "mean_last_10_eval_std": _safe_mean_last(eval_std, k=10),
        "convergence_step_mean": summary.get("convergence_step_mean"),
        "convergence_step_std": summary.get("convergence_step_std"),
        "training_time_mean_hours": training_time_mean_hours,
        "training_time_std_hours": training_time_std_hours,
    }


def _validate_curve_lengths(model_data: dict):
    step = model_data.get("step")
    for key in ["train_mean", "train_std", "eval_mean", "eval_std"]:
        curve = model_data.get(key)
        if step is None or curve is None:
            continue
        if len(step) != len(curve):
            raise ValueError(
                f"Length mismatch: len(step)={len(step)} but len({key})={len(curve)}."
            )


def _plot_with_std(ax, x, mean, std, label):
    line = ax.plot(x, mean, label=label)[0]
    lower = mean - std
    upper = mean + std
    ax.fill_between(x, lower, upper, alpha=0.2)
    return line


def _plot_curves(
    all_data: dict,
    output_dir: Path,
    add_zoom_inset: bool = True,
    zoom_xmin: float | None = None,
    zoom_xmax: float | None = None,
    zoom_ymin: float | None = None,
    zoom_ymax: float | None = None,
):
    train_fig = plt.figure(figsize=(10, 5), constrained_layout=True)
    train_ax = train_fig.add_subplot(111)
    eval_fig = plt.figure(figsize=(10, 5), constrained_layout=True)
    eval_ax = eval_fig.add_subplot(111)
    eval_series = []
    constant_eval_series = []

    for name, model_data in all_data.items():
        step = model_data["step"]
        if step is None:
            eval_mean = model_data["eval_mean"]
            eval_std = model_data["eval_std"]
            if eval_mean is not None and len(eval_mean) > 0:
                mean = float(eval_mean[-1])
                std = float(eval_std[-1]) if eval_std is not None and len(eval_std) > 0 else 0.0
                constant_eval_series.append((name, mean, std))
            continue

        if model_data["train_mean"] is not None and model_data["train_std"] is not None:
            _plot_with_std(train_ax, step, model_data["train_mean"], model_data["train_std"], name)

        if model_data["eval_mean"] is not None and model_data["eval_std"] is not None:
            line = _plot_with_std(eval_ax, step, model_data["eval_mean"], model_data["eval_std"], name)
            eval_series.append(
                {
                    "name": name,
                    "step": np.asarray(step, dtype=float),
                    "mean": np.asarray(model_data["eval_mean"], dtype=float),
                    "std": np.asarray(model_data["eval_std"], dtype=float),
                    "color": line.get_color(),
                }
            )

    if eval_series:
        baseline_xmin = min(float(np.min(item["step"])) for item in eval_series)
        baseline_xmax = max(float(np.max(item["step"])) for item in eval_series)
    else:
        baseline_xmin, baseline_xmax = 0.0, 1.0

    for name, mean, std in constant_eval_series:
        line = eval_ax.axhline(mean, label=name, linestyle="--", linewidth=1.8)
        color = line.get_color()
        eval_ax.fill_between(
            [baseline_xmin, baseline_xmax],
            [mean - std, mean - std],
            [mean + std, mean + std],
            color=color,
            alpha=0.15,
        )
        eval_series.append(
            {
                "name": name,
                "step": np.asarray([baseline_xmin, baseline_xmax], dtype=float),
                "mean": np.asarray([mean, mean], dtype=float),
                "std": np.asarray([std, std], dtype=float),
                "color": color,
            }
        )

    for ax, title in [
        (train_ax, "Training cost-rate comparison"),
        (eval_ax, "Evaluation cost-rate comparison"),
    ]:
        ax.set_xlabel("Step")
        ax.set_ylabel("Cost rate")
        ax.set_title(title)
        ax.grid(False)
        ax.legend()

    if add_zoom_inset and len(eval_series) > 0:
        all_x = np.concatenate([item["step"] for item in eval_series])
        data_xmin = float(np.min(all_x))
        data_xmax = float(np.max(all_x))
        x_span = data_xmax - data_xmin

        x1 = float(zoom_xmin) if zoom_xmin is not None else data_xmin + 0.7 * x_span
        x2 = float(zoom_xmax) if zoom_xmax is not None else data_xmax
        if x2 <= x1:
            x1, x2 = data_xmin, data_xmax

        selected_means = []
        selected_stds = []
        for item in eval_series:
            mask = (item["step"] >= x1) & (item["step"] <= x2)
            if np.any(mask):
                selected_means.append(item["mean"][mask])
                selected_stds.append(item["std"][mask])

        if selected_means:
            y_candidates = np.concatenate(selected_means)
            s_candidates = np.concatenate(selected_stds)
            auto_ymin = float(np.min(y_candidates - s_candidates))
            auto_ymax = float(np.max(y_candidates + s_candidates))
        else:
            all_means = np.concatenate([item["mean"] for item in eval_series])
            all_stds = np.concatenate([item["std"] for item in eval_series])
            auto_ymin = float(np.min(all_means - all_stds))
            auto_ymax = float(np.max(all_means + all_stds))

        y_pad = max((auto_ymax - auto_ymin) * 0.08, 1e-6)
        y1 = float(zoom_ymin) if zoom_ymin is not None else auto_ymin - y_pad
        y2 = float(zoom_ymax) if zoom_ymax is not None else auto_ymax + y_pad
        if y2 <= y1:
            y1, y2 = auto_ymin - y_pad, auto_ymax + y_pad

        inset_ax = inset_axes(eval_ax, width="40%", height="45%", loc="center right", borderpad=2)
        for item in eval_series:
            inset_ax.plot(item["step"], item["mean"], color=item["color"], linewidth=1.8)
            inset_ax.fill_between(
                item["step"],
                item["mean"] - item["std"],
                item["mean"] + item["std"],
                color=item["color"],
                alpha=0.15,
            )

        inset_ax.set_xlim(x1, x2)
        inset_ax.set_ylim(y1, y2)
        inset_ax.grid(False)
        mark_inset(eval_ax, inset_ax, loc1=2, loc2=4, fc="none", ec="0.5", lw=1.0)

    train_fig.savefig(output_dir / "three_model_train_avg_seed.png", dpi=150)
    eval_fig.savefig(output_dir / "three_model_eval_avg_seed.png", dpi=150)
    return train_fig, eval_fig


def _format_float(value, precision=4):
    if value is None:
        return "N/A"
    return f"{float(value):.{precision}f}"


def _format_pm(mean_value, std_value, precision=2):
    if mean_value is None:
        return "N/A"
    if std_value is None:
        return f"{float(mean_value):.{precision}f}"
    return f"{float(mean_value):.{precision}f} +/- {float(std_value):.{precision}f}"


def _format_pm_int(mean_value, std_value):
    if mean_value is None:
        return "N/A"
    if std_value is None:
        return f"{int(round(float(mean_value))):,}"
    return f"{int(round(float(mean_value))):,} +/- {int(round(float(std_value))):,}"


def _build_markdown(metrics: list[dict]):
    valid = [m for m in metrics if m["final_eval_mean"] is not None]
    if not valid:
        return "No valid averaged evaluation logs found for the selected models."

    ranked = sorted(valid, key=lambda item: item["final_eval_mean"])
    baseline = next((item for item in valid if item["name"] == "D3QN"), ranked[0])
    best = ranked[0]

    lines = [
        "# Multi-Model Comparison (Average Over Seeds)",
        "",
        "Lower cost rate is better.",
        "",
        "| Method | Eval cost rate (final) | Eval cost rate (last 10) | Best eval cost rate | Convergence step | Training time (h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for item in ranked:
        lines.append(
            "| "
            f"{item['name']} | "
            f"{_format_pm(item['final_eval_mean'], item['final_eval_std'], precision=2)} | "
            f"{_format_pm(item['mean_last_10_eval'], item['mean_last_10_eval_std'], precision=2)} | "
            f"{_format_float(item['best_eval_mean'])} | "
            f"{_format_pm_int(item['convergence_step_mean'], item['convergence_step_std'])} | "
            f"{_format_pm(item['training_time_mean_hours'], item['training_time_std_hours'], precision=2)} |"
        )

    lines.append("")
    lines.append("## Discussion")
    lines.append("")
    lines.append(
        f"- Best model by final averaged evaluation cost-rate is {best['name']} "
        f"({_format_float(best['final_eval_mean'])})."
    )

    for item in ranked:
        if item["name"] == baseline["name"]:
            continue
        base = baseline["final_eval_mean"]
        current = item["final_eval_mean"]
        if base is None or current is None or base == 0:
            continue

        relative = (base - current) / base * 100.0
        if relative >= 0:
            lines.append(
                f"- Compared with {baseline['name']}, {item['name']} improves final averaged eval cost-rate by "
                f"{relative:.2f}% (lower is better)."
            )
        else:
            lines.append(
                f"- Compared with {baseline['name']}, {item['name']} is worse by {abs(relative):.2f}% "
                "on final averaged eval cost-rate."
            )

    conv_valid = [item for item in ranked if item["convergence_step_mean"] is not None]
    if conv_valid:
        fastest = min(conv_valid, key=lambda item: item["convergence_step_mean"])
        slowest = max(conv_valid, key=lambda item: item["convergence_step_mean"])
        ratio = (
            float(slowest["convergence_step_mean"]) / float(fastest["convergence_step_mean"])
            if float(fastest["convergence_step_mean"]) > 0
            else np.nan
        )
        lines.append(
            f"- Convergence speed: {fastest['name']} converges fastest on average, and {slowest['name']} "
            f"needs about {ratio:.2f}x more steps."
        )

    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare multiple models using seed-averaged outputs from multi-seed experiments."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/comparison/multi_seed",
        help="Directory containing *_cost_rate_*_mean.pt, *_std.pt, *_step.pt, and *_summary.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/comparison/multi_seed",
        help="Directory for generated plots and markdown report.",
    )
    parser.add_argument(
        "--no-zoom-inset",
        action="store_true",
        help="Disable the zoom inset on the evaluation plot.",
    )
    parser.add_argument(
        "--zoom-xmin",
        type=float,
        default=None,
        help="Left x-limit for zoom inset. Default: auto (last 30%% of steps).",
    )
    parser.add_argument(
        "--zoom-xmax",
        type=float,
        default=None,
        help="Right x-limit for zoom inset. Default: auto (max step).",
    )
    parser.add_argument(
        "--zoom-ymin",
        type=float,
        default=None,
        help="Lower y-limit for zoom inset. Default: auto from selected region.",
    )
    parser.add_argument(
        "--zoom-ymax",
        type=float,
        default=None,
        help="Upper y-limit for zoom inset. Default: auto from selected region.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_data = {}
    metrics = []
    repo_root = Path.cwd()

    for display_name, model_key in MODEL_SPECS:
        model_data = _load_model_data(input_dir, model_key)
        _validate_curve_lengths(model_data)
        all_data[display_name] = model_data
        training_times_sec = _load_training_times_seconds(repo_root, model_key)
        metrics.append(_compute_metrics(display_name, model_data, training_times_sec))

    _plot_curves(
        all_data,
        output_dir,
        add_zoom_inset=not args.no_zoom_inset,
        zoom_xmin=args.zoom_xmin,
        zoom_xmax=args.zoom_xmax,
        zoom_ymin=args.zoom_ymin,
        zoom_ymax=args.zoom_ymax,
    )

    report_text = _build_markdown(metrics)
    report_path = output_dir / "three_model_average_seed_discussion.md"
    report_path.write_text(report_text, encoding="utf-8")

    print("Saved train plot:", output_dir / "three_model_train_avg_seed.png")
    print("Saved eval plot:", output_dir / "three_model_eval_avg_seed.png")
    print("Saved report:", report_path)
    print("\n" + report_text)

    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
