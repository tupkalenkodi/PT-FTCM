import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import config

CITIES = ["dc"]

METRICS = {
    "eta_cov": r"$\eta_{\mathrm{cov}}$",
    "eta_pt_absolute": r"$\eta_{\mathrm{pt}}^{\mathrm{abs}}$",
    "eta_direct": r"$\eta_{\mathrm{direct}}$",
}

EQUAL_OUTPUT = "equal_weight_metrics_{city}.png"
JOINT_OUTPUT = "joint_weight_metrics_{city}.png"


def _set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "LMRoman10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 11,

        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#333333",

        "axes.grid": True,
        "grid.color": "#e0e0e0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,

        "xtick.color": "#333333",
        "ytick.color": "#333333",

        "lines.linewidth": 2.0,
        "lines.markersize": 3,

        "figure.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.001,

        "legend.frameon": False,
        "legend.fontsize": 11,
    })

    return {
        "equal_figsize": (6.5, 4.3),
        "joint_figsize": (11.5, 2.8),

        "equal_label_size": 14,
        "joint_label_size": 12,

        "equal_tick_size": 13,
        "joint_tick_size": 11,

        "joint_title_size": 12,

        "annotate_joint": False,
        "equal_annot_size": 13,
        "joint_annot_size": 11,
        "annot_xytext": (7, 11),

        "joint_legend_y": 1.08,
        "equal_y_margin": 0.12,

        "colors": {
            "eta_cov": "#264653",
            "eta_pt_absolute": "#e76f51",
            "eta_direct": "#2a9d8f",
        }
    }


def _load(path):
    data = pd.read_csv(path)
    expected_cols = {"city", "w1", "w2", "n_opened", "eta_cov", "eta_pt_absolute", "solve_time"}
    missing = expected_cols - set(data.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    data["eta_direct"] = data["eta_cov"] - data["eta_pt_absolute"]
    return data


def _city(data, city):
    subset = data[data["city"].eq(city)].copy()
    if subset.empty:
        raise ValueError(f"No results found for city {city!r}")
    return subset


def _format(ax, x):
    ax.set_xlim(x.min() - 0.03, x.max() + 0.03)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#333333")


def _annotate_relative(ax, x, y, rel, color, xytext, fontsize):
    for xi, yi, ri in zip(x, y, rel):
        ax.annotate(
            f"{ri:.0%}",
            xy=(xi, yi), xytext=xytext, textcoords="offset points",
            ha="center", va="bottom", fontsize=fontsize, color=color,
        )


def _plot_equal(city, data, style):
    data = data.sort_values("w1")
    fig, ax = plt.subplots(figsize=style["equal_figsize"])

    for metric, label in METRICS.items():
        ax.plot(
            data["w1"], data[metric], "o-",
            color=style["colors"][metric], label=label,
        )

    _annotate_relative(
        ax, data["w1"], data["eta_pt_absolute"], data["eta_pt_relative"],
        color="black", xytext=style["annot_xytext"], fontsize=style["equal_annot_size"],
    )

    ax.set_xlabel(r"Common policy weight $w_1=w_2$", fontsize=style["equal_label_size"])
    ax.set_ylabel("Share of observed trips", fontsize=style["equal_label_size"])
    ax.tick_params(axis='both', labelsize=style["equal_tick_size"])

    ax.margins(y=style["equal_y_margin"])
    _format(ax, data["w1"])

    handles, labels = ax.get_legend_handles_labels()
    for i, label in enumerate(labels):
        if label == METRICS["eta_pt_absolute"]:
            labels[i] = label + r" ($\mathbf{labels:}$ $\eta_{\mathrm{pt}}^{\mathrm{rel}}$)"

    ax.legend(handles, labels, loc="best")
    fig.tight_layout()

    path = config.OUTPUT_DIR / EQUAL_OUTPUT.format(city=city)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def _plot_joint(city, data, style):
    fig, axes = plt.subplots(
        1, len(config.JOINT_W1_VALUES), figsize=style["joint_figsize"], sharey=True,
    )
    axes = np.atleast_1d(axes)

    for ax, w1 in zip(axes, config.JOINT_W1_VALUES):
        subset = data[np.isclose(data["w1"], w1)].sort_values("w2")
        if subset.empty:
            raise ValueError(f"No joint-weight results for city={city!r}, w1={w1}")

        for metric, label in METRICS.items():
            ax.plot(
                subset["w2"], subset[metric], "o-",
                color=style["colors"][metric], label=label,
            )

        if style["annotate_joint"]:
            _annotate_relative(
                ax, subset["w2"], subset["eta_pt_absolute"], subset["eta_pt_relative"],
                color="black", xytext=style["annot_xytext"], fontsize=style["joint_annot_size"],
            )

        ax.set_title(fr"$w_1={w1:.1f}$", fontsize=style["joint_title_size"])
        ax.set_xlabel(r"Joint policy weight $w_2$", fontsize=style["joint_label_size"])
        ax.tick_params(axis='both', labelsize=style["joint_tick_size"])

        _format(ax, subset["w2"])

    axes[0].set_ylabel("Share of observed trips", fontsize=style["joint_label_size"])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(METRICS),
        bbox_to_anchor=(0.5, style["joint_legend_y"]),
    )
    fig.tight_layout()

    path = config.OUTPUT_DIR / JOINT_OUTPUT.format(city=city)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    style = _set_style()

    equal = _load(config.EQUAL_WEIGHT_RESULTS_PATH)
    joint = _load(config.JOINT_WEIGHT_RESULTS_PATH)

    for city in CITIES:
        _plot_equal(city, _city(equal, city), style)
        _plot_joint(city, _city(joint, city), style)


if __name__ == "__main__":
    main()