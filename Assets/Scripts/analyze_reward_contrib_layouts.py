"""
Combine per-layout reward-contribution logs into one table (mean and range across layouts).

Usage:
    python analyze_reward_contrib_layouts.py reward_contrib_layout*.csv
Each CSV = one test layout (written by PIEAS_UAV_LEARNER [CONTRIB] logging).
Outputs: reward_contrib_by_layout.csv, reward_contrib_layouts_table.tex
"""
import sys, glob, os
import pandas as pd

DENSE = ["progress", "approach", "proximity", "velocity", "drift", "bearing", "obstacle",
         "boundary", "safety", "altitude", "alive", "hold_stability", "hold_precision",
         "building", "staying", "grace_warning", "abandon"]
TERMINAL = ["completion", "swarm_jackpot", "re_acquired", "bad_switch", "good_switch"]
COOP = ["target_quality", "voronoi", "empty_target", "almost_full", "communication",
        "emergency", "scheduled"]


def category(k):
    if any(x in k for x in DENSE): return "Dense"
    if any(x in k for x in TERMINAL): return "Terminal"
    if any(x in k for x in COOP): return "Cooperative"
    return "Remaining"


def esc(t):
    return t.replace("_", "\\_")


def shares_for_file(path):
    df = pd.read_csv(path)
    df = df[df["steps"] > 0].reset_index(drop=True)
    # Each Play session restarts every agent's episode counter at 0. If the file holds
    # several sessions (old data not deleted), keep only each agent's LAST session.
    sess = (df.groupby("agent")["episode"].diff() < 0).groupby(df["agent"]).cumsum()
    df = df.assign(_session=sess)
    last = df.groupby("agent")["_session"].transform("max")
    if (df["_session"] > 0).any():
        n_drop = int((df["_session"] < last).sum())
        print(f"  NOTE {path}: {int(last.max()) + 1} Play sessions found - keeping only the last one "
              f"(dropped {n_drop} earlier rows)")
        df = df[df["_session"] == last]
    df = df.drop(columns="_session")
    if df.groupby("agent")["episode"].min().max() > 0:
        print(f"  WARNING {path}: some agents have no episode-0 rows - file may start mid-session")
    dup = df.duplicated(["behavior", "agent", "episode", "component"]).sum()
    if dup:
        print(f"  WARNING {path}: {dup} duplicate rows - was an old CSV appended? Delete it before each run.")
    layout = os.path.splitext(os.path.basename(path))[0].replace("reward_contrib_", "")
    steps = df.drop_duplicates(["behavior", "agent", "episode"])["steps"].sum()
    hold = df[df.component == "hold_base"]["active_steps"].sum() / max(steps, 1)
    print(f"  {layout}: {len(df.drop_duplicates(['behavior','agent','episode']))} agent-episodes, "
          f"{steps} agent-steps, at hold radius {100*hold:.2f}% of steps")
    out = []
    for beh, g in df.groupby("behavior"):
        tot = g.groupby("component")["abs_sum"].sum()
        s = 100 * tot / tot.sum()
        out.append(pd.DataFrame({"layout": layout, "behavior": beh,
                                 "component": s.index, "share_pct": s.values}))
    return pd.concat(out)


def main(paths):
    files = sorted({f for p in paths for f in glob.glob(p)})
    if not files:
        sys.exit("No CSV files found.")
    print(f"Layouts: {len(files)}")
    allsh = pd.concat(shares_for_file(f) for f in files)
    # components missing in a layout count as 0%
    full = (allsh.pivot_table(index=["behavior", "component"], columns="layout",
                              values="share_pct").fillna(0.0))
    full.to_csv("reward_contrib_by_layout.csv")
    stats = pd.DataFrame({"mean": full.mean(axis=1), "min": full.min(axis=1),
                          "max": full.max(axis=1)}).reset_index()
    stats["category"] = stats["component"].map(category)

    behs = sorted(stats["behavior"].unique())
    for b in behs:
        t = stats[stats.behavior == b].sort_values("mean", ascending=False)
        print(f"\n=== {b} (mean [min-max] across {len(files)} layouts) ===")
        for r in t.itertuples():
            if r.max >= 0.1:
                print(f"  {r.component:28s} {r.category:12s} {r.mean:6.1f}  [{r.min:.1f}-{r.max:.1f}]")
        cat = full.loc[b].groupby(full.loc[b].index.map(category)).sum()
        print("  By category (mean):", cat.mean(axis=1).round(1).to_dict())

    # LaTeX table: mean (range) for each island
    order = stats.groupby("component")["mean"].max().sort_values(ascending=False)
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Share of each reward component in the cumulative normalized reward magnitude "
             r"$\sum_t |w_c r_c/\kappa_{\phi(c)}|$, averaged over " + str(len(files)) +
             r" test layouts (range across layouts in parentheses), for both island policies. "
             r"Components below 0.1\% are omitted.}",
             r"\label{tab:reward_contrib}",
             r"\begin{tabular}{@{}ll" + "c" * len(behs) + r"@{}}", r"\toprule",
             r"\textbf{Component} & \textbf{Category} & " +
             " & ".join(r"\textbf{" + esc(b) + r" (\%)}" for b in behs) + r" \\", r"\midrule"]
    for comp in order.index:
        rows = stats[stats.component == comp].set_index("behavior")
        if rows["max"].max() < 0.1:
            continue
        cells = []
        for b in behs:
            if b in rows.index:
                r = rows.loc[b]
                cells.append(f"{r['mean']:.1f} ({r['min']:.1f}--{r['max']:.1f})")
            else:
                cells.append("--")
        lines.append(esc(comp) + f" & {category(comp)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("reward_contrib_layouts_table.tex", "w").write("\n".join(lines))
    print("\nWrote reward_contrib_by_layout.csv and reward_contrib_layouts_table.tex")


if __name__ == "__main__":
    main(sys.argv[1:] or ["reward_contrib_*.csv"])
