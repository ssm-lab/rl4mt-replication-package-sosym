#!/usr/bin/env python3
"""Summarize frozen-policy evaluation episodes and action trajectories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("LEFT", "DOWN", "RIGHT", "UP")
GROUP = ["configuration", "uncertainty"]
POLICY = GROUP + ["policy_id", "source_block"]
EPISODE = POLICY + ["eval_seed", "episode"]


def summarize_group(episode_file):
    """Join logs by episode ID, then calculate one row per trained policy."""
    episodes = pd.read_csv(episode_file, keep_default_na=False)
    trajectories = pd.read_csv(episode_file.with_name("trajectories.csv"), keep_default_na=False)
    if episodes.empty or episodes.duplicated(EPISODE).any():
        raise ValueError(f"Empty or duplicate episodes: {episode_file}")
    if not episodes.success.isin([0, 1]).all() or not trajectories.action.isin(ACTIONS).all():
        raise ValueError(f"Invalid success or action value: {episode_file}")
    if (episodes.steps < 1).any() or trajectories.duplicated(EPISODE + ["step"]).any():
        raise ValueError(f"Invalid steps or duplicate trajectory rows: {episode_file}")

    # Prevent partial logs or mismatched episode IDs from silently entering a summary.
    counts = trajectories.groupby(EPISODE).step.agg(["count", "min", "max"])
    check = episodes.set_index(EPISODE).join(counts)
    if not ((check.steps == check["count"]) & (check["min"] == 1) & (check.steps == check["max"])).all():
        raise ValueError(f"Episode steps do not match trajectories: {episode_file}")
    trajectories = trajectories.merge(
        episodes[EPISODE + ["success"]], on=EPISODE, how="left", validate="many_to_one"
    )
    if trajectories.success.isna().any():
        raise ValueError(f"Trajectory has no matching episode: {episode_file}")

    result = episodes.groupby(POLICY).agg(
        episodes=("success", "size"), successes=("success", "sum"),
    )
    result["success_rate"] = result.successes / result.episodes
    successful = episodes.loc[episodes.success == 1].groupby(POLICY)
    result["successful_steps_mean"] = successful.steps.mean()
    # Mean executions of each action per successful episode, not an action proportion.
    action_counts = (trajectories.loc[trajectories.success == 1]
                     .groupby(POLICY + ["action"]).size().unstack("action"))
    action_counts = action_counts.reindex(index=result.index, columns=ACTIONS).fillna(0)
    for action in ACTIONS:
        result["successful_" + action.lower() + "_count_mean"] = (
            action_counts[action] / result.successes.replace(0, np.nan)
        )
    return result.reset_index()


def configuration_summary(policies):
    """Equal weight per trained policy; std is sample SD (ddof=1), not a CI."""
    metrics = ["success_rate", "successful_steps_mean"]
    metrics += ["successful_" + a.lower() + "_count_mean" for a in ACTIONS]
    rows = []
    for (configuration, uncertainty), group in policies.groupby(GROUP, sort=False):
        row = dict(configuration=configuration, uncertainty=uncertainty,
                   policies=len(group), episodes=int(group.episodes.sum()),
                   successes=int(group.successes.sum()),
                   policies_with_success=int((group.successes > 0).sum()))
        for metric in metrics:
            # NaN excludes policies with no successful episodes from conditional metrics.
            label = metric.removesuffix("_mean")
            row[label + "_mean"] = group[metric].mean()
            row[label + "_std"] = group[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "02-data/evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "04-results/evaluation")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    files = sorted(source.glob("*/u-*/episodes.csv"))
    if not files:
        raise ValueError(f"No evaluation episode CSVs found: {source}")
    policies = pd.concat([summarize_group(file) for file in files], ignore_index=True)
    policies = policies.sort_values(POLICY).reset_index(drop=True)
    summary = configuration_summary(policies)
    output.mkdir(parents=True, exist_ok=True)
    policies.to_csv(output / "policy_summary.csv", index=False, float_format="%.8f", na_rep="NA")
    summary.to_csv(output / "configuration_summary.csv", index=False, float_format="%.8f", na_rep="NA")
    print(f"Saved {len(policies)} policy summaries and {len(summary)} configuration summaries to {output}")
    print(f"Episodes: {int(policies.episodes.sum()):,}")


if __name__ == "__main__":
    main()
