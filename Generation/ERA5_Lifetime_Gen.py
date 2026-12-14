# -*- coding: utf-8 -*-
"""
Patch Lifetime Tracker

Tracks calm-wind patches through time using pixel overlap.

Algorithm
---------
1. Load patches and pixels from SQLite.
2. Link patches between consecutive 3-hour timesteps.
3. Build event chains.
4. Compute lifetime statistics.
5. Save results back to SQLite.
"""

import sqlite3
from collections import defaultdict
from datetime import timedelta

import pandas as pd

import os

# ==========================================================
# OUTPUT
# ==========================================================

OUT_DIR = (
    r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor"
    r"\0Wind\ClimChange\Lifetime"
)

os.makedirs(OUT_DIR, exist_ok=True)

OUT_DB = os.path.join(
    OUT_DIR,
    "Lifetime.sqlite"
)
# ==========================================================
# CONFIG
# ==========================================================

PATCH_DB = (
    r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor"
    r"\0Wind\ClimChange\PatchDatabase_AllPixels.sqlite"
)

# None = whole database
START_DATE = None
END_DATE   = None

MIN_OVERLAP_PIXELS = 3
OVERLAP_THRESHOLDS = [1, 2, 3, 4]

# ==========================================================
# LOAD DATABASE
# ==========================================================

print("Loading patch database...")

conn = sqlite3.connect(PATCH_DB)

# ------------------------------------------
# Load patch table
# ------------------------------------------

query = """
SELECT *
FROM patches
"""

if START_DATE is not None:

    query += f"""
    WHERE time >= '{START_DATE}'
      AND time <  '{END_DATE}'
    """

query += """
ORDER BY time
"""

patches = pd.read_sql_query(
    query,
    conn,
    parse_dates=["time"],
)

print(f"Loaded {len(patches):,} patches")

# ------------------------------------------
# Load only required pixels
# ------------------------------------------
pixel_query = """
SELECT patch_id, row, col
FROM patch_pixels
"""

pixels = pd.read_sql_query(
    pixel_query,
    conn,
)

conn.close()

print(f"Loaded {len(pixels):,} pixels")

# ==========================================================
# BUILD LOOKUP TABLES
# ==========================================================

print("Building lookup tables...")

# ------------------------------------------
# Pixel lookup
#
# patch_id -> {(row,col), ...}
# ------------------------------------------

pixel_lookup = defaultdict(set)

for row in pixels.itertuples(index=False):

    pixel_lookup[row.patch_id].add(
        (row.row, row.col)
    )

# ------------------------------------------
# Time lookup
#
# timestamp -> [patch_ids]
# ------------------------------------------

time_lookup = defaultdict(list)

for row in patches.itertuples(index=False):

    time_lookup[row.time].append(
        row.patch_id
    )

times = sorted(time_lookup.keys())

print(f"Unique timesteps : {len(times):,}")
print(f"Pixel lookups    : {len(pixel_lookup):,}")


# ==========================================================
# PERSISTENT-CORE TRACKING - SAME METHOD AS AMSR2
# ==========================================================

def track_persistent_events(threshold):

    active = []
    completed = []
    next_event_id = 1

    previous_time = None

    for step, current_time in enumerate(times):

        # Only consecutive 3-hour observations can be linked.
        if (
            previous_time is not None
            and current_time - previous_time != timedelta(hours=3)
        ):
            completed.extend(active)
            active = []

        previous_time = current_time

        patch_ids = time_lookup[current_time]

        current_patches = []

        for patch_id in patch_ids:

            pixel_set = pixel_lookup[patch_id]

            rows = [p[0] for p in pixel_set]
            cols = [p[1] for p in pixel_set]

            current_patches.append({
                "patch_id": patch_id,
                "pixels": pixel_set,
                "bbox": (
                    min(rows), max(rows),
                    min(cols), max(cols)
                )
            })

        # Index current patches by pixel for faster matching.
        pixel_to_patch = defaultdict(list)

        for i, patch in enumerate(current_patches):
            for pixel in patch["pixels"]:
                pixel_to_patch[pixel].append(i)

        used = set()
        new_active = []

        # Process existing events in their original order,
        # as in the AMSR2 tracker.
        for event in active:

            best_idx = -1
            best_overlap = 0
            best_core = None

            ey0, ey1, ex0, ex1 = event["bbox"]

            # Only patches sharing pixels with the
            # persistent core can qualify.
            candidates = set()

            for pixel in event["core"]:
                candidates.update(
                    pixel_to_patch.get(pixel, [])
                )

            for i in sorted(candidates):

                if i in used:
                    continue

                patch = current_patches[i]

                py0, py1, px0, px1 = patch["bbox"]

                # Same bounding-box check as AMSR2.
                if (
                    ey1 < py0 or py1 < ey0
                    or ex1 < px0 or px1 < ex0
                ):
                    continue

                intersection = (
                    event["core"] & patch["pixels"]
                )

                overlap = len(intersection)

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = i
                    best_core = intersection

            if best_overlap >= threshold:

                patch = current_patches[best_idx]

                used.add(best_idx)

                event["core"] = best_core
                event["bbox"] = patch["bbox"]
                event["records"].append(patch["patch_id"])

                new_active.append(event)

            else:
                completed.append(event)

        # Every unmatched patch starts a new event.
        for i, patch in enumerate(current_patches):

            if i in used:
                continue

            new_active.append({
                "event_id": next_event_id,
                "core": patch["pixels"].copy(),
                "bbox": patch["bbox"],
                "records": [patch["patch_id"]]
            })

            next_event_id += 1

        active = new_active

        if (step + 1) % 5000 == 0:
            print(
                f"[TRACK] Threshold {threshold}: "
                f"{step + 1:,}/{len(times):,} timesteps",
                flush=True
            )

    completed.extend(active)

    # Build event records and summary.
    records = []
    summaries = []

    for event in completed:

        patch_ids = event["records"]
        n_steps = len(patch_ids)

        for event_step, patch_id in enumerate(
            patch_ids, start=1
        ):
            records.append({
                "patch_id": patch_id,
                "event_id": event["event_id"],
                "event_step": event_step,
                "lifetime_steps": n_steps,
                "event_fraction": (
                    (event_step - 1) / (n_steps - 1)
                    if n_steps > 1 else 0.0
                )
            })

        summaries.append({
            "event_id": event["event_id"],
            "first_patch": patch_ids[0],
            "last_patch": patch_ids[-1],
            "lifetime_steps": n_steps,
            "n_steps": n_steps,
            "duration_hours": (n_steps - 1) * 3,
            "core_pixels": len(event["core"])
        })

    events_df = pd.DataFrame(records)
    summary_df = pd.DataFrame(summaries)

    return events_df, summary_df


# ==========================================================
# OVERLAP SENSITIVITY
# ==========================================================

sensitivity_results = []

selected_events = None
selected_summary = None

for threshold in OVERLAP_THRESHOLDS:

    print(
        f"\n===== PERSISTENT-CORE OVERLAP: "
        f"{threshold} PIXELS =====",
        flush=True
    )

    test_events, test_summary = (
        track_persistent_events(threshold)
    )

    hours = test_summary["duration_hours"]

    sensitivity_results.append({
        "Overlap (pixels)": threshold,
        "Total events": len(hours),
        ">=3 h (%)": 100 * (hours >= 3).mean(),
        ">=6 h (%)": 100 * (hours >= 6).mean(),
        ">=12 h (%)": 100 * (hours >= 12).mean(),
        "Maximum (h)": int(hours.max())
    })

    if threshold == MIN_OVERLAP_PIXELS:
        selected_events = test_events
        selected_summary = test_summary

    del test_events, test_summary


sensitivity_df = pd.DataFrame(sensitivity_results)

print("\n===== ERA5 PERSISTENT-CORE SENSITIVITY =====")
print(sensitivity_df.to_string(index=False))

sensitivity_df.to_csv(
    os.path.join(
        OUT_DIR,
        "ERA5_Overlap_Sensitivity.csv"
    ),
    index=False
)


# ==========================================================
# SAVE SELECTED THREE-PIXEL TRACKING RESULTS
# ==========================================================

if selected_events is None:
    raise ValueError(
        "MIN_OVERLAP_PIXELS was not tested."
    )

patch_times = patches[["patch_id", "time"]]

event_summary = selected_summary.merge(
    patch_times.rename(
        columns={
            "patch_id": "first_patch",
            "time": "start_time"
        }
    ),
    on="first_patch"
)

event_summary = event_summary.merge(
    patch_times.rename(
        columns={
            "patch_id": "last_patch",
            "time": "end_time"
        }
    ),
    on="last_patch"
)

events = selected_events.merge(
    patches,
    on="patch_id",
    how="left"
)

# Verify that every detected patch belongs to one event.
if len(events) != len(patches):
    raise ValueError(
        "Tracking did not preserve all patch detections."
    )

if not events["patch_id"].is_unique:
    raise ValueError(
        "A patch was assigned to multiple events."
    )

print("\nSaving persistent-core tracking results...")

# Save a backup before replacing the existing database.
if os.path.exists(OUT_DB):
    import shutil

    backup = os.path.join(
        OUT_DIR,
        "Lifetime_BeforePersistentCore.sqlite"
    )

    if not os.path.exists(backup):
        shutil.copy2(OUT_DB, backup)

conn = sqlite3.connect(OUT_DB)

try:
    # Keep the existing table names used by Figure 6.
    events.to_sql(
        "event_patches",
        conn,
        if_exists="replace",
        index=False
    )

    event_summary.to_sql(
        "event_summary",
        conn,
        if_exists="replace",
        index=False
    )

    # The old patch_links table describes a different
    # algorithm and must not be retained.
    conn.execute("DROP TABLE IF EXISTS patch_links")

    conn.commit()

finally:
    conn.close()

print(f"\nSensitivity table saved to: {OUT_DIR}")
print(f"Lifetime database saved to: {OUT_DB}")
print("Persistent-core tracking complete.")

