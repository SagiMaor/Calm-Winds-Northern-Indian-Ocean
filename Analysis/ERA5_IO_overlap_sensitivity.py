"""ERA5 persistent-core overlap sensitivity for Northern Indian Ocean.

Read-only. Reconstructs events using the original ERA5_Lifetime_Gen(4).py
matching rule, for overlap thresholds 1, 2, 3, 4. Prints results only.

Patches are selected by centroid inside an expanded box; events are counted
only when their first patch centroid is inside the exact study domain.
A centroid buffer is an approximation, not a proof of global equivalence.
"""

from collections import defaultdict
from datetime import timedelta
from pathlib import Path
import sqlite3
import pandas as pd

BASE = Path(r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange")
PATCH_DB = BASE / "PatchDatabase_AllPixels.sqlite"

LAT_MIN, LAT_MAX = -15.0, 25.0
LON_MIN, LON_MAX = 40.0, 100.0
BUFFER_DEG = 5.0  # increase and rerun to test boundary sensitivity
OVERLAPS = (1, 2, 3, 4)

# Existing Fig. 4 benchmark for 3-pixel overlap. Not guaranteed to match
# if the buffer changes the event reconstruction near domain boundaries.
EXPECTED_THREE_PIXEL_EVENTS = 800_050
EXPECTED_THREE_PIXEL_PERSISTENT = 78_836


def inside(lat, lon):
    lon = (lon + 180) % 360 - 180
    return LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX


def finish_event(event, counts):
    if not event["born_inside"]:
        return
    steps = event["steps"]
    counts["total"] += 1
    for minimum in (2, 3, 5):
        if steps >= minimum:
            counts[minimum] += 1


def run():
    if not PATCH_DB.is_file():
        raise FileNotFoundError(PATCH_DB)

    # Explicit read-only connection. Longitude in this database is expected
    # to be in the 0..360 or -180..180 convention; IO longitudes are positive.
    uri = PATCH_DB.resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        print("Loading patch metadata within buffered Indian Ocean domain...")
        metadata = pd.read_sql_query(
            """
            SELECT rowid AS source_order, patch_id, time, lat, lon, n_pixels
            FROM patches
            WHERE lat BETWEEN ? AND ?
              AND lon BETWEEN ? AND ?
              AND n_pixels >= 1
            ORDER BY time, source_order
            """,
            con,
            params=(LAT_MIN-BUFFER_DEG, LAT_MAX+BUFFER_DEG,
                    LON_MIN-BUFFER_DEG, LON_MAX+BUFFER_DEG),
        )
        if metadata.empty:
            raise RuntimeError("No patches selected. Check coordinates and database.")
        if metadata.patch_id.duplicated().any():
            raise RuntimeError("Duplicate patch_id in selected database records")
        metadata["time"] = pd.to_datetime(metadata["time"])
        metadata["born_inside"] = [inside(a, b) for a, b in
                                   zip(metadata.lat, metadata.lon)]
        print(f"Selected {len(metadata):,} patches; "
              f"{metadata.born_inside.sum():,} with centroids inside IO.")

        # Temporary table is connection-local. URI mode=ro prevents modifying
        # the source database; SQLite temp storage is allowed.
        con.execute("CREATE TEMP TABLE selected_ids (patch_id INTEGER PRIMARY KEY)")
        con.executemany("INSERT INTO selected_ids VALUES (?)",
                        ((int(pid),) for pid in metadata.patch_id))
        pixel_lookup = defaultdict(set)
        print("Loading footprints for selected patches only...")
        cursor = con.execute("""
            SELECT px.patch_id, px.row, px.col
            FROM patch_pixels px
            JOIN selected_ids s ON s.patch_id = px.patch_id
        """)
        for pid, row, col in cursor:
            pixel_lookup[int(pid)].add((int(row), int(col)))
        if any(not pixel_lookup[int(pid)] for pid in metadata.patch_id):
            raise RuntimeError("Missing footprint for one or more selected patches")

        # Prepare time groups once. Preserve original patch order within each
        # timestamp (original tracker used SELECT * ORDER BY time).
        groups = []
        for timestamp, frame in metadata.groupby("time", sort=True):
            patches = []
            for rec in frame.itertuples(index=False):
                pix = pixel_lookup[int(rec.patch_id)]
                rr = [p[0] for p in pix]
                cc = [p[1] for p in pix]
                patches.append({
                    "pixels": pix,
                    "bbox": (min(rr), max(rr), min(cc), max(cc)),
                    "born_inside": bool(rec.born_inside),
                })
            groups.append((timestamp, patches))

        print(f"Tracking {len(groups):,} timestamps with thresholds {OVERLAPS}...")
        states = {k: {"active": [], "counts": defaultdict(int)} for k in OVERLAPS}
        previous_time = None
        for frame_index, (timestamp, patches) in enumerate(groups, 1):
            contiguous = previous_time is None or timestamp - previous_time == timedelta(hours=3)
            previous_time = timestamp
            pixel_to_patch = defaultdict(list)
            for i, patch in enumerate(patches):
                for pixel in patch["pixels"]:
                    pixel_to_patch[pixel].append(i)

            for threshold, state in states.items():
                if not contiguous:
                    for event in state["active"]:
                        finish_event(event, state["counts"])
                    state["active"] = []

                used = set()
                next_active = []
                for event in state["active"]:
                    best_idx, best_overlap, best_core = -1, 0, None
                    candidates = set()
                    for pixel in event["core"]:
                        candidates.update(pixel_to_patch.get(pixel, ()))
                    ey0, ey1, ex0, ex1 = event["bbox"]
                    for i in sorted(candidates):
                        if i in used:
                            continue
                        patch = patches[i]
                        py0, py1, px0, px1 = patch["bbox"]
                        if ey1 < py0 or py1 < ey0 or ex1 < px0 or px1 < ex0:
                            continue
                        core = event["core"] & patch["pixels"]
                        overlap = len(core)
                        if overlap > best_overlap:
                            best_idx, best_overlap, best_core = i, overlap, core
                    if best_overlap >= threshold:
                        used.add(best_idx)
                        event["core"] = best_core
                        event["bbox"] = patches[best_idx]["bbox"]
                        event["steps"] += 1
                        next_active.append(event)
                    else:
                        finish_event(event, state["counts"])

                for i, patch in enumerate(patches):
                    if i not in used:
                        next_active.append({
                            "core": patch["pixels"].copy(),
                            "bbox": patch["bbox"],
                            "born_inside": patch["born_inside"],
                            "steps": 1,
                        })
                state["active"] = next_active

            if frame_index % 5000 == 0:
                print(f"  {frame_index:,}/{len(groups):,} timestamps", flush=True)

        for state in states.values():
            for event in state["active"]:
                finish_event(event, state["counts"])

        print("\nERA5 IO PERSISTENT-CORE OVERLAP SENSITIVITY")
        print(f"Domain: {LAT_MIN} to {LAT_MAX} lat; {LON_MIN} to {LON_MAX} lon")
        print(f"Input centroid buffer: {BUFFER_DEG:g} degrees")
        print("Elapsed lifetime = (number of observations - 1) * 3 hours")
        print(f"{'Overlap':>8} {'Total events':>15} {'>=3h (%)':>12} "
              f"{'>=6h (%)':>12} {'>=12h (%)':>12} {'>=3h N':>12}")
        for threshold in OVERLAPS:
            c = states[threshold]["counts"]
            n = c["total"]
            if not n:
                raise RuntimeError(f"No events at threshold {threshold}")
            print(f"{threshold:8d} {n:15,d} {100*c[2]/n:12.4f} "
                  f"{100*c[3]/n:12.4f} {100*c[5]/n:12.4f} {c[2]:12,d}")

        c = states[3]["counts"]
        print("\nThree-pixel check against existing Fig. 4:")
        print(f"  Total events: {c['total']:,} (reference {EXPECTED_THREE_PIXEL_EVENTS:,})")
        print(f"  >=3h events: {c[2]:,} (reference {EXPECTED_THREE_PIXEL_PERSISTENT:,})")
        if (c["total"] != EXPECTED_THREE_PIXEL_EVENTS or
                c[2] != EXPECTED_THREE_PIXEL_PERSISTENT):
            print("  WARNING: Different from existing Fig. 4. Do not replace Table S3 yet.")
            print("  Test a larger BUFFER_DEG and investigate input order / database version.")
        else:
            print("  PASS: exact match to existing Fig. 4 benchmark.")
    finally:
        con.close()


if __name__ == "__main__":
    run()
