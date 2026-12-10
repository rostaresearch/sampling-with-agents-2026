import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct


def record_bytes(handle, expected=None, collect=False):
    marker = handle.read(4)
    if len(marker) != 4:
        raise ValueError("Missing DCD record marker")
    length = struct.unpack("<i", marker)[0]
    if length <= 0 or (expected is not None and length != expected):
        raise ValueError(f"Unexpected DCD record length {length}, expected {expected}")
    if collect:
        payload = handle.read(length)
    else:
        handle.seek(length, 1)
        payload = None
    if handle.read(4) != marker:
        raise ValueError("Incomplete or mismatched DCD record")
    return payload


def check_dcd(path, expected_frames):
    with path.open("rb") as handle:
        marker, frames = struct.unpack_from("<4si", record_bytes(handle, 84, collect=True))
        if marker != b"CORD" or frames != expected_frames:
            raise ValueError(f"The trajectory header does not match the run length: {path}")
        record_bytes(handle)
        atoms = struct.unpack("<i", record_bytes(handle, 4, collect=True))[0]
        for _ in range(frames):
            record_bytes(handle, 48)
            for _ in range(3):
                record_bytes(handle, atoms * 4)
        if handle.read(1):
            raise ValueError(f"Unexpected data after the last declared frame: {path}")
    return frames


def summarize(folder):
    with (folder / "trace.csv").open(newline="") as handle:
        data = list(csv.DictReader(handle))
    report = json.loads((folder / "result.json").read_text())
    criterion = report["criterion"]
    hits, confirmed = 0, None
    max_distance = 0.0
    for row in data:
        radius = float(row["separation_nm"])
        contact = float(row["min_contact_nm"])
        max_distance = max(max_distance, radius)
        hits = hits + 1 if radius > criterion["separation_nm"] and contact > criterion["min_contact_nm"] else 0
        if hits == criterion["consecutive_observations"] and confirmed is None:
            confirmed = float(row["time_ps"])
    if confirmed != report["confirmed_escape_ps"] or abs(max_distance - report["maximum_separation_nm"]) > 1e-9:
        raise ValueError(f"Recorded escape is inconsistent with trace: {folder}")
    executed = int(data[-1]["step"])
    if executed != report["executed_steps"]:
        raise ValueError(f"Run ended at a different step than reported: {folder}")
    source = folder / "bound-start.xml"
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["equilibration"]["restart_sha256"]:
        raise ValueError(f"The bound restart checksum does not match: {folder}")
    frames = check_dcd(folder / "escape.dcd", executed // 50)
    final = data[-1]
    return {
        "run": folder.name, "system": report["system"],
        "coordinate": report.get("bias_coordinate", "distance"),
        "bias_shape": report.get("bias_shape", "signed"),
        "bias_cap_kcal_mol": report["maximum_bias_kcal_mol"],
        "confirmed_escaped": confirmed is not None, "confirmed_escape_ps": confirmed,
        "max_separation_nm": max_distance, "final_separation_nm": float(final["separation_nm"]),
        "final_min_contact_nm": float(final["min_contact_nm"]),
        "executed_steps": executed, "dcd_frames": frames, "seed": report["seed"],
        "start_cavity_waters": int(data[0]["cavity_waters"]), "end_cavity_waters": int(final["cavity_waters"]),
        "bound_restart_sha256": report["equilibration"]["restart_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", type=Path)
    args = parser.parse_args()
    rows = [summarize(path.parent) for path in sorted(args.outputs.glob("kombi-*/result.json"))]
    if not rows:
        raise ValueError("No completed KOMBI result files")
    with (args.outputs / "kombi-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['run']}: max {row['max_separation_nm']:.3f} nm, "
              f"confirmed {row['confirmed_escape_ps']} ps, {row['dcd_frames']} frames")


if __name__ == "__main__":
    main()
