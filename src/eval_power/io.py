"""Explicit shared-item CSV input for the CLI and Python API."""

import csv

import numpy as np


def read_paired_csv(path):
    """Return (item_ids, binary outcomes[n, 2]) from one shared-item table.

    Required columns are exactly item_id, model_a, model_b, in any order. Each
    nonempty ID occurs once. Both scores must be literal 0 or 1; missing items
    are errors, not silently dropped or joined by row position across files.
    A UTF-8 byte-order mark, as written by spreadsheet exports, is accepted.
    """
    ids, rows, seen = [], [], set()
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            columns = ["item_id", "model_a", "model_b"]
            if sorted(header) != columns:
                raise ValueError("CSV line 1: columns must be exactly item_id,model_a,model_b")
            id_col, a_col, b_col = map(header.index, columns)
            for row in reader:
                if not row:
                    continue
                if len(row) != 3:
                    raise ValueError(f"CSV line {reader.line_num}: expected exactly three fields")
                item_id, a, b = row[id_col], row[a_col], row[b_col]
                # NumPy fixed-width strings strip trailing NULs, collapsing distinct IDs.
                if "\0" in item_id or not item_id.strip() or item_id in seen:
                    raise ValueError(
                        f"CSV line {reader.line_num}: item_id must be unique, nonempty and NUL-free"
                    )
                if a not in ("0", "1") or b not in ("0", "1"):
                    raise ValueError(
                        f"CSV line {reader.line_num}: model_a and model_b must both be 0 or 1"
                    )
                seen.add(item_id)
                ids.append(item_id)
                rows.append([int(a), int(b)])
        except csv.Error as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    if len(rows) < 2:
        raise ValueError("CSV pilot requires at least two shared items")
    return np.array(ids), np.array(rows, dtype=np.uint8)
