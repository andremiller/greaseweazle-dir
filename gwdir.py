#!/usr/bin/env python3

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime


@dataclass
class DirEntry:
    name: str
    size: int
    attrs: str
    modified: str
    deleted: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read first two tracks via Greaseweazle and list FAT directory entries"
    )
    parser.add_argument(
        "--format",
        required=True,
        help="Greaseweazle disk format (for example: ibm.1200, ibm.1440)",
    )
    parser.add_argument("--device", help="Greaseweazle device name", default=None)
    parser.add_argument(
        "--drive",
        default="A",
        help="Drive to read (default: A)",
    )
    parser.add_argument(
        "--revs",
        default="1",
        help="Revolutions to read per track (default: 1)",
    )
    parser.add_argument(
        "--tracks",
        default="c=0:h=0-1",
        help="Track spec to read (default: c=0:h=0-1, first 2 physical tracks)",
    )
    return parser.parse_args()


def run_gw_read(args: argparse.Namespace, out_path: str) -> None:
    cmd = [
        "gw",
        "read",
        "--format",
        args.format,
        "--drive",
        args.drive,
        "--revs",
        str(args.revs),
        "--tracks",
        args.tracks,
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    cmd.append(out_path)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise RuntimeError("'gw' command not found in PATH")

    if result.returncode != 0:
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        details = stderr or stdout or "unknown error"
        raise RuntimeError(f"gw read failed: {details}")


def parse_boot_sector(data: bytes) -> dict:
    if len(data) < 62:
        raise ValueError("Image is too small to contain a valid FAT boot sector")

    bytes_per_sector = struct.unpack_from("<H", data, 11)[0]
    sectors_per_cluster = data[13]
    reserved_sectors = struct.unpack_from("<H", data, 14)[0]
    fat_count = data[16]
    root_entries = struct.unpack_from("<H", data, 17)[0]
    total_sectors_16 = struct.unpack_from("<H", data, 19)[0]
    sectors_per_fat = struct.unpack_from("<H", data, 22)[0]
    total_sectors_32 = struct.unpack_from("<I", data, 32)[0]

    if bytes_per_sector == 0:
        raise ValueError("Invalid FAT BPB: bytes/sector is zero")
    if fat_count == 0:
        raise ValueError("Invalid FAT BPB: FAT count is zero")

    total_sectors = total_sectors_16 if total_sectors_16 else total_sectors_32
    if total_sectors == 0:
        raise ValueError("Invalid FAT BPB: total sectors is zero")

    root_dir_sectors = math.ceil((root_entries * 32) / bytes_per_sector)
    root_dir_lba = reserved_sectors + (fat_count * sectors_per_fat)

    return {
        "bytes_per_sector": bytes_per_sector,
        "sectors_per_cluster": sectors_per_cluster,
        "reserved_sectors": reserved_sectors,
        "fat_count": fat_count,
        "root_entries": root_entries,
        "total_sectors": total_sectors,
        "sectors_per_fat": sectors_per_fat,
        "root_dir_lba": root_dir_lba,
        "root_dir_sectors": root_dir_sectors,
    }


def decode_83_name(raw_name: bytes, raw_ext: bytes, deleted: bool) -> str:
    name_bytes = bytearray(raw_name)
    if deleted:
        name_bytes[0] = ord("_")
    elif name_bytes[0] == 0x05:
        name_bytes[0] = 0xE5
    name = bytes(name_bytes).decode("ascii", errors="replace").rstrip()
    ext = raw_ext.decode("ascii", errors="replace").rstrip()
    if ext:
        return f"{name}.{ext}"
    return name


def decode_lfn_part(entry: bytes) -> str:
    raw = entry[1:11] + entry[14:26] + entry[28:32]
    chars: list[str] = []
    for i in range(0, len(raw), 2):
        codepoint = raw[i] | (raw[i + 1] << 8)
        if codepoint == 0x0000:
            break
        if codepoint == 0xFFFF:
            continue
        chars.append(chr(codepoint))
    return "".join(chars)


def decode_attrs(attr: int) -> str:
    flags = [
        (0x01, "R"),
        (0x02, "H"),
        (0x04, "S"),
        (0x08, "V"),
        (0x10, "D"),
        (0x20, "A"),
    ]
    out = "".join(letter for mask, letter in flags if (attr & mask))
    return out or "-"


def decode_fat_datetime(date_raw: int, time_raw: int) -> str:
    if date_raw == 0:
        return "---- -- -- --:--"
    year = 1980 + ((date_raw >> 9) & 0x7F)
    month = (date_raw >> 5) & 0x0F
    day = date_raw & 0x1F
    hour = (time_raw >> 11) & 0x1F
    minute = (time_raw >> 5) & 0x3F
    second = (time_raw & 0x1F) * 2
    try:
        dt = datetime(year, month, day, hour, minute, second)
        return dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return "---- -- -- --:--"


def parse_root_entries(image: bytes, bpb: dict) -> list[DirEntry]:
    bps = bpb["bytes_per_sector"]
    root_start = bpb["root_dir_lba"] * bps
    root_size = bpb["root_dir_sectors"] * bps
    root_end = root_start + root_size

    if root_end > len(image):
        raise ValueError(
            "Root directory is not fully contained in captured tracks. "
            "Try reading more tracks, for example: --tracks c=0-3:h=0-1"
        )

    entries: list[DirEntry] = []
    lfn_parts: list[str] = []
    root = image[root_start:root_end]
    for i in range(0, len(root), 32):
        entry = root[i : i + 32]
        first_byte = entry[0]
        if first_byte == 0x00:
            break

        attr = entry[11]
        if attr == 0x0F:
            lfn_parts.insert(0, decode_lfn_part(entry))
            continue

        deleted = first_byte == 0xE5
        short_name = decode_83_name(entry[0:8], entry[8:11], deleted)
        long_name = "".join(lfn_parts).strip()
        name = long_name or short_name
        wrt_time = struct.unpack_from("<H", entry, 22)[0]
        wrt_date = struct.unpack_from("<H", entry, 24)[0]
        size = struct.unpack_from("<I", entry, 28)[0]
        entries.append(
            DirEntry(
                name=name,
                size=size,
                attrs=decode_attrs(attr),
                modified=decode_fat_datetime(wrt_date, wrt_time),
                deleted=deleted,
            )
        )
        lfn_parts.clear()

    return entries


def print_listing(entries: list[DirEntry]) -> None:
    if not entries:
        print("No directory entries found.")
        return

    print(f"{'Name':<40} {'Size':>12} {'Modified':<16} Attr  Status")
    print("-" * 84)
    total = 0
    deleted_count = 0
    for e in entries:
        status = "DEL" if e.deleted else "OK"
        print(f"{e.name:<40} {e.size:>12,} {e.modified:<16} {e.attrs:<4}  {status}")
        total += e.size
        if e.deleted:
            deleted_count += 1
    print("-" * 84)
    print(
        f"{len(entries)} entries ({len(entries) - deleted_count} active, {deleted_count} deleted), {total:,} bytes"
    )


def main() -> int:
    args = parse_args()

    with tempfile.NamedTemporaryFile(
        prefix="gw_ls_", suffix=".img", delete=False
    ) as tmp:
        image_path = tmp.name

    try:
        run_gw_read(args, image_path)
        with open(image_path, "rb") as f:
            image = f.read()

        bpb = parse_boot_sector(image)
        entries = parse_root_entries(image, bpb)
        print_listing(entries)
        return 0
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            os.remove(image_path)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
