#!/usr/bin/env python3
"""Writes the set.txt of the three engine sets (NVFP4, INT8, FP8) from wilsjo2's OptiScaler NR "nvfp4" folder.

The release does not carry that folder: a player puts it into the OptiScaler folder, and each set's list says which of
its files the set needs (name, size, CRC32 and, for weights files, the weights number that needs it). Run this again when
the host is updated to a new release (see OptiScaler/dlssnr/engine_nvfp4/wilsjo/SOURCE.txt), then check the diff.

    python tools/make_engine_lists.py --folder <the nvfp4 folder> --host-version v0.10.3.2 [--out <folder>] [--check]

--out defaults to OptiScaler/dlssnr/engine_sets. With --check nothing is written: the folder is compared with the lists
that are there, and the exit code is 1 when they differ (a way to see that a folder is the one a list was made for).

Only names, sizes and CRC32 go into a list. The folder itself is never copied or checked in.
"""
import argparse
import os
import re
import sys
import zlib

SETS = [
    # (set folder name, engine, weights the combo lists, prefix of the set's own pack folder inside the nvfp4 folder,
    #  gpu text, what the set is for)
    ("NVFP4 (RTX 50)", "nvfp4", [("Original", 0), ("2xPass", 10), ("3xPass", 11)], "", "sm120",
     "the 4-bit host runs Model A for Preset A passes (RTX 50 only)"),
    ("INT8 (RTX 30+)", "int8", [("Original", 1), ("2xPass", 2)], "int8/",
     "RTX 30 sm86, RTX 40 sm89 (the shared helper file falls back to sm86), RTX 50 sm120",
     "the INT8 host runs Model A for Preset A passes (RTX 30 or newer; not tested on RTX 30 or RTX 40)"),
    ("FP8 (RTX 30+)", "fp8", [("2xPass", 5), ("3xPass", 6)], "fp8/",
     "RTX 30 sm86, RTX 40 sm89 (per file fallback to sm86), RTX 50 sm120",
     "the FP8 host runs Model A for Preset A passes (RTX 30 or newer; not tested on RTX 30 or RTX 40)"),
]
OTHER_PACKS = ("int8/", "fp8/")


def crc32_of(path):
    crc = 0
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 22)
            if not block:
                break
            crc = zlib.crc32(block, crc)
    return crc & 0xFFFFFFFF


def weights_tag(name):
    """The weights number a file belongs to by its name (None = every weights name needs it)."""
    base = os.path.basename(name)
    m = re.search(r"_set(\d+)", base)
    if m:
        return int(m.group(1))
    return None  # includes the "_trained" files: the host reads them with the 10 and 11 sets too


def files_of(folder, prefix, kind):
    out = []
    for dirpath, _, names in os.walk(folder):
        for n in names:
            rel = os.path.relpath(os.path.join(dirpath, n), folder).replace("\\", "/")
            if kind == "nvfp4":
                if rel.startswith(OTHER_PACKS):
                    continue
            elif not rel.startswith(prefix):
                continue
            out.append(rel)
    return sorted(out)


def build(folder, host_version, entry):
    set_name, kind, weights, prefix, gpu, what = entry
    wanted = {number for _, number in weights}
    lines = [
        "# Engine set: %s." % what,
        "# The files are not in this folder: they are in the \"nvfp4\" folder of wilsjo2's OptiScaler NR %s, which goes into the"
        % host_version,
        "# OptiScaler folder. Only the files the chosen weights need are checked (size and CRC32) once per session",
        "# before the plugin is loaded.",
        "format=2",
        "name=%s" % set_name,
        "engine=%s" % kind,
        "engine_dll=nr_engine.dll",
        "files_from=nvfp4",
        "host_version=%s" % host_version,
        "gpu=%s" % gpu,
        "source=files of wilsjo2's OptiScaler NR %s release" % host_version,
    ]
    for name, number in weights:
        lines.append("weights.%s=%d" % (name, number))
    n = 0
    for rel in files_of(folder, prefix, kind):
        tag = weights_tag(rel)
        if tag is not None and tag not in wanted:
            continue  # a weights file of a name this set does not offer
        if kind == "nvfp4":
            tag = None  # NVFP4 loads every weights set it finds at its first create: all of them are checked
        path = os.path.join(folder, rel)
        n += 1
        line = "file.%d=%s|%d|%08X" % (n, rel, os.path.getsize(path), crc32_of(path))
        if tag is not None:
            line += "|w=%d" % tag
        lines.append(line)
    return "\r\n".join(lines) + "\r\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="wilsjo2's nvfp4 folder")
    ap.add_argument("--host-version", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OptiScaler", "dlssnr",
                                                   "engine_sets"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not os.path.isdir(args.folder):
        print("not a folder: " + args.folder)
        return 2
    differ = False
    for entry in SETS:
        text = build(args.folder, args.host_version, entry)
        target = os.path.join(args.out, entry[0], "set.txt")
        if args.check:
            have = open(target, "rb").read().decode("utf-8") if os.path.isfile(target) else None
            # line endings do not count (a checkout may have changed them)
            same = have is not None and have.replace("\r\n", "\n") == text.replace("\r\n", "\n")
            print("%-18s %s" % (entry[0], "same" if same else "DIFFERENT"))
            differ = differ or not same
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(text.encode("utf-8"))
            print("%-18s %d files" % (entry[0], text.count("\nfile.")))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
