#!/usr/bin/env python3
"""Check the Hopper16 production mask reader without CUDA or Git history."""
import argparse
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .host_cxx import compiler_command, compiler_flags
else:
    from host_cxx import compiler_command, compiler_flags

HERE = Path(__file__).resolve().parent
MODES = (
    ("narrow mode 3", 0, 0, 0, 0),
    ("wide mode 3", 1, 0, 0, 0),
    ("wide grouped mode 4", 1, 1, 0, 0),
    ("narrow joint mode 5", 0, 0, 1, 0),
    ("wide joint mode 5", 1, 0, 0, 1),
    ("wide joint and grouped", 1, 1, 0, 1),
)
FLAGS = ("LF_FL16_SEER_WIDE", "LF_FL16_SEER_GROUPS", "LF_FL_SEER_JOINT", "LF_FL_SEER_WIDE_JOINT")


def switched_off(source, switch):
    """The text as the preprocessor leaves it with one flat switch at 0."""
    out, state = [], None   # None outside, False in the dropped arm, True in the kept arm
    depth = 0
    for line in source.splitlines(keepends=True):
        word = line.split()
        if state is None:
            if word[:1] == ["#if"] and word[1:] == [switch]:
                state, depth = False, 0
            else:
                out.append(line)
            continue
        if line.startswith("#if"):
            depth += 1
        elif depth == 0 and word[:1] == ["#else"]:
            state = True
            continue
        elif depth == 0 and word[:1] == ["#elif"]:
            raise ValueError(f"{switch}: #elif is not read here")
        elif line.startswith("#endif"):
            if depth == 0:
                state = None
                continue
            depth -= 1
        if state:
            out.append(line)
    if state is not None:
        raise ValueError(f"{switch}: #if without #endif")
    return "".join(out)


def excerpt(source, begin, end):
    occurrences = source.count(begin)
    if occurrences > 1:
        raise ValueError(f"ambiguous production source marker {begin.strip()!r}: found {occurrences}")
    start = source.find(begin)
    stop = source.find(end, start + len(begin)) if start >= 0 else -1
    if start < 0 or stop < 0:
        raise ValueError(f"production source shape changed around {begin.strip()!r}")
    return source[start:stop + len(end)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined or address,undefined")
    args = parser.parse_args()
    src = args.repo / "af3" / "src"
    try:
        kernel = (src / "flash90_4x4_16_tu.cu").read_text()
        common = (src / "flash90_4x4_common.cuh").read_text()
        reader = excerpt(kernel, "  auto getItemMask =", "\n  };")
        groups = [excerpt(common, f"struct {name} {{", "\n};") for name in ("JointGroups", "Wide16Groups")]
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sdk = compiler_flags(compiler)
    sanitizers = [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"] if args.sanitize else []
    with tempfile.TemporaryDirectory(prefix="hopper16-mask-check-") as tmp:
        tmp = Path(tmp)
        (tmp / "mask_reader.inc").write_text(reader + "\n")
        (tmp / "mask_groups.inc").write_text("\n".join(groups) + "\n")
        binary = tmp / "validate_masks"
        for label, *values in MODES:
            defines = [f"-D{name}={int(value)}" for name, value in zip(FLAGS, values)]
            print(label, flush=True)
            subprocess.run([*compiler, *sdk, *sanitizers, *defines, "-std=c++17", "-O2",
                            "-DLF_FL_SP_SEER=1", "-DLF_FL16_SP_SEER=1", f"-I{tmp}",
                            str(HERE / "hopper16_mask_cases.cpp"), "-o", str(binary)], check=True, timeout=45)
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()
