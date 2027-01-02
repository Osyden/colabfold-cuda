#!/usr/bin/env python3
"""Check Hopper16 accumulator, output, and gate-prefetch coordinates."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import excerpt, switched_off
from host_cxx import compiler_command, compiler_flags

HERE = Path(__file__).resolve().parent


def call_group(source, first_name):
    start = "const GPre4x4 " + first_name + " ="
    if source.count(start) != 1:
        raise ValueError(f"expected one gate prefetch group at {first_name}")
    lines = (start + source.split(start, 1)[1]).splitlines()
    for index, line in enumerate(lines):
        if not line.strip().startswith(("const GPre4x4 ", "writeOut4x4<")):
            return "\n".join(lines[:index])
    raise ValueError(f"unterminated epilogue group at {first_name}")


def extract(source):
    width = excerpt(source, "#if LF_BILINEAR_QK_D16\n#define FL16_DQK_ARG", "\n#endif")
    consumer = excerpt(source, "  constexpr bool USE_4P =", "\n// A form of streamRows16_4x4K")
    four_p = excerpt(consumer, "  constexpr bool USE_4P =", ";")
    warpgroup = excerpt(source, "  const int tid = threadIdx.x, wg =", ";")
    lanes = excerpt(source, "  const int warp = (tid >>", ";")
    skip = excerpt(consumer, "    if constexpr (USE_4P && PAIR8 != 1) {", "\n    auto scaleQTile")
    trip = excerpt(consumer, "    if (!USE_4P && PAIR8 != 1 && isTrip) {\n      if constexpr", " {\n        const int wgU")
    trip = trip.removesuffix("\n        const int wgU")
    trip_slots = excerpt(consumer, "        const int tqA = (wgU < 2) ?", ";")
    qwg = excerpt(consumer, "    } else if constexpr (QWG) {\n      const int wgU =", ";")
    wg_u = excerpt(qwg, "      const int wgU =", ";")
    bias_slot = excerpt(consumer, "      const int bSlot =", ";")
    qwg_output = excerpt(consumer, "      const int outRow0 =", "\n      const GPre4x4 gpre2_0")
    qwg_output = qwg_output.removesuffix("\n      const GPre4x4 gpre2_0")
    row_output = excerpt(consumer, "      const int rowB =", "\n      const GPre4x4 gpre3_0")
    row_output = row_output.removesuffix("\n      const GPre4x4 gpre3_0")
    return "\n".join((width, "#define FL16_KVPK_ARG", four_p, warpgroup, lanes, skip.removesuffix("\n    auto scaleQTile"), trip, wg_u, trip_slots,
                      call_group(consumer, "gpre0_0"), "      } else {",
                      call_group(consumer, "gpre1_0"), "      }", qwg, bias_slot, qwg_output,
                      call_group(consumer, "gpre2_0"), "    } else {", row_output,
                      call_group(consumer, "gpre3_0"), "    }", "#undef FL16_DQK_ARG", "#undef FL16_KVPK_ARG", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="")
    args = parser.parse_args()
    try:
        source = (args.repo / "af3/src/flash90_4x4_16_tu.cu").read_text()
        lifted = extract(switched_off(source, "LF_WIDE_KV16_PACK"))
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-epilogue-coordinates-") as directory:
        work = Path(directory)
        (work / "epilogue.inc").write_text(lifted)
        binary = work / "check"
        for four_p, d16 in ((1, 0), (0, 0), (1, 1), (0, 1)):
            subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-DLF_FL16_4X4_4P={four_p}",
                            f"-DLF_BILINEAR_QK_D16={d16}", f"-I{work}",
                            str(HERE / "hopper16_epilogue_coordinates_cases.cpp"), "-o", str(binary)],
                           check=True, timeout=45)
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()
