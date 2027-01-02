#!/usr/bin/env python3
'''Live cf-plm --masked-log-probs E2E parity test (esmc-300m & esmc-600m).'''
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from safetensors.numpy import save_file

ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"


def make_seq(length: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 20, size=length)
    return "".join(ALPHABET[i] for i in idx)


def make_head(path: Path, C: int, V: int = 64, seed: int = 7202) -> None:
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(C)
    save_file({
        "lm_head.dense.weight": (rng.standard_normal((C, C)) * scale).astype(np.float32),
        "lm_head.dense.bias": (rng.standard_normal(C) * 0.05).astype(np.float32),
        "lm_head.layer_norm.weight": np.ones(C, np.float32),
        "lm_head.layer_norm.bias": np.zeros(C, np.float32),
        "lm_head.decoder.weight": (rng.standard_normal((V, C)) * scale).astype(np.float32),
        "lm_head.decoder.bias": (rng.standard_normal(V) * 0.05).astype(np.float32),
    }, path)


def run_plm(exe: Path, work: Path, prefix: str, model: str, head: Path, extra: list[str]) -> tuple[np.ndarray, np.ndarray]:
    cmd = [str(exe), f"--model={model}", f"--masked-log-probs={head}", f"--out={prefix}", *extra]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed ({r.returncode}): {' '.join(cmd)}\nstderr:\n{r.stderr}")
    arr = np.load(work / f"{prefix}_masked_log_probs.npy")
    off = np.load(work / f"{prefix}_offsets.npy")
    assert np.isfinite(arr).all(), f"non-finite output for {prefix}"
    return arr, off


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--m3a", type=Path, required=True)
    ap.add_argument("--m3c", type=Path, required=True)
    ap.add_argument("--m3", type=Path, required=True)
    ap.add_argument("--models", default="esmc-300m:960,esmc-600m:1152")
    args = ap.parse_args()

    for spec in args.models.split(","):
        model, c_str = spec.split(":")
        C = int(c_str)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            head = work / f"{model}_head.safetensors"
            make_head(head, C, 64, seed=7200 + C)
            # Mixed + repeated lengths exercising copies=1 fallback, EsmcReplay invalidation/reuse,
            # scratch growth repeatability, and masking invariance.
            s68 = make_seq(68, 3)
            s68_mut = s68[:34] + ("A" if s68[34] != "A" else "G") + s68[35:]
            seqs = [
                ("s1", "A"),
                ("s17", make_seq(17, 1)),
                ("s20", make_seq(20, 2)),
                ("s68", s68),
                ("s68_b", make_seq(68, 4)),
                ("s68_c", make_seq(68, 7)),
                ("s137", make_seq(137, 5)),
                ("s257", make_seq(257, 6)),
                ("s68_repeat", s68),
                ("s68_mut34", s68_mut),
            ]
            idx = {name: i for i, (name, _) in enumerate(seqs)}

            fa = work / "in.fa"
            fa.write_text("".join(f">{name}\n{seq}\n" for name, seq in seqs))

            ref_nofp8 = None
            off_fp8_mae_vs_nofp8 = None
            off_fp8_tv_vs_nofp8 = None
            for mode_name, extra in [("no_fp8", ["--fasta=in.fa", "--no-fp8"]), ("fp8", ["--fasta=in.fa"])]:
                ref, off_ref = run_plm(args.off, work, f"off_{mode_name}", model, head, extra)
                if mode_name == "no_fp8":
                    ref_nofp8 = ref
                else:
                    off_fp8_mae_vs_nofp8 = float(np.abs(ref[:, 4:24] - ref_nofp8[:, 4:24]).mean())
                    off_fp8_tv_vs_nofp8 = float(np.abs(np.exp(ref) - np.exp(ref_nofp8)).sum(1).mean() / 2.0)
                    print(f"VS_NOFP8 {model} off  | mae={off_fp8_mae_vs_nofp8:.6f} tv={off_fp8_tv_vs_nofp8:.6f}")
                for label, exe in [("m3a", args.m3a), ("m3c", args.m3c), ("m3", args.m3)]:
                    got, off_got = run_plm(exe, work, f"{label}_{mode_name}", model, head, extra)
                    assert np.array_equal(off_ref, off_got), f"offset mismatch {model} {mode_name} {label}"
                    assert ref.shape == got.shape
                    mae = float(np.abs(got[:, 4:24] - ref[:, 4:24]).mean())
                    tv = float(np.abs(np.exp(got) - np.exp(ref)).sum(1).mean() / 2.0)
                    # Repeatability check on s68 vs s68_repeat after s257 scratch growth
                    i68, iRep, iMut = idx["s68"], idx["s68_repeat"], idx["s68_mut34"]
                    rep_err = float(np.abs(got[off_got[i68]:off_got[i68 + 1]] - got[off_got[iRep]:off_got[iRep + 1]]).max())
                    # Masking invariance check on row 34 of s68 vs s68_mut34
                    r_a = got[off_got[i68] + 34]
                    r_b = got[off_got[iMut] + 34]
                    inv_err = float(np.abs(r_a - r_b).max())
                    print(f"E2E {model} {mode_name:6s} {label:3s} | shape={got.shape} mae={mae:.6f} tv={tv:.6f} repMax={rep_err:.6e} invMax={inv_err:.6f}")
                    assert np.array_equal(got[off_got[i68]:off_got[i68 + 1]], got[off_got[iRep]:off_got[iRep + 1]]), f"s68 repeat mismatch: {rep_err}"
                    assert inv_err <= 1e-5, f"masking invariance failed: {inv_err}"
                    if mode_name == "no_fp8":
                        assert mae < 1e-3 and tv < 5e-4, f"{label} no_fp8 drift: mae={mae} tv={tv}"
                    elif label == "m3a":
                        assert mae < 1e-4 and tv < 1e-4, f"m3a fp8 drift: mae={mae} tv={tv}"
                    else:
                        assert mae < 5e-3 and tv < 2.5e-3, f"{label} fp8 drift: mae={mae} tv={tv}"
                        got_mae_nf = float(np.abs(got[:, 4:24] - ref_nofp8[:, 4:24]).mean())
                        got_tv_nf = float(np.abs(np.exp(got) - np.exp(ref_nofp8)).sum(1).mean() / 2.0)
                        d_mae = got_mae_nf - off_fp8_mae_vs_nofp8
                        d_tv = got_tv_nf - off_fp8_tv_vs_nofp8
                        print(f"VS_NOFP8 {model} {label:3s}  | mae={got_mae_nf:.6f} (d={d_mae:+.6f}) tv={got_tv_nf:.6f} (d={d_tv:+.6f})")
                        assert abs(d_mae) < 2e-4 and abs(d_tv) < 1e-4, f"{label} fp8 degraded vs no_fp8: d_mae={d_mae} d_tv={d_tv}"

                # CUDA graph replay parity (eager == --graph) on M3 (OPT=3) and M3a (OPT=1)
                for label, exe in [("m3a", args.m3a), ("m3", args.m3)]:
                    eg, _ = run_plm(exe, work, f"{label}_{mode_name}_eg", model, head, extra)
                    gr, _ = run_plm(exe, work, f"{label}_{mode_name}_gr", model, head, [*extra, "--graph"])
                    diff_max = float(np.abs(eg - gr).max())
                    print(f"GRAPH {model} {mode_name:6s} {label:3s} | maxDiff={diff_max:.6e}")
                    assert np.array_equal(eg, gr), f"graph != eager for {model} {mode_name} {label} (maxDiff={diff_max})"

    print("PLM_MASKED_E2E: PASS")


if __name__ == "__main__":
    main()
