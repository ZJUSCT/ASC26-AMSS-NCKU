#!/usr/bin/env python3
"""
User-provided RMS validator, adapted to our normal-mode test layout:
  baseline: /pool/nvme/asc26/AMSS/input_example/BSSN_EScalar_Input/AMSS_NCKU_output/bssn_BH.dat
  result:   ./AMSS-NCKU_result/BSSN_EScalar_Input/AMSS_NCKU_output/bssn_BH.dat
"""
import argparse
import numpy as np
import os


def load_xyz(path, n_bh):
    data = []
    with open(path, 'r') as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            if len(parts) < 1 + 3 * n_bh:
                continue
            try:
                row = [float(x) for x in parts[:1 + 3 * n_bh]]
                data.append(row)
            except Exception:
                continue
    arr = np.array(data, dtype=np.float64)
    t = arr[:, 0]
    xyz = [arr[:, 1 + 3 * i: 1 + 3 * (i + 1)] for i in range(n_bh)]
    return t, xyz


def match_by_time(t0, t1, tol=1e-8):
    idxs = []
    for ti in t0:
        diff = np.abs(t1 - ti)
        j = np.argmin(diff)
        if diff[j] <= tol:
            idxs.append(j)
        else:
            idxs.append(-1)
    return np.array(idxs)


def compute_rms(xyz0, xyz1, mask):
    r0 = np.linalg.norm(xyz0, axis=1)
    r1 = np.linalg.norm(xyz1, axis=1)
    valid = mask & (r0 >= 0.01)
    if not np.any(valid):
        return np.nan
    rel = np.abs(r0[valid] - r1[valid]) / np.maximum(r0[valid], r1[valid])
    rms = np.sqrt(np.mean(rel ** 2))
    return rms


def run(baseline, target, n_bh=2, tol=1e-8):
    t0, xyz0s = load_xyz(baseline, n_bh)
    t1, xyz1s = load_xyz(target, n_bh)
    idxs = match_by_time(t0, t1, tol=tol)
    mask = idxs >= 0
    if not np.any(mask):
        print("error (no matched time)")
        return np.nan
    rms_list = []
    for i in range(n_bh):
        xyz0 = xyz0s[i][mask]
        xyz1 = xyz1s[i][idxs[mask]]
        rms = compute_rms(xyz0, xyz1, np.ones_like(mask[mask], dtype=bool))
        rms_list.append(rms)
        print(f"  Black Hole {i+1}: RMS(r) = {rms*100:.6f}%")
    max_rms = np.nanmax(rms_list)
    print(f"  Max RMS(r) = {max_rms*100:.6f}%")
    return max_rms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', default='/pool/nvme/asc26/AMSS/input_example/BSSN_EScalar_Input/AMSS_NCKU_output/bssn_BH.dat')
    p.add_argument('--target', default='./AMSS-NCKU_result/BSSN_EScalar_Input/AMSS_NCKU_output/bssn_BH.dat')
    p.add_argument('--tol', type=float, default=1e-8)
    args = p.parse_args()
    print(f"Baseline: {args.baseline}")
    print(f"Target:   {args.target}")
    if not os.path.isfile(args.baseline):
        print(f"baseline not found")
        return
    if not os.path.isfile(args.target):
        print(f"target not found")
        return
    run(args.baseline, args.target, n_bh=2, tol=args.tol)


if __name__ == '__main__':
    main()
