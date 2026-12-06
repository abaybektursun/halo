# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CLI for exact SVD rank-r orthogonal LoRA task-vector fusion (reproduces V7.5-Soup)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

from halo.environments.tasks.kernelforge.r3_sspo_switcher import merge_lora_orthogonal_soup


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fuse two PEFT LoRA branches sharing a common ancestor via exact reduced-QR + SVD."
    )
    parser.add_argument("--ancestor-dir", required=True, help="Common ancestor PEFT adapter directory (e.g. V7.4).")
    parser.add_argument("--branch-a-dir", required=True, help="First branch PEFT adapter directory (e.g. V7.5-RL).")
    parser.add_argument("--branch-b-dir", required=True, help="Second branch PEFT adapter directory (e.g. V7.5-SDPO).")
    parser.add_argument("--weight-a", type=float, default=0.5, help="Task-vector weight for branch A (default: 0.5).")
    parser.add_argument("--weight-b", type=float, default=1.0, help="Task-vector weight for branch B (default: 1.0).")
    parser.add_argument("--rank", type=int, default=None, help="Output LoRA rank (default: match ancestor rank).")
    parser.add_argument("--out-dir", required=True, help="Output standalone PEFT adapter directory.")
    args = parser.parse_args()

    anc_dir = Path(args.ancestor_dir)
    a_dir = Path(args.branch_a_dir)
    b_dir = Path(args.branch_b_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for src_file in a_dir.iterdir():
        if src_file.is_file() and src_file.name != "adapter_model.safetensors":
            shutil.copy2(src_file, out_dir / src_file.name)

    anc_state = load_file(str(anc_dir / "adapter_model.safetensors"))
    a_state = load_file(str(a_dir / "adapter_model.safetensors"))
    b_state = load_file(str(b_dir / "adapter_model.safetensors"))

    merged, metrics = merge_lora_orthogonal_soup(
        anc_state,
        a_state,
        b_state,
        weight_a=args.weight_a,
        weight_b=args.weight_b,
        rank=args.rank,
    )
    save_file(merged, str(out_dir / "adapter_model.safetensors"))
    report = {
        "ancestor_dir": str(anc_dir),
        "branch_a_dir": str(a_dir),
        "branch_b_dir": str(b_dir),
        "weight_a": args.weight_a,
        "weight_b": args.weight_b,
        **metrics,
    }
    (out_dir / "soup_merge_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
