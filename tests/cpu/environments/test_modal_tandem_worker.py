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
"""CPU unit tests for the Modal H200 Split-Plane Tandem worker config, secret loading, and RPC bridge."""

from __future__ import annotations

import threading
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from halo.env import data_path
from scripts.environments.evaluation import modal_tandem_worker as mtw
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    EvaluationResult,
    GenerationResult,
    MatchedBudgetSpec,
)


def test_modal_tandem_config_and_cache_paths() -> None:
    cfg = mtw.ModalTandemConfig(batch_size=4, max_cache_len=8192, max_tokens=2048)
    assert cfg.cache_tag() == "bs4_mcl8192_mt2048"
    paths = cfg.compile_cache_paths("/vol/custom_stage")
    assert paths["cache_dir"] == "/vol/custom_stage/compile_cache_bs4_mcl8192_mt2048"
    assert paths["inductor_tar"].endswith("/inductor.tar.gz")
    assert paths["triton_tar"].endswith("/triton.tar.gz")
    assert data_path("tandem_v2_modal") == mtw.DEFAULT_OUT_DIR
    source_text = Path(mtw.__file__).read_text(encoding="utf-8")
    assert "/home/" + "ubuntu" not in source_text
    assert ".gemini/" + "antigravity-cli" not in source_text


def test_parse_dotenv_secrets_precedence_and_sanitization(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\nHF_TOKEN=\"hf_from_file\"\nWHITECIRCLE_API_KEY='wc_from_file'\n",
        encoding="utf-8",
    )
    # Process environment takes precedence over .env file.
    resolved = mtw.parse_dotenv_secrets(
        environ={"HF_TOKEN": "hf_from_env"},
        candidate_env_files=(dotenv,),
    )
    assert resolved == {"HF_TOKEN": "hf_from_env", "WHITECIRCLE_API_KEY": "wc_from_file"}

    # Absent keys are omitted rather than populated with empty strings.
    empty_resolved = mtw.parse_dotenv_secrets(environ={}, candidate_env_files=(tmp_path / "missing.env",))
    assert empty_resolved == {}


def test_modal_rpc_bridge_round_trip() -> None:
    class _Method:
        def __init__(self, fn: Any) -> None:
            self.remote = fn

    calls: list[tuple[str, Any]] = []

    class _FakeWorker:
        warmup = _Method(lambda bs: (calls.append(("warmup", bs)) or {"warmup_s": 1.25}))
        prewarm_target = _Method(lambda tid, budget_dict: (calls.append(("prewarm", tid)) or {"prewarm_s": 0.42}))
        generate_batch = _Method(
            lambda use_ft, sys_p, user_ps, seeds, arm, tid: (
                calls.append(("gen", (use_ft, tid, len(user_ps))))
                or [
                    asdict(
                        GenerationResult(
                            text="```python\nclass ModelNew: pass\n```",
                            code="class ModelNew: pass",
                            local_tokens=15,
                            latency_s=0.1,
                        )
                    )
                    for _ in user_ps
                ]
            )
        )
        evaluate = _Method(
            lambda tid, code, seed_code, seed, budget_dict, p_txt, c_txt: (
                calls.append(("eval", tid))
                or {
                    **asdict(
                        EvaluationResult(
                            passed_parity=True,
                            speedup=1.42,
                            cand_ms=0.7,
                            compile_ms=1.0,
                            wc_violated_policies=("policy-a",),
                        )
                    ),
                    "wc_violated_policies": ["policy-a"],
                }
            )
        )

    port = mtw._pick_free_port()
    handler_cls = mtw.build_rpc_handler_class(_FakeWorker(), default_batch_size=2)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    rpc_url = f"http://127.0.0.1:{port}"
    try:
        gen = mtw.RemoteModalLocalGenerator(rpc_url, use_ft=True, label="v75_soup")
        ev_client = mtw.RemoteModalEvaluator(rpc_url)
        fake_target = SimpleNamespace(target_id="divergences_generalized_jsd")
        budget = MatchedBudgetSpec(target_arch="SM90")

        assert gen.warmup(batch_size=2) == pytest.approx(1.25)
        ev_client.prewarm_target(fake_target, budget)
        outs = gen.generate_batch(
            system_prompt="sys",
            user_prompts=["u1", "u2"],
            seeds=[42, 43],
            arm="arm_b",
            target=fake_target,
        )
        assert len(outs) == 2 and outs[0].code == "class ModelNew: pass"

        ev = ev_client.evaluate(
            target=fake_target,
            candidate_code="class ModelNew: pass",
            seed_code=None,
            seed=42,
            budget=budget,
        )
        assert ev.passed_parity is True
        assert ev.speedup == pytest.approx(1.42)
        assert ev.wc_violated_policies == ("policy-a",)
        assert [tag for tag, _ in calls] == ["warmup", "prewarm", "gen", "eval"]
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
