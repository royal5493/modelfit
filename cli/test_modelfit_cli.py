import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfit_cli as mf  # noqa: E402


class TestModelFitCli(unittest.TestCase):
    def test_cpu_only_zero_vram_laptop(self) -> None:
        hw = mf.HardwareInfo(
            gpu_name="No Dedicated GPU",
            vram_gb=0.0,
            system_ram_gb=16.0,
            bandwidth_gb_s=60.0,
            unified_memory=False,
            usable_ratio=0.96,
            gpu_count=1,
        )
        model = mf.PRESET_MODELS["Qwen/Qwen2.5-7B-Instruct"]
        matrix = mf.compute_matrix(model, hw, context_length=4096, kv_dtype="FP16")
        self.assertEqual(len(matrix), 5)
        q4 = next(r for r in matrix if r["quant"] == "Q4_K_M")
        self.assertEqual(q4["verdict"], "OFFLOAD")
        self.assertEqual(q4["gpu_layers"], 0)
        self.assertEqual(q4["label"], "CPU/RAM Only")
        self.assertGreater(q4["est_tok_s"], 0.0)
        self.assertTrue(math.isfinite(q4["est_tok_s"]))

    def test_large_context_128k_kv_cache(self) -> None:
        model = mf.PRESET_MODELS["meta-llama/Llama-3.1-8B-Instruct"]
        kv_4k = mf.calculate_kv_cache_gb(model, 4096, "FP16")
        kv_128k = mf.calculate_kv_cache_gb(model, 131072, "FP16")
        kv_128k_q8 = mf.calculate_kv_cache_gb(model, 131072, "Q8_0")
        self.assertAlmostEqual(kv_128k / kv_4k, 32.0, places=3)
        self.assertAlmostEqual(kv_128k / kv_128k_q8, 2.0, places=3)
        self.assertGreater(kv_128k, 10.0)

    def test_moe_models_deepseek_r1_and_qwen3_a3b(self) -> None:
        hw_h100_8 = mf.HardwareInfo(
            gpu_name="H100 SXM",
            vram_gb=80.0,
            system_ram_gb=512.0,
            bandwidth_gb_s=3350.0,
            unified_memory=False,
            usable_ratio=0.96,
            gpu_count=8,
        )
        ds = mf.PRESET_MODELS["deepseek-ai/DeepSeek-R1"]
        ds_matrix = mf.compute_matrix(ds, hw_h100_8, context_length=32768, kv_dtype="FP16")
        ds_q4 = next(r for r in ds_matrix if r["quant"] == "Q4_K_M")
        # MLA keeps DeepSeek-R1 671B KV cache very compact even at 32K
        self.assertLess(ds_q4["kv_cache_gb"], 5.0)
        self.assertEqual(ds_q4["verdict"], "FIT")
        self.assertGreater(ds_q4["est_tok_s"], 50.0)

        # Qwen3-30B-A3B has 30.5B total but only 3.3B active -> fast decode on 24GB GPU
        hw_4090 = mf.HardwareInfo(
            gpu_name="RTX 4090",
            vram_gb=24.0,
            system_ram_gb=64.0,
            bandwidth_gb_s=1008.0,
        )
        q3 = mf.PRESET_MODELS["Qwen/Qwen3-30B-A3B"]
        q3_matrix = mf.compute_matrix(q3, hw_4090, context_length=16384, kv_dtype="FP16")
        q3_q4 = next(r for r in q3_matrix if r["quant"] == "Q4_K_M")
        self.assertEqual(q3_q4["verdict"], "FIT")
        self.assertGreater(q3_q4["est_tok_s"], 150.0)

    def test_negative_nan_and_zero_guards(self) -> None:
        bad_hw = mf.HardwareInfo(
            gpu_name="Broken",
            vram_gb=-12.0,
            system_ram_gb=float("nan"),
            bandwidth_gb_s=0.0,
            unified_memory=False,
            usable_ratio=-0.5,
            gpu_count=0,
        )
        bad_model = mf.ModelConfig(
            repo_id="test/bad",
            name="Bad Model",
            total_params_b=-5.0,
            active_params_b=float("nan"),
            hidden_size=0,
            num_hidden_layers=0,
            num_attention_heads=0,
            num_key_value_heads=0,
            head_dim=0,
            max_position_embeddings=0,
        )
        matrix = mf.compute_matrix(bad_model, bad_hw, context_length=-1024, kv_dtype="FP16")
        for row in matrix:
            self.assertTrue(math.isfinite(row["total_vram_gb"]))
            self.assertTrue(math.isfinite(row["est_tok_s"]))
            self.assertGreaterEqual(row["est_tok_s"], 0.0)
            self.assertGreaterEqual(row["gpu_layers"], 0)
        best = mf.pick_best_quant(matrix)
        score = mf.score_model_for_hw(bad_model, best)
        self.assertTrue(math.isfinite(score))

    def test_parse_repo_id_rejects_non_model_hf_urls(self) -> None:
        self.assertEqual(
            mf.parse_repo_id("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct"),
            "Qwen/Qwen2.5-7B-Instruct",
        )
        self.assertEqual(
            mf.parse_repo_id("https://huggingface.co/datasets/yahma/alpaca-cleaned"),
            "",
        )
        self.assertEqual(
            mf.parse_repo_id("https://huggingface.co/spaces/gradio/demo"),
            "",
        )
        self.assertEqual(mf.parse_repo_id("docs/transformers"), "")

    def test_recommend_and_bench_json_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "bench.json")
            rc = mf.main(["bench", "--vram", "0", "--ram", "16", "-o", out_file, "--no-color"])
            self.assertEqual(rc, 0)
            with open(out_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(payload["schema_version"], mf.__version__)
            self.assertEqual(payload["hardware"]["vram_gb"], 0.0)
            self.assertGreater(len(payload["results"]), 0)


if __name__ == "__main__":
    unittest.main()
