"""Tests for setup.py's Qwen4-35B-A3B path (the q4_lite build, the pinned Unsloth shards and the 4 GB fast config).

No GPU, no download, no build: the tables, the recommendation, the scaling helpers and a run config's parsing.

    python -m unittest tools.test_setup_qwen4
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


class Table(unittest.TestCase):
    def test_the_sizes_and_the_measured_four_gb_one(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertEqual(len(fam["models"]), 22)
        self.assertEqual(list(fam["models"]), ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S",
                                               "UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-IQ3_S", "UD-Q3_K_XL",
                                               "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL",
                                               "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL",
                                               "Q8_0", "UD-Q8_K_XL"])
        self.assertTrue(fam["models"]["UD-Q3_K_XL"]["memory_basis"].startswith("measured"))
        self.assertEqual(fam["models"]["UD-Q3_K_XL"]["ple_gb"], 11.52)
        self.assertEqual(fam["models"]["UD-Q3_K_XL"]["ram_gb"], 24)
        self.assertEqual(fam["models"]["UD-Q3_K_XL"]["vram_beside_gb"], 3.8)
        # only the measured row is measured: every other one says so (the menu prints "(estimated)")
        for m, d in fam["models"].items():
            if m != "UD-Q3_K_XL":
                self.assertEqual(d["memory_basis"], "estimated", m)
        # the VRAM floor is monotonic, so a 4 GB card keeps the measured Q3 as its only comfortable size
        floor = [d["vram_beside_gb"] for d in fam["models"].values()]
        self.assertEqual(floor, sorted(floor))
        self.assertTrue(all(v >= 3.3 for v in floor))
        self.assertTrue(all(d["vram_beside_gb"] >= 4.1 for m, d in fam["models"].items()
                            if d["download_gb"] > fam["models"]["UD-Q3_K_XL"]["download_gb"]))
        self.assertEqual(fam["models"]["UD-Q5_K_XL"]["ram_gb"], 40)
        self.assertEqual(fam["file"], "Qwen4-35B-A3B-{q}-0000{i}-of-00002.gguf")
        self.assertEqual(fam["shards"], 2)
        self.assertTrue(fam["vision"])
        self.assertEqual(fam["mmproj"], "mmproj-BF16.gguf")
        self.assertIn("mmproj-BF16.gguf", setup.QWEN4_FILES)
        self.assertEqual(len(setup.QWEN4_FILES["mmproj-BF16.gguf"][1]), 64)
        self.assertGreater(fam["vision_gb"], 0)
        self.assertGreater(fam["vision_vram_gb"], 0)
        self.assertIn(32768, fam["contexts"])
        self.assertEqual(fam["arch"], "qwen4exp")
        # the draft block is keyed by its real repository path (MTP/…), not by <size>/…
        self.assertIn("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", setup.QWEN4_FILES)
        self.assertNotIn("mtp-Qwen4-35B-A3B-Q8_0.gguf", setup.QWEN4_FILES)

    def test_every_size_has_its_pinned_shards(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        for model, d in fam["models"].items():
            for i in (1, 2):
                name = fam["file"].format(q=model, i=i)
                self.assertIn(name, setup.QWEN4_FILES, (model, i))
                self.assertGreater(setup.QWEN4_FILES[name][0], 0)
                self.assertEqual(len(setup.QWEN4_FILES[name][1]), 64, name)
            for key in ("download_gb", "arena_gb", "dense_gb", "ple_gb", "vram_beside_gb", "ram_gb"):
                self.assertGreater(d[key], 0, (model, key))

    def test_the_repo_is_pinned(self):
        self.assertIn(setup.QWEN4_REPO, setup.HF_REVISIONS)
        self.assertEqual(len(setup.HF_REVISIONS[setup.QWEN4_REPO]), 40)

    def test_the_measured_q3_profile_is_shipped(self):
        p = ROOT / "data" / "qwen4-expert-profile-trace.bin"
        self.assertTrue(p.is_file())
        self.assertGreater(p.stat().st_size, 0)


class InstallArgs:
    """The setup answers install_qwen4() reads: None for everything the install tests do not set (falsy)."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


class GsqRco(unittest.TestCase):
    """ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF: one trunk file per size (no -00002) plus a PLE table of its own."""

    def fam(self):
        return setup.QWEN4_FAMILIES["qwen4-gsq-rco"]

    def test_the_four_sizes_and_their_pins(self):
        fam = self.fam()
        self.assertEqual(list(fam["models"]), ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"])
        self.assertEqual(fam["shards"], 1)
        self.assertTrue(fam["trunk_split"])            # blk.40, split.count 2 and merged tensors: split it
        self.assertEqual(fam["file"], "Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf")
        self.assertNotIn("models", {} and fam)
        for model, d in fam["models"].items():
            name = setup.model_file(fam, model, 1)
            self.assertIn(name, setup.QWEN4_GSQ_FILES, model)
            self.assertEqual(len(setup.QWEN4_GSQ_FILES[name][1]), 64, name)
            self.assertEqual(fam["sha256"][name], setup.QWEN4_GSQ_FILES[name])
            self.assertGreater(setup.QWEN4_GSQ_FILES[name][0], 0)
            for key in ("download_gb", "arena_gb", "dense_gb", "ple_gb", "vram_beside_gb", "ram_gb"):
                self.assertGreater(d[key], 0, (model, key))
            self.assertEqual(d["memory_basis"], "estimated", model)
        # the published names all say -00001-of-00002 and the repository has no -00002 at all
        self.assertFalse(any(k.endswith("-00002-of-00002.gguf") for k in setup.QWEN4_GSQ_FILES))

    def test_the_ple_and_vision_pins(self):
        fam = self.fam()
        self.assertEqual(fam["ple_default"], "Q8_0")
        self.assertEqual(sorted(fam["ple"]), ["BF16", "Q8_0"])
        self.assertEqual(fam["ple"]["Q8_0"]["file"], "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
        self.assertEqual(fam["ple"]["Q8_0"]["size"], 21760487616)
        self.assertEqual(fam["ple"]["Q8_0"]["sha256"],
                         "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")
        self.assertEqual(fam["ple"]["BF16"]["size"], 40960917696)
        for kind in ("Q8_0", "BF16"):
            rel = fam["ple"][kind]["file"]
            self.assertEqual(fam["sha256"][rel], (fam["ple"][kind]["size"], fam["ple"][kind]["sha256"]))
            self.assertEqual(len(fam["ple"][kind]["sha256"]), 64)
        self.assertEqual(fam["mmproj"], "mmproj-Qwen4-35B-A3B-BF16.gguf")
        self.assertEqual(fam["sha256"][fam["mmproj"]],
                         (902822048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a"))
        self.assertEqual(fam["mmproj_hf"], setup.hf(setup.QWEN4_GSQ_REPO))

    def test_the_repo_is_pinned(self):
        self.assertIn(setup.QWEN4_GSQ_REPO, setup.HF_REVISIONS)
        self.assertEqual(len(setup.HF_REVISIONS[setup.QWEN4_GSQ_REPO]), 40)
        self.assertNotEqual(setup.QWEN4_GSQ_REPO, setup.QWEN4_REPO)

    def test_gguf_dir_takes_the_single_trunk(self):
        fam = self.fam()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / setup.model_file(fam, "IQ3_S", 1)).write_bytes(b"x")
            self.assertEqual([p.name for p in setup.gguf_dir_shards(folder, fam, "IQ3_S")],
                             ["Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"])

    def test_a_run_config_is_recognised(self):
        cfg = {"exe": "engine-qwen4/strata",
               "args": ["--max-context", "32768", "--ple-gguf", "/x/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
               "model_name": "qwen4-35b-a3b-gsq-rco-iq3_s"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-qwen4-gsq-rco-iq3_s.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            ch = setup.choices_from_config(path)
        # "qwen4-gsq-rco-" wins over "qwen4-" (the longest tag matches first)
        self.assertEqual(ch["family"], "qwen4-gsq-rco")
        self.assertEqual(ch["model"], "IQ3_S")
        self.assertEqual(ch["context"], 32768)

    def install(self, ple=None):
        """install_qwen4() for one gsq-rco size with every network call, build and file check mocked."""
        urls, verified, runs = [], [], []
        with tempfile.TemporaryDirectory() as d:
            root, data = Path(d), Path(d) / "data"
            (root / "tools").mkdir()
            args = InstallArgs(model="IQ3_S", context=32768, vision="none", yes=True, no_start=True,
                               models_dir=str(data / "models"), ple=ple)

            def fake_download(url, dst, what=None, expect=None, **kw):
                urls.append((url, Path(dst).name, expect))
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(b"x")

            def fake_run(cmd, **kw):
                runs.append(list(cmd))
                for i, c in enumerate(cmd):
                    if c == "--out" and cmd[i + 1].endswith((".part", ".bin")):
                        out = Path(cmd[i + 1])
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(b"x")
                return 0

            with mock.patch.multiple(
                setup, ROOT=root, download=fake_download, run=fake_run,
                check_shards=lambda *a, **k: None,
                verify_sha256=lambda s, size, sha, own=False: verified.append((Path(s).name, size, sha)),
                free_gb=lambda p: 100000.0,
                pip_install=lambda *a, **k: None,
                get_llama_cpp=lambda vision=False: root,
                build_qwen4_engine=lambda *a, **k: (root / "engine" / "strata", []),
                ok=lambda *a, **k: None, say=lambda *a, **k: None, warn=lambda *a, **k: None,
                step=lambda *a, **k: None,
            ):
                code = setup.install_qwen4(args, "qwen4-gsq-rco", {"vram_gb": 24.0, "index": 0}, False, 13,
                                           [], 64.0, data, [], 8080, None)
            cfg = json.loads((root / "strata-qwen4-gsq-rco-iq3_s.json").read_text(encoding="utf-8"))
        return code, urls, verified, runs, cfg

    def test_the_install_downloads_the_trunk_and_the_ple_and_splits(self):
        fam = self.fam()
        code, urls, verified, runs, cfg = self.install()
        self.assertEqual(code, 0)
        trunk = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
        self.assertIn((fam["hf"] + trunk, trunk, setup.QWEN4_GSQ_FILES[trunk]), urls)
        self.assertIn((fam["hf"] + fam["ple"]["Q8_0"]["file"], "Qwen4-35B-A3B-ngram-Q8_0.gguf",
                       (fam["ple"]["Q8_0"]["size"], fam["ple"]["Q8_0"]["sha256"])), urls)
        self.assertIn(("Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616, fam["ple"]["Q8_0"]["sha256"]), verified)
        self.assertTrue(any(cmd[1].endswith("qwen4_split_gguf.py") for cmd in runs), runs)
        self.assertIn("--ple-gguf", cfg["args"])
        self.assertTrue(cfg["args"][cfg["args"].index("--ple-gguf") + 1].endswith(
            "Qwen4-35B-A3B-ngram-Q8_0.gguf"))

    def test_ple_bf16_downloads_the_exact_table(self):
        fam = self.fam()
        code, urls, verified, runs, cfg = self.install("BF16")
        self.assertEqual(code, 0)
        self.assertIn((fam["hf"] + fam["ple"]["BF16"]["file"], "Qwen4-35B-A3B-ngram-BF16.gguf",
                       (fam["ple"]["BF16"]["size"], fam["ple"]["BF16"]["sha256"])), urls)
        self.assertNotIn("Qwen4-35B-A3B-ngram-Q8_0.gguf", [u[1] for u in urls])
        self.assertIn(("Qwen4-35B-A3B-ngram-BF16.gguf", 40960917696, fam["ple"]["BF16"]["sha256"]), verified)
        self.assertTrue(cfg["args"][cfg["args"].index("--ple-gguf") + 1].endswith(
            "Qwen4-35B-A3B-ngram-BF16.gguf"))


class Recommendation(unittest.TestCase):
    def rec(self, ram, vram):
        return setup.qwen4_recommended_size(setup.QWEN4_FAMILIES["qwen4"], ram, vram)

    def test_the_four_gb_laptop_takes_the_measured_q3(self):
        self.assertEqual(self.rec(30.7, 4.0), "UD-Q3_K_XL")

    def test_q4_is_not_recommended_on_a_four_gb_card_even_with_a_lot_of_ram(self):
        self.assertEqual(self.rec(64.0, 4.0), "UD-Q3_K_XL")

    def test_smaller_ram_takes_the_smaller_sizes(self):
        self.assertEqual(self.rec(16.0, 4.0), "UD-IQ2_XS")
        self.assertEqual(self.rec(20.0, 4.0), "UD-Q2_K_XL")
        self.assertEqual(self.rec(24.0, 4.0), "UD-Q3_K_XL")

    def test_a_larger_card_takes_a_larger_size(self):
        self.assertEqual(self.rec(31.5, 8.0), "UD-Q4_K_XL")
        self.assertEqual(self.rec(40.0, 12.0), "UD-Q6_K_XL")
        self.assertEqual(self.rec(48.0, 24.0), "UD-Q8_K_XL")

    def test_a_six_gb_card_prefers_a_full_cache_over_the_largest_file(self):
        self.assertEqual(self.rec(64.0, 6.0), "UD-Q6_K_XL")

    def test_the_verdicts_say_why_a_size_is_not_the_default(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertIn("small expert cache", setup.qwen4_verdict(fam["UD-Q3_K_XL"], 30.7, 4.0))
        self.assertIn("does not start", setup.qwen4_verdict(fam["UD-Q4_K_XL"], 30.7, 4.0))
        self.assertIn("wants ~32 GB", setup.qwen4_verdict(fam["UD-Q4_K_XL"], 16.0, 8.0))


class Scaling(unittest.TestCase):
    def test_context_follows_the_card(self):
        self.assertEqual(setup.qwen4_context(4.0), 32768)
        self.assertEqual(setup.qwen4_context(8.0), 32768)
        self.assertEqual(setup.qwen4_context(12.0), 65536)
        self.assertEqual(setup.qwen4_context(24.0), 131072)
        self.assertEqual(setup.qwen4_context(48.0), 262144)

    def test_the_four_gb_cache_is_the_measured_400(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertEqual(setup.qwen4_cache_slots("UD-Q3_K_XL", fam["UD-Q3_K_XL"], 4.0), 400)

    def test_a_larger_card_gets_a_multiple_of_the_layer_count(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        for model, vram in (("UD-Q3_K_XL", 8.0), ("UD-Q4_K_XL", 8.0), ("UD-Q6_K_XL", 12.0), ("UD-Q8_K_XL", 24.0)):
            slots = setup.qwen4_cache_slots(model, fam[model], vram)
            self.assertEqual(slots % 40, 0, (model, slots))
            self.assertGreater(slots, 400, (model, slots))
            self.assertLessEqual(slots, setup.QWEN4_TOTAL_EXPERTS)

    def test_the_ram_budget_is_the_measured_two_gib_below_the_host(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertEqual(setup.qwen4_resident_budget(fam["UD-Q3_K_XL"], 30.7), 20)
        self.assertEqual(setup.qwen4_resident_budget(fam["UD-Q8_K_XL"], 64.0), 40)

    def test_the_measured_args_and_env(self):
        args = setup.qwen4_args("pack", "trunk", "ple", "profile", 32768, 400, 20, 240)
        for needle in ("--pack", "pack", "--native", "trunk", "--ple-gguf", "ple", "--expert-profile", "profile",
                       "--expert-cache", "400", "--expert-cache-per-layer", "--prefill", "512", "--spec", "2",
                       "--resident-budget-gib", "20", "--max-context", "32768", "--kv-resident", "4096",
                       "--vram-reserve-mib", "240", "--ple-io", "direct"):
            self.assertIn(needle, args)
        self.assertEqual(setup.qwen4_env(False)["STRATA_HC_Q8"], "1")
        self.assertEqual(setup.qwen4_env(False)["STRATA_TOOL_GUIDANCE"], "1")


class ConfigParsing(unittest.TestCase):
    def test_the_q4_lite_engine_is_recognised(self):
        self.assertTrue(setup.qwen4_config({"exe": "/x/engine-qwen4/strata"}))
        self.assertTrue(setup.qwen4_config({"exe": "/x/build-dev/strata-qwen4"}))
        self.assertFalse(setup.qwen4_config({"exe": "/x/engine/strata"}))

    def test_a_qwen4_run_config_is_recognised(self):
        cfg = {"exe": "engine-qwen4/strata", "args": ["--max-context", "32768", "--pack", "p"], "model_name":
               "qwen4-35b-a3b-ud-q3_k_xl"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-qwen4-ud-q3_k_xl.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            ch = setup.choices_from_config(path)
        self.assertEqual(ch["family"], "qwen4")
        self.assertEqual(ch["model"], "UD-Q3_K_XL")
        self.assertEqual(ch["context"], 32768)


class Vision(unittest.TestCase):
    def choices(self, cfg):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-qwen4-ud-q3_k_xl.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            return setup.choices_from_config(path)

    def _run_build_qwen4_vision(self, vision):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            eng = root / "engine-qwen4"
            eng.mkdir()
            (eng / "strata.exe").write_text("x", encoding="utf-8")
            (eng / "BUILD.json").write_text(json.dumps({
                "geometry": "q4_lite", "src": "eh", "archs": [86], "portable": False,
            }), encoding="utf-8")
            calls = []
            install_calls = []
            vcvars_calls = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat):
                calls.append((target, vcvars, list(defs)))
                out = Path(bdir) / "bin"
                out.mkdir(parents=True, exist_ok=True)
                (out / "strata-vision.exe").write_text("v", encoding="utf-8")

            def fake_install(gpu, yes):
                install_calls.append(gpu)
                return ("/cuda/bin/nvcc.exe", "cuda-vcvars")

            def fake_find_vcvars(cuda_v=None):
                vcvars_calls.append(cuda_v)
                return "any-vcvars"

            with mock.patch.multiple(
                setup,
                ROOT=root,
                WIN=True,
                EXE="strata.exe",
                VEXE="strata-vision.exe",
                source_hash=lambda parts: "vh" if parts == setup.VISION_SOURCES else "eh",
                source_version=lambda: "0.1.69",
                get_llama_cpp=lambda vision=False: root / "llama",
                install_build_tools=fake_install,
                find_vcvars=fake_find_vcvars,
                toolkit_root_defs=lambda nvcc: [],
                host_compiler_defs=lambda cuda: [],
                cuda_lib_dirs=lambda tk=13: [],
                cmake_build=fake_cmake,
                ok=lambda *a, **kw: None,
                say=lambda *a, **kw: None,
            ):
                setup.build_qwen4_engine({"arch": 86, "archs": [86], "name": "RTX 3050"}, 13, True, False, vision)
            return calls, install_calls, vcvars_calls

    def test_the_vision_section_names_the_encoder_device(self):
        base = {"exe": "engine-qwen4/strata", "args": ["--max-context", "32768"]}
        cpu = self.choices({**base, "vision": {"exe": "e", "mmproj": "m", "gpu": False}})
        gpu = self.choices({**base, "vision": {"exe": "e", "mmproj": "m", "gpu": True}})
        none = self.choices(base)
        self.assertEqual((cpu["family"], cpu["vision"]), ("qwen4", "cpu"))
        self.assertEqual(gpu["vision"], "gpu")
        self.assertEqual(none["vision"], "none")
        self.assertEqual((cpu["model"], cpu["context"]), ("UD-Q3_K_XL", 32768))

    def test_windows_vcvars_matches_vision_device(self):
        cpu_calls, cpu_install, cpu_vcvars = self._run_build_qwen4_vision("cpu")
        self.assertEqual(cpu_install, [])
        self.assertEqual(cpu_vcvars, [None])
        self.assertEqual(len(cpu_calls), 1)
        self.assertEqual(cpu_calls[0][:2], ("strata-vision", "any-vcvars"))
        self.assertIn("-DSTRATA_VISION_CUDA=OFF", cpu_calls[0][2])

        gpu_calls, gpu_install, gpu_vcvars = self._run_build_qwen4_vision("gpu")
        self.assertEqual(len(gpu_install), 1)
        self.assertEqual(gpu_vcvars, [])
        self.assertEqual(len(gpu_calls), 1)
        self.assertEqual(gpu_calls[0][:2], ("strata-vision", "cuda-vcvars"))
        self.assertIn("-DSTRATA_VISION_CUDA=ON", gpu_calls[0][2])


class SourceHash(unittest.TestCase):
    def test_the_engine_hash_does_not_follow_the_vision_pin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "src" / "main.cpp").write_bytes(b"int main() { return 0; }\n")
            with mock.patch.object(setup, "ROOT", root):
                before = setup.source_hash(("src",))
                with mock.patch.object(setup, "VISION_LLAMA_CPP_COMMIT", "0" * 40):
                    self.assertEqual(setup.source_hash(("src",)), before)

    def test_the_vision_hash_follows_the_vision_pin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "tools" / "vision").mkdir(parents=True)
            (root / "tools" / "vision" / "strata_vision.cpp").write_bytes(b"// vision\n")
            with mock.patch.object(setup, "ROOT", root):
                before = setup.source_hash(("tools/vision",))
                with mock.patch.object(setup, "VISION_LLAMA_CPP_COMMIT", "0" * 40):
                    self.assertNotEqual(setup.source_hash(("tools/vision",)), before)


class WslKv(unittest.TestCase):
    def upgrade(self, exe, context):
        cfg = {"exe": exe, "args": ["--kv-resident", "4096"]}
        if context is not None:
            cfg["args"] += ["--max-context", str(context)]
        with mock.patch.object(setup, "is_wsl", return_value=True), \
                mock.patch.object(setup, "write_config"):
            return setup.upgrade_config(Path("config.json"), cfg)

    def test_qwen4_small_host_kv_survives_startup_on_wsl(self):
        cfg = self.upgrade("/x/engine-qwen4/strata", 32768)
        self.assertEqual(cfg["args"][cfg["args"].index("--kv-resident") + 1], "4096")

    def test_qwen4_larger_or_unspecified_context_keeps_the_wsl_guard(self):
        for context in (65536, None):
            with self.subTest(context=context):
                cfg = self.upgrade("/x/engine-qwen4/strata", context)
                self.assertNotIn("--kv-resident", cfg["args"])

    def test_other_qwen_geometry_keeps_the_wsl_guard(self):
        cfg = self.upgrade("/x/engine/strata", 32768)
        self.assertNotIn("--kv-resident", cfg["args"])


if __name__ == "__main__":
    unittest.main()
