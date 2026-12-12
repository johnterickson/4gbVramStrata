"""docker-entrypoint.sh keeps the install config on the /data volume as the one that counts (#1244): with REINSTALL=0
and a config on the volume, /opt/strata/strata-<tag>.json is a link to it, even when a regular file is already there.
Runs the real script in a temporary tree with a stub for .venv/bin/python (POSIX sh and symlinks needed: skipped on
Windows).

    python -m unittest tools.test_docker_entrypoint
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SH = shutil.which("sh")


class DockerBuild(unittest.TestCase):
    """Run the Dockerfile's actual build script with the compiler and source download stubbed."""

    def run_build(self, target, vision="0"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "cuda" / "bin").mkdir(parents=True)
        calls = []

        def cmake_build(src, bdir, name, defs, vcvars, bat):
            calls.append((name, defs, bdir))
            folder = bdir / "bin" if name == "strata-vision" else bdir
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"compiled")

        setup = SimpleNamespace(
            ROOT=root, EXE="strata", FOURGBVRAM_EXE="strata-fourgbvram",
            ENGINE_FOURGBVRAM_DIR="engine-fourgbvram", KQ_LIB="kq.so", VEXE="strata-vision",
            ENGINE_SOURCES=("src",), VISION_SOURCES=("tools/vision",),
            get_llama_cpp=mock.Mock(side_effect=lambda vision=False: root / ("llama-vision" if vision else "llama.cpp")),
            find_nvcc=lambda: (str(root / "cuda" / "bin" / "nvcc"), None),
            cmake_build=cmake_build, source_version=lambda: "test",
            source_hash=lambda parts: "engine-hash" if parts == ("src",) else "vision-hash",
        )
        text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        script = text.split("RUN .venv/bin/python - <<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
        env = {"CUDA_ARCHITECTURES": "75;86", "BUILD_VISION": vision}
        if target is not None:
            env["BUILD_ENGINE"] = target
        with mock.patch.dict(sys.modules, {"setup": setup}), mock.patch.dict(os.environ, env, clear=True):
            exec(compile(script, str(ROOT / "Dockerfile"), "exec"), {})
        return root, calls, setup

    def test_fourgbvram_build_installs_the_engine_and_matching_metadata(self):
        root, calls, _ = self.run_build("strata-fourgbvram")
        self.assertEqual(calls[0][0], "strata-fourgbvram")
        self.assertEqual(len(calls), 1)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75;86", calls[0][1])
        folder = root / "engine-fourgbvram"
        self.assertEqual((folder / "strata-fourgbvram").read_bytes(), b"compiled")
        meta = json.loads((folder / "BUILD.json").read_text())
        self.assertEqual(meta["src"], "engine-hash")
        self.assertEqual(meta["archs"], [75, 86])
        self.assertEqual(meta["toolkit"], 13)
        self.assertEqual(meta["vision"], "none")
        self.assertFalse((root / "engine").exists())

    def test_default_build_preserves_strata_and_the_image_encoder(self):
        root, calls, _ = self.run_build(None, vision="1")
        self.assertEqual([name for name, _, _ in calls], ["strata", "strata-vision"])
        self.assertTrue((root / "engine" / "strata").is_file())
        self.assertTrue((root / "engine" / "strata-vision").is_file())
        meta = json.loads((root / "engine" / "BUILD.json").read_text())
        self.assertEqual(meta["vision_src"], "vision-hash")

    def test_unknown_engine_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "BUILD_ENGINE"):
            self.run_build("unknown")

    def test_qwen4_build_uses_its_own_geometry_and_engine_directory(self):
        root, calls, _ = self.run_build("qwen4")
        self.assertEqual([name for name, _, _ in calls], ["strata"])
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", calls[0][1])
        self.assertIn("-DSTRATA_NATIVE_EXPERTS=ON", calls[0][1])
        self.assertIn("-DSTRATA_OWN_CPU_QUANT=ON", calls[0][1])
        folder = root / "engine-qwen4"
        self.assertEqual((folder / "strata").read_bytes(), b"compiled")
        meta = json.loads((folder / "BUILD.json").read_text())
        self.assertEqual(meta["geometry"], "q4_lite")
        self.assertEqual(meta["src"], "engine-hash")
        self.assertEqual(meta["archs"], [75, 86])
        self.assertFalse((root / "engine").exists())
        self.assertFalse((root / "engine-fourgbvram").exists())

    def test_models_build_compiles_both_engines_from_source_in_separate_trees(self):
        root, calls, _ = self.run_build("models")
        self.assertEqual([name for name, _, _ in calls], ["strata-fourgbvram", "strata"])
        self.assertNotEqual(calls[0][2], calls[1][2])
        self.assertNotIn("-DSTRATA_GEOMETRY=q4_lite", calls[0][1])
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", calls[1][1])
        for folder, exe in (("engine-fourgbvram", "strata-fourgbvram"), ("engine-qwen4", "strata")):
            with self.subTest(engine=folder):
                eng = root / folder
                self.assertEqual((eng / exe).read_bytes(), b"compiled")
                meta = json.loads((eng / "BUILD.json").read_text())
                self.assertEqual(meta["src"], "engine-hash")
                self.assertEqual(meta.get("geometry"), "q4_lite" if folder == "engine-qwen4" else None)
        self.assertFalse((root / "engine").exists())

    def test_qwen4_encoder_uses_the_upstream_vision_pin_and_requested_device(self):
        for vision, expected in (("cpu", "OFF"), ("1", "ON")):
            with self.subTest(vision=vision):
                root, calls, setup = self.run_build("qwen4", vision=vision)
                self.assertEqual([name for name, _, _ in calls], ["strata", "strata-vision"])
                self.assertIn(f"-DSTRATA_VISION_CUDA={expected}", calls[1][1])
                self.assertIn(f"-DLLAMA_DIR={root / 'llama-vision'}", calls[1][1])
                setup.get_llama_cpp.assert_has_calls([mock.call(), mock.call(vision=True)])
                eng = root / "engine-qwen4"
                self.assertTrue((eng / "strata-vision").is_file())
                meta = json.loads((eng / "BUILD.json").read_text())
                self.assertEqual(meta["vision"], "cpu" if vision == "cpu" else "gpu")
                self.assertEqual(meta["vision_src"], "vision-hash")


@unittest.skipIf(os.name == "nt" or SH is None, "needs POSIX sh and symlinks")
class Entrypoint(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.opt = self.tmp / "opt"
        self.data = self.tmp / "data"
        (self.opt / ".venv" / "bin").mkdir(parents=True)
        (self.data / "config").mkdir(parents=True)
        # the stub "python": setup.py --setup writes the config the way setup does; a plain start prints what it would load
        stub = self.opt / ".venv" / "bin" / "python"
        stub.write_text('#!/bin/sh\nif [ "$2" = "--setup" ]; then echo \'{"args": ["from-setup"]}\' > strata-iq3_s.json\n'
                        'else echo "STARTED WITH: $(cat strata-iq3_s.json)"; fi\n', encoding="utf-8")
        stub.chmod(0o755)
        script = (ROOT / "docker-entrypoint.sh").read_text(encoding="utf-8").replace("/opt/strata", str(self.opt))
        self.script = self.tmp / "entry.sh"
        self.script.write_text(script, encoding="utf-8")

    def run_entry(self, reinstall, **extra):
        env = dict(os.environ, STRATA_DATA=str(self.data), MODEL="IQ3_S", REINSTALL=reinstall, **extra)
        r = subprocess.run([SH, str(self.script)], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_edited_volume_config_wins_over_a_regular_file_in_opt(self):
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["edited", "--kv-resident", "32768"]}\n')
        (self.opt / "strata-iq3_s.json").write_text('{"args": ["stale"]}\n')      # left by an earlier setup
        out = self.run_entry("0")
        self.assertIn("edited", out)
        self.assertNotIn("stale", out)
        self.assertTrue((self.opt / "strata-iq3_s.json").is_symlink())

    def test_link_is_made_when_there_is_no_file(self):
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["on-volume"]}\n')
        self.assertIn("on-volume", self.run_entry("0"))

    def test_first_setup_copies_the_config_to_the_volume_and_the_next_start_links_it(self):
        out = self.run_entry("0")                                    # no config on the volume: setup runs
        self.assertIn("from-setup", out)
        cfg = self.data / "config" / "strata-iq3_s.json"
        self.assertIn("from-setup", cfg.read_text())
        cfg.write_text('{"args": ["edited-later"]}\n')
        self.assertIn("edited-later", self.run_entry("0"))           # the regular file setup left is replaced by the link

    def test_existing_link_into_the_data_config_dir_is_kept(self):      # a pod command that picked a config by linking
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["plain"]}\n')
        other = self.data / "config" / "strata-iq3_s.1x4.json"
        other.write_text('{"args": ["batch8"]}\n')
        os.symlink(other, self.opt / "strata-iq3_s.json")
        out = self.run_entry("0")
        self.assertIn("batch8", out)
        self.assertNotIn("plain", out)
        self.assertIn(f"Config: {other}", out)

    def test_link_to_somewhere_else_is_replaced(self):
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["on-volume"]}\n')
        elsewhere = self.tmp / "elsewhere.json"
        elsewhere.write_text('{"args": ["elsewhere"]}\n')
        os.symlink(elsewhere, self.opt / "strata-iq3_s.json")
        self.assertIn("on-volume", self.run_entry("0"))

    def test_config_env_wins(self):
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["plain"]}\n')
        other = self.tmp / "mine.json"
        other.write_text('{"args": ["mine"]}\n')
        os.symlink(self.data / "config" / "strata-iq3_s.json", self.opt / "strata-iq3_s.json")
        out = self.run_entry("0", CONFIG=str(other))
        self.assertIn("mine", out)
        self.assertNotIn("plain", out)
        self.assertIn(f"Config: {other}", out)

    def test_model_names_the_config_and_it_is_printed(self):
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["by-model"]}\n')
        out = self.run_entry("0")
        self.assertIn("by-model", out)
        self.assertIn(f"Config: {self.data}/config/strata-iq3_s.json", out)

    def warning_for(self, flags):
        info = self.tmp / "cpuinfo"
        info.write_text(f"processor\t: 0\nflags\t\t: {flags}\n")
        (self.data / "config" / "strata-iq3_s.json").write_text('{"args": ["x"]}\n')
        env = dict(os.environ, STRATA_DATA=str(self.data), MODEL="IQ3_S", REINSTALL="0", STRATA_CPUINFO=str(info))
        r = subprocess.run([SH, str(self.script)], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)     # a warning, never a stop (#1584)
        return r.stderr

    def test_a_cpu_without_avx2_is_warned_not_stopped(self):
        err = self.warning_for("fpu sse4_2 avx aes")
        self.assertIn("no AVX2", err)
        self.assertIn("docker build", err)

    def test_a_cpu_with_avx2_gets_no_warning(self):
        self.assertEqual(self.warning_for("fpu sse4_2 avx avx2 fma"), "")


if __name__ == "__main__":
    unittest.main()
