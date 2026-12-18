"""Check the two Part 05 projects without downloading a model or using an accelerator."""
import hashlib
import json
import shlex
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
PRACTICE = ROOT / "05_Integrated_Projects_and_Decisions/open_practice"
PROJECTS = (PRACTICE / "X02_qwen3_post_training_cuda",
            PRACTICE / "X03_qwen3_post_training_ascend_910b2")
DATA = ROOT / "benchmarks/project_inputs/qwen3_post_training"


def template(project):
    return yaml.safe_load((project / "project_config.example.yaml").read_text(encoding="utf-8"))


class QwenPracticeTests(unittest.TestCase):
    def test_shared_inputs(self):
        for project in PROJECTS:
            cfg = template(project)
            self.assertEqual((project / cfg["paths"]["data"]).resolve(), DATA)
            self.assertEqual(cfg["workload"]["data_manifest"], "manifest.json")
        manifest = json.loads((DATA / "manifest.json").read_bytes())
        self.assertEqual(len(manifest), 15)
        for name, sha in manifest.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), sha)

    def test_download_and_checksum_instructions(self):
        expected = json.loads((PROJECTS[0] / "configs/base_checksums.json").read_bytes())
        self.assertEqual(len(expected), 7)
        self.assertIn("model.safetensors", expected)
        for project in PROJECTS:
            with self.subTest(project=project.name):
                cfg = template(project)
                readme = (project / "README.md").read_text(encoding="utf-8")
                command, = [shlex.split(line) for line in readme.splitlines() if line.startswith("uvx ")]
                self.assertEqual(command[command.index("download") + 1], "Qwen/Qwen3-0.6B")
                self.assertEqual(command[command.index("--revision") + 1], cfg["workload"]["modelscope_revision"])
                self.assertEqual(command[command.index("--local-dir") + 1], cfg["paths"]["model"])
                self.assertEqual(Path(cfg["paths"]["model"]), Path("model/Qwen3-0.6B"))
                self.assertIn("python -m utils.course check-model", readme)
                self.assertEqual(json.loads((project / "configs/base_checksums.json").read_bytes()), expected)
                self.assertTrue((project / "model/.gitkeep").is_file())

    def test_notebooks_and_mirrors(self):
        for project in PROJECTS:
            notebooks = sorted(project.glob("*.ipynb"))
            self.assertEqual(len(notebooks), 9)
            for path in notebooks:
                with self.subTest(path=path.name):
                    mirror = ROOT / "docs" / path.relative_to(ROOT).with_suffix(".md")
                    self.assertTrue(mirror.exists())
                    cells = json.loads(path.read_bytes())["cells"]
                    self.assertEqual(len({cell["id"] for cell in cells}), len(cells))
                    code = [cell for cell in cells if cell["cell_type"] == "code"]
                    for cell in code:
                        compile("".join(cell["source"]), str(path), "exec")
                        self.assertFalse(cell["outputs"])
                    if path.name.startswith("Qwen3_"):
                        self.assertEqual("".join(code[0]["source"]).strip(), 'RUN_STAGE = "contract_check"')
                    else:
                        self.assertEqual(sum("check" in c["metadata"].get("tags", []) for c in code), 2)
