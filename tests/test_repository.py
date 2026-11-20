"""Fast, offline checks; they do not download datasets or run an 8B model.

Run from repository root: python -m unittest discover -s tests -v
"""

import ast
import csv
import importlib.util
import json
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "finetune-scripts" / "02_train_peft.py"
EXPECTED_CSV_COLUMNS = {
    "author", "language", "sample_id", "generated_text", "tokens_generated", "gen_time_sec"
}


def load_standalone_function(path, name):
    """Extract a pure function from a large, optional-GPU script, without importing torch."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = {"os": os, "Path": Path, "__file__": str(path)}
    isolated_module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(isolated_module, str(path), "exec"), scope)
    return scope[name]


class RepositoryChecks(unittest.TestCase):
    def test_all_python_files_have_valid_syntax(self):
        for file in ROOT.rglob("*.py"):
            with self.subTest(file=file.relative_to(ROOT)):
                compile(file.read_bytes(), str(file), "exec")

    def test_config_does_not_include_secrets(self):
        tree = ast.parse(TRAIN_SCRIPT.read_text(encoding="utf-8"))
        config = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "BASE_CONFIG"
                              for target in node.targets))
        self.assertNotIn("hf_token", config)
        self.assertNotIn("HF_TOKEN", config)
        self.assertNotIn("token", config)
        self.assertEqual(config["save_steps"] % config["eval_steps"], 0)

    def test_best_eval_step_matches_minimum_loss(self):
        best_eval_row = load_standalone_function(TRAIN_SCRIPT, "best_eval_row")
        rows = [
            {"step": 11, "eval_loss": None, "train_loss": 2.2},
            {"step": 20, "eval_loss": 1.5, "train_loss": None},
            {"step": 30, "eval_loss": None, "train_loss": 1.9},
            {"step": 40, "eval_loss": 1.1, "train_loss": None},
        ]
        self.assertEqual(best_eval_row(rows)["step"], 40)
        self.assertIsNone(best_eval_row([rows[0]]))
        self.assertIsNone(best_eval_row([]))

    def test_default_output_folders_are_versioned(self):
        output_dir_for = load_standalone_function(TRAIN_SCRIPT, "output_dir_for")
        old = os.environ.pop("STYLOMETRY_OUTPUT_DIR", None)
        try:
            self.assertNotEqual(output_dir_for("v1", None), output_dir_for("v2", None))
            self.assertEqual(output_dir_for("v1", str(ROOT / "custom")),
                             (ROOT / "custom").resolve())
        finally:
            if old is not None:
                os.environ["STYLOMETRY_OUTPUT_DIR"] = old

    def test_preprocessing_and_chunking(self):
        path = ROOT / "stylometry-classifier" / "preprocessor.py"
        spec = importlib.util.spec_from_file_location("preprocessor_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.map_author("حافظ إبراهيم", "arabic"), "Hafez Ibrahim")
        self.assertEqual(mod.map_author("lorca", "spanish"), "Federico García Lorca")
        self.assertEqual(mod.preprocess_spanish("Canción, 123!"), "cancion")
        self.assertEqual(mod.preprocess_italian("È bello, 55!"), "e bello")
        self.assertEqual(mod.chunk_text("a b c d e", chunk_size=3, stride=2, min_words=2),
                         ["a b c", "c d e"])

    def test_generated_csv_schema(self):
        paths = list((ROOT / "synth_data").glob("*.csv"))
        paths += list(ROOT.glob("finetune_res_v*/generated_poems.csv"))
        self.assertGreaterEqual(len(paths), 5)
        for file in paths:
            with self.subTest(file=file.relative_to(ROOT)):
                with file.open(newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    self.assertTrue(EXPECTED_CSV_COLUMNS.issubset(set(reader.fieldnames or [])))
                    self.assertIsNotNone(next(reader, None))

    def test_notebook_uses_repository_data(self):
        notebook = json.loads((ROOT / "notebooks/stylometry_classifier.ipynb").read_text())
        code = "\n".join("".join(c["source"]) for c in notebook["cells"]
                         if c["cell_type"] == "code")
        self.assertNotIn("gdown.download_folder", code)
        self.assertIn("STYLOMETRY_SYNTH_DIR", code)
        for c in notebook["cells"]:
            if c["cell_type"] == "code":
                ast.parse("".join(c["source"]))


if __name__ == "__main__":
    unittest.main()
