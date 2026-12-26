import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from agentds.cli import main
from agentds.local import process


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "local"


class LocalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out.jsonl"
        self.src = self.root / "資料.jsonl"
        self.good = EXAMPLES / "openai.jsonl"
        self.row = json.loads(self.good.read_text(encoding="utf-8"))
        self.err = io.StringIO()
        ctx = contextlib.redirect_stderr(self.err)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def save(self, *rows):
        self.src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_combined_rows_and_readme(self):
        result = process([self.good, EXAMPLES / "sharegpt.jsonl", EXAMPLES / "invalid.jsonl"], self.out)
        self.assertEqual(result, dict(read=5, kept=2, rejected=2, duplicates=1))
        first, second = map(json.loads, self.out.read_text(encoding="utf-8").splitlines())
        self.assertEqual(first["tool_names"], ["city_weather"])
        self.assertEqual(json.loads(second["metadata"])["source_line"], 2)
        self.assertIn("invalid.jsonl:1: no_assistant_turn", self.err.getvalue())
        self.assertIn("invalid.jsonl:2: no_declared_tools", self.err.getvalue())
        docs = (EXAMPLES.parents[1] / "README.md").read_text(encoding="utf-8")
        example = docs.split("Example normalized row</summary>")[1].split("```json")[1].split("```")[0]
        self.assertEqual(first, json.loads(example))

    def test_preserve_different_schemas(self):
        params = self.row["tools"][0]["function"]["parameters"]
        params["properties"]["units"] = {"type": "string"}
        self.save(self.row)
        counts = process([self.good, self.src], self.out)
        self.assertEqual(counts["kept"], 2)

    def test_license_roundtrip_does_not_copy_untrusted_fields(self):
        self.save({**self.row, "metadata": {"license": " synthetic ", "source_line": 42,
                                            "unrelated": "private"}},
                  {**self.row, "license": "synthetic"})
        counts = process([self.src], self.out)
        self.assertEqual(counts["duplicates"], 1)
        second = self.root / "again.jsonl"
        process([self.out], second)
        for path in (self.out, second):
            metadata = json.loads(json.loads(path.read_text(encoding="utf-8"))["metadata"])
            self.assertEqual(metadata, {"license": "synthetic", "source_line": 1})

    def test_invalid_or_inconsistent_license(self):
        self.save({**self.row, "license": 5}, {**self.row, "metadata": "broken"},
                  {**self.row, "license": "one", "metadata": '{"license":"two"}'})
        self.assertEqual(process([self.src])["rejected"], 3)
        self.assertIn("conflicting_license", self.err.getvalue())
        for label in ("two", None):
            self.save({**self.row, "license": "one"}, {**self.row, "license": label})
            with self.assertRaisesRegex(ValueError, "duplicate.*license"):
                process([self.src], self.out)
            self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_calls_only_skips_greetings_and_keeps_errors_separate(self):
        result = process([self.good, EXAMPLES / "sharegpt.jsonl", EXAMPLES / "invalid.jsonl"],
                         self.out, require_calls=True)
        self.assertEqual(result, dict(read=5, kept=1, rejected=2, duplicates=1, filtered=1))
        self.assertEqual(json.loads(self.out.read_text(encoding="utf-8"))["tool_names"], ["city_weather"])
        self.save({"messages": [{"role": "user", "content": "Hi"},
                                {"role": "assistant", "content": "Hello!"}]})
        dest = self.root / "empty.jsonl"
        with self.assertRaises(SystemExit) as err:
            main(["local", str(self.src), "--out", str(dest), "--require-calls"])
        self.assertEqual(err.exception.code, 1)
        self.assertFalse(dest.exists())

    def test_existing_input_and_output_protected(self):
        self.save(self.row)
        original = self.src.read_bytes()
        for dest in (self.src, self.out):
            if dest != self.src:
                dest.hardlink_to(self.src)
            with self.assertRaises(FileExistsError):
                process([self.src], dest)
            self.assertEqual(self.src.read_bytes(), original)

    def test_no_partial_file_on_missing_second_source(self):
        with self.assertRaises(FileNotFoundError):
            process([self.good, self.src], self.out)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_bad_inputs_do_not_hide_following_records(self):
        self.src.write_bytes(b"bad\n\xff\nnull\n" + self.good.read_bytes())
        result = process([self.src], self.out)
        self.assertEqual(result["rejected"], 3)
        self.assertEqual(result["kept"], 1)
        self.assertIn("資料.jsonl:2: invalid_json", self.err.getvalue())

    def test_no_valid_rows(self):
        with self.assertRaises(SystemExit) as err:
            main(["local", str(EXAMPLES / "invalid.jsonl"), "--out", str(self.out)])
        self.assertEqual(err.exception.code, 1)
        self.assertFalse(self.out.exists())

    def test_check_fails_on_mixed_input(self):
        with self.assertRaises(SystemExit) as err:
            main(["local", str(self.good), str(EXAMPLES / "invalid.jsonl"), "--check"])
        self.assertEqual(err.exception.code, 1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_missing_and_unexpected_arguments(self):
        fn = self.row["messages"][1]["tool_calls"][0]["function"]
        for args in [{}, {"city": "Taipei", "unexpected": 2}, "bad", [], True]:
            fn["arguments"] = args
            self.save(self.row)
            self.assertEqual(process([self.src])["rejected"], 1)
        fn["arguments"] = '{"city":"Taipei"}'
        self.save(self.row)
        self.assertEqual(process([self.src])["kept"], 1)

    def test_tool_response_round_trip(self):
        self.row["messages"].extend([{"role": "tool", "name": "city_weather", "content": "Sunny"},
                                     {"role": "assistant", "content": "Sunny in Taipei."}])
        self.save(self.row)
        process([self.src], self.out)
        result = process([self.out, self.src])
        self.assertEqual(result["duplicates"], 1)

    def test_normalized_tool_names_must_be_unambiguous(self):
        self.row["tools"].append({"name": "city weather", "parameters": {}})
        self.save(self.row)
        self.assertEqual(process([self.src])["rejected"], 1)
        self.assertIn("invalid_or_duplicate_tool_name", self.err.getvalue())
