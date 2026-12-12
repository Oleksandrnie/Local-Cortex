"""Synthetic sanitizer regressions without importing the application or its config."""

import ast
from pathlib import Path
import unittest


class ResponseSanitizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # This pure formatting helper needs no application dependencies. Avoid startup,
        # database setup and model dependencies during this focused test's collection.
        source = Path(__file__).resolve().parents[2] / "backend/apps/chat/service.py"
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "sanitize_reply"
        )
        module = ast.Module(body=[function], type_ignores=[])
        namespace = {}
        # Execute only a trusted local function AST, never external input.
        exec(compile(module, str(source), "exec"), namespace)  # nosec B102
        cls.sanitize = staticmethod(namespace["sanitize_reply"])

    def test_preserves_multilingual_answer_and_day_glyph(self):
        answer = "你好世界。\n日本語の文章です。\n3 ⽇\nРусский текст. English text."
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_requested_sections_and_phrase(self):
        answer = (
            "## Минимальный набор фактов\nСинтетический факт.\n\n"
            "## Чеклист перед отправкой\n- Проверить пример.\n\n"
            "## Checklist before sending\n- Review the example.\n\n"
            "Теперь вы можете повторить упражнение."
        )
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_repetition_in_data_lists_and_distinct_sections(self):
        answer = (
            "### Example\n- Again\n- Again\n\n"
            "### Another example\nrow\nrow\n\n"
            "### Example\nA different body."
        )
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_markdown_hard_breaks_and_blank_lines(self):
        answer = "First line  \nSecond line\n\n\nAnother paragraph."
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_requested_latex_calculation(self):
        answer = r"Итого: \[ 12 \, \text{m} + 8 \, \text{m} = 20 \, \text{m} \]"
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_csv_and_decimal_comma(self):
        answer = "sample;length;temperature\nA;1,25;12,345\nB;2,50;23,456"
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_inline_and_fenced_code_literals(self):
        answer = (
            r"Use `\[1,234 m\]` and ``\text{m}``."
            "\n\n```text\n"
            r"\[1,234 m\]"
            "\n"
            r"\[1,234 m\]"
            "\n```\n\n"
            "~~~text\n1,234 m\n~~~"
        )
        self.assertEqual(self.sanitize(answer), answer)

    def test_preserves_unclosed_fenced_code(self):
        answer = "Example:\n```text\n1,234 m\n1,234 m"
        self.assertEqual(self.sanitize(answer), answer)

    def test_trims_only_outer_whitespace(self):
        self.assertEqual(self.sanitize(" \nAnswer.\n\t"), "Answer.")
        self.assertEqual(self.sanitize(" \n\t"), "")


if __name__ == "__main__":
    unittest.main()
