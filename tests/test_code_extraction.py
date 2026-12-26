import sys
import unittest
from unittest.mock import Mock, patch


class CodeExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Importing the task registry otherwise initializes an unrelated model client.
        with patch.dict(sys.modules, {"model_openai": Mock()}):
            from tasks.code import TaskCode

        cls.task = TaskCode()

    def test_inner_from_import_keeps_function_header(self):
        code = (
            "def generate_list(n):\n    from math import factorial\n"
            "    return [factorial(i) for i in range(n)]"
        )
        self.assertEqual(self.task.extract_answer(code), code)

    def test_local_import_stays_conditional(self):
        code = "def root(n):\n    if n >= 0:\n        import math\n        return math.sqrt(n)"
        self.assertEqual(self.task.extract_answer(code), code)

    def test_module_imports_and_decorator_survive_leading_prose(self):
        code = (
            "import math as m\nfrom functools import cache\n\n"
            "@cache\ndef root(n):\n    return m.sqrt(n)"
        )
        self.assertEqual(self.task.extract_answer("Here is the answer:\n" + code), code)

    def test_last_function_does_not_inherit_other_local_imports(self):
        first = "def first():\n    import os\n    return os.getcwd()\n\n"
        last = "def last():\n    def nested():\n        return 'important'\n    return nested()"
        self.assertEqual(self.task.extract_answer(first + last), last)

    def test_fenced_import_is_not_duplicated(self):
        code = "def root(n):\n    import math\n    return math.sqrt(n)"
        response = "```\n" + code + "\n```"
        self.assertEqual(self.task.extract_answer(response), code)

    def test_inline_definition_after_prose(self):
        code = "def identity(x):\n    return x"
        self.assertEqual(self.task.extract_answer("Answer: " + code), code)

    def test_last_definition_after_revision(self):
        code = "def value():\n    return 2"
        response = "def value():\n    return 1\n\nCorrection:\n" + code
        self.assertEqual(self.task.extract_answer(response), code)

    def test_revision_preserves_new_module_import(self):
        code = "import math\n\ndef value():\n    return math.pi"
        response = "def value():\n    return 1\n\nCorrection:\n" + code
        self.assertEqual(self.task.extract_answer(response), code)

    def test_inline_module_import_after_prose(self):
        code = "import math\n\ndef value():\n    return math.pi"
        self.assertEqual(self.task.extract_answer("Answer: " + code), code)

    def test_repeated_introductions_keep_final_import(self):
        code = "import math\n\ndef value():\n    return math.pi"
        response = "First draft:\ndef value():\n    return 1\n\nCorrection:\n" + code
        self.assertEqual(self.task.extract_answer(response), code)

    def test_method_is_not_a_top_level_function(self):
        code = "class Example:\n    def value(self):\n        return 2"
        self.assertEqual(self.task.extract_answer(code), "")

    def test_no_top_level_function(self):
        self.assertEqual(self.task.extract_answer("import math"), "")
        self.assertEqual(self.task.extract_answer("def unfinished("), "")
