import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROGRAM_ROOTS = (
    ROOT / "verifier",
    ROOT / "tests",
    ROOT / "benchmark_fn_fp" / "eval_scripts",
    ROOT / "benchmark_fn_fp" / "generation" / "generators",
)
PYTHON_PROTOCOLS = {"__init__", "__post_init__", "__getattr__", "__str__", "__add__"}


def program_paths():
    for root in PROGRAM_ROOTS:
        yield from sorted(root.rglob("*.py"))
    yield ROOT / "benchmark_fn_fp" / "modal_runner.py"


def test_function_names_and_explicit_else():
    failures = []
    for path in program_paths():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") and node.name not in PYTHON_PROTOCOLS:
                    failures.append(f"{path.relative_to(ROOT)}:{node.lineno}: function {node.name} starts with an underscore")
                else:
                    pass
            else:
                pass
            if isinstance(node, ast.If) and not node.orelse:
                failures.append(f"{path.relative_to(ROOT)}:{node.lineno}: if statement has no else")
            else:
                pass
    assert not failures, "\n".join(failures)
