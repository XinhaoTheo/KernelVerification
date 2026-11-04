# Repository rules

- Solo with tools is the default verifier. Debate, no-tool single-call, and Allclose require explicit selection.
- Append new active cases without renumbering or moving archived cases. Archive registry keys include their archive root; keep historical case directories and trace bytes unchanged.
- Ordinary function and method names must not start with `_`. Preserve Python protocol names such as `__init__` and `__post_init__`, which Python or dataclasses call by name.
- Every Python `if` statement must have an `else` branch. Use `else: pass` if no action is needed. An `elif` chain must end with `else`.
- Comments must explain why the code is needed. Do not repeat what the code does or add reviewer-facing justification. Keep license notices and tool directives.
- Remove redundant checks and unused code. Keep checks that enforce correctness, evidence integrity, execution isolation, valid API requests, or preservation of experiment records.
- Apply these rules to repository-owned Python programs and tests. Do not rewrite third-party code, frozen benchmark artifacts, source templates for those artifacts, or historical traces to satisfy style rules.
- Run the offline tests after changes to shared runtime code. The style checks are in `tests/test_code_style.py`.
- Keep English documentation direct and consistent with ASD-STE100. Keep each prose paragraph on one physical line.
