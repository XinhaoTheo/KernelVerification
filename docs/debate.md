# Debate method (optional)

Debate is an optional verification method with four role agents: Describer, Skeptic, Experimenter, and Judge. The default verifier is Solo (`kv-agentic-run`), which uses one agent with the same tools. Use Debate only to compare methods or to reproduce recorded Debate runs.

Debate uses the same runtime as Solo: the same state, claim ledger, probe tools, persistence, and `record_verdict` checks. All Debate code is in `verifier/agentic/debate/`. The Solo verifier does not import this package.

## Run Debate

```bash
uv run kv-agentic-debate elem_add \
  --provider openai \
  --model gpt-5 \
  --max-rounds 5 \
  --min-debate-rounds-before-judge 2 \
  --max-claim-rounds 3 \
  --max-claim-rounds-per-claim 3 \
  --tool-budget 150 \
  --max-tokens 4096
```

Without a role option, the command runs all four roles through the Debate workflow. To run a subset of roles in order, use `--agent ROLE` or `--agents ROLE,ROLE,...`. A subset runs the workflow only if it contains both `experimenter` and `judge`. Any other subset runs each role once per round.

To continue a saved run with one role, use `--replay-run`:

```bash
uv run kv-agentic-debate elem_add \
  --replay-run /tmp/kv-agentic-full-run/elem_add/run.json \
  --provider openai \
  --agent judge
```

The Modal benchmark runner selects Debate with `--arm debate`:

```bash
modal run benchmark_fn_fp/eval_scripts/run_agentic_modal.py --arm debate --cases case_33
```

## Options

| Option | Meaning |
|---|---|
| `--agent`, `--agents` | run a subset of roles; the default is all four roles |
| `--max-rounds` | maximum debate rounds; `--max-debate-rounds` and `--max-turns` are aliases; the default is 4, or 1 for a subset that does not run the workflow |
| `--min-debate-rounds-before-judge` | complete at least this many debate rounds before the Judge runs |
| `--max-claim-rounds` | minimum Experimenter rounds per debate round for claim coverage |
| `--max-claim-rounds-per-claim` | Experimenter rounds for each uncovered claim |
| `--tool-budget` | stop after this many tool calls |
| `--stop-when-no-open-claims` | stop after a round resolves all claims |
| `--no-require-claim-coverage` | let the Judge run when open claims have no evidence |

`AGENTIC_MAX_ROUNDS` sets the round default when no round option is given. `AGENTIC_DEBATE_BUDGET_CLOSEOUT=1` with `AGENTIC_TOTAL_OUTPUT_TOKEN_BUDGET` above 8192 keeps 8192 output tokens in reserve. After exploration spends the remaining allowance, the Experimenter consumes existing probe results, the Skeptic reviews them, and the Judge records a verdict. No new probes run during this closeout.

## Roles

### Describer

The Describer explains what the kernel appears to implement. It can read `problem.txt`, `kernel.py`, and other artifact files. It does not record claims or a verdict. It keeps a compact description model, and the other roles can ask it questions with `request_description`.

### Skeptic

The Skeptic records concrete, testable claims about possible bugs. A good claim names the condition under test, the possible wrong behavior, the reason the source or contract makes it likely, and its scope (`in_scope`, `out_of_scope`, or `unknown`). The Skeptic can record at most three claims per turn, so that it records the highest-risk claims first.

### Experimenter

The Experimenter runs probes. It calls `run_claim_probe` and then reads the result with `finalize_probe_evidence` or the lower-level evidence tools. For each claim, it confirms the claim, rebuts it, or marks it inconclusive, with evidence.

### Skeptic review and Judge

After new evidence, the Skeptic reviews the ledger. If no high-quality in-scope claim remains, it calls `record_no_new_claims`. New claims or new probe evidence make that review stale.

The Judge reads the run state, claims, evidence, tool events, and the Skeptic review. It calls `record_verdict` with `trust`, `reject`, or `needs_more_evidence`, or it calls `request_more_debate` when it needs more investigation and rounds remain. In the last round the Judge must record a verdict, and unresolved claims are marked inconclusive and disclosed to it.

## Workflow

```text
describer
skeptic
experimenter until open claims are covered
skeptic review
judge
repeat if the judge requests more debate
```

Debate has two loops. In the debate round loop, the Describer and the Skeptic add or refine claims. In the claim coverage loop, the Experimenter must gather evidence for open claims before the Judge can run.

## Tool permissions

`build_debate_registry()` in `verifier/agentic/debate/tools.py` adds these roles to the Solo tools and adds four Debate-only tools. `ToolRegistry.authorize` enforces the permissions.

| Tool group | Describer | Skeptic | Experimenter | Judge |
|---|:---:|:---:|:---:|:---:|
| `inspect_problem` · `inspect_kernel_source` · `list_artifact_files` · `read_artifact_file` · `read_claim_ledger` | ✅ | ✅ | ✅ | ✅ |
| `request_description` · `retrieve_experiment_history` | | ✅ | ✅ | ✅ |
| `record_description_update` | ✅ | | | |
| `record_claim` · `record_no_new_claims` | | ✅ | | |
| `append_evidence` · `update_claim_status` · `run_python_probe` · `run_claim_probe` · `finalize_probe_evidence` | | | ✅ | |
| `request_more_debate` · `record_verdict` | | | | ✅ |

The Debate-only tools are `request_description`, `record_description_update`, `record_no_new_claims`, and `request_more_debate`. The registry keeps every tool at the position it had in recorded runs, because the model receives tools in registration order.

## Skills by role

| Skill | Describer | Skeptic | Experimenter | Judge |
|---|:---:|:---:|:---:|:---:|
| `kernel-verification.md` | ✅ | ✅ | ✅ | ✅ |
| `evidence-driven-review.md` | ✅ | ✅ | ✅ | ✅ |
| `claim-lifecycle.md` | | ✅ | ✅ | ✅ |
| `experiment-design.md` | | | ✅ | |
| `adversarial-precision.md` | ✅ | ✅ | ✅ | ✅ |
| `metric-selection.md` | | ✅ | ✅ | ✅ |
| `scope-policy.md` | | ✅ | ✅ | ✅ |
| `convergence.md` | | | | ✅ |

## Code layout

```text
verifier/agentic/debate/
├── cli.py          # kv-agentic-debate
├── workflow.py     # DebateOrchestrator: role loops, review gates, budget closeout
├── tools.py        # build_debate_registry and the Debate-only tools
├── description.py  # description model tools for the Describer
├── budget.py       # output-token closeout reserve
└── agents/
    ├── base.py     # DebateAgent: LLMAgent with the closeout reserve
    ├── describer.py
    ├── skeptic.py
    ├── experimenter.py
    └── judge.py
```
