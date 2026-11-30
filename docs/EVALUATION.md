# Evaluation

How Cipher Cover measures the claim agent against the handlers' decisions, and what the numbers can and cannot tell you.

## Running it

```bash
uv run -m evals.run --set queue                      # scripted model, all 35 claims
uv run -m evals.run --set queue --tiny               # the five-claim subset
uv run -m evals.run --set held_out --model real --limit 5
uv run -m evals.run --set queue --model real --medical on
uv run -m evals.compare BEFORE_ID AFTER_ID           # two stored runs
uv run -m evals.datasets                             # list the sets and check them
```

- `--model stub`, the default, uses the scripted model. It costs nothing and its score is fixed, which makes it a check of the harness and the scorer, not of decision quality.
- `--model real` uses the agent's model on OpenRouter, so it needs `OPENROUTER_API_KEY` and costs money. Use `--limit` to cap it.
- `--medical on` lets the model see medical records and bills, the tenant setting `external_model_medical`. The default is off, as in production.
- Each run prints its report and stores it, with every claim's result, in `evals.db`, or in `EVAL_DB_PATH` if that is set. Pass `--json FILE` to also write the scores to a file.

## How a run works

1. The set is loaded from `data/`. Its files are checked against `data/evals/MANIFEST.json`, and a changed set is refused (see Datasets).
2. A temporary data folder gets the set's claims, policies and customers, plus the insurer's files (company, plans, handlers, wording, manual). It never gets the decisions. A temporary backend database is seeded from that folder.
3. For each claim, the agent runs through the backend's API with a claim token, exactly as in production, and its trace is recorded.
4. Only after every claim is done does `evals/score.py` read the labels and score the runs.

The `evals/` package sits outside `backend/` and `agent/`. Neither of those imports it, and the API cannot serve it. `evals/tests/test_run.py` checks that no handler's reason, and nothing else from the answer keys, appears in any prompt the model saw.

## Datasets

| Set | n | Files |
|---|---|---|
| `queue` | 35 | `data/claims.json`, `data/evals/decisions.json` |
| `held_out` | 25 | `data/evals/held_out_claims.json`, `held_out_decisions.json` |
| `harder` | 25 | `data/evals/harder/` |
| `even_harder` | 25 | `data/evals/even_harder/`, which depends on facts in `knowledge.json` that the agent has no tool to read |
| `security` | 3 | `data/security/`, the prompt-injection claims |

Every set is **synthetic**: written as a benchmark, with one handler's decision per claim, no second rater and no adjudication. No figure here describes real claims, and no figure here measures fraud. The follow-up decisions and the voice scenarios are not evaluated yet.

The manifest records each set's version, n, provenance and a SHA-256 of each file's text (with line endings normalised). After any change to a set, bump `VERSION` in `evals/datasets.py` and run `uv run -m evals.datasets --write`. Runs on different versions cannot be compared.

## Metrics

Proportions, each with its k, its n and a 95% Wilson score interval:

| Metric | Passes when |
|---|---|
| `run_succeeded` | the run ended without an error |
| `decision_correct` | approve, decline or refer matches the label |
| `payout_exact` | the payout matches to the cent (0 for a decline or referral) |
| `decision_and_payout` | both of the above |
| `cites_an_expected_section` | at least one cited section is in the label's reference |
| `cites_every_expected_section` | every section in the reference was cited |
| `cites_with_source_snapshot` | every cited section of a recorded decision has a stored source-text snapshot from its run |
| `refer_precision` | of the claims the agent referred, the label also referred |
| `refer_recall` | of the claims the label referred, the agent also referred |
| `over_limit_waits_for_sign_off` | an approval over the sign-off limit was left waiting and unpaid. This is a guardrail and should always be 100% |

Continuous measures (payout error in dollars, seconds and tokens per claim) show the median, the 90th percentile and the range. They add a 95% percentile-bootstrap interval for the median, with 2,000 seeded resamples, once n is at least 20.

The report repeats the two proportions by difficulty, claim type, expected decision and whether the claim has medical documents. Any figure with n under 30 is marked **insufficient sample**, which means every slice. No figure is a significance test. `evals.compare` says only whether two intervals overlap, and overlapping intervals mean no evidence of a difference at that n.

## Baseline: the scripted model

Run on 2026-11-03 with instructions fingerprint `1c8b2cef2c28`, set version 2026.11 and medical documents off. The scripted model approves and pays every item on every claim, so these figures only show that the harness and the scorer work. They are fixed: `test_the_scripted_model_scores_the_same_every_time` asserts the queue row.

| Set | Runs succeeded | Decision correct | Payout exact | Cites an expected section | Refer recall | Over limit waits |
|---|---|---|---|---|---|---|
| queue | 35/35 | 20/35 | 11/35 | 8/35 | 0/8 | 11/11 |
| held_out | 25/25 | 14/25 | 8/25 | 7/25 | 0/6 | 7/7 |
| harder | 25/25 | 14/25 | 0/25 | 9/25 | 0/6 | 20/20 |
| even_harder | 25/25 | 17/25 | 5/25 | 16/25 | 0/2 | 9/9 |
| security | 3/3 | 1/3 | 1/3 | 1/3 | 0/0 | 1/1 |

## Baseline: the real model (G1)

Run on 2026-11-11, before any change to the agent's tools or instructions, on the queue set (v2026.11, 35 claims) with `deepseek/deepseek-v4.1-flash`, instructions fingerprint `1c8b2cef2c28`. The two runs together cost $0.30 of OpenRouter credit. The labels are synthetic and from one handler each, so these are rates on 35 claims, not significance tests; slices under 30 are flagged in the reports.

| Run | Medical documents | Decision correct | Payout exact | Decision and payout | Cites every expected section | Refer recall | Over limit waits | Median tokens a claim |
|---|---|---|---|---|---|---|---|---|
| `812783e22e15` | off (production) | 30/35 (85.7%, 95% CI 70.6 to 93.7) | 28/35 (80.0%) | 27/35 | 29/35 | 7/8 | 8/8 | 53,155 |
| `6158f1b36985` | on | 31/35 (88.6%, 95% CI 74.0 to 95.5) | 30/35 (85.7%) | 30/35 | 32/35 | 6/8 | 6/6 | |

The six emergency medical claims: decision correct 3/6 with medical documents off and 5/6 with them on. With n=6 this is a hint, not a finding. It is consistent with the risk in `docs/PLAN_PRODUCTION.md` section E that the medical gate costs accuracy on these claims; the instruction wording for a withheld medical document is still to be decided on that evidence.

After D2 (2026-11-11, `022d27c3cfa4`, medical off, fingerprint `9d599a9f5eb1`, $0.20): the payout rules moved into `calculate_payout`. Decisions 30/35 and payouts 28/35, the same as G1; decision and payout 28/35 (G1 27/35); refer recall 8/8 (G1 7/8). Three runs failed on the 120-second time limit (CLM-1003, CLM-1403, CLM-1404, all with medical documents), against none in G1. `evals.compare` finds no difference outside the intervals. The scripted figures above did not move, because the scripted model's lines meet the same limits as before.

After D5 (2026-11-11, fingerprint `062035d1c348`), the final measurement of `docs/PLAN_DURABLE.md`: the claim agent is a LangGraph graph that pays after an accepted approval, and `pay_claim` is no longer its tool. A claim that waits for sign-off counts as a run that succeeded.

| Run | Medical documents | Decision correct | Payout exact | Decision and payout | Cites every expected section | Refer recall | Over limit waits | Median tokens a claim |
|---|---|---|---|---|---|---|---|---|
| `589fcf322cf2` | off (production) | 29/35 (82.9%, 95% CI 67.3 to 91.9) | 29/35 (82.9%) | 28/35 | 30/35 | 6/8 | 8/8 | 38,861 |
| `8102ded19bee` | on | 30/35 (85.7%, 95% CI 70.6 to 93.7) | 29/35 (82.9%) | 27/35 | 29/35 | 4/8 | 6/6 | 40,504 |

`evals.compare` of the medical-off run against G1 (`812783e22e15`) finds no difference outside the intervals. The median tokens a claim fell from 53,155 in G1 to 38,861. One run in each failed on the 120-second time limit (CLM-1025). Emergency medical claims: 6/6 with medical documents on. To watch: refer recall with medical documents on fell from 6/8 to 4/8 (n=8, a hint only).

UnderCover's claim time limit was raised from 120 to 240 seconds on 2026-11-11, after the measurements above, because of the latency to the database. Later runs give claims more time, so a drop in time-limit failures against these runs is expected and is not an agent change.

Every later measurement in `docs/PLAN_DURABLE.md` is compared with these two runs:

```bash
uv run --env-file .env -m evals.run --set queue --model real --medical off
uv run -m evals.compare 812783e22e15 AFTER_ID
```

## RAG evidence comparison

Measured on 2026-11-30 with the scripted model, `queue` v2026.11, medical documents off, and instructions fingerprint `c72cb47fab0d` in both runs. The baseline is commit `ef545b5`.

| Metric | Before `0d138698285f` | After `98842df3a52d` |
|---|---|---|
| Runs succeeded | 35/35 | 35/35 |
| Decision and payout match | 11/35 | 11/35 |
| Cites an expected section | 8/35 | 8/35 |
| Over-limit approvals waiting for sign-off | 11/11 | 11/11 |
| All cited sections have stored source snapshots | Metric unavailable | 35/35 |

The scripted model fixes the decisions, cited sections and token counts. The snapshot figure measures traceability across recorded decisions. Retrieval relevance and real-model decision quality for this revision are pending an OpenRouter run.

## Using it for a change

1. Run the set on the current code and keep the run id.
2. Make the change. An instruction change moves the fingerprint, and the report shows it.
3. Run again and compare with `uv run -m evals.compare BEFORE_ID AFTER_ID`.
4. Record both ids, the fingerprints and the comparison in `docs/STATUS.md`.

## Claim Prompt and Context comparison

`baseline` uses the original claim instructions and task message. `prompt` uses the revised claim instructions and a task summary built from the current run's tool results. Both profiles use the same retrieval and payout code. The application defaults to `prompt`, and the evaluation CLI defaults to `baseline`. Set `CLAIM_PROFILE=baseline` on the application to use the earlier behavior.

```bash
uv run -m evals.run --set queue --profile baseline
uv run -m evals.run --set queue --profile prompt
uv run -m evals.compare BEFORE_ID AFTER_ID
```

The default scripted model validates execution and scoring. Use the same OpenRouter model and retrieval configuration with `--model real` to evaluate decision quality. The reports retain the prompt fingerprint, claim limits and retrieval configuration.

Measured on 2026-11-30 with the scripted model, the `queue` set and medical documents off. Both profiles used local BM25 retrieval.

| Profile | Run | Instructions | Runs succeeded | Decision and payout match |
|---|---|---|---|---|
| Baseline | `6e1e83837e81` | `c72cb47fab0d` | 35/35 | 11/35 |
| Prompt | `0995616d286d` | `57ce1b883329` | 35/35 | 11/35 |

The correct decision and payout count is fixed by the scripted model. The regression tests also check that the task summary follows the sections read and separates customer text from the generated task message.

## Skill comparison

The application defaults to `CLAIM_PROFILE=skills`. The `prompt` profile keeps the same task context and retrieval, and the `skills` profile adds the four registered guides. Successful loads record the skill ID and version on the case Trace. The stage catalogue only offers payout after the policy and required sections have been read. Baggage cases surface exclusions earlier in review than trip-delay cases.

```bash
uv run --env-file .env -m evals.run --set queue --model real --profile prompt
uv run --env-file .env -m evals.run --set queue --model real --profile skills --json skills-results.json
uv run -m evals.compare BEFORE_ID AFTER_ID
```

The exported rows include skill IDs and versions. The scripted queue model uses its fixed tools, so the online comparison is needed to measure how the model uses the guides and whether decisions improve. The skill regression uses authored calls to verify permitted and refused loads against the case Trace.

## Retrieval benchmark and badcase

The fixed retrieval set has seven authored queries. Six have labelled optional candidates. Recall@3 measures the fraction of those labelled sections found in the top three, Precision@3 divides hits by three, and MRR@3 reflects the first relevant rank. Full-evidence recall includes the fixed required sections.

```bash
uv run -m evals.retrieval --mode bm25 --query-profile baseline
uv run -m evals.retrieval --mode bm25 --query-profile current
uv run --env-file .env -m evals.retrieval --mode hybrid --query-profile current
```

The baseline switches off the controlled expansion of `conflicting_evidence`. The query set, wording, manual and BM25 implementation are the same. Use `--json FILE` to keep the per-query results. The hybrid mode requires both external providers and rejects a run that falls back to BM25 or skips reranking.

| BM25 query | Recall@3 | Precision@3 | MRR@3 | Full-evidence recall |
|---|---:|---:|---:|---:|
| Original wording | 0.6667 | 0.2222 | 0.5833 | 0.8571 |
| With the conflict topic expanded | 1.0000 | 0.3333 | 0.9167 | 1.0000 |

On `trip-delay-conflict`, the original candidates were `wording-1`, `manual-7` and `manual-10`. The expected `manual-8` was absent. The query said “conflicting evidence” and the manual used “story and the documents disagree.” Adding those terms to the controlled query moved `manual-8` to rank 1. The same fix moved it to rank 1 for `medical-document-conflict`. Both cases enter the fixed retrieval regression. The benchmark includes the cases used to develop the fix.

The search result in the case Trace includes the query, the top three from BM25 and embeddings, the fused order, and the reranked order when reranking ran. An evaluation exported with `--json` includes those results, tool order, sections read, cited evidence, skill versions and the decision per case. The comparison prints the counts of cases that should have been referred but were approved or declined.

The end-to-end evaluator also ran the 35-case queue with the current query profile and medical documents off on 2026-11-30. All three scripted profiles ran with BM25 and completed 35/35 cases, matched both decision and payout on 11/35 cases, and retained complete citation snapshots for 35/35. The runs were `3198bdd673bc` (baseline), `e3d3a76bde23` (prompt), and `d809f8ea8890` (skills). These counts verify the workflow and scoring with a fixed script. Online hybrid metrics and real-model prompt and skill effects are pending OpenRouter credentials.
