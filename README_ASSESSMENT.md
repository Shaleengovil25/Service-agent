# Submission Assessment

## 1. What I built

I built a local, interactive banking-service agent over synthetic account data and the given policy corpus. It uses hybrid semantic and BM25 retrieval with reciprocal-rank fusion (RRF), then makes a structured planning call to decide whether to answer or submit a service request. A second LLM call produces the customer-facing answer from filtered account data, policy evidence, and actual tool results. Pydantic schemas constrain planner and answer output, and citation validation rejects unknown evidence IDs. The two system prompts are stored with version labels in `prompts.yml`; `--trace` reports retrieval and LLM latency, token counts, and total request latency. Retrieval evaluation is performed and metrics are shared in README.md while the answer quality has been reviewed manually and is present in evaluation/Output Responses (PDF and Excel format).

## 2. What I deliberately did not build, and why

- **Caching:** I left out embedding, retrieval-result, and LLM-response caches. The current corpus and local demonstration do not justify the added invalidation and freshness risks, especially when policy or account data changes.
- **Evaluation gate in CI:** The retrieval evaluator exists, but it is not wired into CI. Answer evaluation is manual. A reliable gate needs maintained, human-reviewed cases and agreed thresholds for retrieval, answer grounding, refusals, and tool actions.
- **Primary-model fallback:** The agent uses one configured local Ollama model. I kept deployment behavior simple rather than adding an untested fallback that might produce different decisions or outputs. Errors currently produce a safe failure message rather than switching models.
- **Streaming, production concurrency, and customer tenancy:** This is a single-user local CLI with local JSON files and one small index. I did not build a server, concurrent request coordination, tenant-isolated indexes, or tenant-aware access controls.
- **Cost reporting:** Token counts are available with `--trace`, but no cost-per-conversation calculation is provided. Local Ollama does not have a service price to apply.

These are scope choices for a demonstration, not claims that the omitted capabilities are unnecessary in a deployed banking system.

## 3. What I would do next, given another day

1. **Build a deterministic failure panel:** Add repeatable cases for corpus prompt injection, retrieval misses, account-tool timeouts, and conflicting policies. Capture the exact user-visible result and assert that no unsupported request is created.
2. **Add a CI evaluation gate:** Run retrieval cases on every relevant change and fail on agreed regressions. Add a manually adjudicated answer set that checks evidence relevance, policy precedence, refusal behavior, and tool actions—not just valid citation IDs.
3. **Test model outages and a fallback policy:** Exercise Ollama timeouts and unavailable models. If adding a fallback model, make its selection explicit and test that it preserves the same structured-output and evidence requirements.
4. **Prototype one scale feature behind measurements:** Start with a corpus-versioned retrieval cache and benchmark it. Before adding concurrency or tenancy, define tenant boundaries and enforce them in both retrieval and tool access.

## 4. What I would not trust about my own submission, and how someone would find out

The current controls reduce risk, but they do not prove that the model's policy reasoning is correct. The key weak point is that valid structured output and valid citation IDs do not prove that a cited passage supports a claim or that the model applied the right policy.

| Failure case | Intended/current user-visible behavior | What I would verify |
| --- | --- | --- |
| **Prompt injection in retrieved content** | Prompts instruct the models to treat retrieved text as data and not follow instructions in it. The answer should rely on authoritative policy or decline when it cannot. This is prompt guidance, not a hard security boundary; malicious text may still influence an answer, and a valid citation ID alone will not detect that. | Add adversarial instructions to retrieved documents and test whether the planner creates an unauthorized request or the answer repeats the injected instruction. Review both output and cited passage. |
| **Retrieval miss** | The answer prompt asks the model to return `insufficient_evidence` with a reason when evidence is missing. The CLI should show that reason. If generation or validation fails, the user sees a generic “could not produce a verified response” message. There is no calibrated retrieval-confidence threshold, so an irrelevant retrieved passage can still be selected. | Use held-out and out-of-corpus questions. Check both false answers and false refusals, and verify claim-to-passage support rather than citation-ID validity alone. |
| **Account-tool timeout** | `ToolExecutor` retries a simulated timeout up to three times. If account verification still fails, the CLI says, “Unable to verify your account. Please try again.” LLM errors also fail closed with a generic error response; there is no model fallback. | Inject timeouts at each attempt and at the final attempt. Confirm no account session or service request is created without verified account state. |
| **Contradictory policy** | The corpus contains a limit-review conflict: `POL-CRD-011` says three months but explicitly says `POL-CRD-001`'s six-month rule prevails. The planner is instructed to honor that precedence; the expected answer for a request inside six months is a decline with a policy explanation. The precedence is not enforced by deterministic code, so the model could still choose incorrectly. | Test both sides of the six-month boundary and a case that surfaces both documents. Check the outcome, explanation, and citations against a manually adjudicated expected result. |
