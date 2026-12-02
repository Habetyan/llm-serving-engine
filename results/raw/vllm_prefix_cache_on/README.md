Runs set aside: vLLM here had prefix caching on (its default) while the engine had it off. The load levels reuse the
first requests of the trace, so vLLM skipped prefill for prompts it had already seen at the previous level. Kept to
measure how much that changed the numbers; the comparison in REPORT.md uses the h2h_* runs with caching off on both.
The h2h_graphs* files here are valid engine runs from the stopped first attempt.
