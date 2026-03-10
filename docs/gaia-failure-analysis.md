# GAIA Benchmark Failure Analysis — March 4, 2026 Runs

## Context

Four sequential GAIA benchmark runs on 2026-03-04 using `wait_and_run.sh`:
1. **L2 SOAR** (15 tasks): 11/15 correct (73.3%) — $25.76 total
2. **L2 Single** (15 tasks): 9/15 correct (60.0%) — $10.97 total
3. **L3 SOAR** (5 tasks): 0/5 correct (0%) — $1.47 total
4. **L3 Single** (5 tasks): 0/5 correct (0%) — $0.30 total

SOAR beat single-agent on L2 (+2 tasks), but both completely failed on L3. This analysis identifies root causes and proposes fixes ranked by impact.

---

## Scorecard

| Task ID | Question Summary | L2/L3 | SOAR | Single | Failure Category |
|---------|-----------------|-------|------|--------|-----------------|
| 04a04a9b | Nature 2020 statistical significance | L2 | 260 (wrong) | 41 (correct) | Over-interpretation |
| 2a649bb1 | EC numbers ELISA chemicals | L2 | wrong EC type | wrong spacing* | Semantic ambiguity |
| 624cbf11 | Ben & Jerry graveyard headstone | L2 | no answer | wrong | Blocked site + no Wayback |
| e4e91f1c | Greetham 2008 "cloak" fact-check | L2 | gave up | gave up | Paywalled source |
| 7619a514 | numpy regression label date | L2 | correct | 04/11 (wrong) | Single lacked code exec |
| f0f46385 | ASEAN furthest capitals | L2 | correct | wrong pair | Single lacked computation |
| 56137764 | OpenCV contributor = Chinese PM | L2 | correct | 30-iter limit | Single ran out of iterations |
| 8b3379c0 | Monterey Bay / NatGeo short | L2 | correct | 30-iter limit | Single ran out of iterations |
| 676e5e31 | USDA 1959 standards superseded % | L3 | 80 (wrong) | garbage | Sub-agents crashed + estimation |
| 00d579ea | Thinking Machine documentary | L3 | Herbert Simon (wrong) | garbage | Hallucination under tool failure |
| 384d0dd8 | PubChem compound CID | L3 | empty | 30-iter limit | Router misroute + silent crash |
| de9887f5 | Harlequin shrimp percentage | L3 | 486 (wrong) | garbage | Hallucinated measurements |
| 983bba7c | Hafnia alvei animal mention | L3 | gave up | garbage | web_search broken, no fallback |

*Task 2a649bb1 single-agent: predicted `3.1.3.1;1.11.1.7` vs expected `3.1.3.1; 1.11.1.7` — correct answer, wrong spacing.

---

## Systemic Issues (ranked by impact)

### 1. CRITICAL: All Haiku sub-agents silently crashed (L3 runs)

**Evidence:** Every L3 SOAR run spawned Haiku sub-agents that immediately showed `tasks_failed:1, budget_spent:0.0, health:DEGRADED` — zero LLM calls made. This happened across all 5 L3 tasks (15+ sub-agents total).

**Root cause:** `_call_with_retry` in `soar/llm/provider.py:127-149` only catches `RateLimitError`, `ServiceUnavailableError`, and `Timeout`. Any other LiteLLM error (e.g., `BadRequestError`, `ContentPolicyViolationError`, model deprecation) propagates as an unhandled exception. In `_run_agent` (`soar/core/runner.py:392-396`), the bare `except Exception` handler silently records `task_outcome(False, 0)` and returns — no trace entry, no error propagation.

**Impact:** SOAR's entire multi-agent strategy was neutralized for L3. All research fell on the root agent alone.

**Fix — Phase 1:**
```
File: soar/llm/provider.py, _call_with_retry (~line 134)
- Add litellm.BadRequestError to the retry/escalation catches
- Log the actual exception before re-raising
- Wrap uncaught LiteLLM errors as TransientError so _run_agent retries

File: soar/core/runner.py, _run_agent (~line 392)
- In the except Exception handler, emit a tracer.error() event with the full exception
- Consider retrying with a different model tier (get_cheaper_model or get_more_expensive_model)
```

### 2. CRITICAL: Tavily HTTP 432 broke web_search with no search fallback

**Evidence:** L3 runs 2/4/5: Tavily returned HTTP 432 on all web_search calls. After 3 failures, web_search was marked `TOOL BROKEN`. Agents with broken web_search did not fall back to `web_fetch` with constructed URLs.

**Root cause:** `search.py` only has Tavily/Serper/Brave providers, tried in order based on which API key is configured. If Tavily returns 432 (not rate-limit, not timeout), `httpx.HTTPStatusError` propagates as a tool error. There's no automatic fallback to Serper/Brave when Tavily fails. The `_check_tool_failure` in runner.py marks the tool broken after 3 failures, but doesn't suggest `web_fetch` as an alternative.

**Impact:** 3/5 L3 tasks could not do any web research.

**Fix — Phase 1:**
```
File: soar/tools/bootstrap/search.py
- Try all configured providers before returning error (not just the first one)
- If Tavily fails with non-retryable status, try Serper, then Brave
- Add a fallback message in the error: "web_search unavailable; use web_fetch with specific URLs"

File: soar/core/runner.py, _build_system_prompt
- When a tool is in _broken_tools, inject guidance into the system prompt:
  "web_search is unavailable. Use web_fetch with directly-constructed URLs
   (Wikipedia, Google Scholar, etc.) to find information."
```

### 3. HIGH: Answer extraction captures garbage when no ANSWER: marker

**Evidence:** 8 predictions across runs were sentence fragments from refusals:
- `"your question, I would need to:"`
- `"in the format \"First name Last name\"."`
- `"this specific question. The question requires:"`

**Root cause:** `extract_answer` in `run.py:96-120` falls back to the last non-empty line when no `ANSWER:` pattern matches. For refusal/incomplete outputs, this grabs trailing fragments.

**Fix — Phase 1:**
```
File: experiments/gaia/run.py, extract_answer (~line 118)
- After regex patterns fail, check if last line looks like an actual answer:
  - Reject lines ending with ":" (trailing colons indicate incomplete thought)
  - Reject lines starting with common refusal prefixes ("I ", "to ", "your ", "this ")
  - Reject lines > 100 chars (likely explanation, not answer)
- If all lines rejected, return "" (explicit no-answer is better than garbage)
```

### 4. HIGH: Router misclassifies complex tasks as SIMPLE_EXTRACTION

**Evidence:** Task 384d0dd8 (PubChem CID, L3) contains "what is" which matches `SIMPLE_EXTRACTION` keywords ("get the") -> `execution` tier -> Haiku as root at depth=0. This overrides the depth=0 -> strategic fallback. Haiku crashed immediately.

**Root cause:** `classify_task_type` in `router.py:106-131` uses substring matching with no complexity weighting. "What is the PubChem CID of the heaviest..." triggers "get the" -> SIMPLE_EXTRACTION, even though the full question is a multi-hop L3 research task.

**Fix — Phase 1:**
```
File: soar/core/runner.py, run() (~line 120)
- For the ROOT agent (depth=0), always use the strategic tier regardless of
  keyword classification. The root must be the most capable model to orchestrate.
  Replace: root_model = self.router.route(self.goal, depth=0)
  With:    root_model = self.router.get_model("strategic")

  The router still applies to child agents spawned by the root.
```

### 5. HIGH: No Wayback Machine fallback for blocked sites

**Evidence:** Task 624cbf11 (Ben & Jerry graveyard) — benjerry.com returned 403 on every attempt. The question explicitly says "as of end of 2022" pointing to a historical snapshot. Neither agent tried web.archive.org. Same pattern for paywalled academic papers.

**Root cause:** No system-prompt guidance or tool support for Wayback Machine. Agents don't know to try `web.archive.org/web/2022*/benjerry.com/...` when direct access fails.

**Fix — Phase 2:**
```
File: soar/core/runner.py, _build_system_prompt
- Add to system prompt: "If web_fetch returns 403/paywall, try the Wayback Machine:
  web_fetch('https://web.archive.org/web/2022/https://original-url.com')"

File: soar/tools/bootstrap/web_fetch.py
- After HTTP 403, automatically suggest Wayback Machine URL in the error response:
  {"error": "HTTP 403", "suggestion": "Try Wayback Machine: https://web.archive.org/web/*/URL"}
```

### 6. MEDIUM: normalize_answer doesn't handle delimiter spacing

**Evidence:** Task 2a649bb1 single-agent predicted `3.1.3.1;1.11.1.7` vs expected `3.1.3.1; 1.11.1.7`. Correct substance, marked wrong due to missing space after semicolon.

**Fix — Phase 1:**
```
File: experiments/gaia/run.py, normalize_answer (~line 75)
- Add: s = re.sub(r"\s*;\s*", "; ", s)   # normalize semicolon spacing
- Add: s = re.sub(r"\s*,\s*", ", ", s)   # normalize comma spacing
```

### 7. MEDIUM: Premature parallel spawning wastes budget

**Evidence:**
- Task 2a649bb1: chemical_analyst spawned before testing method known — $0.80 wasted on PCR research
- Task 624cbf11: photo_analyzer spawned before oldest flavor identified — duplicated work
- Task de9887f5: researcher sub-agents spawned but all crashed — wasted spawn overhead

**Root cause:** Root agents spawn children with speculative goals ("once the method is identified, find...") but children start immediately.

**Fix — Phase 2:**
```
File: soar/core/runner.py, _build_system_prompt
- Add guidance: "IMPORTANT: Only spawn sub-agents after you have confirmed the key
  information their task depends on. Do NOT spawn speculative agents with goals like
  'once X is found, do Y' — first find X yourself, then spawn with concrete goals."
```

### 8. MEDIUM: Agents hallucinate rather than admitting uncertainty

**Evidence:**
- Task 00d579ea: Root fabricated "Herbert Simon" using code_execute to print hardcoded claims
- Task de9887f5: Root guessed "typical" shrimp/sea star sizes instead of finding actual paper data
- Task 676e5e31: Root estimated "80%" instead of systematically checking

**Fix — Phase 2:**
```
File: soar/core/runner.py, _build_system_prompt
- Add: "NEVER fabricate or estimate answers. If you cannot find the specific data
  needed, say so clearly on the ANSWER: line. A wrong answer is worse than no answer.
  Do NOT use code_execute to print hardcoded guesses — only use it for actual computation."
```

### 9. LOW: Critic defaults to "basic pass" (0.60) when LLM judge unavailable

**Evidence:** `soar/capability/critics.py:213-215` — when the LLM judge call fails, it returns `CriticResult(passed=True, score=0.6, feedback="LLM judge unavailable; basic pass.")`. This let hallucinated answers through in L3.

**Fix — Phase 3:**
```
File: soar/capability/critics.py (~line 213)
- When LLM judge is unavailable, return passed=False, score=0.4 instead
- Or: retry the critic call with a cheaper model before giving up
```

### 10. LOW: Single-agent 30-iteration limit too low for multi-step tasks

**Evidence:** Tasks 56137764 and 8b3379c0 hit the 30-iteration cap. SOAR solved both because sub-agents each get their own 30-iteration budget.

**Fix — Phase 3:**
```
File: soar/llm/tool_loop.py, MAX_ITERATIONS
- Increase to 50 for single-agent mode, or make it configurable
- In run.py _run_single_agent, pass max_iterations=50
```

### 11. LOW: SOAR over-interprets simple questions

**Evidence:** Task 04a04a9b — expected 4% of 1002 = 41, but SOAR's statistician child applied Bayesian calibration (Sellke et al.) to get 26% = 260. Single-agent applied the obvious interpretation correctly.

**Fix — Phase 3:**
```
File: soar/core/runner.py, _build_system_prompt
- Add: "Prefer the simplest interpretation of a question. If a straightforward
  calculation gives an answer, do NOT apply advanced academic frameworks unless
  the question explicitly calls for them."
```

---

## Summary of What SOAR Does Better Than Single-Agent

| Mechanism | Tasks Won | Why |
|-----------|-----------|-----|
| Code execution via sub-agents (GitHub API, Haversine) | 7619a514, f0f46385 | Precise computation vs. estimation |
| Task decomposition breaks iteration ceiling | 56137764, 8b3379c0 | Each sub-agent gets 30 iterations |
| Fresh context per sub-agent | 56137764 | Avoids context exhaustion on large pages |
| Parallel research branches | 8b3379c0 | Multiple sub-problems explored simultaneously |

## What Single-Agent Does Better

| Task | Single Won | Why |
|------|-----------|-----|
| 04a04a9b (Nature stats) | Single: 41, SOAR: 260 | SOAR over-engineered with Bayesian framework; single applied the obvious 4% interpretation |

---

## Implementation Phases

### Phase 1 — Critical infrastructure fixes (do first)
1. Search provider fallback chain (`search.py`)
2. Root always uses strategic tier (`runner.py:120`)
3. Catch more LiteLLM errors in retry (`provider.py`, `runner.py`)
4. Trace sub-agent crash reasons (`runner.py:392`)
5. Answer extraction hardening (`run.py:96-120`)
6. Normalize delimiter spacing (`run.py:75-86`)

### Phase 2 — Prompt & guidance improvements
7. Wayback Machine guidance (`runner.py` system prompt, `web_fetch.py`)
8. Anti-speculative-spawn prompt (`runner.py` system prompt)
9. Anti-hallucination prompt (`runner.py` system prompt)

### Phase 3 — Polish
10. Critic fail-safe on judge unavailable (`critics.py`)
11. Increase single-agent iteration cap (`tool_loop.py`, `run.py`)
12. Anti-over-interpretation prompt (`runner.py` system prompt)

## Verification

After implementing fixes, re-run:
```bash
python -m experiments.gaia.run --level 2 --limit 15 --mode soar --model-config sonnet_root --budget 2.0 --text-only
python -m experiments.gaia.run --level 3 --limit 5 --mode soar --model-config sonnet_root --budget 3.0 --text-only
```

Expected improvements:
- L2 SOAR: 11->12+ (delimiter fix + better answer extraction)
- L3 SOAR: 0->2+ (search fallback + root strategic routing + sub-agent crash fix)
- L3 tasks requiring Wayback Machine or paywalled sources will still be hard without PDF/image tools
