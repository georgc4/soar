"""Critic layer: evaluates agent output and triggers capability discovery.

The key innovation: critic failures don't just cause retries — they can
identify capability gaps that trigger the capability engine to synthesize
new tools.
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

from soar.llm.provider import LLMProvider
from soar.models import CriticResult, TaskType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Critic implementations
# ---------------------------------------------------------------------------


async def critique_code(output: str, goal: str, provider: LLMProvider | None = None, model: str = "") -> CriticResult:
    """Evaluate code output: syntax, basic structure."""
    issues = []
    score = 1.0

    # Check if output contains code
    code = _extract_code(output)
    if not code:
        return CriticResult(
            passed=False, score=0.2, feedback="Output doesn't contain identifiable code.",
            critic_type="code",
        )

    # Syntax check
    try:
        ast.parse(code)
    except SyntaxError as e:
        issues.append(f"SyntaxError at line {e.lineno}: {e.msg}")
        score -= 0.4

    # Check for obvious problems
    if len(code.strip().split("\n")) < 3:
        issues.append("Code is suspiciously short (< 3 lines).")
        score -= 0.2

    if "TODO" in code or "FIXME" in code or "pass  #" in code:
        issues.append("Code contains placeholder stubs (TODO/FIXME/pass).")
        score -= 0.2

    if issues:
        return CriticResult(
            passed=False, score=max(0, score),
            feedback="; ".join(issues), critic_type="code",
        )

    return CriticResult(passed=True, score=score, feedback="Code passes basic checks.", critic_type="code")


async def critique_prose(output: str, goal: str, provider: LLMProvider | None = None, model: str = "") -> CriticResult:
    """Evaluate prose output using LLM-as-judge if provider available."""
    if not output.strip():
        return CriticResult(passed=False, score=0.0, feedback="Empty output.", critic_type="prose")

    # Basic checks without LLM
    word_count = len(output.split())
    if word_count < 20:
        return CriticResult(
            passed=False, score=0.2,
            feedback=f"Output too short ({word_count} words).",
            critic_type="prose",
        )

    # AI-detection heuristics (cheap, no LLM needed)
    ai_score = _ai_detection_heuristics(output)
    if ai_score > 0.7:
        return CriticResult(
            passed=False, score=1.0 - ai_score,
            feedback="Output reads as AI-generated (high detection score).",
            capability_gap="text_humanizer",
            critic_type="prose",
        )

    # If we have a provider, use LLM-as-judge for quality
    if provider and model:
        return await _llm_judge_prose(output, goal, provider, model)

    return CriticResult(passed=True, score=0.8, feedback="Prose passes basic checks.", critic_type="prose")


async def critique_research(output: str, goal: str, provider: LLMProvider | None = None, model: str = "") -> CriticResult:
    """Evaluate research output: citations, claims."""
    if not output.strip():
        return CriticResult(passed=False, score=0.0, feedback="Empty output.", critic_type="research")

    issues = []
    score = 1.0

    # Check for citations/references
    has_citations = bool(re.search(r'\[\d+\]|\(\w+,?\s*\d{4}\)|http[s]?://', output))
    if not has_citations:
        issues.append("No citations or references found. Research output should cite sources.")
        score -= 0.3

    # Check for hedging (good in research)
    hedging_words = ["suggests", "indicates", "may", "could", "appears", "according to"]
    has_hedging = any(w in output.lower() for w in hedging_words)

    # Check for unsupported absolutes (bad in research)
    absolute_words = ["always", "never", "proves", "definitely", "certainly"]
    has_absolutes = any(w in output.lower() for w in absolute_words)
    if has_absolutes and not has_hedging:
        issues.append("Contains absolute claims without hedging language.")
        score -= 0.15

    word_count = len(output.split())
    if word_count < 50:
        issues.append(f"Research output is very brief ({word_count} words).")
        score -= 0.1

    if issues:
        return CriticResult(
            passed=score >= 0.6, score=max(0, score),
            feedback="; ".join(issues), critic_type="research",
        )

    return CriticResult(passed=True, score=score, feedback="Research passes checks.", critic_type="research")


async def critique_general(output: str, goal: str, provider: LLMProvider | None = None, model: str = "") -> CriticResult:
    """General quality critic using LLM-as-judge."""
    if not output.strip():
        return CriticResult(passed=False, score=0.0, feedback="Empty output.", critic_type="general")

    if len(output.split()) < 10:
        return CriticResult(
            passed=False, score=0.2,
            feedback="Output too short to be useful.",
            critic_type="general",
        )

    # Use LLM-as-judge if available
    if provider and model:
        return await _llm_judge_general(output, goal, provider, model)

    # Without LLM, do basic pass
    return CriticResult(passed=True, score=0.7, feedback="Basic checks passed (no LLM judge available).", critic_type="general")


# ---------------------------------------------------------------------------
# Critic dispatch
# ---------------------------------------------------------------------------

# Map task types to critic functions
_CRITIC_MAP = {
    TaskType.CODE_GENERATION: critique_code,
    TaskType.PROSE_WRITING: critique_prose,
    TaskType.RESEARCH: critique_research,
    TaskType.SYNTHESIS: critique_research,  # synthesis is research-like
}


async def evaluate(
    output: str,
    goal: str,
    task_type: TaskType | None = None,
    provider: LLMProvider | None = None,
    model: str = "",
) -> CriticResult:
    """Evaluate an agent's output using the appropriate critic.

    Returns CriticResult with passed/failed, score, feedback, and
    optionally a capability_gap that should trigger the capability engine.
    """
    critic_fn = _CRITIC_MAP.get(task_type, critique_general) if task_type else critique_general
    return await critic_fn(output, goal, provider, model)


# ---------------------------------------------------------------------------
# LLM-as-judge helpers
# ---------------------------------------------------------------------------


async def _llm_judge_prose(output: str, goal: str, provider: LLMProvider, model: str) -> CriticResult:
    """Use an LLM to judge prose quality."""
    system = (
        "You are a writing quality critic. Evaluate the given text against the stated goal. "
        "Rate quality 0.0-1.0. Focus on: does the text address the goal? Is it well-reasoned? "
        "The agent HAS web search and code execution tools. Do NOT penalize for:\n"
        "- Which specific sources were used\n"
        "- Lack of citations or URLs\n"
        "- Not following a specific research methodology\n"
        "DO evaluate: content accuracy, reasoning quality, clarity, completeness.\n"
        "Set passed=true if the output addresses the goal with reasonable quality (score >= 0.6). "
        "Respond with JSON: {\"score\": float, \"passed\": bool, \"feedback\": str, \"capability_gap\": str|null}\n"
        "capability_gap must be a short snake_case tool name (e.g. 'pdf_reader', 'web_scraper') or null. "
        "Do NOT put feedback or descriptions in capability_gap."
    )
    user = f"Goal: {goal}\n\nText to evaluate:\n{output[:3000]}"

    try:
        result = await provider.complete_json(model, system, user)
        return CriticResult(
            passed=result.get("passed", False),
            score=result.get("score", 0.5),
            feedback=result.get("feedback", ""),
            capability_gap=result.get("capability_gap"),
            critic_type="prose",
        )
    except Exception as e:
        logger.warning("LLM judge failed: %s", e)
        return CriticResult(passed=True, score=0.6, feedback="LLM judge unavailable; basic pass.", critic_type="prose")


async def _llm_judge_general(output: str, goal: str, provider: LLMProvider, model: str) -> CriticResult:
    """Use an LLM to judge general output quality."""
    system = (
        "You are an output quality critic. Your PRIMARY job is to check whether the answer "
        "ACTUALLY ANSWERS the specific question that was asked.\n\n"
        "CRITICAL CHECKS (in order of importance):\n"
        "1. ANSWER-QUESTION ALIGNMENT: Does the final answer directly answer what was asked?\n"
        "   - If the question asks for a word from Source B, the answer must be the word AS IT APPEARS in Source B.\n"
        "   - If the question asks 'how many', the answer must be a number.\n"
        "   - If the answer transforms, paraphrases, or gives a different form than what was asked for, FAIL it.\n"
        "2. REASONING QUALITY: Is the reasoning logical and well-supported?\n"
        "3. COMPLETENESS: Does it address all parts of the question?\n\n"
        "Rate quality 0.0-1.0. "
        "The agent HAS web search and code execution tools. Do NOT penalize for:\n"
        "- Which specific sources were used\n"
        "- Lack of citations or URLs\n"
        "Set passed=true only if the answer directly and correctly answers the question (score >= 0.6). "
        "Respond with JSON: {\"score\": float, \"passed\": bool, \"feedback\": str, \"capability_gap\": str|null}\n"
        "capability_gap must be a short snake_case tool name (e.g. 'pdf_reader', 'web_scraper') or null. "
        "Do NOT put feedback or descriptions in capability_gap."
    )
    user = f"Goal: {goal}\n\nOutput to evaluate:\n{output[:3000]}"

    try:
        result = await provider.complete_json(model, system, user)
        return CriticResult(
            passed=result.get("passed", False),
            score=result.get("score", 0.5),
            feedback=result.get("feedback", ""),
            capability_gap=result.get("capability_gap"),
            critic_type="general",
        )
    except Exception as e:
        logger.warning("LLM judge failed: %s", e)
        return CriticResult(passed=True, score=0.6, feedback="LLM judge unavailable; basic pass.", critic_type="general")


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------


def _ai_detection_heuristics(text: str) -> float:
    """Cheap AI-detection heuristics. Returns 0.0-1.0 (higher = more AI-like)."""
    signals = 0
    total_checks = 7

    # Overuse of em dashes
    if text.count("—") > 3:
        signals += 1

    # "In conclusion" / "In summary" / "It's worth noting"
    filler_phrases = [
        "in conclusion", "in summary", "it's worth noting", "it is worth noting",
        "it's important to note", "delve", "tapestry", "landscape", "multifaceted",
        "holistic", "synergy", "paradigm", "leverage", "foster",
    ]
    filler_count = sum(1 for p in filler_phrases if p in text.lower())
    if filler_count >= 2:
        signals += 1
    if filler_count >= 4:
        signals += 1

    # Excessive bullet points
    bullet_lines = sum(1 for line in text.split("\n") if line.strip().startswith(("- ", "* ", "• ")))
    if bullet_lines > 10:
        signals += 1

    # Rule of three pattern: "X, Y, and Z" appearing multiple times
    rule_of_three = len(re.findall(r'\w+, \w+, and \w+', text))
    if rule_of_three >= 3:
        signals += 1

    # Overly uniform paragraph lengths
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) >= 4:
        lengths = [len(p.split()) for p in paragraphs]
        avg = sum(lengths) / len(lengths)
        variance = sum((l - avg) ** 2 for l in lengths) / len(lengths)
        if avg > 0 and (variance / (avg ** 2)) < 0.05:  # very uniform
            signals += 1

    # Starts with "I'd be happy to" or similar
    opener = text[:100].lower()
    if any(p in opener for p in ["i'd be happy to", "certainly!", "absolutely!", "great question"]):
        signals += 1

    return signals / total_checks


def _extract_code(text: str) -> str | None:
    """Extract code block from text, or return text if it looks like code."""
    # Try fenced code block
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # If the whole thing looks like code
    lines = text.strip().split("\n")
    code_indicators = sum(
        1 for l in lines[:20]
        if l.strip().startswith(("import ", "from ", "def ", "class ", "if ", "for ", "return ", "#"))
    )
    if code_indicators >= 3:
        return text

    return None
