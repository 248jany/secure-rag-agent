"""Multi-agent automation workflow.

    Planner -> Researcher (secure RAG) -> Writer -> Security Reviewer
                                                        |
                                              human approval gate
                                              for side-effect tools

Each agent has a narrow job and narrow permissions. The orchestrator keeps
an audit log of every step, which is what makes the workflow debuggable --
and what UAE government / banking reviewers expect to see.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .guardrails import check_input, check_output, check_tool_call
from .rag import SecureRAGAgent


@dataclass
class Step:
    agent: str
    action: str
    detail: str


@dataclass
class WorkflowResult:
    output: str
    blocked: bool = False
    audit_log: list[Step] = field(default_factory=list)

    def render(self) -> str:
        lines = ["=== Audit log ==="]
        lines += [f"[{s.agent}] {s.action}: {s.detail}" for s in self.audit_log]
        lines += ["", "=== Output ===", self.output]
        return "\n".join(lines)


class PlannerAgent:
    """Breaks a goal into a small, explicit plan. No tool access."""

    def plan(self, goal: str) -> list[str]:
        return [
            f"Research trusted documents for: {goal}",
            "Draft a concise summary with citations",
            "Security-review the draft before delivery",
        ]


class ResearcherAgent:
    """Only tool allowed: search_documents, via the secure RAG agent."""

    def __init__(self, rag: SecureRAGAgent):
        self.rag = rag

    def research(self, goal: str):
        gate = check_tool_call("search_documents")
        assert gate.allowed
        return self.rag.ask(goal)


class WriterAgent:
    """Turns cited research into a draft. No external tools."""

    def write(self, goal: str, research_text: str) -> str:
        return (
            f"Summary for: {goal}\n\n"
            f"{research_text}\n\n"
            "Next step: review the cited sources before acting on this summary."
        )


class SecurityReviewerAgent:
    """Final check: PII, citations, and approval for side-effect tools."""

    def review(self, draft: str) -> tuple[bool, str, list[str]]:
        out = check_output(draft, require_citation=True)
        return out.allowed, out.cleaned_text, out.reasons


class MultiAgentWorkflow:
    def __init__(self, rag: SecureRAGAgent):
        self.planner = PlannerAgent()
        self.researcher = ResearcherAgent(rag)
        self.writer = WriterAgent()
        self.reviewer = SecurityReviewerAgent()

    def run(self, goal: str, *, requested_tool: str | None = None,
            human_approved: bool = False) -> WorkflowResult:
        log: list[Step] = []

        gate = check_input(goal)
        if not gate.allowed:
            log.append(Step("Guardrails", "blocked goal", "; ".join(gate.reasons)))
            return WorkflowResult("Goal blocked by input guardrails.",
                                  blocked=True, audit_log=log)

        plan = self.planner.plan(gate.cleaned_text)
        log.append(Step("Planner", "created plan", " -> ".join(plan)))

        research = self.researcher.research(gate.cleaned_text)
        log.append(Step("Researcher", "searched documents",
                        f"sources={research.sources or []} blocked={research.blocked}"))
        if research.blocked:
            return WorkflowResult(research.text, blocked=True, audit_log=log)

        draft = self.writer.write(gate.cleaned_text, research.text)
        log.append(Step("Writer", "drafted summary", f"{len(draft)} chars"))

        ok, cleaned, notes = self.reviewer.review(draft)
        log.append(Step("SecurityReviewer", "reviewed draft",
                        "; ".join(notes) or "no issues"))
        if not ok:
            return WorkflowResult("Draft failed security review.",
                                  blocked=True, audit_log=log)

        if requested_tool:
            tool_gate = check_tool_call(requested_tool, human_approved=human_approved)
            log.append(Step("Guardrails", f"tool check: {requested_tool}",
                            "; ".join(tool_gate.reasons) or "allowed"))
            if not tool_gate.allowed:
                cleaned += (f"\n\nNote: '{requested_tool}' was NOT run. "
                            "It needs explicit human approval first.")

        return WorkflowResult(cleaned, audit_log=log)
