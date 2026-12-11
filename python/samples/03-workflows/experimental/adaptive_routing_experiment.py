# Copyright (c) Microsoft. All rights reserved.
"""Fork-only research prototype for #10727; not an approved upstream contribution.

Run directly with the Agent Framework Python environment. The synthetic router
demonstrates evaluation and versioned policy promotion, not production learning.
No external tools, credentials, or live model calls are used.
"""

import asyncio
from dataclasses import dataclass

from agent_framework import Executor, WorkflowBuilder, WorkflowContext, handler


@dataclass(frozen=True)
class RoutingPolicy:
    version: int
    routes: tuple[tuple[str, str], ...]

    def select(self, category: str) -> str:
        return dict(self.routes).get(category, "general")


@dataclass(frozen=True)
class Task:
    category: str
    expected: str


@dataclass(frozen=True)
class Evaluation:
    correct: int
    total: int


class Router(Executor):
    def __init__(self, policy: RoutingPolicy) -> None:
        super().__init__(id="router")
        self.policy = policy

    @handler
    async def route(self, category: str, ctx: WorkflowContext[str, str]) -> None:
        await ctx.yield_output(self.policy.select(category))


async def evaluate(policy: RoutingPolicy, tasks: tuple[Task, ...]) -> Evaluation:
    if not tasks:
        raise ValueError("Evaluation tasks must not be empty")
    correct = 0
    for task in tasks:
        workflow = WorkflowBuilder(start_executor=Router(policy)).build()
        result = await workflow.run(task.category)
        correct += result.get_outputs() == [task.expected]
    return Evaluation(correct, len(tasks))


def learn_candidate(active: RoutingPolicy, experience: tuple[Task, ...]) -> RoutingPolicy:
    counts: dict[str, dict[str, int]] = {}
    for task in experience:
        if task.expected not in {"general", "research", "verify"}:
            raise ValueError("Route not in authorized catalog")
        options = counts.setdefault(task.category, {})
        options[task.expected] = options.get(task.expected, 0) + 1
    routes = dict(active.routes)
    for category, options in sorted(counts.items()):
        routes[category] = max(sorted(options), key=options.__getitem__)
    return RoutingPolicy(active.version + 1, tuple(sorted(routes.items())))


def promote(
    active: RoutingPolicy, candidate: RoutingPolicy, baseline: Evaluation,
    score: Evaluation, *, approved: bool,
) -> RoutingPolicy:
    if (
        approved
        and candidate.version == active.version + 1
        and score.total == baseline.total > 0
        and score.correct > baseline.correct
        and all(route in {"general", "research", "verify"} for _, route in candidate.routes)
    ):
        return candidate
    return active


async def main() -> None:
    active = RoutingPolicy(0, ())
    training = (Task("facts", "research"), Task("audit", "verify"))
    validation = (Task("audit", "verify"), Task("facts", "research"), Task("chat", "general"))
    candidate = learn_candidate(active, training)
    baseline = await evaluate(active, validation)
    score = await evaluate(candidate, validation)
    assert promote(active, candidate, baseline, score, approved=False) == active
    assert promote(active, candidate, baseline, score, approved=True) == candidate
    assert promote(candidate, active, score, baseline, approved=True) == candidate
    print({"baseline": baseline, "candidate": score, "approved_version": candidate.version})


if __name__ == "__main__":
    asyncio.run(main())
