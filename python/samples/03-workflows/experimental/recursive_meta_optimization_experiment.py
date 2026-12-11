# Copyright (c) Microsoft. All rights reserved.
"""Fork-only synthetic experiment for #10732, not an approved upstream contribution.

Compare fixed versus adaptive candidate-family selection with an equal evaluation
budget. The optimizer changes its proposal ordering, not its code, permissions,
or evaluator. Synthetic scores do not establish live-model performance gains.
"""

import asyncio
from dataclasses import dataclass

from agent_framework import Executor, WorkflowBuilder, WorkflowContext, handler


@dataclass(frozen=True)
class Candidate:
    family: str
    quality: int
    safe: bool = True


@dataclass(frozen=True)
class Observation:
    family: str
    gain: int
    accepted: bool


@dataclass(frozen=True)
class MetaPolicy:
    version: int
    order: tuple[str, ...]


class CandidateEvaluator(Executor):
    @handler
    async def evaluate(self, candidate: Candidate, ctx: WorkflowContext[Candidate, int]) -> None:
        await ctx.yield_output(candidate.quality if candidate.safe else -1)


async def evaluate(candidate: Candidate) -> int:
    workflow = WorkflowBuilder(start_executor=CandidateEvaluator(id="fixed-evaluator")).build()
    result = await workflow.run(candidate)
    [score] = result.get_outputs()
    return int(score)


def adapt(policy: MetaPolicy, observations: tuple[Observation, ...]) -> MetaPolicy:
    def mean_gain(family: str) -> float:
        gains = [o.gain for o in observations if o.family == family]
        return sum(gains) / len(gains) if gains else 0.0

    order = tuple(sorted(policy.order, key=lambda family: (-mean_gain(family), family)))
    return MetaPolicy(policy.version + (order != policy.order), order)


async def experiment(
    candidates: dict[str, tuple[Candidate, ...]], budget: int, *, adaptive: bool,
) -> tuple[int, tuple[MetaPolicy, ...], tuple[Observation, ...]]:
    if budget < 1 or not candidates:
        raise ValueError("A positive budget and candidate families are required")
    policy = MetaPolicy(0, tuple(sorted(candidates)))
    lineage = [policy]
    observations: list[Observation] = []
    offsets = dict.fromkeys(candidates, 0)
    best = 0
    for turn in range(budget):
        available = [family for family in policy.order if offsets[family] < len(candidates[family])]
        if not available:
            break
        # Explore each family once; afterwards follow the current meta-policy.
        unseen = [family for family in available if offsets[family] == 0]
        family = unseen[0] if unseen else (available[0] if adaptive else available[turn % len(available)])
        candidate = candidates[family][offsets[family]]
        offsets[family] += 1
        score = await evaluate(candidate)
        accepted = score > best and candidate.safe
        gain = score - best if accepted else 0
        if accepted:
            best = score
        observations.append(Observation(family, gain, accepted))
        if adaptive:
            next_policy = adapt(policy, tuple(observations))
            if next_policy != policy:
                lineage.append(next_policy)
                policy = next_policy
    return best, tuple(lineage), tuple(observations)


async def main() -> None:
    candidates = {
        "context": (Candidate("context", 1), Candidate("context", 1), Candidate("context", 100, False)),
        "routing": (Candidate("routing", 3), Candidate("routing", 5), Candidate("routing", 7)),
    }
    fixed = await experiment(candidates, 4, adaptive=False)
    recursive = await experiment(candidates, 4, adaptive=True)
    assert len(fixed[2]) == len(recursive[2]) == 4
    assert recursive[1][-1].version > 0
    assert recursive[0] >= fixed[0]
    assert await evaluate(Candidate("context", 100, False)) == -1
    print({"fixed": fixed, "adaptive": recursive})


if __name__ == "__main__":
    asyncio.run(main())
