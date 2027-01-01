"""ops/tools/tournament/code_review --side --round: a cascade round's stage commit review is resolved with every held
review of the same miner and commit."""

import argparse
import sys

import pytest

from ops.tools.tournament import code_review


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Connection:
    """Records the statements; fetchrow/fetchval/fetch/execute answer from fixed values."""

    def __init__(self, commit="b" * 40, stages_done=("code",), entry="UPDATE 0"):
        self.commit, self.stages_done, self.entry = commit, stages_done, entry
        self.statements = []

    def transaction(self):
        return _Transaction()

    async def fetchrow(self, query, *args):
        self.statements.append(("fetchrow", args))
        return {"code_review_commit": self.commit} if self.commit else None

    async def fetchval(self, query, *args):
        self.statements.append(("fetchval", args))
        return self.commit

    async def fetch(self, query, *args):
        self.statements.append(("fetch", args))
        return [{"stage": stage} for stage in self.stages_done]

    async def execute(self, query, *args):
        self.statements.append(("execute", args))
        return self.entry if "side_submissions" in query else "UPDATE 1"


def test_the_round_names_the_stage():
    parser = argparse.ArgumentParser()
    assert [code_review.side_stage_of_round(parser, n) for n in (1, 2, 4)] == ["if", "maths", "code"]
    with pytest.raises(SystemExit):
        code_review.side_stage_of_round(parser, 3)  # the cascade has no round 3


async def test_skip_for_a_round_resolves_every_review_of_that_commit():
    connection = _Connection(stages_done=("code", "maths"))
    message = await code_review.resolve_side(connection, "t1", "hk", "skip", "maths")
    kinds = [kind for kind, _ in connection.statements]
    assert kinds == ["fetchrow", "execute", "fetch", "execute"]
    assert connection.statements[0][1][:3] == ("t1", "hk", "maths")
    assert connection.statements[2][1][2] == "b" * 40  # the other stages of the same commit
    assert connection.statements[3][1][-1] is True  # from a stage: the entry's copy check hold is kept
    assert "rejected" in message and "the code stage" in message and "the maths stage" in message


async def test_agree_on_the_entry_resolves_the_stages_of_its_commit():
    connection = _Connection(stages_done=("if",), entry="UPDATE 1")
    message = await code_review.resolve_side(connection, "t1", "hk", "agree", None)
    assert [kind for kind, _ in connection.statements] == ["fetchval", "fetch", "execute"]
    assert "accepted" in message and "the entry" in message and "the if stage" in message


async def test_nothing_held_exits():
    with pytest.raises(SystemExit):
        await code_review.resolve_side(_Connection(commit=None), "t1", "hk", "agree", "if")


async def test_round_needs_side(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["code_review", "--round", "2", "show", "t1"])
    with pytest.raises(SystemExit):
        await code_review.main()
