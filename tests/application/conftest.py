import pytest

from app.application.use_cases.caller import Caller
from app.application.use_cases.build_context import BuildContext
from app.application.use_cases.forget import ForgetData
from app.application.use_cases.ingest_turns import IngestTurns
from app.application.use_cases.refresh_digest import RefreshDigest
from app.application.use_cases.topics import TopicService
from app.domain.services import ContextPacker, QueryExpander, Ranker
from tests.application import fakes as f


class Env:
    def __init__(self, embedder_down=False):
        self.clock = f.FakeClock()
        self.cache = f.FakeCache()
        self.topics_repo = f.FakeTopics(self.clock)
        self.turns = f.FakeTurns(self.clock, self.topics_repo)
        self.memory = f.FakeMemory()
        self.digests = f.FakeDigests(self.clock)
        self.jobs = f.FakeJobs(self.clock)
        self.log = f.FakeLog()
        self.purger = f.FakePurger()
        self.embedder = f.FakeEmbedder(embedder_down)
        self.topics = TopicService(self.topics_repo, self.jobs, self.digests, self.cache, self.clock)
        self.ingest = IngestTurns(self.topics_repo, self.turns, self.jobs, self.cache, self.clock, 8)
        self.context = BuildContext(self.topics_repo, self.turns, self.memory, self.digests, self.embedder,
                                    self.log, self.cache, self.clock, Ranker(), QueryExpander(), ContextPacker())
        self.digest = RefreshDigest(self.memory, self.digests, None, self.jobs, self.cache)
        self.forget = ForgetData(self.topics_repo, self.purger, self.digests, self.jobs, self.cache)


@pytest.fixture
def env():
    return Env()


@pytest.fixture
def alice():
    return Caller("t", "u1")


@pytest.fixture
def bob():
    return Caller("t", "u2")
