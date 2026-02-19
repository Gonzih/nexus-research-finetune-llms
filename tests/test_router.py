from orchestrator.agent import LLMAgent
from orchestrator.router import Router

class DummyAgent:
    def __init__(self, name, allowed):
        self.name = name
        self.allowed = allowed


def test_router_keyword_match():
    ag1 = DummyAgent("design", {"typography"})
    ag2 = DummyAgent("infra", {"cloud architecture"})
    router = Router({"design": ag1, "infra": ag2})

    # message mentions typography
    agents = router.route("Need help with typography and kerning")
    assert agents[0].name == "design"

    # message mentions cloud
    agents = router.route("Best practices for cloud architecture?")
    assert agents[0].name == "infra"