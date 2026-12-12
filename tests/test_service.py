"""Checks of the rules enforced by code. No network: the model is replaced by a stub."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent import Agent
from app.catalog import ALIASES, Catalog
from app.llm import Decision, Model, ModelUnavailable, parse_decision
from app.schemas import Message
from scripts.samples import load_roles, load_samples

CATALOG = Catalog()
OPQ = "Occupational Personality Questionnaire OPQ32r"
JAVA = "Core Java (Advanced Level) (New)"


class StubModel:
    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.states = []

    async def decide(self, rules, state, messages):
        self.states.append(state)
        if not self.decisions:
            raise ModelUnavailable("stub")
        return self.decisions.pop(0)


def decision(action, names=(), reply="ok"):
    return Decision(action=action, reply=reply, assessment_names=list(names))


def ask(model, *texts):
    """Texts alternate user, assistant, user..."""
    roles = ["user", "assistant"]
    messages = [Message(role=roles[i % 2], content=text) for i, text in enumerate(texts)]
    return asyncio.run(Agent(CATALOG, model).respond(messages))


def names(response):
    return [r.name for r in response.recommendations]


def test_catalog_is_complete_and_every_item_has_a_type():
    assert len(CATALOG.items) == 377
    assert all(item.test_type for item in CATALOG.items)
    assert all(CATALOG.find(item.name) is item for item in CATALOG.items)


def test_sample_labels_all_exist_in_catalog():
    samples = load_samples(CATALOG)
    assert len(samples) == 10 and all(len(load_roles(CATALOG, name)) == 20 for name in ("dev", "test"))
    assert all(s.user_turns and s.expected_urls for s in samples)


def test_invented_and_duplicate_names_are_dropped():
    response = ask(StubModel(decision("recommend", ["Rust Expert Test", JAVA, JAVA, OPQ])), "Java dev")
    assert names(response) == [JAVA, OPQ]


def test_short_names_resolve_to_the_right_product():
    assert CATALOG.find("OPQ32r").name == OPQ
    assert all(CATALOG.find(alias) for alias in ALIASES)
    assert CATALOG.find("Verify G+").name == "SHL Verify Interactive G+"
    assert CATALOG.find("Numerical Reasoning").name == "SHL Verify Interactive – Numerical Reasoning"
    assert CATALOG.find("Verify - G+").name == "Verify - G+"


def test_abbreviated_catalog_names_match_when_written_in_full():
    item = CATALOG.find("Manufacturing & Industrial - Safety & Dependability 8.0")
    assert item.name == "Manufac. & Indust. - Safety & Dependability 8.0"
    assert CATALOG.find("Java 9 (New)") is None


def test_user_limit_on_number_of_tests_is_enforced():
    answer = Decision(action="recommend", reply="ok", assessment_names=[JAVA, "Spring (New)", OPQ], max_tests=2)
    assert len(names(ask(StubModel(answer), "Java dev, two tests at most"))) == 2


def test_saying_verify_g_plus_keeps_the_version_already_listed():
    current, older = "SHL Verify Interactive G+", "Verify - G+"
    first = ask(StubModel(decision("recommend", [current, OPQ])), "Graduates")
    edit = decision("confirm", [older])
    kept = ask(StubModel(edit), "Graduates", first.reply, "Drop the OPQ. Final list: Verify G+")
    assert names(kept) == [current]
    swapped = ask(StubModel(edit), "Graduates", first.reply, "Use the older Verify G+ instead")
    assert names(swapped) == [older]


def test_limit_keeps_the_test_the_user_just_added():
    first = ask(StubModel(decision("recommend", [JAVA, "Jenkins (New)", OPQ])), "Java dev")
    edit = Decision(action="recommend", reply="Now three tests.", max_tests=2,
                    assessment_names=[JAVA, OPQ, "Shell Scripting (New)"])
    response = ask(StubModel(edit), "Java dev", first.reply, "Swap Jenkins for shell, 2 at most")
    assert names(response) == [JAVA, "Shell Scripting (New)"]
    assert "three" not in response.reply and OPQ in response.reply


def test_goodbye_without_a_shortlist_does_not_create_one():
    response = ask(StubModel(decision("confirm")), "Thanks, bye")
    assert response.recommendations == [] and not response.end_of_conversation


def test_never_more_than_ten():
    many = [item.name for item in CATALOG.items[:15]]
    assert len(names(ask(StubModel(decision("recommend", many)), "x"))) == 10


@pytest.mark.parametrize("action", ["clarify", "refuse"])
def test_clarify_and_refuse_return_no_recommendations(action):
    response = ask(StubModel(decision(action, [OPQ])), "I need an assessment")
    assert response.recommendations == [] and not response.end_of_conversation


def test_shortlist_survives_a_stateless_round_trip():
    first = ask(StubModel(decision("recommend", [JAVA, OPQ])), "Java dev")
    model = StubModel(decision("confirm"))
    last = ask(model, "Java dev", first.reply, "Perfect, thanks")
    assert names(last) == [JAVA, OPQ] and last.end_of_conversation
    assert JAVA in model.states[0]


def test_compare_keeps_the_shortlist_and_a_refusal_does_not_lose_it():
    first = ask(StubModel(decision("recommend", [JAVA, OPQ])), "Java dev")
    compared = ask(StubModel(decision("compare")), "Java dev", first.reply, "Why OPQ?")
    assert names(compared) == [JAVA, OPQ]
    refused = ask(StubModel(decision("refuse")), "Java dev", first.reply, "Is it legal?")
    assert names(refused) == []
    kept = ask(StubModel(decision("confirm")), "Java dev", first.reply, "Is it legal?", refused.reply, "Ok keep it")
    assert names(kept) == [JAVA, OPQ]


def test_third_question_becomes_a_shortlist():
    model = StubModel(decision("clarify"))
    response = ask(model, "Python developer", "Level?", "no preference", "Focus?", "no preference")
    assert "Do not clarify again" in model.states[0]
    assert "Python (New)" in names(response)


def test_urls_outside_the_catalog_are_removed_from_the_reply():
    response = ask(StubModel(decision("refuse", reply="See https://evil.example/x now")), "hi")
    assert "evil.example" not in response.reply


def test_model_outage_still_gives_valid_answers():
    assert ask(StubModel(), "Java dev").recommendations == []
    assert names(ask(StubModel(), "Java dev", "Level?", "Senior, Spring"))
    first = ask(StubModel(decision("recommend", [JAVA])), "Java dev")
    assert names(ask(StubModel(), "Java dev", first.reply, "Add OPQ")) == [JAVA]


def test_shortlist_written_in_prose_can_be_edited():
    model = StubModel(decision("recommend", [JAVA]))
    response = ask(model, "Java dev", f"I suggest {JAVA} and {OPQ}.", "Drop the OPQ")
    assert names(response) == [JAVA]
    assert "in prose" in model.states[0]


@pytest.mark.parametrize("reply", [None, SimpleNamespace(choices=None, usage=None)])
def test_any_malformed_model_response_becomes_unavailable(reply):
    async def create(**kwargs):
        return reply

    model = Model()
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(ModelUnavailable):
        asyncio.run(model.decide("rules", "state", [{"role": "user", "content": "x"}]))


def test_parse_accepts_fenced_json_and_rejects_bad_json():
    good = '```json\n{"action":"refuse","reply":"no","assessment_names":[]}\n```'
    assert parse_decision(good).action == "refuse"
    for bad in ["", "hello", '{"action":"dance","reply":"","assessment_names":[]}']:
        with pytest.raises(ValueError):
            parse_decision(bad)


def test_http_contract(monkeypatch):
    monkeypatch.setattr(main, "agent", Agent(CATALOG, StubModel(decision("recommend", [OPQ]))))
    client = TestClient(main.app)
    assert client.get("/health").json() == {"status": "ok"}
    body = client.post("/chat", json={"messages": [{"role": "user", "content": "x"}]}).json()
    assert set(body) == {"reply", "recommendations", "end_of_conversation"}
    assert set(body["recommendations"][0]) == {"name", "url", "test_type"}
    for bad in [{}, {"messages": "hello"}, {"messages": []}, {"messages": [{"role": "system", "content": "x"}]}]:
        assert client.post("/chat", json=bad).status_code == 422
    blank = client.post("/chat", json={"messages": [{"role": "user", "content": "  "}]})
    assert blank.status_code == 200 and blank.json()["recommendations"] == []
    only_assistant = client.post("/chat", json={"messages": [{"role": "assistant", "content": "x"}]})
    assert only_assistant.status_code == 200
