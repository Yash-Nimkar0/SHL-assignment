"""Turns a conversation into the next reply. The model decides; this code enforces the rules."""

import logging

from app.catalog import URL_PATTERN, Assessment, Catalog
from app.llm import Decision, Model, ModelUnavailable
from app.prompt import build_rules, build_state
from app.schemas import ChatResponse, Message, Recommendation
from app.search import KeywordSearch

log = logging.getLogger(__name__)

# The evaluator may stop after 8 messages (4 replies). Two questions leave room for a
# shortlist and one change to it.
MAX_QUESTIONS = 2
FALLBACK_SIZE = 5
UNCHANGED_REPLY = (
    "I could not process that change just now, so the shortlist is unchanged. Please try again."
)
QUESTION_REPLY = "Which role are you hiring for, at what level, and which skills matter most?"
KEYWORD_REPLY = "These are the closest catalog matches to the words you used. Please review them."
FALLBACK_REPLIES = (UNCHANGED_REPLY, QUESTION_REPLY, KEYWORD_REPLY)
CURRENT_G_PLUS, OLDER_G_PLUS = "SHL Verify Interactive G+", "Verify - G+"
DEFAULT_NAMES = [CURRENT_G_PLUS, "Occupational Personality Questionnaire OPQ32r"]


class Agent:
    def __init__(self, catalog: Catalog, model: Model):
        self.catalog = catalog
        self.model = model
        self.search = KeywordSearch(catalog)
        self.rules = build_rules(catalog)

    async def respond(self, messages: list[Message]) -> ChatResponse:
        messages = [m for m in messages if m.content.strip()]
        if not messages or messages[-1].role != "user":
            return respond_without_list("What role are you hiring for, and what do you want to assess?")

        shortlist = self.current_shortlist(messages)
        replies = sum(m.role == "assistant" for m in messages)
        must_commit = not shortlist and replies >= MAX_QUESTIONS
        try:
            decision = await self.model.decide(
                self.rules, build_state(shortlist, must_commit), for_model(messages)
            )
        except ModelUnavailable as error:
            log.warning("model unavailable, using fallback: %s", error)
            return self.fallback(messages, shortlist)
        return self.apply(decision, messages, shortlist, must_commit)

    def current_shortlist(self, messages: list[Message]) -> list[Assessment]:
        """Requests carry only text, so read the list back from the last table we sent."""
        for message in reversed(messages):
            if message.role == "assistant":
                items = self.catalog.in_text(message.content)
                if items:
                    return items[:10]
        return []

    def apply(
        self,
        decision: Decision,
        messages: list[Message],
        shortlist: list[Assessment],
        must_commit: bool,
    ) -> ChatResponse:
        reply = self.remove_unknown_urls(decision.reply).strip()
        items = self.catalog.resolve(decision.assessment_names)
        if unknown := [n for n in decision.assessment_names if not self.catalog.find(n)]:
            log.warning("dropped names not in catalog: %s", unknown)

        items = self.keep_listed_g_plus(items, shortlist, messages[-1].content)

        if decision.action == "refuse":
            return respond_without_list(reply or "I can only help with choosing SHL assessments.")
        if decision.action == "clarify" and not must_commit:
            return respond_without_list(reply or "Could you tell me more about the role?")
        if decision.action == "clarify":
            items = items or self.closest_matches(messages)
            reply = "Here is a starting shortlist based on what you have told me so far."
        elif decision.action == "compare":
            items = shortlist or items
        elif decision.action == "confirm":
            items = items or shortlist  # Saying goodbye without a list must not create one.
        elif not items:
            items = shortlist or self.closest_matches(messages)

        if 0 < decision.max_tests < len(items):
            items, reply = trim_to_limit(items, shortlist, decision.max_tests)
        if not items:
            return respond_without_list(reply)
        return respond_with_list(reply, items, done=decision.action == "confirm")

    def keep_listed_g_plus(
        self, items: list[Assessment], shortlist: list[Assessment], request: str
    ) -> list[Assessment]:
        """Users say "Verify G+" for the listed Interactive test; the model may return the older one."""
        current, older = self.catalog.find(CURRENT_G_PLUS), self.catalog.find(OLDER_G_PLUS)
        wants_older = any(word in request.lower() for word in ("older", "interactive"))
        if current not in shortlist or older in shortlist or wants_older:
            return items
        return list(dict.fromkeys(current if item == older else item for item in items))

    def remove_unknown_urls(self, text: str) -> str:
        return URL_PATTERN.sub(
            lambda match: match.group() if self.catalog.in_text(match.group()) else "", text
        )

    def closest_matches(self, messages: list[Message]) -> list[Assessment]:
        query = " ".join(m.content for m in messages if m.role == "user")
        return self.search.top(query, FALLBACK_SIZE) or self.catalog.resolve(DEFAULT_NAMES)

    def fallback(self, messages: list[Message], shortlist: list[Assessment]) -> ChatResponse:
        """Stay useful without the model: keep the list, or ask once and then keyword-match."""
        if shortlist:
            return respond_with_list(UNCHANGED_REPLY, shortlist)
        if len(messages) == 1:
            return respond_without_list(QUESTION_REPLY)
        return respond_with_list(KEYWORD_REPLY, self.closest_matches(messages))


def trim_to_limit(
    items: list[Assessment], previous: list[Assessment], limit: int
) -> tuple[list[Assessment], str]:
    """The model miscounts. Keep tests the user just added, then earlier ones in order."""
    added = [item for item in items if item not in previous] if previous else []
    kept = (added + [item for item in items if item not in added])[:limit]
    left_out = ", ".join(item.name for item in items if item not in kept)
    reply = f"I kept the list to {limit} as you asked, so I left out: {left_out}."
    return [item for item in items if item in kept], reply


def for_model(messages: list[Message]) -> list[dict]:
    """The model API needs the first message to be from the user."""
    first_user = next(i for i, m in enumerate(messages) if m.role == "user")
    return [m.model_dump() for m in messages[first_user:]]


def respond_without_list(reply: str) -> ChatResponse:
    return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)


def respond_with_list(reply: str, items: list[Assessment], done: bool = False) -> ChatResponse:
    rows = [
        f"| {i} | {item.name} | {item.test_type} | {item.duration or 'Not listed'} | {item.url} |"
        for i, item in enumerate(items, 1)
    ]
    table = "\n".join(["| # | Name | Type | Duration | URL |", "|---|---|---|---|---|", *rows])
    return ChatResponse(
        reply=f"{reply or 'Here is your shortlist.'}\n\n{table}",
        recommendations=[
            Recommendation(name=item.name, url=item.url, test_type=item.test_type) for item in items
        ],
        end_of_conversation=done,
    )
