"""Route familiar visitor intents by concepts and the current dialogue context."""

from __future__ import annotations
import re


TOPICS = {
    "multi-robot": ("robots working together", "multiple robots coordination handoff"),
    "aging-in-place": ("technology for aging in place", "older adults home sensors display"),
    "perception": ("how people perceive multi-robot systems", "human perception robot identities bodies"),
    "deployment": ("how the lab tests robots in the real world", "field deployment checklist"),
    "team": ("who works in the lab", "PARCS Lab team"),
    "news": ("recent lab projects and news", "PARCS news recent projects"),
}
_TOPIC_CONCEPTS = {
    "multi-robot": r"\b(?:robots|collaborat\w*|handoff\w*|coordinat\w*|together|multi robot|multiple robots|join|bimanual)\b",
    "aging-in-place": r"\b(?:aging|ageing|elderly|older adults|assisti\w*|smart home|privacy|sensors)\b",
    "perception": r"\b(?:perceiv\w*|perception|identities|bodies|identity|embodiment)\b",
    "deployment": r"\b(?:deployment\w*|field stud\w*|checklist|real world|method\w*|publication\w*|papers|evaluat\w*|testing)\b",
    "team": r"\b(?:members|team|professor|leads|director|people in the lab|who works)\b",
    "news": r"\b(?:news|recent projects|ongoing projects|latest)\b",
}
_TOUR_CONCEPTS = re.compile(
    r"\b(?:parcs|lab|research|tour|what (?:do|are) (?:you|you guys)|what happens here|learn about)\b"
)
_TOPIC_MARKERS = {
    "aging-in-place": ("aging", "older adults", "assistive", "home"),
    "perception": ("perception", "perceive", "identities", "bodies"),
    "multi-robot": ("bimanual", " join ", "handoff", "working together", "coordination"),
}
_ACCEPT = {"yes", "yeah", "yep", "sure", "okay", "ok", "go ahead", "sounds good", "please do"}
_END = {
    "stop",
    "thanks",
    "thank you",
    "no thanks",
    "no thank you",
    "thats enough",
    "that is enough",
    "im done",
    "goodbye",
}


# Speech recognition often hears "PARCS lab" as one of these; route them as the lab's name.
_PARCS_MISHEARD = re.compile(r"\b(?:parks? ?lab|park slide|parts lab|parcs lab|parc lab|parx lab|perks lab)\b")


def words(text: str) -> str:
    """Return casefolded alphanumeric words without apostrophes, with misheard lab names mapped to "parcs lab"."""
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.casefold().replace("'", "").replace("’", "")))
    return _PARCS_MISHEARD.sub("parcs lab", normalized)


_AUDIENCE = re.compile(
    r"\b(?:tell(?:ing)?|show(?:ing)?|explain(?:ing)?(?: to)?|introduc(?:e|ing) (?:yourself|the lab|parcs)(?: to)?|"
    r"talk(?:ing)? to|shar(?:e|ing) with|say(?:ing)? hi to|welcom(?:e|ing)|giv(?:e|ing))"
    r" (?:them|everyone|everybody|the group|the audience|the visitors|our visitors|our guests|the guests|the class|"
    r"the students|these (?:people|folks|visitors|guests)|all of you|you all|yall|the room)\b"
)


def addresses_audience(text: str) -> bool:
    """Return True when a co-host asks Reachy to speak to the others ("can you tell them about the PARCS lab")."""
    return bool(_AUDIENCE.search(words(text)))


def is_topic_reference(text: str) -> bool:
    """Whether a lookup needs the resolved topic rather than the literal words."""
    phrase = words(text)
    return phrase in _ACCEPT or bool(
        re.fullmatch(
            r"(?:the )?(?:first|second)(?: one| option)?|(?:what about )?(?:the )?other one|that one|"
            r"(?:can you )?(?:tell me more|go deeper|go on|explain more)(?: about that)?|"
            r"(?:please )?(?:continue|resume)(?: the tour)?",
            phrase,
        )
    )


def visitor_intent(text: str, topic: str | None, options: tuple[str, ...]) -> tuple[str, str | None]:
    """Resolve visitor intent without treating a direction estimate as identity."""
    original = words(text)
    phrase = re.sub(r"^(?:(?:hi|hello|hey) (?:reachy|richie)\b|hey\b)\s*", "", original)
    if original in {"hi", "hello", "hey", "hi reachy", "hello reachy", "hey reachy", "hi richie", "hey richie"}:
        return "greeting", None
    if (
        phrase in _END
        or phrase.startswith(("stop the tour", "end the tour", "thats enough "))
        or re.fullmatch(
            r"(?:thanks|thank you) (?:thats enough|that is enough|for (?:the tour|showing (?:me|us) around))",
            phrase,
        )
    ):
        return "end", None
    if phrase == "no":
        return "decline", None
    if options:
        for idx, reference in enumerate(("first", "second")):
            if re.fullmatch(rf"(?:the )?{reference}(?: one| option)?", phrase) and idx < len(options):
                return "topic", options[idx]
        if phrase in {"the other one", "other one", "what about the other one"}:
            return "topic", next((x for x in reversed(options) if x != topic), options[-1])
        if phrase in _ACCEPT or phrase in {"that one", "that sounds interesting"}:
            return "topic", options[0]
    if phrase in _ACCEPT:
        return "acknowledge", None
    if re.fullmatch(r"(?:please )?(?:continue|resume)(?: the tour)?", phrase):
        return "resume", topic
    if re.fullmatch(r"(?:can you )?(?:tell me more|go deeper|go on|explain more)(?: about that)?", phrase):
        return "deepen", topic
    scores = {key: len(set(re.findall(pattern, phrase))) for key, pattern in _TOPIC_CONCEPTS.items()}
    for key, markers in _TOPIC_MARKERS.items():
        scores[key] += 2 * sum(marker in f" {phrase} " for marker in markers)
    if max(scores.values()) > 0:
        return "topic", max(scores, key=scores.__getitem__)
    if _TOUR_CONCEPTS.search(phrase):
        return "overview", "overview"
    return "question", None


def invitation_reply(text: str) -> str:
    """Interpret a reply to the consent question, separate from tour routing."""
    phrase = words(text)
    if phrase in _ACCEPT or phrase in {
        "tell me more",
        "what is it",
        "what is that",
        "id love to",
        "we would love to",
        "yes please",
    }:
        return "accept"
    if phrase in _END or phrase in {"no", "not right now", "maybe later", "another time", "not now"}:
        return "decline"
    if phrase in {"maybe", "hmm", "um", "uh", "i dont know", "not sure", "i guess", "huh", "okay maybe"}:
        return "uncertain"
    if re.search(r"\b(?:what|where|why|who|how|when|can|could|do|does|did|is|are|tell|show)\b", phrase):
        return "question"
    return "uncertain"
