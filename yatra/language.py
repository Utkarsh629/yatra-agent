"""Which language to reply in, decided in code from the user's own messages (no LLM).

English in -> English out. Hinglish (Roman-script Hindi) or Devanagari in -> Hinglish is allowed too.
A short answer with no signal either way ("4", "Bangalore", "80k") keeps the language decided earlier."""

import re
from collections.abc import Sequence
from typing import Literal

from langchain_core.messages import AnyMessage, HumanMessage

Language = Literal["english", "hinglish"]

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Common Roman-script Hindi words. Two different ones in a text make it Hinglish: one alone is often a
# place name or a borrowed word ("Har Ki Pauri", "dhaba"). Words that are also English ("the", "me", "to",
# "do", "hum") are left out.
HINGLISH_WORDS = frozenset("""
    hai hain tha thi ho hoga hogi honge jaana jana jayenge jaenge chahiye chahte chahta chahti
    kya kaise kahan kahaan kidhar kab kitna kitne kitni kaun kyun nahi nahin mat mein mujhe humein hume humko
    hamara hamare hamari aap aapka aapki aapke tum tumhara karna karo karenge kariye chalo chalna ghumna
    ghoomna din log logon wala wali wale accha acha theek thik yaar bhai bhaiya aur bhi ki ka ke ko se toh
    ek dono bachhe bacche bachche baccha mummy papa shuru batao bataiye dekhna dekho jagah sasta sasti
    zyada jyada thoda thodi abhi phir kuch koi sab bahut bohot
""".split())
# Ordinary English words: one is enough to call a message English (Hinglish words are checked first).
ENGLISH_WORDS = frozenset("""
    the a an to for of in on at with and or but me my we our us i you your is are was be want would like
    please ask trip travel days day people budget plan suggest help can could need going go from
""".split())


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def is_hinglish(text: str) -> bool:
    """Devanagari, or at least two different common Hindi words in Roman script."""
    return bool(DEVANAGARI.search(text)) or len(words(text) & HINGLISH_WORDS) >= 2


def reply_language(messages: Sequence[AnyMessage]) -> Language:
    """The newest user message with a clear signal decides; with none at all, English."""
    for message in reversed(messages):
        if not isinstance(message, HumanMessage):
            continue
        if is_hinglish(message.text):
            return "hinglish"
        if words(message.text) & ENGLISH_WORDS:
            return "english"
    return "english"


def off_language(text: str, language: Language) -> bool:
    """The code check on a reply: English was asked for and the text reads as Hinglish."""
    return language == "english" and is_hinglish(text)


def language_rule(language: Language) -> str:
    """The prompt line for every agent that writes text the user reads."""
    if language == "english":
        return "Write everything the user reads in English, even if they used a few Hindi words."
    return "Write in the user's own style: English or Hinglish in Roman script, as they wrote."
