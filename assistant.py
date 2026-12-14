"""WellBot: a small offline wellness Q&A assistant.

Each message goes through four steps: plan, retrieve, check relevance, answer.
"""
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GREETING_WORDS = {"hi", "hello", "hey", "namaste", "good", "morning",
                  "evening", "there", "wellbot"}
OFF_TOPIC_WORDS = {"cricket", "football", "movie", "stock", "stocks",
                   "bitcoin", "weather", "election", "python", "code"}
MIN_SCORE = 0.15
GREETING_REPLY = ("Namaste! I'm WellBot. Ask me about yoga, Ayurveda, Siddha, "
                  "sleep, stress or digestion.")
OFF_TOPIC_REPLY = ("I'm WellBot, a wellness assistant, so I can only help "
                   "with health and wellbeing questions.")
FALLBACK_REPLY = ("I couldn't find anything about that in my library yet. "
                  "Please ask a qualified practitioner.")
DISCLAIMER = "This is general wellness information, not medical advice."

KNOWLEDGE_BASE_PATH = Path(__file__).with_name("knowledge_base.json")


# FR-1: Knowledge base
def load_knowledge_base(path):
    """Read the article list from a JSON file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


# FR-2: Plan
def plan(message):
    """Classify a message as greeting, off_topic or health_question."""
    words = re.findall(r"[a-z]+", message.lower())
    if not words:
        return "off_topic"
    if all(word in GREETING_WORDS for word in words):
        return "greeting"
    if any(word in OFF_TOPIC_WORDS for word in words):
        return "off_topic"
    return "health_question"


# FR-3: Retrieve
class Retriever:
    """TF-IDF search over the title and text of each article."""

    def __init__(self, articles):
        self.articles = articles
        documents = [f"{a['title']} {a['text']}" for a in articles]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(documents)

    def search(self, query, top_k=3):
        """Return up to top_k (article, score) pairs, best first."""
        # transform (not fit_transform): reuse the vocabulary learned from articles.
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix)[0]
        ranked = sorted(zip(self.articles, scores),
                        key=lambda pair: pair[1], reverse=True)
        return [(article, float(score)) for article, score in ranked[:top_k]]


# FR-4: Check relevance
def keep_relevant(results):
    """Drop results scoring below MIN_SCORE."""
    return [(article, score) for article, score in results if score >= MIN_SCORE]


# FR-5: Answer
def build_health_reply(article):
    """Fixed template: article title, its tradition, its text, then the disclaimer."""
    return (f"{article['title']} comes from the {article['tradition']} "
            f"tradition. {article['text']}\n\n{DISCLAIMER}")


def make_response(intent, reply, sources=()):
    return {"intent": intent, "reply": reply, "sources": list(sources)}


def answer(message, retriever):
    """Run the four steps and return {intent, reply, sources}."""
    intent = plan(message)
    if intent == "greeting":
        return make_response(intent, GREETING_REPLY)
    if intent == "off_topic":
        return make_response(intent, OFF_TOPIC_REPLY)

    relevant = keep_relevant(retriever.search(message))
    if not relevant:
        return make_response(intent, FALLBACK_REPLY)
    best_article = relevant[0][0]
    return make_response(intent, build_health_reply(best_article),
                         [article["id"] for article, _ in relevant])


# FR-6: Chat loop
def main():
    retriever = Retriever(load_knowledge_base(KNOWLEDGE_BASE_PATH))
    print("WellBot is ready. Type 'quit' or 'exit' to stop.")
    while True:
        try:
            message = input("\nYou: ").strip()
        except EOFError:
            break
        if message.lower() in ("quit", "exit"):
            break
        result = answer(message, retriever)
        print(f"[intent: {result['intent']}]")
        print(f"WellBot: {result['reply']}")
        if result["sources"]:
            print(f"Sources: {', '.join(result['sources'])}")


if __name__ == "__main__":
    main()
