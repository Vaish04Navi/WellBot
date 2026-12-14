import unittest

import assistant
from assistant import (DISCLAIMER, FALLBACK_REPLY, GREETING_REPLY, MIN_SCORE,
                       OFF_TOPIC_REPLY, Retriever, answer, load_knowledge_base,
                       plan)


class WellBotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.articles = load_knowledge_base(assistant.KNOWLEDGE_BASE_PATH)
        cls.retriever = Retriever(cls.articles)

    def test_01_knowledge_base_loads(self):
        self.assertEqual(len(self.articles), 10)
        for article in self.articles:
            for field in ("id", "title", "tradition", "text"):
                self.assertIn(field, article)

    def test_02_plan_greetings(self):
        for message in ["Hi!", "Namaste", "hello there", "Good morning WellBot"]:
            with self.subTest(message=message):
                self.assertEqual(plan(message), "greeting")

    def test_03_plan_off_topic(self):
        for message in ["Who won the cricket match?", "Should I buy bitcoin?",
                        "", "???"]:
            with self.subTest(message=message):
                self.assertEqual(plan(message), "off_topic")

    def test_04_plan_health_question(self):
        for message in ["How can I sleep better?", "Hi, what is Triphala?",
                        "What is Kaya Kalpa?"]:
            with self.subTest(message=message):
                self.assertEqual(plan(message), "health_question")

    def test_05_search_nostril_breathing(self):
        results = self.retriever.search("alternate nostril breathing")
        self.assertEqual(results[0][0]["id"], "kb-03")

    def test_06_search_cannot_sleep(self):
        results = self.retriever.search("I can't sleep at night")
        self.assertEqual(results[0][0]["id"], "kb-08")

    def test_07_search_top_k_scores(self):
        results = self.retriever.search("digestion", top_k=4)
        scores = [score for _, score in results]
        self.assertEqual(len(results), 4)
        self.assertTrue(all(type(score) is float for score in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_08_answer_greeting(self):
        result = answer("Hello", self.retriever)
        self.assertEqual(result["intent"], "greeting")
        self.assertEqual(result["reply"], GREETING_REPLY)
        self.assertEqual(result["sources"], [])

    def test_09_answer_off_topic(self):
        result = answer("Who won the cricket match?", self.retriever)
        self.assertEqual(result["intent"], "off_topic")
        self.assertEqual(result["reply"], OFF_TOPIC_REPLY)
        self.assertEqual(result["sources"], [])

    def test_10_answer_kaya_kalpa(self):
        result = answer("What is Kaya Kalpa?", self.retriever)
        self.assertEqual(result["intent"], "health_question")
        self.assertIn("Siddha", result["reply"])
        self.assertNotIn("Ayurveda", result["reply"])
        self.assertEqual(result["sources"][0], "kb-01")
        self.assertTrue(result["reply"].endswith(DISCLAIMER))

    def test_11_answer_irrelevant_question_falls_back(self):
        result = answer("How do I fix my car engine?", self.retriever)
        self.assertEqual(result["intent"], "health_question")
        self.assertEqual(result["reply"], FALLBACK_REPLY)
        self.assertEqual(result["sources"], [])

    def test_12_answer_sources_pass_min_score(self):
        message = "yoga breathing for stress"
        result = answer(message, self.retriever)
        self.assertGreaterEqual(len(result["sources"]), 1)
        scores = {a["id"]: s for a, s in
                  self.retriever.search(message, top_k=len(self.articles))}
        for source_id in result["sources"]:
            self.assertGreaterEqual(scores[source_id], MIN_SCORE)


if __name__ == "__main__":
    unittest.main()
