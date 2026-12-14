# WellBot: a wellness Q&A assistant

WellBot is a small command-line assistant that answers wellness questions from a fixed library of 10 short articles. It runs fully offline. For every message it follows four steps:

1. **Plan**: keyword rules decide whether the message is a greeting, a health question or off topic.
2. **Retrieve**: TF-IDF with cosine similarity finds the closest articles.
3. **Check relevance**: results scoring below `MIN_SCORE = 0.15` are dropped. If none are left, WellBot says so.
4. **Answer**: a fixed template replies from the best article, names its tradition and lists the sources.

## Files

| File | Purpose |
|---|---|
| `assistant.py` | All the code (FR-1 to FR-6) |
| `knowledge_base.json` | The 10 articles from Appendix A |
| `test_assistant.py` | 12 `unittest` acceptance tests |
| `README.md` | This file |
| `WellBot_Learning_Guide.pdf` | Plain-language explanation of the whole project (TF-IDF, code, tests, interview Q&A) |

## Install

Requires Python 3.10 or later.

```
pip install scikit-learn
```

## Run

Start the chat (type `quit` or `exit` to stop):

```
python assistant.py
```

Run the tests:

```
python test_assistant.py
```

## Test output

```
............
----------------------------------------------------------------------
Ran 12 tests in 0.008s

OK
```

## Sample chat

```
You: Namaste
[intent: greeting]
WellBot: Namaste! I'm WellBot. Ask me about yoga, Ayurveda, Siddha, sleep, stress or digestion.

You: What is Kaya Kalpa?
[intent: health_question]
WellBot: Kaya Kalpa comes from the Siddha tradition. Kaya Kalpa is a rejuvenation practice from the Siddha tradition of South India. ...

This is general wellness information, not medical advice.
Sources: kb-01

You: I can't sleep at night
[intent: health_question]
WellBot: Yoga Nidra for sleep comes from the Yoga tradition. ...
Sources: kb-08, kb-06

You: How do I fix my car engine?
[intent: health_question]
WellBot: I couldn't find anything about that in my library yet. Please ask a qualified practitioner.

You: Who won the cricket match?
[intent: off_topic]
WellBot: I'm WellBot, a wellness assistant, so I can only help with health and wellbeing questions.
```

## Answers to the questions

**1. Why must `search()` use `vectorizer.transform` on the question, not `fit_transform`?**
`fit_transform` learns a new vocabulary and new IDF weights from whatever text it is given. If it ran on the question, the question would get its own vocabulary, with columns that no longer line up with the article matrix, so the cosine similarity would be meaningless. `transform` reuses the vocabulary and IDF weights learned from the 10 articles, so the question lands in the same vector space as the articles. Words the articles never used are ignored.

**2. Which part of your code makes sure the tradition for "What is Kaya Kalpa?" is right?**
The tradition is never guessed. `build_health_reply()` reads `article['tradition']` from the best-matching article, so the reply says "Siddha" because kb-01's `tradition` field in `knowledge_base.json` is "Siddha". Retrieval picks kb-01 first because "Kaya" and "Kalpa" appear in its title and text. Other articles score 0.0.

**3. What would happen without the relevance check for "How do I fix my car engine?"**
TF-IDF always returns the "closest" articles, even when every score is near zero. Without the check, `search()` would return a random-looking article (here all scores are 0.0, so it would be the first one, Kaya Kalpa). WellBot would then answer a car question with a confident wellness article. In a health assistant this is dangerous, because it gives made-up or unrelated advice that looks trustworthy. The `MIN_SCORE` check makes WellBot say "I couldn't find anything" and point to a qualified practitioner.

**4. What does the assistant reply to "I feel tired all the time", and why? What would an embedding model do better?**
It replies with the fallback message ("I couldn't find anything about that in my library yet...") and no sources. All 10 articles score 0.0, because TF-IDF only matches exact words. "Tired" appears in no article, and the other words ("feel", "time", "all") are either stop words or absent. An embedding model compares meaning, not spelling. It would see that "tired all the time" is close to ideas like sleep, rest, relaxation and strength, and could return Yoga Nidra for sleep (kb-08) or Qi Gong (kb-06).

## Notes

- Optional bonus: `streamlit_app/` contains a browser chat UI that reuses `assistant.py`. It is not part of the required deliverables and is the only place that needs Streamlit (`pip install -r streamlit_app/requirements.txt`, then `streamlit run streamlit_app/app.py`).
- The core project (`assistant.py`) uses only the Python standard library and scikit-learn.
- There are no API calls and no internet access anywhere in the project.
- Other help used: I used Claude (an AI assistant) to help plan the build flow and to write and check the code and this README. I also read the scikit-learn documentation for `TfidfVectorizer` and `cosine_similarity`.
- The optional stretch goals were not attempted.
