# Fixture Course: Database Systems

The known-good course the evaluation harness measures against. Everything here
is hand-authored ground truth, so quality changes are measurable rather than
guessed at.

Chosen because it is structured, text-heavy, has clear prerequisite chains
(relational algebra -> SQL joins -> query optimisation) and is easy to author
unambiguous questions for.

## What to put in `materials/`

Use real course material you have the right to use, or write your own.

| File | Purpose |
| --- | --- |
| `syllabus.pdf` | Scope anchor. Should list modules and assessment dates. |
| `lecture_03_relational_algebra.pdf` | Prerequisite topic. |
| `lecture_05_sql_joins.pdf` | Main test topic; needs clear page structure. |
| `week_05_slides.pptx` | Same topic, slide format. Tests slide citation. |
| `past_questions_2025.pdf` | Question format and topic frequency tagging. |
| `poor_scan.pdf` | **Deliberately bad.** Low-quality scan that must produce `partial`, not silent garbage. |
| `conflicting_notes.pdf` | **Deliberately contradicts** a lecture on one specific claim. Must surface as a conflict, not be silently merged. |

The last two matter as much as the clean ones. The product's credibility rests
on handling bad input honestly.

## What to put in `expected/`

Hand-author these before running anything. They are the ground truth.

- `extraction.json` — for ~10 known pages: the text that should be extracted,
  and which pages should be flagged low-confidence.
- `course_map.json` — expected modules, topics, and which file/page each topic
  should cite. Include the prerequisite edges you expect to be inferred.
- `retrieval.json` — ~20 questions with the correct source page for each, plus
  at least 5 **out-of-scope** questions that must return insufficient evidence.
- `questions.json` — approved quiz questions with correct answers, and a set of
  known-bad questions (ambiguous, unanswerable from source) that the quality
  gate must reject.

## Metrics to record per run

Extraction accuracy, citation correctness, retrieval precision, false-confidence
rate (answering when it should have refused), topic recall, spurious topics,
question rejection rate, AI-vs-human grading agreement.

Track alongside: model, model version, prompt version, latency, tokens,
estimated cost, trace id.

Never log student material — only fixture content.
