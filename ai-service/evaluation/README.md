# Evaluation Harness

Starts in AI Phase 1, not at the end. Quality that is not measured from the
beginning cannot be recovered later.

## Fixture course

Build one known course (recommended: Database Systems) in `fixtures/` with:

- course outline / syllabus
- lecture slides (PPTX)
- lecture notes (PDF)
- past questions
- a deliberately poor-quality scan
- a known source conflict between two materials

Then hand-author the expected outputs: expected course map, expected source
references per topic, approved questions.

## What to measure

| System | Question it must answer |
| --- | --- |
| Extraction | Did we read the source correctly? |
| Citation | Does the cited page/slide actually support the claim? |
| Retrieval | Did we retrieve the right evidence? |
| Course map | Did we capture the real topics and coverage? |
| Tutor | Does it stay in scope and scaffold rather than answer? |
| Flashcards | Is the answer supported by a source? |
| Quiz | Is it unambiguous and source-answerable? |
| Grading | Does AI scoring agree with human scoring? |
| Mastery | Does one activity cause an unreasonable jump? |

Track per run: model, model version, prompt version, retrieved chunk ids,
latency, tokens, estimated cost, validation result, failure reason, trace id.

Do not log student material.
