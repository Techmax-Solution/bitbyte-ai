# BitByte AI Service

The AI intelligence layer for the BitByte university learning platform. The
Laravel backend and the frontend live in separate repositories owned by other
engineers; this repo is the Python AI service only.

## Architectural rule

**Laravel owns truth. This service owns inference.**

This service produces proposals, retrieved evidence, generated content and
computed signals. Laravel decides what becomes canonical. The frontend never
calls this service directly.

Two consequences worth internalising before writing code here:

- An AI-proposed course map is never authoritative. The student confirms it, and
  a confirmed map is never silently overwritten by new material.
- Mastery and study priority are **deterministic code**, not model calls. The
  model may phrase the explanation; it does not decide the priority.

See [docs/integration-contract.md](docs/integration-contract.md) for the
boundary definition, [docs/phase-5-tutor.md](docs/phase-5-tutor.md),
[docs/phase-6-flashcards.md](docs/phase-6-flashcards.md) and
[docs/phase-7-assessments.md](docs/phase-7-assessments.md) and
[docs/phase-8-mastery.md](docs/phase-8-mastery.md) and
[docs/phase-9-revision.md](docs/phase-9-revision.md) for the tutor, flashcard,
assessment, mastery and exam-preparation contracts in detail,
[docs/execution-plan.md](docs/execution-plan.md) for
the 6-week plan, and [docs/week-0-explained.md](docs/week-0-explained.md) for a
plain-language account of what exists so far.

## Quick start

```bash
cd ai-service
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e ".[dev]"   # Windows
cp .env.example .env
docker compose up -d                                    # postgres + redis
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload
./.venv/Scripts/python.exe -m pytest
```

Health check: <http://127.0.0.1:8000/health>
API docs: <http://127.0.0.1:8000/docs>

## Try it on a real file

Extraction runs standalone - no Laravel, no Redis, no job queue:

```bash
cd ai-service
./.venv/Scripts/python.exe extract.py "C:/path/to/your/lecture.pdf"
./.venv/Scripts/python.exe extract.py "C:/path/to/slides.pptx" --full
./.venv/Scripts/python.exe extract.py "C:/path/to/notes.docx" --page 4
./.venv/Scripts/python.exe extract.py "C:/folder/of/materials" --summary
```

Confidence is colour-coded: green means the text may back a graded question,
red means it may not. `gaps:` names the pages that could not be read.

## Layout

```
ai-service/app/
  core/                 config, enums, provenance schemas   <- contract
  api/v1/               endpoints Laravel calls
  jobs/                 queue, worker, job lifecycle
  documents/            intake and processing orchestration  (Phase 1)
  extraction/           PDF / PPTX / DOCX / OCR              (Phase 1)
  retrieval/            chunking, embeddings, hybrid search  (Phase 2)
  course_intelligence/  course map proposals                 (Phase 3)
  planning/             priority scoring, mission composer   (Phase 4)
  tutor/                guided lessons, scaffolded help      (Phase 5)
  flashcards/           card generation and scheduling       (Phase 6)
  assessments/          question generation and quality gates(Phase 7)
  mastery/              evidence weighting, mastery estimate (Phase 8)
  revision/             revision mode, mocks, readiness      (Phase 9)
  providers/            model/embedding abstraction
  evaluation/           offline quality harness
```

## Phase roadmap

| Phase | Area | Outcome |
| --- | --- | --- |
| 0 | Foundation & contracts | Service, job lifecycle, integration contract |
| 1 | Document processing | Materials become structured, cited text |
| 2 | Indexing & RAG | Reliable source-grounded retrieval |
| 3 | Course intelligence | AI proposes the course map |
| 4 | Planning | System decides what to study next |
| 5 | Tutor | Guided, source-grounded lessons |
| 6 | Flashcards | Scheduled retrieval practice |
| 7 | Assessment | Quality-gated quizzes |
| 8 | Mastery | Evidence changes mastery and next action |
| 9 | Revision & mocks | Exam-preparation loop |
| — | Evaluation | Continuous, starting in Phase 1 |

## The vertical slice to prove first

Per PRD 26, prove this end to end before broadening any single phase:

upload one PDF -> extract with page provenance -> embed -> propose 3-5 topics
with sources -> student confirms -> one guided lesson -> one 5-question quiz ->
mastery evidence updates -> next activity changes.

## Non-negotiables from the PRD

- Every material claim exposes provenance: lecturer / student / supplementary /
  AI inference / insufficient evidence.
- A lesson is never generated for a topic the uploaded material cannot teach.
  "Not enough evidence to teach this" is the correct output, not a fallback.
- "Not enough reliable evidence" is a success state, not a failure.
- Low-confidence extraction never backs scored assessment.
- New topics show "Not enough evidence", never 0%.
- One good quiz is not mastery. Uploads, clicks and time are not evidence.
- Reading a lesson step is not learning. Passive activity emits evidence of
  strength `none`, and hint usage travels with every observation so an
  independent success is never confused with a scaffolded one.
- One flashcard answered Easy is not mastery. Retrieval evidence is capped
  below `strong`, and every review records whether it was a delayed recall or
  the same sitting.
- A question must not affect evidence unless the question itself is valid. A
  quiz answer is the strongest observation this product makes, and it is only
  emitted once the question has passed eleven quality checks; a question found
  broken later has its evidence re-marked rather than deleted.
- Mastery is earned through evidence. Uploading material, reading a page,
  spending time and clicking Continue are how learning happens and are not
  evidence that it did — passive activity is dropped before the calculation
  sees it, never scored zero.
- A topic nobody has been assessed on shows "Not enough evidence", never 0%.
  A student answering badly is Emerging; the two are different findings and
  collapsing them hides the clearest signal that somebody needs help.
- Readiness is an estimate over the evidence gathered, never a predicted grade.
  A mock covering half a course at 80% says nothing about the other half, so
  readiness integrates coverage, mastery, recency, independence and cumulative
  practice — and returns no number at all where the evidence cannot support one.
- A wrong answer that reads like the right one is marked wrong. Marking is
  deterministic or rubric-based, never embedding similarity, because similarity
  rewards the exact misconception the course is trying to correct.
- Readiness is an estimate with confidence, never a predicted grade.
- No unrestricted web research; supplementary sources are opt-in and labelled.
