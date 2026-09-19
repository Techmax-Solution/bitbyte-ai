# BitByte AI — 6-Week Execution Plan

**Owner:** AI engineer
**Horizon:** 6 weeks, full-time
**Goal:** A working vertical slice — real course material in, adapted next
action out — with measured quality, not just a running system.

## The commitment

At the end of week 6, this must work end to end on a real course:

```
upload PDF/PPTX -> extract with page provenance -> index -> propose 3-5 topics
with sources -> student confirms map -> guided lesson -> 5-question quiz ->
mastery evidence updates -> next recommendation changes, with a reason
```

Quality does not need to be excellent. It needs to be **measured**, and every
stage must be able to say "I do not have enough evidence for this."

## Governing rules

1. **Vertical before horizontal.** Thin path through every stage first.
   Structural gaps (a missing citation field) block progress; quality gaps (a
   mediocre topic label) do not.
2. **Failure states first.** Build "insufficient evidence" and "low confidence"
   before the happy path in each phase.
3. **Deterministic core.** Mastery and priority are scoring functions, never
   model calls. The model phrases reasons; it does not choose them.
4. **Every phase ends with an eval fixture.** No phase is done until something
   measures it.
5. **Cut scope, not invariants.** When behind, drop features. Never drop
   provenance, quality gates or the confirmation step.

---

## Week 0 — This week (foundation)

*Status: largely complete.*

| Task | State |
| --- | --- |
| Service scaffold, domain packages, config | Done |
| Provenance schemas (`SourceRef`, `Chunk`, `Evidence`) | Done |
| Job API surface (submit/poll/cancel) + contract tests | Done |
| Integration contract document | Done — needs backend sign-off |
| Redis-backed job queue and worker | **Next** |
| Pull backend container, verify handshake | **Next** |
| Evaluation fixture course (Database Systems) | **Next** |

**Exit criteria:** A job submitted by the real Laravel container is picked up by
a worker, processed, and its result read back. Backend engineer has reviewed the
contract and answered the four open questions.

**Do this first:** send `docs/integration-contract.md` to the backend engineer
today. His answers on file access and table ownership shape week 1.

---

## Week 1 — Document processing (Phase 1)

The foundation of every citation. If this is wrong, everything downstream
inherits the error.

- PDF extraction preserving page number, headings, paragraph structure
- PPTX extraction preserving slide number, title, body, speaker notes
- DOCX extraction preserving heading hierarchy
- Per-page extraction confidence; `partial` state when some pages fail
- Empty PDF, password-protected PDF, unsupported type produce correct rejections
- Duplicate detection via `content_hash`
- Wire to real material files from the backend container

**Deliberately deferred:** OCR for scanned images. It is the lowest-value,
highest-effort extraction path. Add in week 5 if time allows; mark images
`unsupported` until then.

**Eval:** 10 known pages across PDF and PPTX with hand-written expected text.
Measure extraction accuracy and confidence calibration.

**Exit criteria:** A real lecture PDF and slide deck produce chunks that carry a
resolvable page or slide reference. A scanned page produces `partial`, not
silent garbage.

---

## Week 2 — Indexing and retrieval (Phase 2)

- Structure-aware chunking that respects page/slide boundaries
- Embedding generation behind the provider interface
- pgvector storage and similarity search
- Hybrid retrieval: vector + keyword, with metadata filtering **before** the
  model sees context
- Course and topic scoping enforced at query time
- **Insufficient-evidence detection** — retrieval must return "not enough
  reliable evidence" rather than the nearest weak match
- Exclude chunks below `assessment_confidence_threshold` from assessment queries

**Eval:** 20 questions with known correct source pages. Measure retrieval
precision, citation accuracy, and false-confidence rate — how often the system
returns an answer when it should have said insufficient.

**Exit criteria:** Ask a question, get the right chunk with the right page
citation. Ask an out-of-scope question, get an honest refusal.

---

## Week 3 — Course map (Phase 3)

- Propose modules, topics, subtopics and learning objectives from indexed
  material
- Every topic carries source references and a coverage confidence
- Prerequisite inference, labelled `ai_inference`, only where evidence supports
- Coverage gap detection
- Proposal versioning: map v(n) + proposal v(n+1); **student edits survive new
  uploads**
- Impact analysis when new material arrives

**Eval:** Compare the proposed map against the hand-authored expected map for the
fixture course. Measure topic recall, spurious topics, citation correctness.

**Exit criteria:** Upload a syllabus and two lectures, get a reviewable map where
every topic cites real pages. Upload a third lecture, get a *proposed change* —
not a silent overwrite of confirmed topics.

---

## Week 4 — Deterministic core (Phases 4 + 8)

The two phases with no LLM in the decision path. Building them together means
the evidence model and the scoring function are designed against each other.

**Mastery engine:**
- Evidence event model (topic, type, difficulty, correctness, hints, timestamp)
- Accumulator over accuracy, difficulty, independence, variety, recency
- Five-state ladder plus confidence band; new topics show `not_enough_evidence`
- Guardrails: one good quiz never yields `strong`; reported items excluded

**Recommendation engine:**
- Priority scoring: deadline risk, prerequisite impact, retrieval due, coverage
  need, repetition penalty
- PRD priority order: urgent assessment, prerequisite risk, retrieval due, new
  coverage, student override
- Mission composer: fit activities into available minutes
- Reason strings derived from the actual signal that dominated the score

**Eval:** Synthetic student trajectories. Assert no unreasonable mastery jumps,
and that priority order holds under deadline pressure.

**Exit criteria:** Feed a student history, get a justified next action. Change
the exam date, watch priorities move for a stateable reason.

---

## Week 5 — Learning and assessment (Phases 5 + 6 + 7)

Thin versions of three phases. The slice needs one working lesson and one
working quiz, not a complete tutor.

**Lesson (thin):** goal, explanation, worked example, knowledge check, close —
grounded in retrieved chunks with visible citations. Quick actions: explain
simpler, another example. Hint-first scaffolding for problem solving.

**Flashcards (thin):** generate cards from confirmed topics; Again/Hard/Good/Easy
ratings feed the scheduler; unsupported answers are not published.

**Quiz (thin):** MCQ and short answer only. Full quality gate pipeline:
answerability, answer validation, ambiguity check, citation check, then publish
or reject. Short-answer grading with a source-derived rubric. Report-question
path that excludes disputed items from mastery.

**Eval:** Generate 30 questions; measure rejection rate and manually review a
sample for ambiguity and source-answerability. Compare AI grading to your own on
20 short answers.

**Exit criteria:** Complete one lesson and one quiz on a real topic. Every
question traces to a page. Bad questions get rejected before publication, and the
rejection rate is a number you know.

---

## Week 6 — Close the loop, integrate, measure

- Wire the full slice end to end through the backend container
- Adaptation loop: quiz result, evidence, mastery, priority, changed
  recommendation — with a visible reason
- Cost, latency and token tracking per job type
- Failure-path hardening: AI unavailable, partial extraction, source deleted
- Run the complete eval suite; write up the numbers
- Demo script on a real course

**Exit criteria:** A student journey from upload to adapted recommendation, with
a quality report containing real measurements.

---

## What is deliberately NOT in these 6 weeks

Cutting these is what makes the rest achievable:

- OCR for scanned images (week 5 if ahead; otherwise `unsupported`)
- Mock exams and readiness (Phase 9) — needs the core loop proven first
- Revision mode
- Cumulative and revision quizzes
- Ordering, matching, scenario question types
- Diagram generation
- Notifications, gamification
- Multi-course cross-prioritisation — one course proves the loop
- Offline caching

---

## Integration rhythm with the backend

The backend container makes this cheap, so integrate continuously rather than in
a big-bang at week 6.

- **Weekly:** pull the latest container, re-run contract tests against it
- **Week 0:** job handshake works
- **Week 1:** real material files flow through extraction
- **Week 3:** map proposals land in Laravel and come back confirmed
- **Week 6:** full slice through real APIs

Any contract change is a conversation before it is a commit.

---

## Weekly discipline

Each week ends with: working code merged, eval fixtures added, numbers recorded,
and a note on what the next phase needs that this one did not provide.

If a week slips, cut that week's scope rather than pushing every later week. The
slice is the deliverable; depth is negotiable.

## The risks worth watching

| Risk | Early signal | Response |
| --- | --- | --- |
| Slide extraction quality | Week 1 eval scores | Narrow to text-heavy decks for MVP |
| Chunking needs rewrites | Week 2 retrieval precision | Keep the interface stable; rewrite behind it |
| Quality gates reject too much | Week 5 rejection rate | Tune thresholds with measurement, never remove the gate |
| Mastery calibration has no ground truth | Week 4 synthetic trajectories | Follow PRD ordering; varied and delayed beats repeated easy |
| Scope creep into Phase 9 | Any week | The cut list above is the contract with yourself |
