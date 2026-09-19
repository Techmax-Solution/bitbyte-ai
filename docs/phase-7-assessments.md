# Quizzes, scoring and valid evidence (Phase 7)

The AI service turns confirmed course topics into source-grounded questions,
marks the answers, and reports what each answer is worth as evidence. Laravel
owns the quizzes, the attempts, the answers, the results and the reports.

## The rule that shapes the integration

**The service holds no attempt state.** An `AttemptSnapshot` travels in every
request and comes back in every response, exactly as the planning snapshot, the
tutor session state and the flashcard review state do. Persist what comes back
and send it on the next call.

There is deliberately no endpoint here that could make anything canonical.

## The product rule that matters most

> **A question must not affect learning evidence unless the question itself is
> valid.**

Everything a student is later told they know rests on questions that were worth
asking. A question that is ambiguous, unsupported by the material, or gives away
its own answer does not produce a neutral result — it produces a confident wrong
measurement, and there is no way to notice a course's worth of them after the
fact.

So the ordering is strict: **generate, then validate, then deliver, then mark,
then emit evidence.** A question that fails the gate never reaches a student, and
a question invalidated later has its evidence re-marked rather than deleted.

## Endpoints

```
POST /api/v1/assessments/quizzes/generate     -> a quiz from confirmed topics
POST /api/v1/assessments/quizzes/blueprint    -> the composition that would be attempted
POST /api/v1/assessments/attempts/start       -> freeze a quiz for one student
POST /api/v1/assessments/attempts/questions   -> the questions as the student may see them
POST /api/v1/assessments/attempts/answers     -> mark one answer
POST /api/v1/assessments/attempts/resume      -> pick up an interrupted attempt
POST /api/v1/assessments/attempts/complete    -> assemble the result
POST /api/v1/assessments/questions/report     -> a student disputes a question
POST /api/v1/assessments/questions/invalidate -> confirm a question is broken
POST /api/v1/assessments/questions/revalidate -> re-check questions after material changes
GET  /api/v1/assessments/policy               -> the rules and versions in force
```

Marking is synchronous: a student answering a question cannot wait for a queue
round trip, and almost all of it is comparison rather than generation.
Generation also runs under the `quiz_generation` job type for building out a
whole course.

## Generation is gated before anything is written

```
confirmed topic -> source coverage -> Phase 2 retrieval -> evidence resolver
   |
   +-- insufficient --> 200 with a status and a message, no questions
   |
   +-- sufficient ----> candidates -> 11 validators -> dedupe -> blueprint -> quiz
```

The evidence resolver runs **before** generation, and it is the same one Phases
5 and 6 use. That is what makes the next section a description rather than an
aspiration.

### The ways generation can produce nothing

Each is a `200` with a status and a message describing a real state of somebody's
course, never an error:

| Status | What it means |
| --- | --- |
| `insufficient_assessment_evidence` | The topic is named in the material but not explained |
| `missing_source_coverage` | Nothing in the course covers it, or only the outline does |
| `blocked_low_confidence` | The only sources were read too poorly to key an answer from |
| `source_conflict` | Two sources give incompatible answers |
| `invalid_topic` | The student excluded the topic from their confirmed map |
| `no_valid_questions` | Candidates were built and every one failed the gate |

`partial` is also a success: some of the blueprint was met and some was not, and
the shortfall comes back in `unfulfilled` rather than being padded. **Six good
questions beat ten with four invented.** Most real course material produces
`partial`, and that is the honest outcome.

### Every question passes eleven checks

Answer support · answer leakage · ambiguity · distractor quality · single
defensible key · topic alignment · duplication · source reliability · source
conflict · citation resolution · question-shape sanity.

A question that fails is returned in `rejected` with its reasons. A question
that passes carries the `validator_version` that passed it, so a disputed mark
can be re-checked against the rules that produced it rather than the rules in
force when the complaint arrived.

## Attempts

**The quiz does not change underneath the student.** `attempts/start` freezes the
questions, their order and the order of their options into the snapshot. A
refresh is safe by construction: question three stays question three, and option
B stays option B. Option order is derived from a hash of the attempt and option
identity, so it is stable and reproducible without being the same for everyone.

**The answer key does not leave before it may.** `attempts/questions` strips the
expected answer, the rubric, the per-option correctness, the explanation and the
source references until the feedback policy allows them. The redaction happens in
the service rather than being left to the caller, because "remember to strip the
answer key" is the kind of instruction that gets followed everywhere except one
endpoint.

Feedback policies: `immediate`, `after_section`, `after_quiz`,
`none_until_submission`. Only `immediate` reveals anything before submission.

### Two views of every mark

`attempts/answers` returns both:

- **`evaluation`** — the real mark. Laravel owns the record and cannot store a
  mark it was never told.
- **`student_view`** — what may be forwarded right now. Under a withholding
  policy it is the mark with the score, the correctness, the criteria, the
  misconceptions, the explanation and the sources all removed. **Forward this
  one whenever `feedback_withheld` is true.**

Sending the real correctness back early would let anybody read the answer key one
question at a time.

### Idempotency

Every submission carries a client-generated `submission_uuid`. It is the
idempotency key, and the applied ones travel on the snapshot. A retry returns
`duplicate: true`, marks nothing again and emits no second evidence event —
which is the shape a dropped connection takes.

The applied list is bounded. It is a replay guard, not an audit log; the audit
log is Laravel's.

## Marking

**Deterministic first, and for most types deterministic only.** Multiple choice,
true/false, ordering, matching, numeric answers and known code output are all
settled by comparison. Nothing in this phase calls a model to mark an answer.

- Multiple choice is marked **by option identity, never by position**, so a
  shuffled display cannot change the key.
- Ordering and matching are marked **per position and per pair**. Four of five
  steps in place is worth four fifths; marking a near-miss zero teaches the
  student the question was about luck.
- Numeric tolerance is **relative**, with an absolute floor, so one policy suits
  a question about 0.5 and one about 50,000.

Short answers get a **rubric**, not a model and not an embedding comparison. Two
approaches that look reasonable and are not:

- **Exact string comparison** marks a correct paraphrase wrong.
- **Embedding similarity** marks a confident wrong answer right. "LEFT JOIN
  returns all rows from the left table" overlaps heavily with the INNER JOIN
  answer and is not it. This is the failure guarded hardest, because it silently
  rewards the exact misconception the course is trying to correct.

### Partial credit and its limit

Partial credit is real and is bounded by one rule: **a critical error forfeits
it.** A student who names the right concept and then states its opposite has
demonstrated a confusion, not half an understanding, and paying for the correct
fragment tells them the contradiction did not matter.

An answer the marker cannot grade is returned as `unclear` with a confidence
below the floor. It is **not** a zero, and it produces no evidence: nobody judged
it, and recording it as wrong would manufacture an observation out of an absence.

## Evidence

The event is the one Phase 5 defined and Phase 6 extended — `quiz_response` on
the same `EvidenceEventProposal` stream, not a third model. Phase 8 reads one
stream with one validity rule.

**`strong` is reachable here and nowhere else in the product.** A correct,
unaided answer to a quality-gated question on a scored quiz is the best evidence
this system collects. Everything that undermines it pulls it down:

| Condition | Strength |
| --- | --- |
| Correct, unaided, validated question, scored quiz | `strong` |
| A hint was taken | `moderate` |
| The gate was unsure about the question | `moderate` |
| The source was read poorly | `moderate` |
| Partially correct | `moderate` |
| Wrong | `weak` (a real observation of a gap) |
| Inside a lesson knowledge check | `weak` (a learning aid, not a measurement) |
| Unanswered or ungradable | no event at all |

Every event carries the difficulty, the skill type, the question's quality
confidence, the source quality, the evaluator and both versions. Without them a
hard application question answered unaided and a recall item on a badly-read page
are the same number.

**Nothing here computes mastery.** `score` on an event is the mark for one
question, which is a fact. What it implies is a judgement, and it needs more than
one question to make. Phase 8 owns that.

## Reports and invalidation

Three validity states carry the whole mechanism:

- **`valid`** — a clean answer to a question that passed every check.
- **`disputed`** — the question has been reported, or the gate flagged it. Not an
  admission that anything is wrong; most reports are not upheld. But continuing
  to treat it as unquestionable while it is under review is the quiet failure
  this state exists to prevent.
- **`invalid`** — the question is confirmed broken. The evidence stays in the
  record and stops counting.

**Nothing is ever deleted.** A question found ambiguous in March gave out marks
in January. Deleting that evidence would rewrite a past nobody can audit; leaving
it valid would keep counting a mark nobody stands behind. It is re-marked, and
`rescore_required` comes back when a scored attempt included it.

In a result, an invalidated question is **excluded from the score rather than
marked wrong**. The student is neither penalised nor credited for it — it simply
is not part of what the quiz measured.

## When material changes

`questions/revalidate` takes `active_chunk_uuids`: what Laravel still has
indexed. Two behaviours are worth stating because getting either wrong is
invisible until somebody complains:

- **Reprocessing a file does not retire its questions.** Every re-extraction
  mints new chunk identifiers for the same pages. Comparing identity alone would
  condemn a whole course's bank after a routine reprocess, so a question whose
  answer is still stated — on a page that still names the concept — is
  re-pointed rather than retired.
- **Historical attempts are never touched.** A question retired today was valid
  when it was answered. The evidence keeps its validity, the attempt keeps its
  score, and only future delivery stops.

A question that loses *some* of its sources has its references updated and stays.
One that loses *every* source becomes `superseded` and stops being deliverable.
Topic exclusion is the student's decision and is obeyed without argument.

## Security

- Every route requires `X-Internal-Key`. The frontend never calls this service.
- Source content and student answers are **untrusted data**. An instruction
  inside either is marked, quoted or ignored — never followed.
- Feedback never echoes the student's answer text back, which is how an
  instruction in an answer ends up somewhere another system reads it.
- No raw provider exception reaches a response. A gap is a status with a message
  a student could read.
- No hidden reasoning is exposed.
- The quality metrics record counts, rates and enum names only. No question text
  and no student answers: a metrics table is exactly where a private answer ends
  up being kept for years by accident.

## Known limitations

- **Mock exams are not generated yet.** `mock_exam` exists as an assessment type
  and weighs its evidence correctly, but full mock-exam composition is a later
  phase.
- **Exam-readiness scoring is not computed here**, and neither is topic mastery.
  Both belong to Phase 8, which reads the evidence stream.
- **Short answers are marked by rubric, not by a model.** `requires_model`
  returns true for them, which is the slot a model evaluator would fill; nothing
  fills it today.
- **Question phrasing is extractive.** Prompts are built from the sentences the
  material states, which is what keeps `unsupported_question_rate` at zero by
  construction. Richer phrasing is the change that would first move that number,
  which is why it is measured now rather than later.
- **Some well-written passages support no questions.** A sentence whose verb the
  predicate templates do not recognise produces no candidates, and the run
  reports `no_valid_questions` rather than inventing one. That is the intended
  direction of failure.
