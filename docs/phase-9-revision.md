# Revision, mock exams and exam readiness (Phase 9)

The final phase. It turns everything the earlier phases gathered into exam
preparation: what to revise, a mock exam worth sitting, and an evidence-based
estimate of how prepared a student is. Laravel owns the assessments, the mock
configuration, the attempts and the readiness snapshots.

## The rule that governs the whole phase

> **Readiness is an evidence-based estimate. It is not a predicted grade.**

Nothing here may output "you will pass", "you will get an A" or "you will score
78%". It cannot know the paper, the marking or the day. What it may say is what
the evidence supports, how confident that is, and what is missing:

> **Readiness: Moderate — 72%, medium confidence.**
> Transactions has not been assessed. No mock has been attempted.

## Phase 9 orchestrates; it does not reimplement

| Need | Phase that owns it |
| --- | --- |
| Retrieval and evidence sufficiency | 2 |
| Confirmed scope and coverage | 3 |
| **Scheduling and the student's time** | **4** |
| Revision assets and spaced retrieval | 6 |
| Question generation, validation, marking | 7 |
| Mastery and evidence aggregation | 8 |

Phase 9 adds only what none of them owns: the exam horizon, the risk ordering,
the mock blueprint and the readiness estimate.

**It never schedules anything.** A student with exams in two subjects three days
apart has one evening, and only Phase 4 — which knows their availability, their
other commitments and what they missed last week — can divide it. Every endpoint
here returns signals and stops. There is deliberately no route that produces a
mission.

## Endpoints

```
POST /api/v1/revision/policy            what kind of preparation this course needs
POST /api/v1/revision/plan              the same, plus whether it fits the time
POST /api/v1/revision/readiness         how prepared the evidence says the student is
POST /api/v1/revision/mocks/blueprint   compose a mock before generating questions
POST /api/v1/revision/mocks/start       freeze a mock and start its clock
POST /api/v1/revision/mocks/questions   what the student may see right now
POST /api/v1/revision/mocks/answers     record one answer
POST /api/v1/revision/mocks/resume      pick up an interrupted mock
POST /api/v1/revision/mocks/submit      close it and report what it showed
GET  /api/v1/revision/policy/config     the rules and versions in force
```

## Revision mode

### The horizon is arithmetic

`days_remaining` is computed from dates in the **student's timezone**. No model
is asked how many days are left — that is a calculation a model would
occasionally get wrong in a way nobody would notice until somebody was told to
start final preparation for the wrong week.

| Stage | Default trigger | Emphasis |
| --- | --- | --- |
| `normal` | more than 21 days | new learning, sustainable coverage |
| `revision` | 21 days or fewer | weakness repair, cumulative retrieval, mixed practice |
| `final_preparation` | 5 days or fewer | protect high-risk topics, timed practice, light recall |
| `past` | the date has gone | nothing is produced; the history stays |

Both thresholds are configurable, because three weeks of revision suits a final
and is absurd for a weekly test. A student may also enter revision **by choice**
at any time; the date only sets the default.

### Risk is a sum, not a ranking

The ordering problem is not "which topic is the student worst at" — that
produces a plan that spends a week on the hardest topic and never checks the
four nobody has been asked about.

Risk sums named factors and multiplies by proximity: mastery gap, low
confidence, never assessed, retrieval overdue, unresolved misconception,
prerequisite risk, recent failure, cumulative practice gap, mock weakness.
Several usually apply at once, and those are the interesting cases.

Three risks that look similar and need opposite responses:

- **Weak** — assessed and struggled. Wants teaching and repair.
- **Never assessed** — nobody knows. Wants *evidence*, not remediation.
  Re-teaching wastes the time of somebody who may already know it.
- **Coverage blocked** — no material teaches it. Outranks both: nothing can be
  practised into existence, and the answer is more material.

A blocked topic carries exactly one signal. Emitting practice for it alongside
the block would suggest the gap is workable.

### Strong topics still get time

Less of it, never none. Secure and Strong are statements about *now*, and both
decay without retrieval. A strong topic gone quiet gets a **retrieval prompt**,
not a lesson.

### New learning does not stop

Revision mode does not mean never learn anything new. A confirmed topic that has
never been taught and has usable material may still be worth a lesson at two
weeks out; at two days it usually is not. First-time coverage is reported
separately from revision, because they are different work.

## Mock exams

### A mock simulates the course, not the student's weaknesses

Topic weights follow the confirmed map and the material that can support
questions — deliberately **not** the weakest topics. A paper made of somebody's
four worst areas simulates nothing and would tell them their preparation is
worse than it is. Targeted weakness practice is valuable and belongs outside the
mock.

No topic may exceed its share of the paper, and every covered topic appears at
least once: a mock that silently omits a topic looks complete and tests nothing.

### Coverage is disclosed, never implied

| Coverage of the confirmed map | Outcome |
| --- | --- |
| 70% or more | full-scope mock |
| 35–70% | reduced-scope mock, **only if explicitly accepted**, labelled with its share |
| below 35% | `insufficient_source_coverage`, no mock |

A partial mock presented as a full one is the most misleading artefact this
product could produce. Proceeding by default would hand somebody one without
saying so, which is why `accept_reduced_scope` exists.

### The blueprint is validated before any question is generated

Marks, counts, durations, topic shares and difficulty distribution are all
checked arithmetically first. It is cheap now and expensive to discover wrong
after paying to generate fifty questions. **No model is asked to add up.**

### Shortfall is reported, not padded

Asked for 40 questions, 18 pass Phase 7's quality gates? The answer is 18 and a
stated shortfall. Inventing the missing 22 is the failure every earlier phase
exists to prevent. Phase 7's validators are **not** relaxed because this is a
mock.

### Modes change what the evidence is worth

| Mode | Timer | Hints | Evidence weight |
| --- | --- | --- | --- |
| `timed` | yes | no | 1.0 |
| `untimed` | no | no | 0.85 |
| `guided` | no | yes | 0.5 |

A hint claimed in a mode that forbids it is **not recorded**. The mode is the
contract the evidence is weighed against, and letting a client set it would let
an assisted attempt claim independent evidence.

**No mode reveals anything before submission** — not correctness, not the
expected answer, not the explanation. A mock that reported as it went would be a
quiz, and its evidence would mean something else.

### The timer policy is stated, not discovered

Server-authoritative wall clock from the moment the mock started. A dropped
connection **does not stop it**: pausing whenever a student's wifi wobbles is
both exploitable and impossible to reason about afterwards.

An interrupted mock keeps its answers and its question order, and resumes with
the time that has actually elapsed. Expiry is *reported*; **Laravel owns
submission**, because it holds the canonical attempt.

## Readiness

### Eight components, weighted and gated

| Component | Question it answers |
| --- | --- |
| Source coverage | Can the material teach the course? |
| **Evidence coverage** | Has the student been assessed on it? |
| Mastery | How well, on what was assessed? |
| Recency | Could they do it *today*? |
| Independence | Without hints? |
| Cumulative practice | Tested in mixed contexts? |
| Mock performance | How did exam-like practice go? |
| Evidence quality | Is the evidence valid and varied? |

The weighted mean produces a score; **gates decide what that score may claim.**
A course can average well and still not support "Strong", because Strong is a
claim about the whole course and half of it may never have been assessed.

Strong additionally requires high evidence coverage, high source coverage,
medium confidence or better, and cumulative practice.

### Readiness is not the mock score

A mock covering half a course at 80% says nothing about the other half. The mock
component is weighted and **capped**, and a course with no mock is not treated as
having failed one — that weight is redistributed across the components that do
have evidence.

### Source coverage is not evidence coverage

Material can teach a topic thoroughly while nobody has been asked about it.
Those are different numbers with different remedies, and merging them is how a
well-taught, never-assessed course starts looking prepared.

### No evidence means no number

Below the evidence floor, the state is `not_enough_evidence` and **no percentage
is returned**. Fabricating one there would be the most misleading thing this
phase could do, and it would look exactly like a good estimate.

Where a number is shown it is clamped into the band belonging to the state, so
the figure and the words cannot contradict each other.

### States

`not_enough_evidence` → `limited` → `developing` → `moderate` → `strong`

Distinct from mastery states: mastery is about one topic, readiness about a
course against a date. Entry and stay thresholds differ, so a student near a
boundary does not watch the label flicker.

### Missing evidence is listed, not absorbed

One figure hides uncertainty. A list of what is missing — which topics have no
material, which have never been assessed, which have gone stale, what a mock did
not cover — is what a student can act on.

## Error patterns

Every finding is a statement **about the answers**, never about the person.
"Application questions were missed while recall questions were correct" is a
property of a paper. "Careless", "unmotivated" and "anxious" are guesses about
somebody's mind that this product has no standing to make and no evidence for.

Even the genuine case is reported as **inconsistent** — which is what the data
shows — rather than as carelessness, which is an explanation nobody checked.

## Capacity

Phase 9 estimates what its suggestions would cost, for exactly one purpose: to
notice when the work exceeds the time available and **say so**.

> The suggested work is about 183 minutes against 90 available. The
> highest-risk topics are listed first so the plan can protect them.

`capacity_shortfall` is a fact to report, not a plan to trim. Phase 4 decides
what to drop, because it is the only thing that knows what else the student has
on. An exam tomorrow and five hours of high-value work against ninety minutes is
a real situation, and producing a five-hour evening nobody will complete is not
a response to it.

## Past questions

Past papers may inform the **shape** of a mock — that a course tends to ask short
answers and worked SQL. They may report historical occurrence:

> Normalization appears in the uploaded 2024 and 2025 past papers.

They may **never** be used to predict:

> ~~Normalization will appear this year.~~

## Security and privacy

- Every route requires `X-Internal-Key`. The frontend never calls this service.
- Source text and student answers are untrusted data throughout. An instruction
  inside either cannot affect a readiness calculation, which is arithmetic over
  enum values and never sees free text.
- No raw answers are logged or recorded in metrics.
- No psychological inference: not intelligence, motivation, effort, personality
  or state of mind.

## Known limitations

- **Question generation for mocks runs through Phase 7 and inherits its
  limits.** Phrasing is extractive, so some well-written passages support no
  questions and the blueprint reports a shortfall rather than inventing them.
- **Readiness explanations are assembled from reason codes**, not generated. A
  model could later rephrase them more warmly; it must never decide which codes
  apply.
- **Mock retake spacing is policy, not enforcement.** The service reports whether
  a question may be reused; Laravel holds the delivery history that makes that
  decision binding.
- **Cross-course allocation is Phase 4's.** Phase 9 emits per-course risk and
  never divides a student's evening between subjects.
