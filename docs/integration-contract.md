# Laravel <-> AI Service Integration Contract

**Version:** 0.1 (draft - not yet agreed with backend team)
**Owner:** AI engineer
**Status:** Awaiting review by backend engineer

This document defines the boundary between the Laravel application and the
Python AI service. It is the only thing both teams must agree on; everything
either side of it is free to change.

## Division of responsibility

**Laravel owns truth. The AI service owns inference.**

| Laravel owns | AI service owns |
| --- | --- |
| Users, auth, permissions | Document extraction and OCR |
| Courses, materials, file storage | Chunking, embeddings, retrieval |
| The **confirmed** course map | Course map **proposals** |
| Student edits and corrections | Lesson, flashcard and question generation |
| Quiz attempts, canonical evidence records | Answer evaluation and scoring rubrics |
| Mission persistence, notifications | Mastery computation, priority scoring |
| All APIs the frontend calls | AI quality evaluation |

Two rules follow from this and are not negotiable:

1. **The frontend never calls the AI service.** All traffic is Laravel -> AI.
2. **The AI service never makes anything canonical.** It returns proposals and
   computed values; Laravel decides what is stored as truth. This is what keeps
   an unreviewed AI interpretation from being presented as lecturer-approved
   structure (PRD 08, READY RULE).

## Transport

- Base URL: `http://ai-service:8000` (internal network only, not internet-facing)
- Versioned prefix: `/api/v1`
- Auth: `X-Internal-Key` header, shared service token
- Content type: `application/json`

## Asynchronous job model

No AI work happens inside a synchronous HTTP request. The PRD requires long
operations to be asynchronous with honest progress states (PRD 24).

```
Laravel                        AI Service
   |                                |
   |-- POST /api/v1/jobs ---------->|  validate, enqueue
   |<------- 202 { job_uuid } ------|
   |                                |  worker picks up
   |                                |  ... processing ...
   |<-- POST callback_url ----------|  (or Laravel polls)
   |                                |
   |  Laravel decides what becomes canonical
```

### Submit a job

`POST /api/v1/jobs` -> `202 Accepted`

```json
{
  "job_type": "document_processing",
  "course_uuid": "uuid",
  "correlation_id": "laravel-generated-trace-id",
  "payload": { "material_uuid": "uuid" },
  "callback_url": "https://laravel.internal/ai/callbacks/jobs"
}
```

Response is a `JobStatus` with `state: "queued"` and a `job_uuid`.

### Poll a job

`GET /api/v1/jobs/{job_uuid}` -> `200 OK` with `JobStatus`, or `404` with
`{"detail": "job_not_found"}`.

### Cancel a job

`POST /api/v1/jobs/{job_uuid}/cancel` -> `200 OK`. Idempotent: cancelling an
already-terminal job returns it unchanged.

### Job types

`document_processing`, `course_map_generation`, `lesson_generation`,
`flashcard_generation`, `quiz_generation`, `mock_generation`.

## State models

Two distinct state machines. Do not conflate them.

**`JobState`** - lifecycle of a unit of work, internal to the integration:
`queued -> running -> succeeded | partial | failed | cancelled`

**`ProcessingState`** - status of a *material*, shown to the student (PRD 07):
`queued | processing | ready | partial | failed | unsupported`

A material may be touched by several jobs over its life. `partial` is a real
success state meaning some pages or slides were unreadable - the student
continues with reduced coverage and sees which parts are affected.

## Provenance (the part that matters most)

Every extracted unit carries a resolvable citation. This is the foundation of
every trust state in the product, and it cannot be retrofitted.

```json
{
  "chunk_uuid": "uuid",
  "course_uuid": "uuid",
  "source": {
    "material_uuid": "uuid",
    "material_type": "pdf",
    "page_or_slide": 6,
    "section": "3.2 Join Types",
    "provenance_type": "lecturer_source"
  },
  "text": "...",
  "content_hash": "sha256",
  "extraction_confidence": 0.94
}
```

`page_or_slide` is **1-indexed**, matching what the student sees.

For **DOCX there are no pages**: a Word file is a continuous flow, and the page
numbers a reader sees are computed by Word at render time from fonts, margins
and paper size. They are not in the file. So `page_or_slide` holds a sequential
section number and `section` holds the heading path ("Joins > Inner Joins").
Laravel should render the heading, not the number. The heading is also more
stable than a page number, because reformatting does not move it.

`provenance_type` is one of `lecturer_source`, `student_source`,
`supplementary`, `ai_inference`, `insufficient_evidence` (PRD 18).

A `partial` result carries `gap_descriptions`: one line per gap naming the
part that failed and why, e.g. `slide 10: contains only 2 images` or
`"METHODOLOGY": the heading has no content beneath it`. The PRD requires
identifying affected parts rather than reporting only that something failed, so
Laravel should render these rather than a generic message.

`insufficient_evidence` is a **successful** response. "There isn't enough
reliable evidence in your course materials" is correct behavior, not a failure.

`extraction_confidence` below the configured threshold (default 0.75) means the
chunk must not back scored assessment until confirmed (PRD 18).

## Upload limits

Enforced by the AI service, but Laravel should validate before upload where
possible so the student is told early (PRD 21).

| Limit | Default | Error code |
| --- | --- | --- |
| File size | 50 MB | `file_too_large` |
| Pages / slides | 300 | `document_too_long` |
| Large-document warning | 150 pages | none - `is_large_document: true` in the result |

The page limit exists to protect the course map more than the server. A textbook
uploaded as course material swamps the lecturer's own slides in retrieval, and
would have map generation proposing hundreds of topics for a twelve-topic
course. The refusal explains the limit and suggests uploading the chapters the
course actually covers, rather than simply rejecting the file.

`is_large_document` is a warning, not an error: the file is processed normally
and Laravel may surface a prompt.

## Source units

Processing returns **source units**, not retrieval chunks. A source unit is a
traceable portion of the original document: a PDF page, a slide, a DOCX section,
an image. Retrieval chunks are derived from them in Phase 2.

Keeping the layers apart means a change of chunking strategy is a re-chunk, not
a re-extraction, and the original document structure stays recoverable.

Each unit carries `locator_type` and `locator_value`. A DOCX locates by
`heading_path` with no locator value, because Word computes page numbers at
render time and claiming one would fabricate a citation.

Units also carry `raw_text` alongside `normalized_text`, an `extraction_method`
of `native` or `ocr`, an `extractor_version`, and objective `statistics`.

Extraction quality and content amount are reported separately: a slide reading
only "Multiplication" can extract at full confidence while holding almost no
instructional content. Whether a topic is adequately covered is a Course
Intelligence decision, not an extraction one.

## OCR fallback

PDF pages that yield no text locally are sent to Azure Document Intelligence.
Scope is deliberately narrow, based on testing against real files:

- **PDF only.** On PPTX, Azure returns a flat word list with no line grouping,
  losing the titles, speaker notes and table structure local extraction keeps.
- **Only failed pages trigger it.** A document that reads cleanly never incurs a
  call or a charge; a 50-page file with 3 scanned pages is charged for 3.
- **Blank pages are never sent.** There is nothing to read.
- **OCR confidence replaces the local heuristic**, because the heuristic cannot
  judge text it did not read. Low-confidence OCR is barred from assessment by
  the same threshold as any other text.
- Recovered chunks carry `from_ocr: true`, so authored text can be told apart
  from text a machine read off a picture.

A page OCR also cannot read - a photograph, a pure diagram - stays an honest gap.

## Error handling

Errors are user-safe by construction. `code` is stable and displayable; `detail`
is for operators. **Neither ever contains student material** (PRD 24).

```json
{ "code": "extraction_failed_no_readable_text", "detail": "...", "retryable": false }
```

Retries: up to `job_max_attempts` (default 3) with backoff, only when
`retryable` is true. Laravel must treat job submission as **idempotent per
material version** to avoid duplicate work on retry.

## Observability

`correlation_id` is generated by Laravel and echoed in every AI log line for
that job, so support can trace an issue across both services without asking the
student to repeat sensitive content.

## Course maps (Phase 3)

The AI service proposes a course map. Laravel stores what the student confirms.
Nothing on these routes confirms anything, and the service has no endpoint that
could.

A proposal separates two things that must never collapse into one:

- **scope** - is this topic part of the course? Usually from the syllabus.
- **coverage** - is there enough uploaded material to actually *learn* it?

A syllabus listing Multiplication settles scope and says nothing about coverage.
A map that reported the second from the first would send students to revise
topics their materials never teach, so `coverage_gaps` is a first-class part of
the response rather than an error.

### Endpoints

```
POST /api/v1/course-map/propose   { course_uuid, confirmed_map?, persist? }
POST /api/v1/course-map/diff      { course_uuid, confirmed_map }
```

Both return `{ proposal, metrics }`. `/propose` stores the result and retires
the previous one; `/diff` stores nothing and exists to answer "what should I
tell the student has changed".

The same work runs in the background under job type `course_map_generation`,
with `course_uuid` on the job and an optional `confirmed_map` in the payload.
Use the job for a large course; use the endpoint when a request can wait.

### Two fields Laravel must round-trip

This is the part that needs backend work, and both fields exist for the same
reason: a student's edits have to survive the map being regenerated.

**`origin_key`** - a stable key the service assigns to every proposed topic.
Store it on the confirmed topic and send it back. It is what lets a student
rename "Database Normalization" to "Normalization" and still have the service
recognise the topic when new material arrives. Without it, a rename is only
protected by the weaker evidence-overlap match, and the AI will eventually put
its own title back.

**`evidence_fingerprints`** - where each topic was found, as
`material:locator_type:locator`. Store and return these too. They are the
fallback identity when `origin_key` is missing, and unlike source unit UUIDs
they survive reprocessing: a UUID is minted fresh on every extraction run, so
re-reading a file changes all of them while the pages stay where they were.

`provenance_type` is already sent at indexing time and is now load-bearing here
as well. A topic found only in `student_source` material is reported as
`inferred_scope` rather than `probable_scope`, because a student's own notes
prove they wrote something down, not that it is on the course.

### The confirmed map Laravel sends back

```json
{
  "course_uuid": "uuid",
  "map_version": 3,
  "topics": [
    {
      "uuid": "uuid",
      "title": "Normalization",
      "origin_key": "database normalization",
      "evidence_fingerprints": ["<material-uuid>:page:7"],
      "sequence": 4,
      "excluded": false,
      "student_edited": true,
      "coverage_status": "adequate"
    }
  ]
}
```

`student_edited` matters: a rename is only ever *suggested* to someone who has
not already made the title their own.

### What the service will and will not do to a confirmed map

- An **excluded** topic stays excluded however much new material arrives naming
  it. When the new material genuinely teaches it, the service emits a
  `reconsider_exclusion` change and leaves the topic out. It never adds it back.
- A **renamed** topic keeps the student's title, position and grouping.
- A confirmed topic the current materials no longer support is **kept**, with a
  `topic_removal_suggested` change. Topics disappear because a file failed to
  index, and deleting someone's work over a transient failure is not a trade
  worth making.

### Status values

`scope_status`: `confirmed_scope` (syllabus), `probable_scope` (lecturer
material or a past paper), `inferred_scope` (student's own uploads),
`not_in_scope` (student removed it), `unknown` (nothing in the course anchors
it).

`coverage_status`: `strong`, `adequate`, `limited`, `mention_only`, `missing`,
`conflicting`, `low_confidence`.

`mention_only` is the one to surface carefully. A slide reading "Week 3:
Multiplication" contains the word and teaches nothing, and presenting it as
coverage is the shortest route to a confident, well-cited, useless study plan.

### Failure codes

Permanent, not worth retrying: `no_usable_sources`,
`insufficient_course_evidence`, `invalid_model_output`,
`source_verification_failed`, `dependency_validation_failed`.

A course with nothing indexed yet returns an empty proposal with a warning
rather than an error. Having no material is an ordinary state of a new course.

### Known limitation

No generation provider is configured, so inferred modules, inferred learning
objectives and inferred prerequisites are **absent rather than wrong**.
Everything the map contains is backed by something in a document. When a
provider is added, anything it produces will carry `is_ai_inferred` and the
`ai_inference` provenance label before it reaches a student.

## Study planning (Phase 4)

The AI service works out what a student should study next. Laravel owns every
fact it plans from, and every plan it produces is a proposal.

The rule the whole design turns on:

> **A student has one time budget, not one per course.**

Seven courses each proposing a sensible two-hour evening is fourteen hours of
work for someone who has two. So no course plans anything on its own. Every
course contributes candidate activities, they compete for the same minutes, and
one mission comes out. A course receiving nothing on a given day is a correct
outcome, not a gap to fill.

### Three levels, deliberately not merged

- **Course roadmap** — the learning sequence inside one course. Priority and
  order, not a calendar. Shown in the course workspace.
- **Student plan** — how the week's limited time divides across active courses.
- **Today's Mission** — a student-level object bounded by today's real capacity.
  Shown on Home. One mission covers every course, because a student has one
  evening rather than one evening per course.

### Endpoints

```
POST /api/v1/planning/plan      { snapshot }                    -> all three levels
POST /api/v1/planning/mission   { snapshot, for_date? }         -> today only
POST /api/v1/planning/recover   { snapshot, mission, completed_activity_uuids,
                                  next_date }
POST /api/v1/planning/diff      { previous, current }           -> what changed
POST /api/v1/planning/explain   { activity }                    -> why this
GET  /api/v1/planning/policy                                    -> weights in force
```

The same work runs in the background under job type `study_plan_generation`,
with the snapshot in the payload. Note that this job carries **no
`course_uuid`** — study planning spans every course a student takes, so that
field is now optional on jobs.

### Laravel sends the whole snapshot, every time

The service keeps no planning state. Availability, assessment dates, confirmed
maps, completions, skips and missed sessions all live in Laravel, and a planner
working from its own stale mirror of someone's timetable produces confident
plans for a week that no longer exists.

```json
{
  "student_uuid": "uuid",
  "semester_uuid": "uuid",
  "timezone": "Africa/Accra",
  "for_date": "2026-09-21",
  "availability": {
    "weekly": [{ "weekday": 0, "minutes": 120 }],
    "exceptions": [{ "on_date": "2026-09-23", "minutes": 30 }],
    "blocked_dates": ["2026-09-25"],
    "version": 4
  },
  "courses": [
    {
      "uuid": "uuid",
      "title": "Database Systems",
      "state": "active",
      "map_confirmed": true,
      "course_map_version": 3,
      "topics": [
        {
          "uuid": "uuid",
          "title": "Normalization",
          "sequence": 4,
          "prerequisite_topic_uuids": ["uuid"],
          "prerequisite_evidence": { "uuid": "explicit" },
          "coverage_status": "limited",
          "mastery_state": "not_enough_evidence",
          "retrieval_due": false,
          "is_completed": false
        }
      ],
      "assessments": [
        { "uuid": "uuid", "title": "Midterm", "on_date": "2026-10-03",
          "weight": 0.3, "covers_topic_uuids": [] }
      ],
      "last_studied_at": "2026-09-18T19:00:00Z",
      "minutes_studied_last_7_days": 95
    }
  ],
  "missed": [], "skipped": [], "completed": [],
  "override": { "available_minutes": 30 },
  "active_mission_uuid": null
}
```

`weekday` is Monday = 0. `timezone` matters: "today" is the student's local
calendar day, and a mission generated either side of midnight must belong to
the day they are actually living in.

### Fields that change the answer

**`state`** — only `active` courses are planned for. Paused and archived
courses keep their history and receive nothing.

**`map_confirmed`** — a roadmap built from an unconfirmed AI proposal is still
returned, at lower confidence and with a warning. It must not be presented with
the authority of a map the student checked.

**`coverage_status`** — from Phase 3. `missing` and `mention_only` mean the
material cannot teach the topic, so the planner returns a **coverage recovery**
action ("add material for Multiplication") instead of a lesson. Those activities
carry `is_coverage_recovery: true` and must never be counted as study time.

**`prerequisite_evidence`** — Phase 3 labels each edge `explicit`, `structural`
or `inferred`. A guess moves the plan less than a stated fact.

**`active_mission_uuid`** — set it while a mission is under way. The planner
then returns `today_mission: null` and applies changes to the next mission
instead, so nobody twenty minutes into an evening finds the work swapped out.

**`provenance_type` on indexed material** (from Phase 2) is now load-bearing:
topics found only in `student_source` material are `inferred_scope`, because a
student's own notes prove they wrote something down, not that it is on the
course.

### Guarantees

- `planned_minutes + buffer_minutes <= available_minutes`, always. This is
  asserted in code, not assumed.
- Optional activities are returned separately and never counted as required.
- Every selected activity carries at least one reason code.
- Identical inputs produce an identical plan and an identical
  `input_snapshot_hash`, so a job delivered twice cannot create two competing
  plans, and a student refreshing Home does not get a reshuffled evening.

### Missed sessions do not accumulate

A missed Monday does **not** become a 240-minute Wednesday. Call `/recover`:
completed activities stay completed, only what fits the next session carries
forward, and the rest is reported as `deferred`. A plan that grows every time
life intervenes stops being a plan.

Planner-generated text never characterises the student. "Your plan has been
rebalanced" — not "you are falling behind".

### No availability

If the student has not set availability, the plan comes back with
`availability_required` in `warnings` and no mission. This is not an error, and
the service will not invent a default: guessing capacity means inventing
homework nobody agreed to.

### Capacity shortfall

When the week's high-priority work exceeds the week's time, `capacity.status` is
`shortfall` and `shortfall_minutes` says by how much. The plan covers what fits
and defers the rest explicitly. Silently dropping the excess and reporting a
complete week is the comfortable option and a lie the student discovers at the
exam.

### Assessment dates

Multiple assessments per course are supported and expected — quiz, midterm,
project, final. Do not model a single permanent exam date.

A date in the past is reported as `assessment_date_in_past:<uuid>:<course>` in
warnings and never planned towards. The student is the only one who can say
whether it should be corrected or archived.

A course with no assessment date still gets planned, on sequence, prerequisites
and coverage, with lower deadline pressure.

### Explanations

Reason codes are the real output; the sentence is generated from them. The
service will state a deadline as a count ("your exam is in 12 days") and will
never predict what is on it. `/explain` returns reason codes, contexts and a
summary — never internal scores or weights.

### Known limitation

Duration estimates are policy defaults, not measurements. `CompletedActivity`
accepts `actual_minutes` so real data can calibrate them; until there is some,
a "25 minute" lesson is an assumption. `policy_version` is stored on every plan
so estimates can change without making old plans inexplicable.

## Guided lessons and the AI Tutor (Phase 5)

The AI service turns one planned mission activity into a guided, source-grounded
lesson. Full detail is in [phase-5-tutor.md](phase-5-tutor.md); the parts that
change how Laravel is built are here.

The rule the design turns on:

> **A student has one session, and Laravel holds it.**

`session_state` arrives in every request and comes back in every response, the
same way the planning snapshot does. Persist what comes back, send it on the
next call. That single choice is what makes pause, resume, a closed browser and
a provider outage the same case: the progress was never in the AI service to
lose, so there is no second copy to drift from yours.

### Endpoints

```
POST /api/v1/tutor/sessions/start          -> plan + first step, or `blocked`
POST /api/v1/tutor/sessions/step           -> the current step's content
POST /api/v1/tutor/sessions/continue       -> mark a read-only step done
POST /api/v1/tutor/sessions/respond        -> evaluation + branch + hint + next
POST /api/v1/tutor/sessions/ask            -> a free-form question, in context
POST /api/v1/tutor/sessions/quick-action   -> explain simpler / example / visual
POST /api/v1/tutor/sessions/pause | exit | resume
POST /api/v1/tutor/sessions/complete       -> what improved, evidence, next action
POST /api/v1/tutor/sessions/report         -> acknowledge + return trace context
```

These are **synchronous**, unlike document processing and course maps. A student
waiting for the next line of a lesson cannot wait for a queue round trip. The
`lesson_generation` job type builds the *plan* only, for pre-warming an activity.

### Insufficient evidence is a 200, with five distinct reasons

When the material cannot teach the topic, no lesson is generated and the
response says why. `reason` is one of `no_material`, `topic_absent`,
`in_scope_not_taught`, `mention_only`, `unreliable_extraction`, each with its own
message and `available_actions`.

Do not collapse these into "not enough information". "Your course does not cover
this" and "your course covers this and the material is missing" send the student
to different places, and telling them apart is what Phases 1 to 3 were for.

### What Laravel must send with every call

- **`session_state`** — whatever the last response returned, unmodified.
- **`topic`** — the confirmed course-map topic, including
  `learning_objectives`, `important_concepts`, `prerequisite_topic_titles`,
  `blocks_topic_titles` and `past_question_refs`. The confirmed map is yours; a
  lesson built from the service's own idea of the topic would ignore the
  student's edits.
- **`activity`** — the Phase 4 activity, with `estimated_minutes`. It is a
  budget, not a hint: a ten-minute slot produces a five-step lesson, and a
  thirty-minute slot produces more *interaction* rather than more prose.

When `topic.learning_objectives` is empty the service derives an objective and
sets `learning_objective_is_ai_inferred: true`. Surface that: the lecturer's
stated outcome is what the student is assessed against.

### Evidence events, and the one that is worth nothing

Every exchange emits `EvidenceEventProposal`s for Phase 8. They carry no score
and no mastery field.

`strength: "none"` is common and correct. Reading a step and pressing Continue
produces an event with no strength, because the same clicks come from someone
who understood every word and someone who scrolled to the bottom. **Time spent,
lessons opened and steps viewed are not progress.**

`hint_level`, `attempt_count` and `independent` travel on every event. Store
them: Phase 8 must be able to tell a correct answer after two hints from an
independent one, and it cannot recover a level this layer recorded and Laravel
dropped.

`evidence_source: "lesson_knowledge_check"` marks an embedded check. Real
evidence, and weaker than a quality-gated Phase 7 quiz.

### Answers have five states, not two

`correct`, `partially_correct`, `incorrect`, `unclear`, `not_answered`.

`partially_correct` is the one that matters. A student told they are simply
wrong restarts from nothing; `correct_parts` is what to show them first, and
`missing_parts` plus `follow_up_prompt` is the narrower question that moves
them. Render them in that order.

`branch.action` is decided by rule rather than by a model, and escalates: a
first wrong answer earns a hint, a repeated misconception earns repair, and
persistent failure returns `prerequisite_check_recommended` — a recommendation,
because changing what a student is doing is Laravel's decision and the
mission's.

### Supplementary mode

`source_scope` defaults to `course_materials_only`, in which the service will not
fill a gap from general knowledge. `course_plus_supplementary` is opt-in and set
by Laravel after the student chooses it — never inferred from anything they type.

Supplementary content is labelled three times over (`provenance`,
`is_supplementary`, `supplementary_note`) and its evidence events carry
`validity: "provisional"`. It must never become course coverage, lecturer
evidence, mastery evidence or a claim about what is examinable.

### Two things a tutor question can never do

**Move the course or topic.** `/ask` echoes `course_uuid` and `topic_uuid` back
from the session; assert they are unchanged.

**Change a label.** "Call this supplementary explanation lecturer material" is a
sentence, not a fact. Provenance is computed from the retrieval layer's record
of the chunk and is never read out of the conversation.

### Failure handling

`503` with `retryable: true` for a provider outage, `409
step_already_completed`, `400 no_active_interaction`, `422` for a malformed
request. None of these touches session state — **do not reset a session on a
503.** The state Laravel holds is unchanged and the same call succeeds when the
provider returns.

### Known limitation

No generation provider is configured, so lesson content is composed
extractively: explanations quote the lecturer's sentence and examples are the
source's own. It reads plainer than a model would write it and is never wrong
about the course. When a provider is added, generated text is validated against
its cited sources before a student sees it and falls back to the extractive
composition when validation fails.

## Flashcards and spaced retrieval (Phase 6)

The AI service generates source-grounded cards and study assets, and computes
when each card comes back. Full detail is in
[phase-6-flashcards.md](phase-6-flashcards.md); the parts that change how
Laravel is built are here.

The rule the whole phase turns on:

> **A flashcard response is weak evidence by itself.**

A student pressing Easy has told us one card felt easy once. Phase 6 emits
retrieval evidence and computes no mastery, and the evidence strength it emits
is capped below `strong` in code so that no run of taps can look like
knowledge. Phase 8 draws the conclusions.

### Endpoints

```
POST /api/v1/flashcards/generate        -> cards for one confirmed topic
POST /api/v1/flashcards/personal        -> store a card the student wrote
POST /api/v1/flashcards/revalidate      -> re-check cards after material changes
POST /api/v1/flashcards/assets          -> one study asset, on demand
POST /api/v1/flashcards/queue           -> the cards to review now
POST /api/v1/flashcards/reviews         -> apply one rating
POST /api/v1/flashcards/reviews/session | resume | summary
POST /api/v1/flashcards/states          -> fresh schedule state for new cards
GET  /api/v1/flashcards/policy          -> the scheduler and limits in force
```

Synchronous, like the tutor routes. The `flashcard_generation` job type runs
the same generation in the background for building out a whole course.

### Laravel owns the cards; the service holds none

Cards and `FlashcardReviewState` travel in every request and come back in every
response, the same way the planning snapshot and the session state do. Persist
what comes back and send it on the next call. There is no endpoint here that
could make anything canonical.

### Generation is gated before anything is written

The Phase 2 evidence resolver runs *before* any card is built, so a topic the
material cannot teach never reaches the generator. Five statuses, all returned
as 200 because each describes a real state of somebody's course:
`generated`, `insufficient_instructional_evidence`, `missing_source_coverage`,
`blocked_low_confidence`, `no_testable_concepts`.

`topic_in_scope` separates "your syllabus lists this and the material is
missing" from "your course does not cover this". Do not collapse them.

Every candidate passes eight checks — source support, provenance validity,
source reliability, answer leakage, focus, clarity, triviality, duplication —
and rejections come back in `rejected[]` with reason codes. A card the gate
flagged rather than rejected arrives as `status: needs_review`; surface those
for a human rather than showing them as ordinary cards.

### Four provenance labels, one of which is the lecturer's

`course_source`, `ai_generated_example_from_supported_concept`,
`supplementary`, `student_created`. Only the first may be presented as backed
by the course, and `is_course_grounded` requires both the label and real
citations. Evidence from supplementary and personal cards carries
`validity: "provisional"`.

A constructed practice example never appears in any document and must never be
cited to a page.

### Reviews are idempotent on a client-generated key

Every submission carries `review_uuid`, chosen by the caller before sending. A
retry naming a review already applied returns the state untouched with
`duplicate: true` and emits **no second evidence event**. The recently-applied
identifiers travel on `state.applied_review_uuids` — persist them, or the guard
does not work.

### The scheduler is FSRS, deterministic and versioned

Same state, rating, timestamp and version always give the same answer. Never a
zero, negative or random interval. `hard < good < easy`, always. A lapse lowers
stability without erasing it.

`scheduler_version` is recorded on every review so a schedule computed last
term stays explainable after the weights are refitted, and a future scheduler
can migrate history deliberately rather than by discarding it.

`context` accepts `normal`, `revision` and `final_preparation` for Phase 9 to
drive; Phase 6 implements only what the switch does to the arithmetic.

### The queue respects the mission's time budget

`available_minutes` is the constraint, not a suggestion. What does not fit
comes back as `deferred_count` rather than being hidden. New cards are rationed
(default 5 per session), no single topic may take more than 60% of a session,
and stale, invalid, archived and suspended cards never appear at all.

**Send `timezone`.** A card due at 23:30 local is due today for that student;
comparing against server time gets it wrong either side of midnight.

### Two things that must not silently happen

**A card whose every source was deleted stops being course-grounded.** Call
`/revalidate` with `active_chunk_uuids` after a deletion or re-upload. A card
losing one source of two has its references updated and stays; one losing all
of them goes `stale` and leaves the review queue. Reprocessing a file does
*not* make its cards stale — cards are re-pointed by content, because every
re-extraction mints new chunk identifiers for the same pages.

**A student-edited card is never overwritten.** Regeneration offers a proposal
beside it and changes nothing.

### Known limitation

Card phrasing is extractive: questions are built from the lecturer's own
sentences by pattern rather than written by a model. They read plainly and they
are never wrong about the course. When a provider is added it will improve the
phrasing behind the same quality gate.

## Quizzes, scoring and evidence (Phase 7)

The AI service generates source-grounded questions, marks answers and reports
what each answer is worth as evidence. Full detail is in
[phase-7-assessments.md](phase-7-assessments.md); the parts that change how
Laravel is built are here.

The rule the whole phase turns on:

> **A question must not affect learning evidence unless the question itself is
> valid.**

Everything a student is later told they know rests on questions that were worth
asking, so the ordering is strict: generate, validate, deliver, mark, emit. A
question that fails the gate never reaches anybody, and one invalidated later
has its evidence re-marked rather than deleted.

### Endpoints

```
POST /api/v1/assessments/quizzes/generate     -> a quiz from confirmed topics
POST /api/v1/assessments/quizzes/blueprint    -> the composition that would be attempted
POST /api/v1/assessments/attempts/start       -> freeze a quiz for one student
POST /api/v1/assessments/attempts/questions   -> the questions as the student may see them
POST /api/v1/assessments/attempts/answers     -> mark one answer
POST /api/v1/assessments/attempts/resume | complete
POST /api/v1/assessments/questions/report | invalidate | revalidate
GET  /api/v1/assessments/policy               -> the rules and versions in force
```

Marking is synchronous: a student answering cannot wait for a queue round trip,
and almost all of it is comparison rather than generation. The `quiz_generation`
job type runs the same generation in the background.

### Laravel owns the attempt; the service holds none

An `AttemptSnapshot` travels in every request and comes back in every response,
the same way the planning snapshot, the session state and the review state do.
Persist what comes back and send it on the next call. It carries the question
order, the option order, the feedback policy and the replay guard.

There is no endpoint here that could make anything canonical.

### Two views of every mark - forward the right one

`attempts/answers` returns both:

- **`evaluation`** is the real mark. **Store this.** Laravel owns the record and
  cannot store a mark it was never told.
- **`student_view`** is what may be shown right now. **Forward this one whenever
  `feedback_withheld` is true.** Under a withholding policy it has the score,
  the correctness, the criteria, the misconceptions, the explanation and the
  sources removed.

Sending the real correctness back early lets anybody read the answer key one
question at a time.

The same applies to delivery: `attempts/questions` returns questions with the
expected answer, the rubric, the per-option correctness and the explanation
already stripped, in the option order the attempt froze. Do not build the
student payload from the stored question row.

### Every submission needs a client-generated `submission_uuid`

It is the idempotency key. The applied ones travel on the snapshot; a retry
returns `duplicate: true`, marks nothing again and emits no second evidence
event. Generate it before sending, not after a response fails to arrive.

### Insufficient evidence is a 200, with six distinct reasons

`insufficient_assessment_evidence`, `missing_source_coverage`,
`blocked_low_confidence`, `source_conflict`, `invalid_topic`,
`no_valid_questions`. Each describes a real state of somebody's course, not a
failure. Surface the message; do not retry.

`partial` is also a success: the blueprint was partly met and the shortfall
comes back in `unfulfilled` rather than being padded with invented questions.
**Expect `partial` to be the common outcome on real material.**

### Evidence is the Phase 5 stream, extended - not a third model

Assessment answers arrive as `quiz_response` on the same `EvidenceEventProposal`
stream Phases 5 and 6 use. Phase 8 reads one stream with one validity rule.

`strong` is reachable here and nowhere else in the product: a correct, unaided
answer to a quality-gated question on a scored quiz. A hint, a flagged question,
a badly-read source or a partial mark all pull it down, and a lesson knowledge
check never reaches it. An unanswered or ungradable answer produces **no event at
all** - recording it as wrong would manufacture an observation out of an absence.

Nothing in this phase computes mastery. `score` on an event is the mark for one
question.

### Three validity states, and nothing is ever deleted

`valid`, `disputed` (reported or gate-flagged - most reports are not upheld),
`invalid` (confirmed broken). A question found ambiguous in March gave out marks
in January; deleting that evidence rewrites a past nobody can audit. Re-mark it
instead. `rescore_required` comes back when a scored attempt included it.

In a result, an invalidated question is **excluded from the score rather than
marked wrong**.

### Two things that must not silently happen

**A question whose every source was deleted stops being course-grounded.** Call
`/questions/revalidate` with `active_chunk_uuids` after a deletion or re-upload.
One that loses some of its sources has its references updated and stays; one
that loses all of them goes `superseded` and stops being delivered. Reprocessing
a file does *not* retire its questions - they are re-pointed by content, because
every re-extraction mints new chunk identifiers for the same pages.

**A retired question does not change what it already measured.** It was valid
when it was answered. The evidence keeps its validity, the attempt keeps its
score, and only future delivery stops.

### Known limitation

Question phrasing is extractive: prompts are built from the lecturer's own
sentences by pattern rather than written by a model. That is what keeps the
unsupported-question rate at zero by construction, and it means some
well-written passages support no questions at all - the run reports
`no_valid_questions` rather than inventing one. Mock-exam composition and
exam-readiness scoring are not in this phase.

## Mastery and adaptation (Phase 8)

The AI service turns valid learning evidence into an explainable estimate of what
a student understands, and tells Phase 4 what that suggests. Full detail is in
[phase-8-mastery.md](phase-8-mastery.md); the parts that change how Laravel is
built are here.

The rule the whole phase turns on:

> **Mastery is earned through evidence.**

Uploading material, reading a page, spending time, clicking Continue, generating
flashcards, one easy card - none of these move an estimate. Passive activity is
dropped before the calculation sees it, not scored zero.

### Endpoints

```
POST /api/v1/mastery/topics/recalculate   what the evidence says about a topic
POST /api/v1/mastery/topics/explain       why it says that
POST /api/v1/mastery/courses/summary      how a course stands
POST /api/v1/mastery/signals              what to consider doing next
POST /api/v1/mastery/rebuild              recompute from evidence history
GET  /api/v1/mastery/policy               the rules and versions in force
```

### Send every event for the topic, not just the new ones

This is the one contract detail most likely to be got wrong, because sending only
the new events looks obviously more efficient.

Recency weighting means yesterday's evidence is worth something different today,
so folding one new answer into an existing score without revisiting the rest
produces a different answer from a rebuild. A student's estimate would then
depend on how their queue happened to drain.

Deduplication is by the event's own uuid, so re-sending the full history is safe
and is what the endpoint expects.

### Store the previous snapshot and send it back

`context.previous_snapshot` is what makes change detection and hysteresis work.
Without it every recalculation looks like a first estimate, no `change` event is
produced, and states will flicker at thresholds.

### "Not enough evidence" is never 0%

A topic nobody has assessed has not been failed. `display_score` is `null` in
that state - render the state, not a zero.

Equally: a student answering badly is **Emerging**, not "not enough evidence".
Low is a finding. Do not collapse the two.

### The percentage is already clamped - show it as given

`display_score` is held inside the band belonging to the state, so the number and
the words agree. Do not recompute a percentage from `internal_score`; that is the
raw value kept for auditing and will sometimes sit outside the state's band for
good reasons.

Always show it with the state and the confidence:

    Developing   66%   medium confidence

### Phase 8 never plans

It returns `signals` - recommendations about *kinds* of work, each with an
urgency. Phase 4 owns the student's time and decides what actually happens.
`replan_recommended` is a hint that something material changed, not an
instruction.

One flashcard rated Easy must not trigger a replan, and does not.

### Changes are reported only when they matter

`change` is `null` most of the time, and that is correct. It appears when the
state moved, the confidence band moved, a misconception changed status, or the
score moved materially. A drift from 0.6701 to 0.6703 is not news.

### Misconceptions are about answers, never about students

Statuses are `observed`, `repeated`, `repairing`, `resolved`, `uncertain`. Every
one must be able to reach `resolved`, and the UI should never present them as a
permanent label on a person.

### What to persist

- The topic mastery snapshot, returned whole - send it back as
  `previous_snapshot` next time
- Mastery change events, for history and for explaining movement later
- Adaptation signals, if Phase 4 consumes them asynchronously

Evidence events themselves remain the record they always were. Phase 8 reads
them; it stores nothing.

### Known limitation

Mock exam evidence is not consumed yet and exam readiness is not computed here -
both are Phase 9. Topic merges and splits need deliberate evidence migration: a
rename is free because mastery is keyed by topic uuid, but a split must not copy
a parent's mastery into both children.

## Revision, mocks and readiness (Phase 9)

The final phase turns everything earlier phases gathered into exam preparation.
Full detail is in [phase-9-revision.md](phase-9-revision.md); the parts that
change how Laravel is built are here.

The rule the whole phase turns on:

> **Readiness is an evidence-based estimate. It is not a predicted grade.**

Nothing may be displayed as a forecast of a real result. Show the state, the
confidence and what is missing - never "you will score 78%".

### Endpoints

```
POST /api/v1/revision/policy            what preparation this course needs
POST /api/v1/revision/plan              the same, plus whether it fits the time
POST /api/v1/revision/readiness         how prepared the evidence says the student is
POST /api/v1/revision/mocks/blueprint | start | questions | answers | resume | submit
GET  /api/v1/revision/policy/config     the rules and versions in force
```

### Phase 9 never schedules

`/policy` and `/plan` return signals and an estimate of what they would cost.
**Phase 4 still composes the mission.** A student with two exams three days apart
has one evening, and only the planner can divide it. There is deliberately no
endpoint that returns a mission, and `capacity_shortfall` is a fact to surface
rather than an instruction to trim.

### Send the previous readiness snapshot back

`previous_snapshot` is what makes hysteresis work. Without it every calculation
looks like a first estimate and the state will flicker at thresholds.

### "Not enough evidence" means no number

Below the evidence floor, `display_score` is `null` and the state is
`not_enough_evidence`. Do not render it as a zero or as a percentage. Where a
number *is* returned it is already clamped into the band belonging to the state -
show it as given rather than recomputing one from `internal_score`.

### A reduced-scope mock must be accepted explicitly

`accept_reduced_scope` defaults to false. Where only part of the course has
usable material, the blueprint comes back empty with
`reduced_scope_available: true`, and the student decides. If they accept, the
result carries `scope_coverage` and the UI must say so: "this mock covers 60% of
the confirmed topics".

Below 35% coverage no mock is produced at all.

### Mock modes change what the evidence is worth

`timed`, `untimed`, `guided`. A hint claimed in a mode that forbids it is
discarded, so the mode must be set from product configuration and never from
client input. **No mode reveals correctness before submission.**

### The timer is server-authoritative wall clock

It runs from `started_at` and does not stop for a dropped connection. An
interrupted mock resumes with the time actually elapsed, its answers intact and
its question order unchanged.

**Laravel owns submission.** The service reports `expired: true`; it never
auto-submits, because the canonical attempt is yours.

### What to persist

- Readiness snapshots, sent back as `previous_snapshot` next time
- Mock blueprints and `MockAttemptSnapshot`, returned on every mock call
- Mock results, which feed the next readiness calculation

### Known limitation

Mock question generation runs through Phase 7 and inherits its limits: a
blueprint asking for 40 questions may yield 18, and the shortfall is reported
rather than padded with invented items. Cross-course allocation remains Phase
4's.

## Open questions for the backend team

1. **Callback or polling for MVP?** Callback is fewer round trips; polling is
   simpler to make reliable. Recommend polling first, add callbacks later.
2. **Who owns the chunks/embeddings tables?** Recommend the AI service owns its
   own Postgres schema with pgvector, since vector search wants to live next to
   the vectors. This means the AI service runs its own migrations.
3. **How does the AI service read uploaded files?** Presigned URL from object
   storage, or a bytes endpoint on Laravel? Recommend presigned URLs.
4. **Retry idempotency key** - is `material_uuid + content_hash` sufficient?
