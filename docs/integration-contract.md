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

## Open questions for the backend team

1. **Callback or polling for MVP?** Callback is fewer round trips; polling is
   simpler to make reliable. Recommend polling first, add callbacks later.
2. **Who owns the chunks/embeddings tables?** Recommend the AI service owns its
   own Postgres schema with pgvector, since vector search wants to live next to
   the vectors. This means the AI service runs its own migrations.
3. **How does the AI service read uploaded files?** Presigned URL from object
   storage, or a bytes endpoint on Laravel? Recommend presigned URLs.
4. **Retry idempotency key** - is `material_uuid + content_hash` sufficient?
