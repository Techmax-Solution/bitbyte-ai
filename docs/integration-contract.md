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

## Open questions for the backend team

1. **Callback or polling for MVP?** Callback is fewer round trips; polling is
   simpler to make reliable. Recommend polling first, add callbacks later.
2. **Who owns the chunks/embeddings tables?** Recommend the AI service owns its
   own Postgres schema with pgvector, since vector search wants to live next to
   the vectors. This means the AI service runs its own migrations.
3. **How does the AI service read uploaded files?** Presigned URL from object
   storage, or a bytes endpoint on Laravel? Recommend presigned URLs.
4. **Retry idempotency key** - is `material_uuid + content_hash` sufficient?
