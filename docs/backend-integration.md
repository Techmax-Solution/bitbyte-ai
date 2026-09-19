# Integrating with the BitByte AI service

Written for the backend team. Everything needed to call the AI service, plus the
handful of behaviours that will look like bugs and are not.

## Connection details

| | |
| --- | --- |
| **Base URL** | `https://bitbyte-ai-api.bluecliff-755e93ee.polandcentral.azurecontainerapps.io` |
| **Auth header** | `X-Internal-Key: <SENT SEPARATELY>` |
| **Browsable API** | `<base-url>/docs` |
| **Liveness** | `<base-url>/health` — no key required |
| **Readiness** | `<base-url>/ready` — no key required |

The key is sent through a different channel from this document on purpose.
Together they are full access to the service, and documents get forwarded.

**Check connectivity before anything else:**

```bash
curl https://bitbyte-ai-api.bluecliff-755e93ee.polandcentral.azurecontainerapps.io/ready
```

Expected:

```json
{"status":"ready","environment":"production",
 "checks":{"database":"ok","embeddings":"configured","ocr":"ok"}}
```

Neither health route needs the key, so this works from any machine on any
network. A `503` names which dependency is broken — report it rather than
debugging your own side. If this returns `200`, connectivity is fine and
anything failing afterwards is request shapes.

## Calling it from Laravel

```php
// config/services.php
'ai' => [
    'url' => env('AI_SERVICE_URL'),
    'key' => env('AI_SERVICE_KEY'),
],
```

```php
$response = Http::withHeaders(['X-Internal-Key' => config('services.ai.key')])
    ->timeout(120)
    ->post(config('services.ai.url') . '/api/v1/mastery/topics/recalculate', $payload);
```

Two things worth setting deliberately.

**Raise the timeout.** Laravel's HTTP client defaults to 30 seconds. Most
endpoints answer in milliseconds, but document processing and quiz generation
can take longer.

**Keep the URL and key in config, not inline.** Both will change - the key if it
is ever rotated, the URL when the service moves to its permanent home.

### If PHP cannot verify the certificate

On Windows, PHP often ships without a CA bundle, so `cURL error 60: SSL
certificate problem` appears for every HTTPS site, not this one specifically.
Fix it properly rather than disabling verification:

1. Download `https://curl.se/ca/cacert.pem`
2. Save it, for example `C:\php\extras\ssl\cacert.pem`
3. In `php.ini`: `curl.cainfo` and `openssl.cafile` both pointing at it
4. Restart PHP

**Do not use `'verify' => false`.** It turns off certificate checking entirely,
tends to survive into production, and removes the protection HTTPS exists to
provide.

## What this environment is

A **disposable integration environment**. It runs on a subscription with finite
credit, and its Redis has no persistence, so a restart drops anything queued.

Fine for wiring up the integration and for demos. **No real student data.**

---

# Part 2 — Calling the service

## Authentication

Every route under `/api/v1` requires `X-Internal-Key`. `/health` and `/ready` do
not. The frontend never calls this service directly — Laravel is the API
boundary.

## The endpoint map

```
POST /api/v1/jobs                              queue a background job
GET  /api/v1/jobs/{uuid}                       poll job status
POST /api/v1/jobs/{uuid}/cancel

POST /api/v1/retrieval/search                  hybrid search over course material
POST /api/v1/retrieval/answer                  answer grounded in the material

POST /api/v1/course-map/propose                propose a course map
POST /api/v1/course-map/diff                   what changed since last time

POST /api/v1/planning/plan                     a study plan
POST /api/v1/planning/mission                  Today's Mission
POST /api/v1/planning/recover                  recover a missed mission
POST /api/v1/planning/diff | explain
GET  /api/v1/planning/policy

POST /api/v1/tutor/sessions/start | step | respond | continue
POST /api/v1/tutor/sessions/ask | quick-action | pause | resume | complete | exit
POST /api/v1/tutor/sessions/report

POST /api/v1/flashcards/generate | personal | revalidate | assets
POST /api/v1/flashcards/queue | reviews | states
POST /api/v1/flashcards/reviews/session | resume | summary
GET  /api/v1/flashcards/policy

POST /api/v1/assessments/quizzes/generate | blueprint
POST /api/v1/assessments/attempts/start | questions | answers | resume | complete
POST /api/v1/assessments/questions/report | invalidate | revalidate
GET  /api/v1/assessments/policy

POST /api/v1/mastery/topics/recalculate        what the evidence says about a topic
POST /api/v1/mastery/topics/explain            why it says that
POST /api/v1/mastery/courses/summary           how a course stands
POST /api/v1/mastery/signals                   what to consider doing next
POST /api/v1/mastery/rebuild                   recompute from evidence history
GET  /api/v1/mastery/policy
```

Full request and response shapes are at `/docs` on the running service. The
per-phase contracts are in [integration-contract.md](integration-contract.md).

## A first smoke test, in order

1. `GET /health` — the process is up.
2. `GET /ready` — it can actually work.
3. `POST /api/v1/jobs` with a `document_processing` job for one real PDF, then
   poll `GET /api/v1/jobs/{uuid}` until it finishes.
4. `POST /api/v1/retrieval/search` for something the PDF actually covers. If this
   returns nothing, stop here — everything downstream depends on it.
5. `POST /api/v1/course-map/propose`.
6. Confirm the map on your side, then `POST /api/v1/planning/mission`.

Do not skip to step 6. Every later phase refuses to invent content, so a broken
step 3 makes steps 4–6 return honest emptiness that looks like a bug.

---

# Part 3 — Five behaviours that are not bugs

These are the ones that cost a day if nobody says them in advance.

**A gap is a 200, not an error.** `insufficient_assessment_evidence`,
`missing_source_coverage`, `blocked_low_confidence`, `source_conflict`,
`invalid_topic`, `no_valid_questions` are all successful responses describing a
real state of somebody's course. Surface the message; do not retry. Retrying
hammers the service for content that cannot exist.

**`partial` is success and is the common case.** On real material, quiz
generation usually cannot fill the whole blueprint, and the shortfall comes back
in `unfulfilled` rather than being padded with invented questions. Six good
questions beat ten with four made up.

**"Not enough evidence" is never 0%.** A topic nobody has been assessed on has
not been failed. `display_score` is `null` in that state, deliberately. Do not
render it as zero.

**State must round-trip.** The planning snapshot, tutor session state, flashcard
review state and `AttemptSnapshot` all come back in responses and must be sent on
the next call. Attempts lose their question order and their replay guard
otherwise.

**Two views of a quiz mark.** `POST /attempts/answers` returns both:

- `evaluation` — the real mark. **Store this.**
- `student_view` — what may be shown now. **Forward this whenever
  `feedback_withheld` is true.**

Getting that backwards sends the answer key to the browser one question at a
time.

---

# Part 4 — What Laravel must persist

**Evidence events, from day one.** Phases 5, 6 and 7 each return
`evidence_events` in their responses — every lesson answer, card review and quiz
answer. Phase 8 reads them back to compute mastery. If they are not stored from
the first day of testing, that history is simply gone and mastery has nothing to
compute from.

Also persist: the confirmed course map, the planning snapshot, session and
attempt state, flashcard review state, and mastery snapshots (send the previous
one back on the next recalculation so state changes can be detected).

## Idempotency

Client-generated, and generated **before** sending, not after a response fails to
arrive:

- `submission_uuid` on every quiz answer
- `review_uuid` on every flashcard rating

A retry returns `duplicate: true`, marks nothing again and emits no second
evidence event.

---

# Part 5 — Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `cURL error 60` / certificate problem | PHP has no CA bundle - see the setup section above |
| Connection times out | Outbound HTTPS blocked by a corporate proxy or firewall |
| 401 `invalid_internal_key` | Key does not match, or the header name is misspelled |
| 404 on every route | Missing the `/api/v1` prefix |
| 422 | Request shape is wrong - check `/docs` for the exact model |
| 503 on `/ready` | Database or embeddings unavailable; the body names which. Report it |
| Request times out after 30s | Laravel's default HTTP timeout - raise it for slow endpoints |
| Retrieval returns nothing | Nothing indexed yet; upload and process a document first |
| Everything says "not enough evidence" | Same cause as above, one layer up |
| Worked yesterday, not today | Check `/ready` first - it isolates the service from your side |

## Not yet available

- `mock_generation` is a declared job type with **no handler**. Enqueueing it
  fails cleanly with `no_handler_registered` and `retryable: false`. Do not send
  it yet.
- Exam readiness and mock exam composition are Phase 9 and do not exist.
- Text generation runs through a stub, so question and card phrasing is built
  from the lecturer's own sentences rather than written by a model. That is what
  keeps content grounded; it also means some well-written passages support no
  questions at all.
