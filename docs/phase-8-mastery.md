# Mastery, evidence and adaptation (Phase 8)

The AI service turns valid learning evidence into an explainable estimate of what
a student currently understands, and tells Phase 4 what that suggests. Laravel
owns the evidence records and the persisted snapshots.

## The rule that shapes everything

> **Mastery is earned through evidence.**

Uploading material, reading a page, scrolling, spending time, completing
onboarding, clicking Continue, generating flashcards, one easy card, one lucky
answer — **none of these are evidence of understanding**, and none of them may
move an estimate. Only a demonstrated response can.

Passive activity is dropped before the calculation sees it. Not scored zero:
dropped. A step that was read is not a wrong answer.

## Mastery is not a grade

It is an estimate of topic understanding from the evidence available. It is not a
university grade, not a predicted exam score, not an ability label, and not a
permanent judgement about anybody.

Nothing in this phase may produce "you are an 82% student" or "you are bad at
databases". What it produces is:

> **SQL Joins — Developing, 66%, medium confidence**

## Endpoints

```
POST /api/v1/mastery/topics/recalculate   what the evidence says about a topic
POST /api/v1/mastery/topics/explain       why it says that
POST /api/v1/mastery/courses/summary      how a course stands
POST /api/v1/mastery/signals              what the evidence suggests doing next
POST /api/v1/mastery/rebuild              recompute from evidence history
GET  /api/v1/mastery/policy               the rules and versions in force
```

Every route is a pure function of its request. Evidence arrives in the call, the
snapshot leaves in the response, nothing is stored here.

**Send every event for the topic, not only the new ones.** That looks wasteful
and is the only way the answer stays stable: recency weighting means yesterday's
evidence is worth something different today, so folding in one new answer without
revisiting the rest would make a student's estimate depend on how their queue
happened to drain.

## What it consumes

One evidence stream, not three. Phases 5, 6 and 7 all emit
`EvidenceEventProposal`; Phase 8 normalises it and reads each phase's own fields
from where that phase puts them — a lesson's hints and attempts, a flashcard's
elapsed hours and rating, a quiz's partial credit and question quality.

Nothing is discarded in normalising: `source_metadata` keeps the originating
phase's fields, so an estimate stays auditable.

**Deduplication is by `source_event_uuid`.** A retried submission must not be
counted twice, and counting it twice would be completely invisible.

## The five states

| State | Meaning |
| --- | --- |
| `not_enough_evidence` | Nobody has asked. **Not** a score of zero |
| `emerging` | Early evidence, substantial gaps, inconsistent |
| `developing` | Real understanding, gaps remain, limited transfer |
| `secure` | Repeated success, reasonable independence, across days |
| `strong` | Broad, repeated, independent, applied, survived a delay |

These are Phase 4's enum, imported rather than redefined. The planner already
declared them and already accepts them on its `TopicSnapshot`.

### Not enough evidence is the important one

A new topic must never display **0%**. It has not been failed; it has not been
asked about. `display_score` is `null` in that state, deliberately.

The distinction matters in the other direction too: a student who answers eight
questions badly is **Emerging**, not "not enough evidence". Low is a finding.
Reporting a struggling student as unassessed would hide the clearest signal the
system has that they need help.

## How the estimate is calculated

Deterministic and versioned. **No language model is asked how well a student
understands anything.** A model may later rephrase the reason codes into warmer
prose, but it may never decide them — otherwise the explanation and the
arithmetic could disagree, and only the explanation is visible.

Three separate things:

### 1. The score

A weighted mean of how right the answers were, where the weight says how
*informative* each answer was. Each event's weight is the product of named
factors:

```
validity × source × quality × difficulty × skill
        × independence × recency × retrieval spacing
```

Invalid evidence weighs zero. A disputed question weighs a quarter — reduced
rather than dropped, because most reports are not upheld and dropping them would
let any student delete inconvenient evidence by reporting the question.

### 2. The state

**Not read off the score.** It is gated on properties the score cannot express —
variety, independence, delayed retrieval, subskill coverage, distinct days.

This is the answer to "8/10 = 80% mastery". The same 8/10 means different things.
Ten easy questions answered correctly in one sitting produce an excellent score
and cannot reach Secure, because nothing in that evidence shows the knowledge
survived the afternoon.

Strong additionally requires application evidence and at least one delayed
retrieval. Perfect accuracy on recall alone will not reach it.

### 3. Confidence

A third axis, about the evidence rather than the student: how much there is, how
varied, how recent, how independent, how consistent, whether it covers the topic.

One correct hard answer might justify Developing at **low** confidence. Twelve
varied delayed successes justify **high** confidence whatever the score.

### The displayed percentage is clamped to the state's band

"Developing, 89%" invites "then why am I not Secure?" — and the real answer, that
the evidence covers one corner of the topic, is not what 89% conveys. So the
number shown is held inside the band belonging to the state. The raw
`internal_score` is untouched and remains what a rebuild is checked against.

## Subskills, and no false averaging

A topic is not one thing. Where the course map names subskills, each is estimated
on its own evidence using the same calculation, so a subskill and its parent can
never disagree about what the same evidence means.

INNER JOIN at 100% and LEFT JOIN at 20% is **not** SQL Joins at 60%. The 20% may
rest on one question and the 100% on twelve; averaging throws away the difference
between "weak" and "barely looked at", which are the two cases a student most
needs told apart.

A topic whose named subskills are mostly unevidenced **cannot be Strong**, however
good the evidence on the corner that was assessed.

### Source coverage is not mastery coverage

Whether the uploaded material explains a topic (Phase 3) and whether the student
has demonstrated they understand it (here) are different questions with different
answers. A topic can be thoroughly taught and entirely unassessed.

### When the course grows

If new material widens a topic — it covered INNER JOIN, now it covers LEFT JOIN
too — the student did nothing and their understanding did not change. **The target
moved.** Confidence drops and the state may too, and `scope_expanded` says why.

## Recency

Evidence loses influence by exponential decay, floored so it never disappears.
Knowledge does not vanish because nobody asked about it, so old evidence keeps
some weight forever and its age shows up mainly as **reduced confidence** rather
than a lower estimate.

Estimates are recomputed on events, not on a timer. Nothing changes a student's
displayed mastery merely because a day passed.

## Misconceptions

Tracked as `observed → repeated → repairing → resolved`, with `uncertain` for
confusions nobody has seen in a long time.

A misconception describes a pattern in answers, **never a property of a person**,
and must always be able to reach `resolved`. The path out is demonstrated:
correct answers on the same ground, after the last observation. Getting it right
once immediately after being corrected means `repairing`, not `resolved`.

A confusion inferred from a question later found invalid is discarded — that is
an accusation the evidence does not support.

## Adaptation signals

Phase 8 produces signals. **Phase 4 produces plans.** There is exactly one
planning engine, it already knows the student's available time and everything
else competing for it, and none of that is visible from here.

```
teach_foundation          prerequisite_review      targeted_practice
misconception_repair      increase_difficulty      schedule_delayed_retrieval
reduce_repetition         cumulative_review        needs_more_evidence
source_coverage_block     strong_topic_deprioritize transfer_practice
simpler_explanation       topic_retention_risk
```

Each carries an urgency so a planner choosing between them under a fixed budget
has something to sort by. The choice remains Phase 4's.

Three shapes worth naming:

**Good score, thin evidence** → `needs_more_evidence`, not re-teaching. The
student may already know it perfectly well; testing that is cheaper than teaching
it again.

**Strong recall, no application** → `transfer_practice`, not "teach the topic
again".

**Weak prerequisite** → the signal names the *prerequisite*, not the topic that
exposed it. More Normalization practice does not fix Functional Dependencies. An
inferred dependency pushes less hard than a lecturer-stated one, because a guess
should move a plan less than a fact.

## Change events and replanning

A change is reported only when something a person would notice moved: the state,
the confidence, a misconception's status, or the score by a material amount. A
drift from 0.6701 to 0.6703 is not news, and announcing it would train everyone
to ignore the announcements.

**One flashcard rated Easy does not rebuild a semester.** Replanning is expensive
and unsettling when it happens for no reason a student can perceive.

### Hysteresis

Entering a state requires a clearly better score than keeping one already held.
Without that gap a student near a boundary flickers Developing → Secure →
Developing with every answer, which reads as the system being arbitrary rather
than as their understanding being borderline.

## Explanations

Structured reason codes, produced by deterministic checks, assembled into a
sentence:

> SQL Joins moved from Developing to Secure, with medium confidence. That
> reflects recent answers correct without hints, an application question answered
> correctly and success repeated across several days. Still to come: parts of this
> topic have not been assessed.

Downward changes are stated neutrally. "Recent evidence on LEFT JOIN was weaker"
describes answers. "You are getting worse" describes a person, and is not
something this model is entitled to conclude.

Nothing infers intelligence, motivation, effort, personality or learning style.

## Recomputability

Given the same evidence, the same policy version and the same timestamps, the
result is identical. This is mandatory: an estimate that cannot be reproduced
cannot be defended when a student disputes it.

**An incremental update and a full rebuild produce the same snapshot.** Both run
the same calculation over the whole evidence set. The tempting optimisation —
folding new evidence into an existing score — breaks immediately, because recency
weighting means old evidence is worth something different today.

Every snapshot records `mastery_policy_version`, `weight_config_version`,
`recency_policy_version` and `confidence_policy_version`, plus an
`evidence_snapshot_hash` that distinguishes "the model changed" from "the evidence
changed".

Per-event contributions are kept, so a disputed estimate can be traced to exactly
which evidence produced it and which was excluded, and why.

## Configuration

Every weight and threshold lives in `app/mastery/policy.py`. No bare numbers
anywhere else in the package. Each is named, documented, versioned and covered by
a test.

## Security and privacy

- No raw student answers are logged or recorded in metrics. Counts, rates and
  enum names carry everything the measurements need, and a metrics table is
  exactly where a private answer ends up being kept for years by accident.
- No hidden reasoning is exposed.
- Nothing infers anything psychological from performance.
- Evidence from supplementary content stays identifiable and, by default,
  contributes nothing to course mastery.

## Known limitations

- **Mock exam evidence is not consumed yet.** The model is shaped to take it
  without redesign — `mock_exam` already weighs as a scored assessment type.
- **Exam readiness is not computed here.** Phase 8 supplies the inputs Phase 9
  will need; the score itself belongs there.
- **Self-assessment is not supported.** If the product later asks "do you know
  this topic well", it must be weighted as self-report, never as demonstrated
  evidence.
- **Topic merges and splits need deliberate evidence migration.** Mastery is
  keyed by topic UUID, so a rename is free. A split must not copy a parent's
  mastery into both children.
