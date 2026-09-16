# Week 0, in plain language

What got built in the first week of the AI service, why each piece exists, and
what it does not do yet. No prior knowledge of the codebase assumed.

---

## The short version

Week 0 built **plumbing, not intelligence**. There is no AI in it yet.

What exists is the pipe that all the AI work will flow through: a way for the
Laravel backend to hand over a slow task, have it done in the background, and
collect the result later. Plus the vocabulary — the shared words for things like
"where did this fact come from" and "this file was only half readable" — that
every later feature depends on.

---

## The problem being solved

Some of the work this service will do is slow. Reading a 60-page lecture PDF
takes seconds. Generating a quiz takes longer.

If Laravel asked for that work and waited for the answer, the student's browser
would sit there spinning. That is not acceptable, and the product requirements
say so directly: long AI operations must happen in the background with honest
progress states, and no AI operation may block the interface.

So the service needs a way to say: *"I have accepted this task. Here is a ticket
number. Come back later."*

That is what a **job queue** is.

---

## The four pieces

### 1. A waiting line for work

Laravel submits a task. The service writes it down, puts it in a line, and
immediately hands back a ticket number. Laravel walks away.

The line lives in **Redis**, a separate piece of software whose job is to
remember things quickly. Using Redis rather than ordinary program memory matters
for one reason: if the service restarts with twenty tasks waiting, those tasks
are still there afterwards. Nothing is silently lost.

### 2. A worker that does the tasks

A second program sits watching the line. When a task appears it takes it, does
the work, and writes down what happened.

It runs separately from the part that answers Laravel's web requests. The web
part stays fast and responsive; the worker grinds through slow work. Neither one
blocks the other.

### 3. A plug-in point for actual work

The worker does not know how to read a PDF or write a quiz. It only knows how to
run *something* and record the outcome.

Each kind of task registers its own function. Week 1 will add one that reads
PDFs. Week 5 will add one that generates quizzes. Neither requires changing the
worker — they just announce themselves and the worker finds them.

Right now there is one placeholder function that does nothing useful. It exists
to prove the pipe works.

### 4. Three things Laravel can ask for

Submit a task. Check on a task. Cancel a task. That is the entire surface between
the two services.

---

## The decisions that took real thought

Most of the week's code is straightforward. Three choices were not, and they are
worth understanding because they shape everything built later.

### Not every failure deserves a second try

If the AI model times out, trying again makes sense — it might work next time.

If somebody uploads an empty PDF, trying again is pointless. It will be empty all
three times.

So each failure is labelled: *worth retrying* or *do not bother*. A timeout gets
three attempts. An empty file fails immediately and says why.

Without this distinction, the service would waste triple the effort on files that
can never succeed, and students would wait three times as long to be told
something was wrong.

### A cancelled task must not run anyway

Picture a task sitting in the line. The student closes the page. Laravel says
cancel.

But the task is already in the queue and cannot easily be plucked out of the
middle.

So the check happens at the other end: when the worker picks something up, it
first asks *"was this cancelled while it waited?"* If so, it is dropped.

This is the kind of thing that is easy to miss and only shows up as work
mysteriously running after somebody cancelled it.

### "Half worked" is an honest answer, not a failure

A 50-page PDF where pages 3 to 5 are a blurry scan is neither a success nor a
failure. It is 47 good pages and an honest admission about three.

So there is a state called **partial**, and it counts as a kind of success. The
student is told: this worked, except these pages, which I could not read.

This one reaches far beyond the queue. The whole product depends on the system
being willing to say what it does not know — which pages were unreadable, which
topics lack evidence, which questions it cannot answer from the course material.
Building that in from the start is much easier than retrofitting honesty later.

---

## The vocabulary that got fixed

Alongside the plumbing, Week 0 settled the words the whole system will use. These
are small decisions that are expensive to change later.

**Where a fact came from.** Every claim the AI eventually makes must be traceable
to one of five origins: the lecturer's material, the student's own material, an
outside source, the AI's own inference, or — importantly — *not enough evidence
to say*. That last one is a legitimate answer, not an error.

**How confident the reading was.** Text pulled from a clean PDF is trustworthy.
Text pulled from a bad photograph may not be. Every piece of extracted text
carries a confidence score, and text below a threshold is barred from backing
anything that gets graded. Bad scanning must never quietly become an exam
question.

**Where exactly a fact lives.** Every extracted piece of text remembers which
file it came from and which page or slide. This is what makes a citation a real
citation — one the student can click and verify — rather than a vague claim.

---

## What was deliberately not built

No document reading. No AI calls. No search. No course maps, quizzes or mastery
tracking.

That is the plan working as intended. The pipe gets built first so that every
later feature inherits background processing, retries, cancellation and honest
failure states for free, instead of each one reinventing them.

---

## One thing worth recording

Every automated test passed while a real bug sat in the code.

The task's input — which file to process — was being dropped between Laravel
submitting it and the worker receiving it. Thirty tests were green, because they
all checked that the queue *mechanically* worked, and none checked that a task
could actually read the input it was given.

The bug surfaced within a minute of running the thing for real, end to end.

The lesson, recorded here because it will apply again: passing tests mean the
things you thought to check are working. Running the real thing is what tells you
whether you checked the right things. Both fixes now have tests of their own.

---

## Where things stand

Working and verified: the queue, the worker, retries, cancellation, honest
failure states, and the shared vocabulary. Thirty-two automated tests pass, and
the full path has been run live from submission to result.

Still outstanding: agreeing the integration details with the backend engineer,
and assembling a known test course whose correct answers are written down by
hand, so that quality can be measured rather than guessed at from Week 1 onward.

Next up is Week 1: reading PDFs, slide decks and Word documents while preserving
exactly which page or slide each piece of text came from.
