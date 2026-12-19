# Making the voice sound human: research and what it means for us

Collected 2026-12-19 from papers and vendor docs. Tags: **[M]** measured, **[V]** vendor
guidance or default without published numbers, **[O]** our own inference. Claims we
saw only in secondary sources are marked "unverified".

## What we measured on ourselves

From the live runs on 2026-12-19 (recorded speech, both providers):

- The turn ends about 0.8 s after the user stops (VAD hangover, the 0.5 s pause, the
  transcript).
- The first sound of a plain answer comes about 1.05 s after that (OpenAI;
  0.73 s with `gpt-realtime-2.1-mini`).
- So the real gap from the end of the user's speech to our first sound is about
  **1.6 to 1.9 s**.
- During a task the voice says "Sure, on it." and is then silent. The first "still
  working" line comes after 30 s, then every 90 s.

## 1. Gaps between turns

- [M] In 10 languages the modal gap is 0 ms, the median 100 ms, the mean 208 ms; every
  language is within about 250 ms of the mean. Confirmations come faster, non-answers
  slower. Stivers et al. 2009, PNAS. https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608
- [M] About 40% of speaker changes overlap; 70 to 82% of transitions are under 500 ms.
  A 500 ms silence threshold also fires on more than half of the mid-turn pauses.
  Heldner & Edlund 2010, J. Phonetics 38.
- [M] Listeners hear a "yes" after 600 ms and 1200 ms as less willing than the same
  "yes" at once (Roberts, Francis & Morgan 2006, Speech Communication 48). In phone
  calls, unwelcome answers outnumber welcome ones only once the gap passes about
  700 ms (Kendrick & Torreira 2015, Discourse Processes 52).
  https://eprints.whiterose.ac.uk/116177/
- [M] People plan their reply while the other is still talking: a word takes about
  600 ms to produce, a sentence about 1500 ms. Levinson & Torreira 2015.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC4464110
- [V] Targets from vendors: Daily aims for 800 ms from end of speech to first audio
  (https://daily-co.github.io/voice-ai-primer-web); Duplex wanted under 100 ms for
  simple replies and slightly *more* delay after a complex sentence
  (https://research.google/blog/google-duplex-an-ai-system-for-accomplishing-real-world-tasks-over-the-phone/).

**For us [O]:** our 1.6 to 1.9 s is past the point where a gap starts to mean
something. Aim for 800 ms or less, counted from the end of speech.

## 2. Knowing when the user is done

- [V] LiveKit's text turn detector (Qwen2.5-0.5B, 50 to 160 ms on CPU, 14 languages):
  99.3% of finished turns found, 85 to 96% of unfinished ones held. Defaults 0.5 s
  minimum and 3.0 s maximum wait.
  https://docs.livekit.io/agents/logic/turns/turn-detector.md
- [V] Pipecat Smart Turn v3: audio only, 8 MB, 12.6 ms on CPU, 23 languages, 81 to
  97% accuracy (English 94.7% in 3.1). Slovenian is not among them.
  https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/
- [M] Voice Activity Projection predicts both speakers' activity 2 s ahead
  (shift/hold F1 0.899; Ekstedt & Skantze 2022, https://arxiv.org/abs/2205.09812),
  but a model trained on one language does not carry over to others (Inoue et al.
  2024, https://arxiv.org/abs/2403.06487).
- [V] LiveKit starts the reply as soon as the final transcript arrives, before the
  turn is confirmed ("preemptive generation"), and throws it away if the user goes on.

## 3. Backchannels ("mm-hm") while the user talks

- [M] Backchannels are 19% of all utterances in Switchboard (Stolcke et al. 2000).
- [M, unverified] Ward & Tsukahara 2000: after at least 700 ms of speech, a stretch of
  low pitch (below the 26th percentile) for 110 ms or more, with no backchannel in the
  last 800 ms, invites one about 700 ms later.
- [M] Timing matters more than number: an agent that nodded as often but at random
  moments made speakers produce about twice the fillers and disfluencies (Gratch et al.
  2007, IVA).
- [M] Benefits are not guaranteed: in one study (n=101) neither a rule-based nor a
  learned backchanneling listener beat a rubber duck (Parreira et al. 2023,
  https://arxiv.org/abs/2301.06511).
- [M] Benchmarks find today's systems interrupt too eagerly and rarely backchannel
  (Talking Turns, Arora et al. 2025, https://arxiv.org/abs/2503.01174).

## 4. Interruptions

- [M] People settle overlap within 1 to 2 beats, about 180 to 360 ms (Schegloff 2000,
  via Gervits & Scheutz 2018). A common way out: finish to the next possible end, then
  yield.
- [V] LiveKit: an interruption needs 0.5 s of speech; after 2.0 s of silence without
  words it counts as a false alarm and the reply resumes.
  https://docs.livekit.io/agents/logic/turns/tuning.md
- [M] Deciding continuously between pause, continue and resume beat a one-shot
  barge-in decision (Selfridge et al. 2013, SIGDIAL, https://aclanthology.org/W13-4063/).

What we do (pause at 200 ms, backchannel words keep it going, "stop" or 3+ words cut,
trim to what was heard, resume on a false alarm) matches this.

## 5. The wait while the agent works

- [M] Nielsen's limits: about 1 s before flow of thought breaks, about 10 s before
  attention drifts; past 10 s show progress and a way out; when the total is unknown,
  say what is happening now.
  https://www.nngroup.com/articles/response-times-3-important-limits/
- [M] "Uh" and "um" announce a short and a longer delay; they are words, not noise
  (Clark & Fox Tree 2002, Cognition 84). A filler promises an answer within seconds.
- [M] Robots: preference peaks at about 1 s, a filler eases longer delays (Shiwa et al.
  2008, HRI; abstract only).
- [M] VR study with LLM agents (n=54; 1.5, 4 and 6.5 s delays): a spoken filler made
  4 and 6.5 s feel shorter, but did not improve engagement or competence; a spinner
  with a processing sound did nothing; a gesture shown every time felt cartoonish
  (Maslych et al. 2025, https://arxiv.org/abs/2507.22352).
- [M] Telling callers the expected wait cut how much they overestimated it, but each
  second then counted more (Antonides et al. 2002, J. Consumer Psychology 12).
- [M] No study we found measures how long silence feels normal when the listener knows
  the other person is busy, or how often fillers become irritating.
- [V] What products do:
  - OpenAI Realtime: one short preamble before a tool call that names the action,
    worded differently each time; avoid "Let me think…" and "Hmm…"; fillers "must not
    imply success or failure". https://developers.openai.com/api/docs/guides/voice-prompting
  - Pipecat: after 10 s of quiet while work runs, then every 10 s, the model says one
    sentence or chooses to stay silent.
    https://docs.pipecat.ai/api-reference/server/utilities/turn-management/wait-reassurance.md
  - LiveKit: real progress updates for key events, filler only in the gaps (example:
    every 10 s, at most 3). https://docs.livekit.io/agents/logic/tools/async.md
  - Agora: one filler per turn after 1.5 s, from 4 to 6 shuffled phrases. PolyAI: no
    filler for functions under 1 s; a barge-in drops the queue. Alexa: at most 5
    interim responses.
  - A Retell thread reports fillers playing after the tool had already finished.

## 6. Sounding human

- [M] Out of context, synthetic speech is as good as human; in context it is not.
  With 90 s of conversation before the clip, listeners preferred the real recordings
  (Sesame, https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice).
  What gives a voice away is prosody that does not fit the conversation.
- [M] Fillers cost perceived confidence, most of all in the middle of an utterance;
  at the start of a turn much less (Kirkland et al. 2022, Interspeech).
- [M, field] A voice bot calling 11,000 truck drivers: interjections and fillers raised
  response rate, call length and acceptance, and won back part of the cost of saying
  it is an AI (Xu, Dai & Yan, Management Science; abstract only).
- [V] Repetition is the main robot tell: models copy sample phrases closely unless told
  to vary them (OpenAI). Gemini: do not repeat back what the user said; each reply
  should add something new (https://aistudio.google.com/docs/live-api/best-practices).
- [M] Matching the user's rate and loudness helped trust in one English study and hurt
  in a Spanish/Slovak one (Levitan et al. 2016). Match energy lightly; do not mirror.
- [M] Voices show no clear uncanny dip: more humanlike was rated less eerie (Kühne et
  al. 2020). The EU AI Act (Art. 50) requires saying it is an AI at the first
  interaction unless that is obvious.

## 7. Measuring it

- [M] MOS on isolated clips is unstable across tests (Kirkland et al. 2023, "Stuck in
  the MOS pit").
- [M] Full-Duplex-Bench measures pause handling, backchannels, turn-taking and
  interruptions; code is public (https://github.com/DanielLin94144/Full-Duplex-Bench).
  Gemini Live there: takes over in 26 to 31% of user pauses, 1.30 s turn latency.
- Practical for us: per-call numbers from our own log (gap from end of speech to first
  sound, median and p90; talking over a pause; words per turn; repeated phrases), and
  a small paired test where listeners hear the same 60 to 90 s exchange from two
  versions and pick the one that sounds more like a person.

## What to change, by expected gain [O]

1. **Cut the gap to about 800 ms.** Measure from the end of speech. Start the reply
   speculatively after about 250 ms of quiet, keep its audio back until the turn is
   confirmed, and drop it if the user goes on. Later, a small turn model (Smart Turn)
   can shorten the wait when it is sure, with our rules kept for languages it lacks.
2. **Fill the wait with real progress, not sounds.** Name the action in the
   acknowledgement ("Okay, running the tests."). First update at about 10 s from the
   agent's real step, then only when the step changes, backing off (about 10, 25, 45,
   75 s), at most about 5 per task, silence when nothing is new. After 30 to 45 s,
   give control ("still on the tests; I'll tell you when it's done, or say stop").
   Stop at once when the user speaks; drop anything pending when the result arrives.
   A "hmm" clip at most once, right before the result, never as the filler for a long
   wait.
3. **Variety and spoken style in the shared instructions.** Never the same sentence
   twice; sample phrases marked as examples only; one or two sentences; one question
   at a time; do not echo the user; numbers as words. Track repeated phrases per call.
4. **Log the timing numbers** (section 7) on every call, so each change can be checked.
5. **Keep** the interruption rules and the 3.0 s limit. Reconsider the "mm-hm after
   1.5 s of unfinished words" rule once we can measure it: research puts backchannels
   on the user's prosody, not on silence.
