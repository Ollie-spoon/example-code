The following document was created by Claude Code at my request after we discovered an 
upstream bug in the training pipeline of my current research (24-06-26) as part of my PhD. 

I feel that this example demonstrates a core part of my work ethic, to properly dig into a 
problem and understand it.

The TL:DR is at the bottom, marked as **What this demonstrates:**

# Case Study: Diagnosing a Hidden Data-Quality Blind Spot in a Multi-Stage ML Pipeline

**The problem:** a chat dataset used to train part of a multi-stage language-model pipeline
contained tens of thousands of near-identical copy-pasted templates, and a smaller model
trained earlier in the pipeline had already learned to treat large stretches of these
templates as entirely predictable — distorting how later stages of the pipeline processed
them.

**The complication:** retraining that earlier model to remove the bias had already been
ruled out as too expensive, so any fix had to work around a component that could not be
touched.

**Context.** The pipeline trains in stages: a small "entropy" model first predicts how
surprising each byte of text is; an automated process uses those predictions to decide where
to split documents into chunks; a larger "autoencoder" model then learns to compress and
reconstruct those chunks. The entropy model and the autoencoder train on different,
non-overlapping slices of the same underlying dataset — so a quirk learned by one isn't
automatically visible by inspecting the other's training data directly.

**Investigation, part one.** A previously-shipped fix — capping how many copies of any
duplicated template could appear in the autoencoder's training data — was independently
re-verified against the real data rather than its documentation, and held up. The deeper
question was whether that fix mattered at all, given the upstream model's bias was frozen
and unfixable. Two proposed (by Claude) workarounds — reverting the fix, or dropping the 
affected dataset entirely — were rejected after checking the real numbers: the dataset's 
only viable substitute fell roughly 12% short of the required training-data budget on its 
own, and discarding the fix wouldn't undo the upstream model's bias regardless.

**Investigation, part two.** Removing only the most heavily duplicated templates was
explored as a middle ground. A full scan found over 100 templates each duplicated hundreds
to tens of thousands of times, and checking the few cases where real model output already
existed confirmed that big duplicate clusters reliably produced visibly distorted
predictions — with two exceptions. Measuring the upstream model's actual training exposure
directly (rather than using duplicate-count as a stand-in) initially appeared to explain
those two exceptions away as unrelated noise. That conclusion was challenged, the underlying
documents were read directly rather than trusting the summary statistic, and the conclusion
turned out to be wrong: both were duplicated templates after all, just a structurally
different kind — a name or topic swapped in near the start of the document rather than the
end — that the detection method was blind to by design, not by threshold.

**Outcome.** The corrected finding — a confirmed structural blind spot in the detection
approach, not just an incomplete threshold — meant no amount of further tuning would fix it.
The recommendation was to stop refining indirect proxies and measure the upstream model's
real behavior on the dataset directly instead.

**What this demonstrates:** treating a previously-shipped fix as something to re-verify
rather than assume; rejecting proposed solutions that didn't address the actual mechanism
even though they were cheaper; checking recalled numbers against the real ones before acting
on them; and, most importantly, not accepting a clean, internally consistent negative result
without inspecting the underlying data — which is what surfaced the real bug.