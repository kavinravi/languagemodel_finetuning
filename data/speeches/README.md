# speeches/ — rally & official transcripts (secondary source, dropped from shipped model)

`Trump_Labeled_Combined_Rev_Speeches_Final_9-24-2024.json` — 506 transcripts
(~17.3M characters), lowercased. JSON with a top-level `transcript` map (`{index: text}`).

**Role in the pipeline:** used in the *earlier* immersion variants (`immerse` / `tone2`),
then **deliberately dropped** for the shipped model.

**Why dropped:** the lowercase rally transcripts *diluted* the ALL-CAPS signal the voice
depends on, and injected a rally-template tic — the model began opening answers with
canned lines like "This must have been an incredible weekend in North Carolina…". The
tweets-only corpus produced a punchier, less-templated voice.

Kept here for completeness and for anyone who wants to experiment with a speech-flavored
variant (e.g. a longer-form "rally speech" mode).
