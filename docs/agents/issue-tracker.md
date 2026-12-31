# Issue tracker: Local Markdown

Issues and specs live under `project/issues/<feature-slug>/`.
Read [the roadmap](../../project/roadmap.md) when choosing work or assigning it
to a milestone.

## Publish and fetch

- Publish a spec as `project/issues/<feature-slug>/spec.md`.
- Publish one implementation ticket per file as
  `project/issues/<feature-slug>/<NN>-<slug>.md`, numbered from `01` in
  dependency order. Use `Blocked by:` for dependencies within the feature.
- Record triage state in `Status:` using [the triage labels](triage-labels.md).
  Record the triage category in `Category:` (`bug` or `enhancement`).
- Append comments under `## Comments`.
- Fetch by repository-relative path or by feature and ticket number. If a
  bare number matches multiple features, ask which feature it refers to.

## Wayfinding operations

- Store the map at `project/issues/<effort>/map.md` and its decision
  tickets alongside it as `<NN>-<slug>.md`.
- Record the ticket type in `Type:` and dependencies in `Blocked by:`.
- Claim the lowest-numbered open, unclaimed ticket whose blockers are all
  resolved by saving `Status: claimed` before starting work.
- To resolve it, append `## Answer`, set `Status: resolved`, and link to
  the answer with a one-line summary under `## Decisions so far` in the map.
