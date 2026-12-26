# Independent review
Two reviewers receive the same 100 cases in different orders, without system predictions or automatic labels. Judge only the supplied material and permission note. Decide whether a supported answer is available now, cite supporting entries, and flag ambiguous wording separately. Lock both exports before discussing disagreements. Keep the forms and individual responses private.

Run `python scripts/kappa.py A.json B.json` on complete exports. Report raw agreement, unweighted Cohen's kappa (undefined if expected agreement equals one), and disagreement counts by source and task. Adjudicate against the original evidence independently of automatic labels. Log corrections and recompute affected scores on both label versions.

Status: pending. Chinese scenarios adapt settings, names and sometimes relations. These judgments assess the localized tasks. Direct English label agreement requires source-aligned review. Do not pool editions or treat this stratified sample as a prevalence estimate.
Treat uncertain as a third nominal category. Do not silently drop uncertain responses.
