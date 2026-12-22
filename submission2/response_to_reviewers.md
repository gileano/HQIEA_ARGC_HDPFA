# Response to reviewers (PDP 2027, submission 26)

We thank the reviewers. Their comments led us to redo the whole experimental study, and
the conclusions of the paper have changed.

## Correction we found ourselves

While preparing the revision we found a bug in HQIEA's archive: it stored references to the
population instead of copies, so later generations overwrote archived solutions. All
HQIEA numbers in the submitted version were affected. The bug is fixed, the
emission term is corrected (see 2.5), and every result in the paper is from new runs.
Two earlier statements did not survive: that ARGC is almost inert, and that the restart
corrects a plateau it leaves behind.

## Reviewer 1

1. **Abbreviations.** QIEA, HQIEA, ARGC, CVRP and HV are defined at first use.
2. **Style.** Informal wording was removed, including the sentence quoted.
3. **Motivation for a QIEA.** Section I now states it: a repair-free angle encoding plus
   decomposition removes the cause to which earlier work attributed its failure. The
   paper tests whether that is enough. It is not.
4. **Purpose of ARGC.** It was meant to escape stagnation. Section IV-D now tests it by removal. It is
   not inert but harmful: without a restart, removing it raises hypervolume by 24-48%. The earlier
   statement came from 80-generation runs. ARGC is no longer in the title or the algorithm's name.
5. **Redundant objectives / the road factor.** Section II-D explains that the seed is fixed per
   instance but the factor differs per arc. It also shows that f3 = 40K + 25 f2, and Section IV-C
   reports correlations. The problem is effectively four-objective; see 2.4.
6. **Values 3 and 5.** They were heuristic. Table V varies them: every setting is worse than switching ARGC off.
7. **Runtime of the established algorithms.** Table VII.
8. **Unequal tuning.** All five algorithms now get 12 configurations, the same tuning instances and
   seeds, and the same evaluation budget (Section IV-B). HQIEA is also last with all defaults.
9. **Empty section.** Now Section V, with full measurements.
10. **Contribution.** The paper is reframed as a controlled explanation of why this class of algorithm
    falls short. We claim no performance advantage.

## Reviewer 2

1. **Parallel measurements.** Section V reports end-to-end runtimes and speedups for processes and
   threads with 1-20 workers on three instances, and throughput of independent runs.
2. **Equal evaluation budget for the restart.** Restart evaluations now count toward the budget. The
   gain remains (25-58%, all p < 0.001), but relative to a variant without ARGC it is significant on only three instances.
3. **Restart counter.** As the reviewer suspected, a solution that replaces two archive members did not
   reset the counter. Section III-F says so, and Table IV compares this trigger with an
   acceptance-based and a periodic one. The periodic one performs equally well.
4. **Vehicle counts per front.** Exactly one on every front of the four baselines and at most two for HQIEA
   (on one instance). We therefore repeated the comparison
   without f3: HQIEA is again last on all seven instances (Section IV-C).
5. **Load in Eq. (5).** Correct, and the code had the same error. The load on departure from i is now used,
   and all experiments were repeated.
6. **Comparing representations in the same algorithm.** Done as proposed (Section IV-E). Permutations raise
   hypervolume by 63-207%; the remaining gap on larger instances is due to other factors.
7. **Reference [18].** Fixed.

## Reviewer 3

1. **Parallel evidence:** see 2.1. **Budget and restart counter:** see 2.2 and 2.3.
   **Tuning fairness and parameter choice:** see 1.6 and 1.8.
2. **Relation between objectives, arc parameters:** see 1.5 and 2.4. **Eq. (5):** see 2.5.
3. **Editorial:** see 1.1 and 1.2.
4. **Contribution:** see 1.10.
