# Speaker notes: HQIEA-ARGC poster (5 minutes)

About 680 words, or roughly 5 minutes at a relaxed pace. Each heading gives a target
time and the part of the poster to point at. Bold text is what to stress.

---

## 1. Opening and motivation (0:00–0:40) · *Motivation box*

Hi, I'm Olivian from Lucian Blaga University of Sibiu. This poster is about
quantum-inspired evolutionary algorithms, or QIEAs. In a QIEA every gene is a qubit angle,
and the search moves by rotating those angles toward good solutions.

Recent quantum and quantum-inspired multi-objective work, such as QAOA-based and
annealing-based methods, mostly stays on synthetic problems or on two or three objectives.
In our earlier work we applied a multi-objective QIEA to waste-collection routing here in
Sibiu. As the instances grew, it **lost its diversity**, and the cause was the repair step
for infeasible tours.

So the question here is: **can a decomposition-guided QIEA keep up with established
many-objective algorithms on a real five-objective routing problem?**

## 2. Method (0:40–1:40) · *Method panel (a)–(c)*

There are three ingredients.

**(a) One qubit per gene.** Each gene is an angle between 0 and pi over 2. The rotation
gate turns it toward a guide solution by a step delta-theta.

**(b) A repair-free decode.** We simply argsort the angles to get a tour. Sorting real
numbers can never produce duplicates, so **we never need a repair step**, and that was
exactly what broke the earlier algorithm. A capacity-first split then cuts the tour into
vehicle routes, so every solution is feasible by construction, without penalties.

**(c) One generation.** We use 126 Das–Dennis weight vectors for five objectives, MOEA/D
style. There is one individual per subproblem, and mating happens within its 10 nearest
neighbours. Each child goes through crossover, rotation toward the best neighbour and
mutation. Then we replace neighbours on their Tchebycheff score and update a Pareto archive.

**ARGC**, the adaptive rotation-gate control, makes the step decay over the run and scales
it with instance size. It is meant to boost rotation and mutation whenever diversity stalls.
Keep that last part in mind.

## 3. Problem and protocol (1:40–2:15) · *Problem and protocol box*

The problem is waste collection as a CVRP with **five objectives**: distance, travel time,
cost, CO2 and workload balance. CO2 depends on the order of stops, because the truck gets
heavier as it collects.

We used seven instances: four from CVRPLIB and three real Sibiu routes with up to 334
nodes. One honest caveat: the distances are real, but demand, capacity and the cost and
emission coefficients are **synthesised**.

We compared against NSGA-II, SPEA2, MOEA/D and RVEA, with **30 runs × 500 generations**
per instance, hypervolume as the indicator, and Wilcoxon and Friedman tests.

## 4. Diagnosis (2:15–3:10) · *Figure 1*

The first full-scale result was bad: **we were last on all seven instances**, at 17 to 45
percent of the best baseline's hypervolume.

Rather than tune further, we traced hypervolume generation by generation. Look at the
dashed blue line in Figure 1. On A-n32-k5, **the population freezes around generation 60**
and stays flat for the remaining 440 generations, while the baselines keep climbing.

The reason is that the ARGC boost **almost never fired**: its diversity threshold was never
crossed. Once every subproblem had converged, nothing renewed the search. Our earlier
parameter tuning had been done on short runs, and that is why it missed this.

## 5. Correction (3:10–3:50) · *Figure 2*

The fix is simple. **When the archive stops growing for 10 generations, we reseed half of
the subproblems with random angles** and keep the other half. That makes it elitist and
avoids throwing good solutions away.

Figure 2 shows before and after. Hypervolume rose by **28 to 66 percent on all seven
instances**, every one significant at p < 0.005. That is the most consistent gain in the
whole study.

## 6. Comparison and take-home (3:50–5:00) · *Table 1, Take-home messages*

To be clear about the limits: **HQIEA-ARGC is still last everywhere.** We now reach 30 to
58 percent of the best baseline. The one statistical tie is with NSGA-II on route1_334.
MOEA/D and RVEA remain clearly ahead.

I'd leave you with three messages:

1. **Repair-free decoding works.** Argsort gives valid tours on five-objective routing up
   to 334 nodes, without repair or penalties.
2. **Diagnose before you tune.** One per-generation trace found what weeks of parameter
   sweeps had missed.
3. **A gap remains, and we've narrowed down where it comes from.** We ruled out step size,
   mutation rate, neighbourhood size and population size. What's left is structural: the
   reference-vector-guided selection used by RVEA and MOEA/D. That's our next step.

Thank you. I'm happy to take questions.

---

## Backup: likely questions

- **"Why publish a method that loses?"** The contributions are the repair-free encoding at
  scale, the diagnosis and its fix (a validated ablation result), and a clear account of
  what does *not* explain the gap. A negative result at full scale is more useful than a
  positive one on pilot runs. Our own 80-generation pilots looked competitive and did not
  hold at 500.
- **"Is it actually quantum?"** No. It is quantum-*inspired*, a classical algorithm using
  qubit-style encoding and rotation gates. A QAOA baseline is planned but not built yet.
- **"Is the comparison fair?"** MOEA/D, RVEA and our method share the same 126 weight
  vectors. We never use per-instance hyperparameters. We also varied population size for
  all five algorithms together, and QIEA's ranking did not change.
- **"Does ARGC itself help?"** The original boost was effectively inactive, and making it
  fire more often hurt. The restart is what actually escapes stagnation.
- **"Is the demand data real?"** No. Distances are real Sibiu data, but demand, capacity and
  the cost and emission coefficients are synthesised with a fixed seed. This is stated as an
  assumption.
- **"What about the synthetic benchmarks (ZDT/DTLZ/WFG)?"** They are run in the codebase,
  but the stall and the restart fix have not been rechecked on them yet. Present this as
  future work.
- **"What about runtime?"** The restart costs 0–5% extra runtime, all of it from the extra
  evaluations.
