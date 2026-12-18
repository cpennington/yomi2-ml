# Crossover and mutation between islands

**Question.** Can recombining different islands' nets, or perturbing the weakest, shake the population out of its plateau?

**Why now.** Island B is a separate lineage (relative weight distance about 1.0 from A and C), and C is the best on the panel.
Averaging two separately trained nets scrambles them because hidden units can come in any order (the permutation problem).

**Design.**
1. Aligned crossover: match B's and C's hidden units by correlating their activations on a sample of states, permute one,
   then blend the weights (for example 50/50), with the matched pairs kept together. References: safe crossover through
   neuron alignment (arXiv 2003.10306) and shortest edit path crossover (arXiv 2210.14016).
2. Score the blend on the panel without training, then train it a little and score again.
3. Mutation as a control: add Gaussian noise (a few percent of each layer's norm) to the weakest island's net and train.

**Cost.** One alignment script, then a few short arms.

**A yes looks like.** The blended net, after short training, beats both parents on the panel.

**Depends on.** Nothing, but the result is only meaningful while B and C stay different (see island-pressures).
