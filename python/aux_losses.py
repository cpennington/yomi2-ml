"""Auxiliary losses for ppo_update's aux argument: prepare(x) sees each minibatch with its hidden-information columns,
before they are zeroed; loss(net) runs after the policy's forward pass and may read net.last_h, its last hidden layer.
(python/cf_aux.py has the counterfactual heads, with the same interface.)"""
import torch

from belief import NR, OFF_UNSEEN, OPP_REVEALED


class AuxSum:
    """Several auxiliary losses, in order. The order matters: a loss may run its own forward pass, which overwrites net.last_h."""

    def __init__(self, auxes):
        self.auxes = auxes

    def prepare(self, x):
        for aux in self.auxes:
            aux.prepare(x)

    def loss(self, net):
        return sum(aux.loss(net) for aux in self.auxes)


class BeliefAux:
    """--belief-aux: the hand guesser's loss at combat openers, on the policy's last hidden layer.

    cols: the two opener phase columns (belief.opener_cols). stats adds up over the iteration, in place:
    [the guesser's loss, the loss of a uniform redraw, hidden cards]."""

    def __init__(self, weight, oracle_from, cols, stats):
        self.weight, self.oracle_from, self.cols, self.stats = weight, oracle_from, cols, stats

    def prepare(self, x):
        o = self.oracle_from
        first = x[:, self.cols[0]] > 0
        opener = first | (x[:, self.cols[1]] > 0)
        hand = (4 * x[:, o:o + NR]).round()
        table = x[:, o + NR:o + 2 * NR].round()
        revealed = (4 * x[:, OPP_REVEALED:OPP_REVEALED + NR]).round()
        # at the second opener the face-down card on the table goes back into the hand to guess
        hidden = (hand + (~first)[:, None] * table - revealed).clamp_min(0).float()
        unseen = (4 * x[:, OFF_UNSEEN + NR:OFF_UNSEEN + 2 * NR]).round().float()
        self.rows = opener & (hidden.sum(1) > 0) & (hidden <= unseen).all(1)
        self.hidden, self.unseen = hidden, unseen

    def loss(self, net):
        if not self.rows.any():
            return 0.0
        hidden, unseen = self.hidden[self.rows], self.unseen[self.rows]
        prior = torch.log(unseen.clamp_min(1e-9)) + (unseen <= 0) * -1e9
        z = net.bel(net.last_h[self.rows]).float()
        loss = -(hidden * torch.log_softmax(z + prior, -1)).sum()
        cards = hidden.sum()
        with torch.no_grad():
            self.stats[0] += loss.item()
            self.stats[1] += -(hidden * torch.log_softmax(prior, -1)).sum().item()
            self.stats[2] += cards.item()
        return self.weight * loss / cards
