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
        self.at = None   # store(): the place of each of the update's rows in hidden and prior, -1 for one with nothing to guess

    def prepare(self, x):
        self.rows, self.hidden, self.unseen = self.targets(x)

    def reads(self):
        """The ranges of columns targets() reads."""
        o = self.oracle_from
        return [(c, c + 1) for c in self.cols] + [(o, o + NR), (o + NR, o + 2 * NR), (OPP_REVEALED, OPP_REVEALED + NR), (OFF_UNSEEN + NR, OFF_UNSEEN + 2 * NR)]

    def targets(self, x):
        """(whether there is a hand to guess, the hidden cards, the unseen cards) of each row of x."""
        o = self.oracle_from
        first = x[:, self.cols[0]] > 0
        opener = first | (x[:, self.cols[1]] > 0)
        hand = (4 * x[:, o:o + NR]).round()
        table = x[:, o + NR:o + 2 * NR].round()
        revealed = (4 * x[:, OPP_REVEALED:OPP_REVEALED + NR]).round()
        # at the second opener the face-down card on the table goes back into the hand to guess
        hidden = (hand + (~first)[:, None] * table - revealed).clamp_min(0).float()
        unseen = (4 * x[:, OFF_UNSEEN + NR:OFF_UNSEEN + 2 * NR]).round().float()
        return opener & (hidden.sum(1) > 0) & (hidden <= unseen).all(1), hidden, unseen

    @staticmethod
    def redraw(unseen):
        """The guesser's prior: a redraw from the unseen cards."""
        return torch.log(unseen.clamp_min(1e-9)) + (unseen <= 0) * -1e9

    # ppo_update(once=...): the targets are worked out once for all rows of the update, then looked up for each minibatch
    def store(self, batches):
        """Targets of all rows, from their features in row order (an iterable of batches, each with the hidden columns)."""
        at, hidden, prior, k = [], [], [], 0
        for x in batches:
            rows, hid, unseen = self.targets(x)
            at.append(torch.where(rows, rows.cumsum(0) - 1 + k, -1)); k += int(rows.sum())
            hidden.append(hid[rows]); prior.append(self.redraw(unseen[rows]))
        self.at, self.hidden, self.prior = torch.cat(at), torch.cat(hidden), torch.cat(prior)

    def pick(self, i):
        """The minibatch is rows i."""
        at = self.at[i]
        self.pos = (at >= 0).nonzero().squeeze(1)   # its rows with a hand to guess
        self.place = at[self.pos]

    def loss(self, net):
        if self.at is not None:
            if not len(self.pos):
                return 0.0
            hidden, prior, h = self.hidden[self.place], self.prior[self.place], net.last_h[self.pos]
        else:
            if not self.rows.any():
                return 0.0
            hidden, prior, h = self.hidden[self.rows], self.redraw(self.unseen[self.rows]), net.last_h[self.rows]
        z = net.bel(h).float()
        loss = -(hidden * torch.log_softmax(z + prior, -1)).sum()
        cards = hidden.sum()
        with torch.no_grad():
            for k, s in enumerate(torch.stack((loss, -(hidden * torch.log_softmax(prior, -1)).sum(), cards)).tolist()):
                self.stats[k] += s
        return self.weight * loss / cards
