"""The passes before an update's learning steps, in one go and on the used input columns only (YOMI_ONE_PASS=1, 2026-12-31, speed).

Each update values all its rows with the critic (the exploiters'), takes the magnet's log-probabilities and works out the hand guesser's targets. Until now these were two sweeps over dense rows of
2,795 columns, of which the update's rows use about 1,650 (job 1291a: a third of that GPU time went to filling and copying). Here each part of the rows is filled once, contiguous as they lie, with the
used columns, already in the precision the networks run in. The guesser's targets are the same bits. The networks' first layer adds up fewer zeros, which may round differently (bf16), as
YOMI_LIVE_COLUMNS does in the steps after it. Only for the update graph_step.GraphStep holds."""
import torch
import torch.nn.functional as F


class View:
    """Rows on some columns only, read by the full matrix's column numbers: v[:, a:b] and v[:, c], for ranges the layout kept whole."""

    def __init__(self, x, at):
        self.x, self.at = x, at

    def __getitem__(self, key):
        _, c = key
        if isinstance(c, slice):
            a = self.at[c.start]; return self.x[:, a:a + c.stop - c.start].float()
        return self.x[:, self.at[c]].float()


def used_columns(fs, nf):
    """Which columns are not zero in every row of the sparse rows fs."""
    used = torch.zeros(nf, dtype=torch.bool, device=fs[1].device)
    for c in fs[1].split(1 << 22): used[c.long()] = True
    return used


def layout(used, hide, always):
    """(columns, how many of them are public, where each column went). The used columns and the ranges in always, in order; each side of hide is filled up to a multiple of 64 with unused ones,
    as cuBLAS likes it."""
    keep = used.clone(); nf = len(keep)
    for a, b in always: keep[a:b] = True
    out = []
    for a, b in ((0, hide), (hide, nf)):
        k = int(keep[a:b].sum()); more = min(-k % 64, b - a - k)
        spare = (~keep[a:b]).nonzero().squeeze(1)[:more] + a
        out.append(torch.cat([keep[a:b].nonzero().squeeze(1) + a, spare]))   # the spare ones last, so that every kept range stays whole
    columns = torch.cat(out); place = torch.zeros(nf, dtype=torch.long, device=used.device); place[columns] = torch.arange(len(columns), device=used.device)
    return columns, len(out[0]), place


@torch.no_grad()
def passes(fs, legal, nf, used, *, magnet, critic, aux, ac, hide, dtype, critic_rows, rows=16384):
    """(the critic's value of every row or None, the magnet's log-probabilities); aux (or None) stores its targets."""
    rowptr, col, val = fs; n, dev = len(legal), val.device
    ad = getattr(magnet, "ad", None) or getattr(critic, "ad", None)
    always = [(0, 2 * ad.nc + 2 * ad.ng)] if ad is not None else []   # the adapters read who plays whom from the first columns
    if aux is not None: always += aux.reads()
    columns, public, place = layout(used, hide, always)
    at = {}
    if aux is not None:
        starts = [a for a, _ in aux.reads()]; at = dict(zip(starts, place[torch.tensor(starts, device=dev)].tolist()))
    begin = list(range(0, n, rows)) + [n]; ends = rowptr[torch.tensor(begin, device=dev)].tolist(); cnt = rowptr[1:] - rowptr[:-1]
    x_all = torch.empty(min(rows, n), len(columns), dtype=dtype, device=dev); values, logps = [], []
    first = [(magnet.body[0], columns[:public])] + ([(critic.body[0], columns)] if critic is not None else [])

    def batches():
        for b, e, s, t in zip(begin, begin[1:], ends, ends[1:]):
            x = x_all[:e - b]; x.zero_()
            if t > s:
                r = torch.repeat_interleave(torch.arange(e - b, device=dev), cnt[b:e], output_size=t - s)
                x[r, place[col[s:t].long()]] = val[s:t].to(dtype)
            yield View(x, at)
            if critic is not None:
                with ac(critic=True):
                    values.extend(torch.tanh(critic.v(critic.hidden(x[j:j + critic_rows]))).squeeze(-1) for j in range(0, e - b, critic_rows))
            with ac():
                logps.append(F.log_softmax(magnet(x[:, :public], legal[b:e])[0], -1))
    try:
        for layer, live in first: layer.live = live
        if aux is not None: aux.store(batches())
        else:
            for _ in batches(): pass
    finally:
        for layer, _ in first: layer.live = None
        magnet.last_h = None
    return torch.cat(values) if critic is not None else None, torch.cat(logps)
