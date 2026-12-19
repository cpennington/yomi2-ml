# Experiment results

One file per finished experiment (a queue job or a group of jobs), written when the result is in. The research log (`../research-log.md`) says what was changed and why; these say what came out. The dashboard's Experiments tab shows both, and `yomi sync` imports them into the database.

File name: `YYYY-MM-DD-short-name.md`, where the date is the day the last job finished. Template:

```
# Title: what was tested
Date: YYYY-MM-DD
Jobs: 0350-0352 (queue job numbers)

## Setup
What ran: start net, arms, seeds, iterations, how it was scored, how many games (and the noise at that size).

## Result
The numbers, in a table.

## Read
What it means, what it does not show, what comes next.
```
