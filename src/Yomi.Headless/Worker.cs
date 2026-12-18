using System.Text.Json;
using System.Text.Json.Nodes;

namespace Yomi.Headless;

/// <summary>
/// Line-oriented JSON worker for external drivers (e.g. the Python wrapper in python/yomi2_env.py).
/// One request per stdin line, one response per stdout line. Nothing else is written to stdout.
///
/// Requests:
///   {"cmd":"reset","seed":1,"me":0,"opponent":"builtin","c0":"Grave","g0":"Red","c1":"...","g1":"..."}
///       me: the seat the caller plays. opponent: "builtin" | "random" | "none". With "none", the
///       caller drives both seats and always acts for "actor". Missing characters/gems are seed-derived.
///   {"cmd":"legal_actions"}
///   {"cmd":"step","move":"play A1"}            (the move must be in the current legal list)
///   {"cmd":"observation","player":0}           (default: the current actor, else me)
///   {"cmd":"state"}                            (full serialized engine state; not masked!)
///   {"cmd":"close"}
/// Every response has "ok". Errors are {"ok":false,"error":"..."}. reset/step answer with
///   {"ok":true,"actor":p,"legal":[...],"obs":{...actor's view...},"done":bool,"winner":w,"reward":r}
/// where reward is +1/-1/0 for "me" when the game ends and 0 otherwise.
/// </summary>
public sealed class Worker
{
    YRulesGame g;
    int me;
    IAgent opponent;
    Random oppRng;
    readonly Func<int, JsonObject, MatchSetup> setupFor;
    const int MaxAutoMoves = 5000;

    public Worker(Func<int, JsonObject, MatchSetup> setupFor) { this.setupFor = setupFor; }

    public int Run(TextReader input, TextWriter output)
    {
        for (string line; (line = input.ReadLine()) != null;)
        {
            line = line.TrimStart('﻿', 'ï', '»', '¿'); // tolerate a BOM from some shells
            if (string.IsNullOrWhiteSpace(line)) continue;
            JsonObject resp;
            bool close = false;
            try
            {
                var req = JsonNode.Parse(line)!.AsObject();
                string cmd = (string)req["cmd"];
                resp = cmd switch
                {
                    "reset" => Reset(req),
                    "legal_actions" => LegalActions(),
                    "step" => Step((string)req["move"]),
                    "observation" => ObservationOf(req["player"] is JsonNode p ? (int)p : -1),
                    "state" => new JsonObject { ["ok"] = true, ["state"] = Need().Serialize() },
                    "close" => new JsonObject { ["ok"] = true },
                    _ => Error($"unknown cmd '{cmd}'"),
                };
                close = cmd == "close";
            }
            catch (Exception ex) { resp = Error(ex.GetType().Name + ": " + ex.Message); }
            output.WriteLine(resp.ToJsonString());
            output.Flush();
            if (close) break;
        }
        return 0;
    }

    static JsonObject Error(string msg) => new() { ["ok"] = false, ["error"] = msg };

    YRulesGame Need() => g ?? throw new InvalidOperationException("call reset first");

    JsonObject Reset(JsonObject req)
    {
        int seed = req["seed"] is JsonNode s ? (int)s : 1;
        me = req["me"] is JsonNode m ? (int)m : 0;
        string opp = (string)req["opponent"] ?? "builtin";
        opponent = opp switch
        {
            "builtin" => BuiltinAgent.Instance,
            "random" => RandomAgent.Instance,
            "none" => null,
            _ => throw new ArgumentException($"unknown opponent '{opp}'"),
        };
        oppRng = new Random(seed ^ 0x0BB0);
        g = Match.Create(setupFor(seed, req));
        AutoPlayOpponent();
        return Status(0);
    }

    JsonObject LegalActions()
    {
        var d = Actions.Legal(Need());
        return new JsonObject
        {
            ["ok"] = true,
            ["actor"] = d?.Actor ?? -1,
            ["legal"] = new JsonArray((d?.Moves ?? new List<string>()).Select(x => (JsonNode)x).ToArray()),
        };
    }

    JsonObject Step(string move)
    {
        var d = Actions.Legal(Need());
        if (d == null) return Error("game is over");
        if (move == null || !d.Moves.Contains(move)) return Error($"illegal move '{move}' for player {d.Actor}");
        g.HandleMove(move, d.Actor, false, out _);
        AutoPlayOpponent();
        return Status(0);
    }

    /// <summary>Plays the opponent's decisions until "me" must act or the game ends.</summary>
    void AutoPlayOpponent()
    {
        if (opponent == null) return;
        for (int i = 0; i < MaxAutoMoves; i++)
        {
            var d = Actions.Legal(g);
            if (d == null || d.Actor == me) return;
            string m = opponent.Choose(g, d, oppRng);
            if (string.IsNullOrEmpty(m)) m = d.Moves[0];
            g.HandleMove(m, d.Actor, false, out _);
        }
        throw new InvalidOperationException("opponent did not yield");
    }

    JsonObject Status(int _)
    {
        var d = Actions.Legal(g);
        bool done = d == null;
        int winner = done ? g.GetWinnerPlayerIdx() : -1;
        int actor = d?.Actor ?? -1;
        var resp = new JsonObject
        {
            ["ok"] = true,
            ["actor"] = actor,
            ["legal"] = new JsonArray((d?.Moves ?? new List<string>()).Select(x => (JsonNode)x).ToArray()),
            ["obs"] = ObsNode(actor >= 0 ? actor : me),
            ["done"] = done,
            ["winner"] = winner,
            ["reward"] = !done || winner < 0 ? 0 : winner == me ? 1 : -1,
        };
        return resp;
    }

    JsonObject ObservationOf(int player)
    {
        Need();
        if (player < 0) { var d = Actions.Legal(g); player = d?.Actor ?? me; }
        return new JsonObject { ["ok"] = true, ["player"] = player, ["obs"] = ObsNode(player) };
    }

    JsonNode ObsNode(int player) => JsonSerializer.SerializeToNode(Observation.For(g, player));
}
