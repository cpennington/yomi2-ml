using System.Text;

namespace Yomi.Mini;

public enum Kind { Attack, Throw, LowBlock, HighBlock, FullBlock, Dodge }

/// <summary>One card kind in a mini-game deck. Stats come from the game's card CSV.</summary>
public sealed record Card(string Id, string Name, Kind Kind, int Speed, int Damage, int BlockDamage,
                          bool High, bool Low, bool Normal, int Copies)
{
    public bool IsDefense => Kind is Kind.LowBlock or Kind.HighBlock or Kind.FullBlock or Kind.Dodge;
    public bool IsBlock => Kind is Kind.LowBlock or Kind.HighBlock or Kind.FullBlock;
    public override string ToString() => Id;
}

/// <summary>Reads a character's cards from dumps/cards.csv (the CardData TextAsset dumped by Yomi.AssetDump).</summary>
public static class CardCsv
{
    // Short ids used in mini-game info-set keys and policy files.
    static readonly Dictionary<string, string> RankToId = new()
    {
        ["A"] = "A", ["B"] = "B", ["C"] = "C", ["D"] = "D", ["E"] = "E", ["Throw"] = "T",
        ["Low Block"] = "L", ["High Block"] = "H", ["Dodge"] = "G", ["X"] = "X", ["Y"] = "Y", ["Z"] = "Z",
    };

    public static Dictionary<string, Card> Load(string csvPath, string character)
    {
        var rows = Parse(File.ReadAllText(csvPath, Encoding.UTF8));
        var head = rows[0];
        int Col(string name) => Array.FindIndex(head, h => h.Trim().Trim('﻿') == name);
        int cRank = Col("Rank"), cType = Col("Type"), cName = Col("Card name"), cAmt = Col("Amount in deck"),
            cProp = Col("Combo property"), cDmg = Col("Damage"), cBlk = Col("Block damage"), cSpd = Col("Speed"),
            cHigh = Col("High attack"), cLow = Col("Low attack");
        var result = new Dictionary<string, Card>();
        string cur = null;
        foreach (var r in rows.Skip(1))
        {
            if (r.Length <= cType) continue;
            if (r[cRank] != "" && r[cType] == "" && r[cAmt] == "") { cur = r[cRank]; continue; }
            if (cur != character || !RankToId.TryGetValue(r[cRank], out var id)) continue;
            Kind kind = r[cType] switch
            {
                "Attack" => Kind.Attack, "Throw" => Kind.Throw, "Low Block" => Kind.LowBlock,
                "High Block" => Kind.HighBlock, "Full Block" => Kind.FullBlock, "Dodge" => Kind.Dodge,
                _ => (Kind)(-1),
            };
            if ((int)kind < 0) continue;
            static int I(string s) => int.TryParse(s.Trim(), out int v) ? v : 0;
            result[id] = new Card(id, r[cName], kind, I(r[cSpd]), I(r[cDmg]), I(r[cBlk]),
                                  r[cHigh].Trim() == "x", r[cLow].Trim() == "x", r[cProp].Trim() == "Normal", I(r[cAmt]));
        }
        if (result.Count == 0) throw new ArgumentException($"no cards for character '{character}' in {csvPath}");
        return result;
    }

    /// <summary>Minimal RFC-4180 CSV parser (quoted fields may hold commas and newlines).</summary>
    static List<string[]> Parse(string text)
    {
        var rows = new List<string[]>();
        var row = new List<string>();
        var f = new StringBuilder();
        bool q = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (q)
            {
                if (c == '"' && i + 1 < text.Length && text[i + 1] == '"') { f.Append('"'); i++; }
                else if (c == '"') q = false;
                else f.Append(c);
            }
            else if (c == '"') q = true;
            else if (c == ',') { row.Add(f.ToString()); f.Clear(); }
            else if (c == '\n' || c == '\r')
            {
                if (c == '\r' && i + 1 < text.Length && text[i + 1] == '\n') i++;
                row.Add(f.ToString()); f.Clear(); rows.Add(row.ToArray()); row.Clear();
            }
            else f.Append(c);
        }
        if (f.Length > 0 || row.Count > 0) { row.Add(f.ToString()); rows.Add(row.ToArray()); }
        return rows;
    }
}
