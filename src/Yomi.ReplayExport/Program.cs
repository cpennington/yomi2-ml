// Card data for the replay viewer site (github.com/cpennington/yomi-replays), which reads .replay files itself.
//
//   Yomi.ReplayExport --card-table <cards.json> [--dumps <dir>]
//     Writes what a .replay does not hold: the game's character, gem, rank and log event codes, and every card's
//     name (from dumps/cards.csv) and stats. Re-run it after a game update that changes cards, and upload it with
//     the site's scripts/upload-cards.mjs. It is derived from the game: never commit it.
//
//   Yomi.ReplayExport <file.replay> [out.json] [--dumps <dir>]
//     A checking aid: decodes the replay with the game's own rules engine into the site's JSON game record
//     (format "yomi-replay/1"). The site's scripts/check-parse.mts compares its browser parser against these
//     records, for instance after a game update changes the replay format. Also derived from the game.
//
// Neither output holds card text or art.
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using Yomi.Headless;

var rest = new List<string>();
string dumps = null, cardTable = null;
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--dumps" && i + 1 < args.Length) dumps = args[++i];
    else if (args[i] == "--card-table" && i + 1 < args.Length) cardTable = args[++i];
    else rest.Add(args[i]);
}
if (rest.Count < 1 && cardTable == null)
{
    Console.Error.WriteLine("usage: Yomi.ReplayExport --card-table <cards.json> [--dumps <dir>]\n" +
                            "       Yomi.ReplayExport <file.replay> [out.json] [--dumps <dir>]   (checking aid)");
    return 2;
}
dumps ??= FindDumps();
if (dumps == null || !File.Exists(Path.Combine(dumps, "cards.csv")))
{
    Console.Error.WriteLine("cannot find dumps/cards.csv; pass --dumps <dir>");
    return 2;
}

Engine.Init(dumps);
var names = CardNames.Load(Path.Combine(dumps, "cards.csv"));
var cards = new SortedDictionary<string, object>(StringComparer.Ordinal);
var jsonOptions = new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

string KeyOfData(CardData d)
{
    if (d == null) return null;
    string from = d.rank.IsGemRank() || d.rank.ToString().StartsWith("Foreign_Gem") ? d.fromGemColor + " Gem" : CardNames.Section(d.fromCharacter);
    string key = from + "/" + d.rank;
    if (!cards.ContainsKey(key))
    {
        string label = CardNames.CsvRank(d.rank);
        names.TryGetValue((from, label), out var name);
        cards[key] = new
        {
            name = string.IsNullOrEmpty(name) ? d.rank.ToString().Replace('_', ' ') : name,
            from,
            rank = d.rank.ToString(),
            label = CardNames.Short(d.rank),
            type = d.type.ToString(),
            gem = d.rank.IsGemRank(),
            spd = d.speed,
            dmg = d.damage,
            chip = d.blockDamage,
            cp = d.comboPoints,
            combo = d.comboProperty.ToString(),
            proj = d.projectileLevel,
            hi = d.isHighAttack,
            lo = d.isLowAttack,
            kd = d.isKdOnHit,
            unsafeOnBlock = d.isUnsafeOnBlock,
            edge = d.gainsTheEdgeOnBlockOrHit,
            meter = d.superMeterCost,
            pumps = d.maxPumps,
            pumpDmg = d.pumpDamage,
        };
    }
    return key;
}
string Key(CardInstance c) => c == null ? null : KeyOfData(c.data);

if (cardTable != null)
{
    static string Ch(char c) => c.ToString();
    var byCharacter = new SortedDictionary<string, SortedDictionary<string, string>>(StringComparer.Ordinal);
    foreach (var (ch, defs) in CardData.definitions)
    {
        var m = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var (rank, d) in defs) m[Ch(rank.ToCharacter())] = KeyOfData(d);
        byCharacter[Ch(ch.ToChar())] = m;
    }
    var byGem = new SortedDictionary<string, SortedDictionary<string, string>>(StringComparer.Ordinal);
    foreach (var (gem, defs) in CardData.definitionsGemCards)
    {
        var m = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var (rank, d) in defs) m[Ch(rank.ToCharacter())] = KeyOfData(d);
        byGem[Ch(gem.ToChar())] = m;
    }
    var ranks = new SortedDictionary<string, object>(StringComparer.Ordinal);
    foreach (var r in Enum.GetValues<Rank>().Distinct())
    {
        char c;
        try { c = r.ToCharacter(); } catch { continue; }
        if (RankEx.FromCharacter(c) != r) continue;
        ranks[Ch(c)] = new { name = r.ToString(), gem = r.IsGemRank(), eventUnique = r.IsEventUniqueRank(), quinceNonBottom = Ch(r.ToQuinceNonBottomSpecialRank().ToCharacter()) };
    }
    var characters = new SortedDictionary<string, string>(StringComparer.Ordinal);
    foreach (var c in Enum.GetValues<YCharacter>().Distinct()) characters.TryAdd(Ch(c.ToChar()), c.ToString());
    var gems = new SortedDictionary<string, string>(StringComparer.Ordinal);
    foreach (var g in Enum.GetValues<YGemColor>().Distinct()) gems.TryAdd(Ch(g.ToChar()), g.ToString());
    var logTypes = new SortedDictionary<string, string>(StringComparer.Ordinal);
    foreach (var t in Enum.GetValues<LogEventType>().Distinct()) if (t.ToCharacter() != '?') logTypes.TryAdd(Ch(t.ToCharacter()), t.ToString());
    var table = new
    {
        format = "yomi-cards/1",
        characters, gems, logTypes, ranks,
        none = Ch(YCharacter.None.ToChar()),
        byCharacter, byGem, cards,
    };
    File.WriteAllText(cardTable, JsonSerializer.Serialize(table, jsonOptions), new UTF8Encoding(false));
    Console.Error.WriteLine($"card table: {cards.Count} cards, {byCharacter.Count} characters, {byGem.Count} gems -> {cardTable}");
    return 0;
}

YRulesGame.allowLog = true;
var steps = ReplayCheck.Load(rest[0], out var header);
if (steps.Count == 0)
{
    Console.Error.WriteLine("no steps in " + rest[0]);
    return 1;
}

List<string> Keys(IEnumerable<CardInstance> cs) => (cs ?? Enumerable.Empty<CardInstance>()).Select(Key).ToList();

var outSteps = new List<object>();
string lastSig = null;
int prevLog = 0;
for (int i = 0; i < steps.Count; i++)
{
    var g = steps[i];
    var events = new List<object>();
    for (int k = prevLog; k < g.log.Count; k++)
    {
        var e = g.log[k];
        events.Add(new
        {
            type = e.type.ToString(),
            p = e.playerIdx,
            turn = e.turnNumber,
            cards = Keys(e.cards),
            reveal = e.revealCodes,
            dmg = e.totalDamage,
            toWinner = e.damageToWinner,
            block = e.isBlockDamage,
            cp = e.totalComboPoints,
            kd = e.endsWithKnockdown,
            edge = e.endsWithEdge,
            desc = Clean(e.abilityTriggerDesc),
            punish = e.isFullComboPunish,
            hits = (e.comboHits ?? new()).Select(h => h.ToString()).ToList(),
        });
    }
    prevLog = g.log.Count;
    var players = g.players.Select(p => new
    {
        life = p.life,
        meter = p.superMeter,
        kd = p.isKnockedDown,
        edge = p.hasTheEdgeForCombats,
        hand = Keys(p.Hand),
        known = Keys(p.revealedHandCards),
        // The deck list keeps its top card last; the record lists it top first.
        deck = Keys(Enumerable.Reverse(p.Deck)),
        discard = Keys(p.Discard),
        ongoing = Keys(p.Ongoing),
    }).ToList();
    string sig = JsonSerializer.Serialize(players);
    if (events.Count == 0 && sig == lastSig) continue;   // nothing new at this step
    lastSig = sig;
    outSteps.Add(new
    {
        step = i,
        turn = g.turnNumber,
        active = g.activePlayerIdx,
        players,
        events,
    });
}

var last = steps[^1];
int? winner = last.players[0].life <= 0 && last.players[1].life > 0 ? 1
    : last.players[1].life <= 0 && last.players[0].life > 0 ? 0 : null;
var first = steps[0];
var record = new
{
    format = "yomi-replay/1",
    source = new { file = Path.GetFileName(rest[0]), header },
    players = Enumerable.Range(0, 2).Select(p => new
    {
        name = HeaderName(header[1 + p]),
        character = first.players[p].character.ToString(),
        gem = first.players[p].gemColor.ToString(),
        ai = header[1 + p].Contains(":Yomibot"),
        startLife = first.players[p].life,
    }).ToList(),
    winner,
    turns = last.turnNumber,
    cards,
    steps = outSteps,
};
var json = JsonSerializer.Serialize(record, jsonOptions);
if (rest.Count > 1) File.WriteAllText(rest[1], json, new UTF8Encoding(false));
else Console.Out.Write(json);
return 0;

static string HeaderName(string line)
{
    var parts = (line ?? "").Split(':');
    return parts.Length > 1 ? parts[1] : line;
}

static string Clean(string s) => s == null ? null : new string(s.Where(ch => ch >= ' ' && ch < 0x7f).ToArray());

static string FindDumps()
{
    for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
    {
        var d = Path.Combine(dir.FullName, "dumps");
        if (File.Exists(Path.Combine(d, "cards.csv"))) return d;
    }
    return null;
}

static class CardNames
{
    public static string Section(YCharacter c) => c switch
    {
        YCharacter.DragonMidori => "Dragon Midori",
        YCharacter.BalBasBeta => "Bal-Bas-Beta",
        _ => c.ToString(),
    };

    // The rank column of cards.csv.
    public static string CsvRank(Rank r)
    {
        string s = r.ToString();
        if (s.StartsWith("Normal_")) return s[7..];
        if (s.StartsWith("Special_")) return s[8..];
        if (s.StartsWith("Super_")) return "Super " + s[6..];
        if (s.StartsWith("River_Finesse_")) return "River F" + s[^1];
        if (s.StartsWith("River_HyperFinesse_")) return "River H" + s[^1];
        if (s.StartsWith("Lum_Item_")) return "Lum Item " + s[9..];
        if (s.StartsWith("Quince_Special_")) return s[15] + "-Bottom";
        if (s.StartsWith("Foreign_")) s = s[8..];
        return s switch
        {
            "Event_YomiCounter" => "Yomi Counter",
            "Event_YagamiCounter" => "Yagami Counter",
            "Event_DarkPact" => "Dark Pact",
            _ => s.Replace('_', ' '),
        };
    }

    // Short label for the viewer's summary line; null when the card is shown by name.
    public static string Short(Rank r)
    {
        string s = r.ToString();
        if (s.StartsWith("Normal_")) return s[7..];
        if (s.StartsWith("Special_")) return s[8..];
        if (s.StartsWith("Super_")) return "S" + s[6..];
        if (s.StartsWith("Foreign_")) s = s[8..];
        return s switch
        {
            "Throw" => "T",
            "Gem_Special" => "S",
            "Gem_Burst" => "B",
            "Gem_Ability" => "A",
            _ => null,
        };
    }

    public static Dictionary<(string, string), string> Load(string path)
    {
        var map = new Dictionary<(string, string), string>();
        string section = null;
        foreach (var row in Csv(File.ReadAllText(path)))
        {
            if (row.Count == 0 || string.IsNullOrEmpty(row[0])) continue;
            bool header = row.Count < 3 || (string.IsNullOrEmpty(row[1]) && string.IsNullOrEmpty(row[2]));
            if (header) { section = row[0]; continue; }
            if (section != null) map[(section, row[0])] = row[2];
        }
        return map;
    }

    static IEnumerable<List<string>> Csv(string text)
    {
        var row = new List<string>();
        var cell = new StringBuilder();
        bool quoted = false;
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            if (quoted)
            {
                if (ch == '"' && i + 1 < text.Length && text[i + 1] == '"') { cell.Append('"'); i++; }
                else if (ch == '"') quoted = false;
                else cell.Append(ch);
            }
            else if (ch == '"') quoted = true;
            else if (ch == ',') { row.Add(cell.ToString()); cell.Clear(); }
            else if (ch == '\n' || ch == '\r')
            {
                if (ch == '\r' && i + 1 < text.Length && text[i + 1] == '\n') i++;
                row.Add(cell.ToString()); cell.Clear();
                yield return row;
                row = new List<string>();
            }
            else if (ch != '\uFEFF') cell.Append(ch);
        }
        if (cell.Length > 0 || row.Count > 0) { row.Add(cell.ToString()); yield return row; }
    }
}
