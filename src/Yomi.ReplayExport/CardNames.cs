using System.Text;

/// <summary>Card names from cards.csv, and the card keys the replay site uses.</summary>
static class CardNames
{
    /// <summary>The section of cards.csv a card belongs to: its character, or its gem.</summary>
    public static string From(CardData d) => d.rank.IsGemRank() || d.rank.ToString().StartsWith("Foreign_Gem") ? d.fromGemColor + " Gem" : Section(d.fromCharacter);
    public static string Key(CardData d) => From(d) + "/" + d.rank;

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
