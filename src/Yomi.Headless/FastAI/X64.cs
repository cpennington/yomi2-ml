namespace Yomi.Headless;

/// <summary>(int)x as an Intel or AMD processor does it: int.MinValue for NaN and for what an int cannot hold. An Apple chip gives 0 or the nearest int, and the Hard AI's card values
/// are NaN now and then, so it chose other cards on a Mac (2026-12-31).</summary>
static class X64
{
    public static int Int(double x) => x > -2147483649.0 && x < 2147483648.0 ? (int)x : int.MinValue;
}
