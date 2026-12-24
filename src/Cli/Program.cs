using System.Diagnostics;
using System.Text.Json;
using OpenCvSharp;
using AIwatermarkremove.Core;

namespace AIwatermarkremove.Cli;

internal static class Program
{
    private static string? Opt(Dictionary<string, string> opts, string key) =>
        opts.TryGetValue(key, out var v) ? v : null;

    private static int Main(string[] argv)
    {
        if (argv.Length == 0)
        {
            Console.WriteLine("usage: onomark-cli process --models <dir> --out <dir> <images...>");
            Console.WriteLine("       onomark-cli compare --models <dir> --index <golden/index.json> [--limit N]");
            return 1;
        }

        var mode = argv[0];
        var opts = new Dictionary<string, string>();
        var files = new List<string>();
        for (int i = 1; i < argv.Length; i++)
        {
            if (argv[i].StartsWith("--") && i + 1 < argv.Length && !argv[i + 1].StartsWith("--"))
            {
                opts[argv[i][2..]] = argv[++i];
            }
            else if (argv[i].StartsWith("--"))
            {
                opts[argv[i][2..]] = "1";
            }
            else files.Add(argv[i]);
        }

        var models = Opt(opts, "models") ?? "models";
        if (!Directory.Exists(models))
        {
            Console.Error.WriteLine($"models dir not found: {models}");
            return 2;
        }
        Assets.Init(models);
        Console.WriteLine($"models: {models}");

        var sw = Stopwatch.StartNew();
        using var pipeline = new Pipeline();
        Console.WriteLine($"pipeline loaded in {sw.ElapsedMilliseconds} ms");

        return mode switch
        {
            "process" => RunProcess(pipeline, opts, files),
            "compare" => RunCompare(pipeline, opts),
            _ => 1
        };
    }

    private static int RunProcess(Pipeline pipeline, Dictionary<string, string> opts, List<string> files)
    {
        var outDir = Opt(opts, "out") ?? "out";
        Directory.CreateDirectory(outDir);
        foreach (var f in files)
        {
            var name = Path.GetFileNameWithoutExtension(f);
            var dst = Path.Combine(outDir, name + "_clean.png");
            var sw = Stopwatch.StartNew();
            var res = pipeline.Process(f, dst);
            Console.WriteLine($"{Path.GetFileName(f)}  {sw.ElapsedMilliseconds}ms  status={res.Status}  " +
                              $"boxes={res.Regions.Count}  methods=[{string.Join(",", res.Methods)}]");
            File.WriteAllText(Path.Combine(outDir, name + ".json"),
                JsonSerializer.Serialize(res.ToJson(), new JsonSerializerOptions { WriteIndented = true }));
        }
        return 0;
    }

    private static int RunCompare(Pipeline pipeline, Dictionary<string, string> opts)
    {
        var index = Opt(opts, "index") ?? "";
        int limit = int.TryParse(Opt(opts, "limit"), out var l) ? l : int.MaxValue;
        var outDir = Opt(opts, "out");
        using var doc = JsonDocument.Parse(File.ReadAllText(index));
        int ok = 0, boxMismatch = 0, statusMismatch = 0, errors = 0, n = 0;
        foreach (var e in doc.RootElement.EnumerateArray())
        {
            if (n >= limit) break;
            if (!e.TryGetProperty("input", out var inpE) || !e.TryGetProperty("status", out var stE)) continue;
            var input = inpE.GetString()!;
            var filter = Opt(opts, "filter");
            if (filter != null && !input.Contains(filter, StringComparison.OrdinalIgnoreCase)) continue;
            n++;
            var expectedStatus = stE.GetString();
            var expectedBoxes = new List<double[]>();
            if (e.TryGetProperty("boxes", out var bx))
                foreach (var b in bx.EnumerateArray())
                    expectedBoxes.Add(b.EnumerateArray().Select(v => v.GetDouble()).ToArray());

            string dst = outDir != null
                ? Path.Combine(outDir, Path.GetFileNameWithoutExtension(input) + "_clean.png")
                : Path.Combine(Path.GetTempPath(), "onomark_cmp.png");
            try
            {
                var sw = Stopwatch.StartNew();
                var res = pipeline.Process(input, outDir != null ? dst : null);
                long ms = sw.ElapsedMilliseconds;
                bool statusOk = res.Status == expectedStatus;
                bool boxesOk = res.Regions.Count == expectedBoxes.Count;
                double maxDelta = 0;
                if (boxesOk)
                {
                    for (int i = 0; i < expectedBoxes.Count; i++)
                        for (int k = 0; k < 4; k++)
                            maxDelta = Math.Max(maxDelta, Math.Abs(res.Regions[i].Box[k] - expectedBoxes[i][k]));
                    if (expectedBoxes.Count == 0) maxDelta = 0;
                    boxesOk = maxDelta <= 2.0;
                }
                if (statusOk && boxesOk) ok++;
                else if (!statusOk) statusMismatch++;
                else boxMismatch++;
                Console.WriteLine(
                    $"{(statusOk && boxesOk ? "OK  " : "DIFF")} {Path.GetFileName(input),-48} {ms,5}ms " +
                    $"status={res.Status}({expectedStatus}) boxes={res.Regions.Count}/{expectedBoxes.Count} " +
                    $"maxdelta={maxDelta:F2}");
                if (!(statusOk && boxesOk))
                {
                    string F(float[] b) => $"[{b[0]:F1},{b[1]:F1},{b[2]:F1},{b[3]:F1}]";
                    string G(double[] b) => $"[{b[0]:F1},{b[1]:F1},{b[2]:F1},{b[3]:F1}]";
                    Console.WriteLine("       got: " + string.Join(" ", res.Regions.Select(r => F(r.Box) + ":" + r.Source)));
                    Console.WriteLine("       exp: " + string.Join(" ", expectedBoxes.Select(G)));
                }
            }
            catch (Exception ex)
            {
                errors++;
                Console.WriteLine($"ERR  {Path.GetFileName(input)}  {ex.GetType().Name}: {ex.Message}");
            }
        }
        Console.WriteLine($"\n== compare: {ok}/{n} exact, {statusMismatch} status, {boxMismatch} box, {errors} errors ==");
        return 0;
    }
}
