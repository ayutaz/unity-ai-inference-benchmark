using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

namespace UAIB
{
    [Serializable]
    public class TensorSpecJson
    {
        public string name;
        public int[] shape;
        public string dtype;
        public string file;
        public float quant_scale;
        public int quant_zero_point;
    }

    [Serializable]
    public class ReferenceJson
    {
        public string runtime;
        public string[] files;
    }

    [Serializable]
    public class InputSetJson
    {
        public string tag;
        public List<TensorSpecJson> inputs = new();
        public List<ReferenceJson> references = new();
    }

    /// <summary>Real-image evaluation set (python common.realimages): input [N, ...], one reference file [N, ...] per runtime.</summary>
    [Serializable]
    public class EvalSetJson
    {
        public string tag;
        public int count;
        public TensorSpecJson input;
        public string labels_file;
        public List<ReferenceJson> references = new();

        public bool IsSet => count > 0 && input != null && !string.IsNullOrEmpty(input.file);
    }

    [Serializable]
    public class EntryJson
    {
        public string id, track, model, variant, format, precision, asset_path;
        public List<TensorSpecJson> inputs = new();
        public List<TensorSpecJson> outputs = new();
        public List<ReferenceJson> references = new();
        public bool dynamic;
        public List<InputSetJson> extra_input_sets = new();
        public string signature, category, task, notes;
        public bool export_ok;
        public string export_error;
        public double convert_time_s;
        public long file_size_bytes;
        public string[] source_ops = Array.Empty<string>();
        public string[] tags = Array.Empty<string>();
        public string sentis_quantize;
        public EvalSetJson eval_set;

        public string[] ReferenceFiles(string runtime) => references.FirstOrDefault(r => r.runtime == runtime)?.files;
    }

    [Serializable]
    public class ManifestRoot
    {
        public List<EntryJson> entries = new();
    }

    public static class BenchManifest
    {
        public static string DataRoot => Path.Combine(Application.streamingAssetsPath, "bench");
        public static string DefaultPath => Path.Combine(DataRoot, "manifest.json");

        public static ManifestRoot FromJson(string json) => JsonUtility.FromJson<ManifestRoot>(json);

        public static ManifestRoot Load(string path = null) => FromJson(File.ReadAllText(path ?? DefaultPath));

        /// <summary>Comma separated substrings; an entry matches if its id contains any of them. Empty = all.</summary>
        public static IEnumerable<EntryJson> Filter(IEnumerable<EntryJson> entries, string filter)
        {
            if (string.IsNullOrWhiteSpace(filter)) return entries;
            var parts = filter.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(p => p.Trim()).ToArray();
            return entries.Where(e => parts.Any(p => e.id.Contains(p)));
        }
    }

    public sealed class CliArgs
    {
        readonly Dictionary<string, string> m_Values = new(StringComparer.OrdinalIgnoreCase);

        public static CliArgs Parse(string[] args)
        {
            var a = new CliArgs();
            for (var i = 0; i < args.Length; i++)
            {
                if (!args[i].StartsWith("-")) continue;
                var key = args[i].TrimStart('-');
                var hasValue = i + 1 < args.Length && !args[i + 1].StartsWith("-");
                a.m_Values[key] = hasValue ? args[++i] : "";
            }
            return a;
        }

        public static CliArgs FromEnvironment() => Parse(Environment.GetCommandLineArgs());

        public bool Has(string key) => m_Values.ContainsKey(key);
        public string Get(string key, string def = null) => m_Values.TryGetValue(key, out var v) ? v : def;
        public int GetInt(string key, int def) => int.TryParse(Get(key), out var v) ? v : def;
    }
}
