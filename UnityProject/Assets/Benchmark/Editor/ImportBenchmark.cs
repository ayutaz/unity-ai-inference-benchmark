using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace UAIB.Editor
{
    /// <summary>Forced re-import timing of model files and capture of importer warnings / errors.</summary>
    public static class ImportBenchmark
    {
        public static string ProjectRoot => Path.GetFullPath(Path.Combine(Application.dataPath, ".."));

        public static ImportResult Measure(EntryJson e, int trials)
        {
            var r = new ImportResult { attempted = true };
            var path = e.asset_path.Replace('\\', '/');
            if (!File.Exists(Path.Combine(ProjectRoot, path)))
            {
                r.ok = false;
                r.errors.Add($"file not found: {path}");
                return r;
            }

            if (e.format == "tflite") ConfigureSignature(path, e.signature, r);

            var errors = new HashSet<string>();
            var warnings = new HashSet<string>();
            void OnLog(string msg, string stack, LogType type)
            {
                var first = msg.Split('\n')[0].Trim();
                if (type is LogType.Error or LogType.Exception or LogType.Assert) errors.Add(first);
                else if (type == LogType.Warning) warnings.Add(first);
            }

            var times = new List<double>();
            Application.logMessageReceived += OnLog;
            try
            {
                for (var i = 0; i < Math.Max(1, trials); i++)
                {
                    var t0 = Stopwatch.GetTimestamp();
                    AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
                    times.Add((Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency);
                }
            }
            finally
            {
                Application.logMessageReceived -= OnLog;
            }

            r.times = Stats.Summarize(times);
            r.errors.AddRange(errors);
            r.warnings.AddRange(warnings);
            var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(path);
            r.ok = asset != null && r.errors.Count == 0;
            if (asset == null && r.errors.Count == 0) r.errors.Add("ModelAsset was not created");
            if (e.format == "tflite") ReadSignatures(path, r);
            return r;
        }

        static void ConfigureSignature(string path, string signature, ImportResult r)
        {
            var importer = AssetImporter.GetAtPath(path);
            if (importer == null) return;
            var so = new SerializedObject(importer);
            var key = so.FindProperty("signatureKey");
            if (key == null) return;
            var wanted = signature ?? "";
            if (key.stringValue != wanted && !string.IsNullOrEmpty(wanted))
            {
                key.stringValue = wanted;
                so.ApplyModifiedPropertiesWithoutUndo();
                importer.SaveAndReimport();
            }
        }

        static void ReadSignatures(string path, ImportResult r)
        {
            var importer = AssetImporter.GetAtPath(path);
            if (importer == null) return;
            var so = new SerializedObject(importer);
            r.signature = so.FindProperty("signatureKey")?.stringValue ?? "";
            var keys = so.FindProperty("signatureKeys");
            if (keys is { isArray: true })
                for (var i = 0; i < keys.arraySize; i++) r.availableSignatures.Add(keys.GetArrayElementAtIndex(i).stringValue);
        }

        public static ModelAsset LoadAsset(EntryJson e) => AssetDatabase.LoadAssetAtPath<ModelAsset>(e.asset_path.Replace('\\', '/'));
    }
}
