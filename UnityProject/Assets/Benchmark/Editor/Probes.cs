using System;
using Unity.Profiling;
using UnityEditor;
using UnityEngine;
using UnityEngine.Profiling;

namespace UAIB.Editor
{
    /// <summary>Environment probes used while building the harness (kept for reproducibility).</summary>
    public static class Probes
    {
        public static void GcCounters()
        {
            using var rec = ProfilerRecorder.StartNew(ProfilerCategory.Memory, "GC Allocated In Frame");
            using var recCount = ProfilerRecorder.StartNew(ProfilerCategory.Memory, "GC Allocation In Frame Count");
            long a0 = GC.GetAllocatedBytesForCurrentThread(), c0 = Profiler.GetMonoUsedSizeLong();
            long r0 = rec.CurrentValue, n0 = recCount.CurrentValue;
            var junk = new byte[1 << 20];
            long a1 = GC.GetAllocatedBytesForCurrentThread(), c1 = Profiler.GetMonoUsedSizeLong();
            long r1 = rec.CurrentValue, n1 = recCount.CurrentValue;
            Debug.Log($"[UAIB-PROBE] alloc={junk.Length} perThread={a1 - a0} monoUsed={c1 - c0} recorder={r1 - r0} (valid={rec.Valid}) recorderCount={n1 - n0} runtime={Environment.Version} {System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription}");
            if (Application.isBatchMode) EditorApplication.Exit(0);
        }
    }
}
