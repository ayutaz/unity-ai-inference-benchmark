using System;
using System.Runtime.InteropServices;
using Unity.Profiling;
using UnityEngine;
using UnityEngine.Profiling;

namespace UAIB
{
    [Serializable]
    public class MemorySnapshot
    {
        public long processPrivateBytes = -1;
        public long processWorkingSetBytes = -1;
        public long unityAllocatedBytes;
        public long unityReservedBytes;
        public long monoUsedBytes;
        public long vramLocalBytes = -1;     // DXGI QueryVideoMemoryInfo(LOCAL).CurrentUsage for this process
        public long vramNonLocalBytes = -1;  // shared system memory used by the GPU for this process
        public string vramNote = "";
    }

    /// <summary>RAM / VRAM / GC measurement helpers (Windows: psapi + DXGI).</summary>
    public static unsafe class MemoryProbe
    {
        static ProfilerRecorder s_GcAlloc;

        /// <summary>
        /// Managed bytes allocated so far in the current frame ("GC Allocated In Frame" profiler counter).
        /// Unity's Mono does not implement GC.GetAllocatedBytesForCurrentThread (always 0), so deltas must be taken
        /// within one frame. Falls back to the GC API when the counter is unavailable.
        /// </summary>
        public static long AllocatedBytesInFrame()
        {
            if (!s_GcAlloc.Valid)
                s_GcAlloc = ProfilerRecorder.StartNew(ProfilerCategory.Memory, "GC Allocated In Frame");
            return s_GcAlloc.Valid ? s_GcAlloc.CurrentValue : GC.GetAllocatedBytesForCurrentThread();
        }

        /// <summary>True when the graphics device is a real GPU (not WARP / Microsoft Basic Render Driver).</summary>
        public static bool HasHardwareGpu =>
            SystemInfo.supportsComputeShaders && SystemInfo.graphicsDeviceVendorID != 0x1414 &&
            !(SystemInfo.graphicsDeviceName ?? "").Contains("Basic Render");

        public static MemorySnapshot Snapshot()
        {
            var s = new MemorySnapshot
            {
                unityAllocatedBytes = Profiler.GetTotalAllocatedMemoryLong(),
                unityReservedBytes = Profiler.GetTotalReservedMemoryLong(),
                monoUsedBytes = Profiler.GetMonoUsedSizeLong(),
            };
            (s.processPrivateBytes, s.processWorkingSetBytes) = ProcessMemory();
            (s.vramLocalBytes, s.vramNonLocalBytes, s.vramNote) = Vram();
            return s;
        }

        public static long ProcessPrivateBytes() => ProcessMemory().privateBytes;

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
        [StructLayout(LayoutKind.Sequential)]
        struct ProcessMemoryCountersEx
        {
            public uint cb, PageFaultCount;
            public UIntPtr PeakWorkingSetSize, WorkingSetSize, QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage,
                QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage, PagefileUsage, PeakPagefileUsage, PrivateUsage;
        }

        [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
        [DllImport("kernel32.dll", EntryPoint = "K32GetProcessMemoryInfo")]
        static extern bool GetProcessMemoryInfo(IntPtr process, out ProcessMemoryCountersEx counters, uint size);

        static (long privateBytes, long workingSet) ProcessMemory()
        {
            var c = new ProcessMemoryCountersEx { cb = (uint)Marshal.SizeOf<ProcessMemoryCountersEx>() };
            return GetProcessMemoryInfo(GetCurrentProcess(), out c, c.cb)
                ? ((long)c.PrivateUsage.ToUInt64(), (long)c.WorkingSetSize.ToUInt64())
                : (-1, -1);
        }

        // ---- DXGI: IDXGIAdapter3::QueryVideoMemoryInfo gives per-process GPU memory usage ----
        [StructLayout(LayoutKind.Sequential)]
        struct DxgiQueryVideoMemoryInfo { public ulong Budget, CurrentUsage, AvailableForReservation, CurrentReservation; }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct DxgiAdapterDesc1
        {
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
            public uint VendorId, DeviceId, SubSysId, Revision;
            public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
            public uint LuidLow; public int LuidHigh;
            public uint Flags;
        }

        [DllImport("dxgi.dll")] static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr factory);

        static readonly Guid k_IidFactory1 = new("770aae78-f26f-4dba-a829-253c83d1b387");
        static readonly Guid k_IidAdapter3 = new("645967A4-1392-4310-A798-8053CE3E93FD");
        static IntPtr s_Adapter3;
        static string s_AdapterName;

        static IntPtr Vtbl(IntPtr obj, int slot) => (*(IntPtr**)obj)[slot];

        static void Release(IntPtr obj)
        {
            if (obj != IntPtr.Zero) ((delegate* unmanaged[Stdcall]<IntPtr, uint>)Vtbl(obj, 2))(obj);
        }

        static IntPtr FindAdapter3()
        {
            if (s_Adapter3 != IntPtr.Zero) return s_Adapter3;
            var iid = k_IidFactory1;
            if (CreateDXGIFactory1(ref iid, out var factory) < 0) return IntPtr.Zero;
            var wanted = SystemInfo.graphicsDeviceName ?? "";
            IntPtr best = IntPtr.Zero;
            ulong bestVram = 0;
            string bestName = null;
            var bestIsExact = false;
            for (uint i = 0; ; i++)
            {
                IntPtr adapter;
                var hr = ((delegate* unmanaged[Stdcall]<IntPtr, uint, IntPtr*, int>)Vtbl(factory, 12))(factory, i, &adapter); // EnumAdapters1
                if (hr < 0) break;
                DxgiAdapterDesc1 desc;
                var descPtr = Marshal.AllocHGlobal(Marshal.SizeOf<DxgiAdapterDesc1>());
                try
                {
                    ((delegate* unmanaged[Stdcall]<IntPtr, IntPtr, int>)Vtbl(adapter, 10))(adapter, descPtr); // GetDesc1
                    desc = Marshal.PtrToStructure<DxgiAdapterDesc1>(descPtr);
                }
                finally { Marshal.FreeHGlobal(descPtr); }

                var g = k_IidAdapter3;
                IntPtr a3;
                var qi = ((delegate* unmanaged[Stdcall]<IntPtr, Guid*, IntPtr*, int>)Vtbl(adapter, 0))(adapter, &g, &a3);
                Release(adapter);
                if (qi < 0) continue;
                var vram = desc.DedicatedVideoMemory.ToUInt64();
                var exact = wanted.Length > 0 && desc.Description.Contains(wanted);
                var take = best == IntPtr.Zero || (exact && !bestIsExact) || (exact == bestIsExact && vram > bestVram);
                if (take)
                {
                    Release(best);
                    best = a3;
                    bestVram = vram;
                    bestName = desc.Description;
                    bestIsExact = exact;
                }
                else Release(a3);
            }
            Release(factory);
            s_Adapter3 = best;
            s_AdapterName = bestName;
            return best;
        }

        static (long local, long nonLocal, string note) Vram()
        {
            try
            {
                var a = FindAdapter3();
                if (a == IntPtr.Zero) return (-1, -1, "DXGI adapter3 not found");
                DxgiQueryVideoMemoryInfo local, nonLocal;
                var f = (delegate* unmanaged[Stdcall]<IntPtr, uint, int, DxgiQueryVideoMemoryInfo*, int>)Vtbl(a, 14); // QueryVideoMemoryInfo
                if (f(a, 0, 0, &local) < 0 || f(a, 0, 1, &nonLocal) < 0) return (-1, -1, "QueryVideoMemoryInfo failed");
                return ((long)local.CurrentUsage, (long)nonLocal.CurrentUsage, s_AdapterName);
            }
            catch (Exception e)
            {
                return (-1, -1, e.GetType().Name + ": " + e.Message);
            }
        }
#else
        static (long privateBytes, long workingSet) ProcessMemory() => (-1, -1);
        static (long local, long nonLocal, string note) Vram() => (-1, -1, "not Windows");
#endif
    }
}
