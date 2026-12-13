using System;
using System.Collections.Generic;
using UnityEngine;

namespace UAIB
{
    [Serializable]
    public class BenchmarkConfig
    {
        public int warmup = 20;
        public int iterations = 100;
        public int trials = 5;
        public int importTrials = 5;
        public int loadTrials = 5;
        public int extraSetIterations = 20;
        public int gpuTimerFrames = 100;
    }

    public class InputData
    {
        public string name;
        public int[] shape;
        public bool isInt;
        public float[] floats;
        public int[] ints;
    }

    public class InputSet
    {
        public string tag;
        public List<InputData> tensors = new();
        /// <summary>runtime -> one reference array per output</summary>
        public Dictionary<string, List<float[]>> references = new();
    }

    [Serializable]
    public class OutputData
    {
        public string name;
        public int[] shape;
        [NonSerialized] public float[] values;
    }

    [Serializable]
    public class InferenceResult
    {
        public string backend;
        public string inputTag;
        public bool ok;
        public bool skipped;
        public string error = "";
        public double workerCreateMs;
        public double firstInferenceMs;
        /// <summary>CPU time to return from Worker.Schedule (inputs already set).</summary>
        public LatencyStats schedule;
        /// <summary>Inputs resident on the backend: Schedule + blocking download of every output.</summary>
        public LatencyStats resident;
        /// <summary>Upload inputs from managed arrays + Schedule + download outputs.</summary>
        public LatencyStats e2e;
        /// <summary>Download of already computed outputs only (transfer cost).</summary>
        public LatencyStats download;
        /// <summary>GPU execution time from GPU timestamp queries (CommandBuffer + Recorder). Player / PlayMode only.</summary>
        public LatencyStats gpu;
        public string gpuNote = "";
        public double gcAllocBytesPerSchedule;
        public double gcAllocBytesPerInferenceWithDownload;
        public MemorySnapshot memBefore;
        public MemorySnapshot memAfterWorker;
        public MemorySnapshot memAfterRun;
        public List<OutputData> outputs = new();
        public List<ErrorStats> errors = new();
        public List<string> outputFiles = new();
    }

    [Serializable]
    public class OpCount
    {
        public string op;
        public int count;
    }

    [Serializable]
    public class GraphInfo
    {
        public int layerCount;
        public int constantCount;
        public long constantBytes;
        public List<OpCount> layerHistogram = new();
        public List<string> inputs = new();
        public List<string> outputs = new();
        public string producer;
    }

    [Serializable]
    public class ImportResult
    {
        public bool attempted;
        public bool ok;
        public LatencyStats times;
        public List<string> errors = new();
        public List<string> warnings = new();
        public string signature = "";
        public List<string> availableSignatures = new();
    }

    [Serializable]
    public class ModelReport
    {
        public string id, track, model, variant, format, precision, category, task;
        public bool exportOk;
        public string exportError = "";
        public long sourceFileBytes;
        public long sentisSerializedBytes;
        public string sentisQuantize = "";
        public double quantizeMs = -1;
        public ImportResult import = new();
        public bool loadOk;
        public string loadError = "";
        public LatencyStats load;
        public MemorySnapshot memBeforeLoad;
        public MemorySnapshot memAfterLoad;
        public GraphInfo graph;
        public List<InferenceResult> runs = new();
    }

    [Serializable]
    public class EnvironmentInfo
    {
        public string timestampUtc;
        public string runner; // editor | player
        public string unityVersion;
        public string sentisVersion = "2.6.1";
        public string platform;
        public string scriptingBackend;
        public bool isDevelopmentBuild;
        public string graphicsDeviceType;
        public string graphicsDeviceName;
        public int graphicsMemoryMB;
        public string processorType;
        public int processorCount;
        public int systemMemoryMB;
        public string operatingSystem;
        public bool supportsComputeShaders;
        public bool supportsGpuRecorder;
        public bool hardwareGpu;

        public static EnvironmentInfo Capture(string runner) => new()
        {
            timestampUtc = DateTime.UtcNow.ToString("o"),
            runner = runner,
            unityVersion = Application.unityVersion,
            platform = Application.platform.ToString(),
#if ENABLE_IL2CPP
            scriptingBackend = "IL2CPP",
#else
            scriptingBackend = "Mono",
#endif
            isDevelopmentBuild = Debug.isDebugBuild,
            graphicsDeviceType = SystemInfo.graphicsDeviceType.ToString(),
            graphicsDeviceName = SystemInfo.graphicsDeviceName,
            graphicsMemoryMB = SystemInfo.graphicsMemorySize,
            processorType = SystemInfo.processorType,
            processorCount = SystemInfo.processorCount,
            systemMemoryMB = SystemInfo.systemMemorySize,
            operatingSystem = SystemInfo.operatingSystem,
            supportsComputeShaders = SystemInfo.supportsComputeShaders,
            supportsGpuRecorder = SystemInfo.supportsGpuRecorder,
            hardwareGpu = MemoryProbe.HasHardwareGpu,
        };
    }

    [Serializable]
    public class RunReport
    {
        public EnvironmentInfo environment;
        public BenchmarkConfig config;
        public List<ModelReport> models = new();
        public double totalSeconds;
    }
}
