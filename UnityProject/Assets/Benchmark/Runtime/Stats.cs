using System;
using System.Collections.Generic;
using System.Linq;

namespace UAIB
{
    [Serializable]
    public class LatencyStats
    {
        public int n;
        public double mean, std, min, max, p50, p95, p99;
        public int nTrials;
        public double trialMeanStd;
        public double[] trialMeans = Array.Empty<double>();
        public bool available = true;
    }

    /// <summary>Latency statistics. Percentiles use the numpy default (linear interpolation) definition.</summary>
    public static class Stats
    {
        public static double Percentile(double[] sorted, double p)
        {
            if (sorted.Length == 0) throw new ArgumentException("empty");
            var rank = p / 100.0 * (sorted.Length - 1);
            var lo = (int)Math.Floor(rank);
            var hi = Math.Min(lo + 1, sorted.Length - 1);
            return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
        }

        public static LatencyStats Summarize(IReadOnlyCollection<double> samples)
        {
            if (samples == null || samples.Count == 0) throw new ArgumentException("no samples");
            var xs = samples.ToArray();
            var sorted = (double[])xs.Clone();
            Array.Sort(sorted);
            var mean = xs.Average();
            var std = xs.Length > 1 ? Math.Sqrt(xs.Sum(x => (x - mean) * (x - mean)) / (xs.Length - 1)) : 0;
            return new LatencyStats
            {
                n = xs.Length, mean = mean, std = std, min = sorted[0], max = sorted[^1],
                p50 = Percentile(sorted, 50), p95 = Percentile(sorted, 95), p99 = Percentile(sorted, 99),
                nTrials = 1, trialMeans = new[] { mean },
            };
        }

        public static LatencyStats Aggregate(List<List<double>> trials)
        {
            var nonEmpty = trials.Where(t => t.Count > 0).ToList();
            if (nonEmpty.Count == 0) throw new ArgumentException("no trials");
            var s = Summarize(nonEmpty.SelectMany(t => t).ToArray());
            var means = nonEmpty.Select(t => t.Average()).ToArray();
            s.nTrials = nonEmpty.Count;
            s.trialMeans = means;
            if (means.Length > 1)
            {
                var m = means.Average();
                s.trialMeanStd = Math.Sqrt(means.Sum(x => (x - m) * (x - m)) / (means.Length - 1));
            }
            return s;
        }

        public static LatencyStats Unavailable() => new() { available = false };
    }

    [Serializable]
    public class ErrorStats
    {
        public string reference;
        public int outputIndex;
        public bool comparable = true;
        public double mae, rmse, maxAbs, refAbsMax;
        public int n;
        public bool hasNan;
        public double top1 = -1;
        public string note = "";
    }

    public static class ErrorMetrics
    {
        public static ErrorStats Compute(float[] output, float[] reference)
        {
            var e = new ErrorStats { n = output.Length };
            if (output.Length != reference.Length)
            {
                e.comparable = false;
                e.note = $"size mismatch: output {output.Length} vs reference {reference.Length}";
                return e;
            }
            double sum = 0, sq = 0, max = 0, refMax = 0;
            for (var i = 0; i < output.Length; i++)
            {
                double o = output[i], r = reference[i];
                if (double.IsNaN(o) || double.IsNaN(r)) e.hasNan = true;
                var d = Math.Abs(o - r);
                sum += d;
                sq += d * d;
                if (d > max || double.IsNaN(d)) max = d;
                refMax = Math.Max(refMax, Math.Abs(r));
            }
            var n = Math.Max(1, output.Length);
            e.mae = sum / n;
            e.rmse = Math.Sqrt(sq / n);
            e.maxAbs = max;
            e.refAbsMax = refMax;
            return e;
        }

        public static double Top1Agreement(float[] output, float[] reference, int classes)
        {
            if (classes <= 0 || output.Length != reference.Length || output.Length % classes != 0) return -1;
            var rows = output.Length / classes;
            var agree = 0;
            for (var r = 0; r < rows; r++)
            {
                int ao = 0, ar = 0;
                for (var c = 1; c < classes; c++)
                {
                    if (output[r * classes + c] > output[r * classes + ao]) ao = c;
                    if (reference[r * classes + c] > reference[r * classes + ar]) ar = c;
                }
                if (ao == ar) agree++;
            }
            return (double)agree / rows;
        }
    }
}
