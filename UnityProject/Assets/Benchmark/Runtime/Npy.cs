using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace UAIB
{
    /// <summary>Minimal .npy (v1/v2, little endian, C order) reader / writer.</summary>
    public sealed class NpyArray
    {
        public string dtype;
        public int[] shape;
        public byte[] data;

        public int length => shape.Aggregate(1, (a, b) => a * b);

        public float[] ToFloat()
        {
            var n = length;
            var r = new float[n];
            switch (dtype)
            {
                case "<f4": Buffer.BlockCopy(data, 0, r, 0, n * 4); break;
                case "<f8": for (var i = 0; i < n; i++) r[i] = (float)BitConverter.ToDouble(data, i * 8); break;
                case "<f2": for (var i = 0; i < n; i++) r[i] = HalfToFloat(BitConverter.ToUInt16(data, i * 2)); break;
                default:
                    var ints = ToInt();
                    for (var i = 0; i < n; i++) r[i] = ints[i];
                    break;
            }
            return r;
        }

        public int[] ToInt()
        {
            var n = length;
            var r = new int[n];
            switch (dtype)
            {
                case "<i4": Buffer.BlockCopy(data, 0, r, 0, n * 4); break;
                case "<i8": for (var i = 0; i < n; i++) r[i] = (int)Math.Clamp(BitConverter.ToInt64(data, i * 8), int.MinValue, int.MaxValue); break;
                case "|i1": for (var i = 0; i < n; i++) r[i] = (sbyte)data[i]; break;
                case "|u1": case "|b1": for (var i = 0; i < n; i++) r[i] = data[i]; break;
                case "<i2": for (var i = 0; i < n; i++) r[i] = BitConverter.ToInt16(data, i * 2); break;
                case "<u2": for (var i = 0; i < n; i++) r[i] = BitConverter.ToUInt16(data, i * 2); break;
                case "<f4": case "<f8": case "<f2":
                    var f = ToFloat();
                    for (var i = 0; i < n; i++) r[i] = (int)f[i];
                    break;
                default: throw new FormatException($"unsupported npy dtype {dtype}");
            }
            return r;
        }

        public bool IsFloat => dtype.Contains("f");

        static float HalfToFloat(ushort h)
        {
            var sign = (h >> 15) & 1;
            var exp = (h >> 10) & 0x1F;
            var mant = h & 0x3FF;
            float v = exp == 0 ? mant * MathF.Pow(2, -24) : exp == 31 ? (mant == 0 ? float.PositiveInfinity : float.NaN) : (1 + mant / 1024f) * MathF.Pow(2, exp - 15);
            return sign == 1 ? -v : v;
        }
    }

    public static class Npy
    {
        static readonly Regex k_Descr = new(@"'descr'\s*:\s*'([^']+)'");
        static readonly Regex k_Fortran = new(@"'fortran_order'\s*:\s*(True|False)");
        static readonly Regex k_Shape = new(@"'shape'\s*:\s*\(([^)]*)\)");

        public static NpyArray Read(string path) => Parse(File.ReadAllBytes(path));

        public static NpyArray Parse(byte[] bytes)
        {
            if (bytes.Length < 10 || bytes[0] != 0x93 || Encoding.ASCII.GetString(bytes, 1, 5) != "NUMPY")
                throw new FormatException("not a .npy file");
            int major = bytes[6];
            int headerLen, offset;
            if (major == 1) { headerLen = BitConverter.ToUInt16(bytes, 8); offset = 10; }
            else { headerLen = (int)BitConverter.ToUInt32(bytes, 8); offset = 12; }
            var header = Encoding.ASCII.GetString(bytes, offset, headerLen);
            var descr = k_Descr.Match(header).Groups[1].Value;
            if (k_Fortran.Match(header).Groups[1].Value == "True")
                throw new FormatException("fortran_order npy is not supported");
            var shapeStr = k_Shape.Match(header).Groups[1].Value;
            var shape = shapeStr.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(s => int.Parse(s.Trim())).ToArray();
            var start = offset + headerLen;
            var data = new byte[bytes.Length - start];
            Buffer.BlockCopy(bytes, start, data, 0, data.Length);
            return new NpyArray { dtype = descr, shape = shape, data = data };
        }

        public static void WriteFloat(string path, float[] values, int[] shape)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var shapeStr = shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(", ", shape) + ")";
            var header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': {shapeStr}, }}";
            var pad = (64 - (10 + header.Length + 1) % 64) % 64;
            header += new string(' ', pad) + "\n";
            using var fs = File.Create(path);
            fs.WriteByte(0x93);
            fs.Write(Encoding.ASCII.GetBytes("NUMPY"));
            fs.WriteByte(1);
            fs.WriteByte(0);
            fs.Write(BitConverter.GetBytes((ushort)header.Length));
            fs.Write(Encoding.ASCII.GetBytes(header));
            var raw = new byte[values.Length * 4];
            Buffer.BlockCopy(values, 0, raw, 0, raw.Length);
            fs.Write(raw);
        }
    }
}
